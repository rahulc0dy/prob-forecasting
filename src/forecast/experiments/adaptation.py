"""E4: does drift-triggered adaptation recover faster than none, and match periodic retraining at the
same retrain budget?

Strategies (same model, fit window and recency weighting for all):
    none, aci, periodic, periodic+aci, policy, policy+aci, oracle
Synthetic: replicated panels with a known change (abrupt, gradual) and null panels (no change), so the cost
of false retrains is measured too. Melbourne: the 2020 validation period with the first two lockdowns.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import yaml

from forecast.backtest.harness import run_backtest
from forecast.data.splits import origins
from forecast.data.synthetic import SyntheticSpec, make_latent, sample_panel
from forecast.drift.injector import inject
from forecast.eval.metrics import score, seasonal_naive_scale
from forecast.experiments.config import load_config, load_dataset, make_model, regimes
from forecast.policy.strategies import DriftPolicy, Oracle, Scheduled, Static
from forecast.probabilistic.conformal import ConformalRecalibrator
from forecast.reporting.store import RESULTS, save_table

STRATEGIES = ["none", "aci", "periodic", "periodic+aci", "policy", "policy+aci", "oracle"]


def _thresholds() -> dict:
    path = RESULTS / "drift_thresholds.json"
    if path.exists():
        t = json.loads(path.read_text())
        return {"mean_threshold": t["cusum_mean"], "scale_threshold": t["cusum_scale"]}
    return {}


def _strategy(name: str, cfg: dict, scales, budget: int, n_days: int, changes, delay: int):
    base = name.split("+")[0]
    if base == "none" or base == "aci":
        return Static()
    if base == "periodic":
        return Scheduled(every=max(n_days // (budget + 1), 1), budget=budget)
    if base == "oracle":
        return Oracle(changes, delays=delay, budget=budget)
    if base == "policy":
        return DriftPolicy(scales, budget=budget, **cfg["policy"], **_thresholds())
    raise ValueError(name)


def _run_all(model_factory, panel, orig, cfg, scales, budget, changes, delay, fit_window):
    H = cfg["horizon"]
    out = {}
    for name in STRATEGIES:
        strat = _strategy(name, cfg, scales, budget, len(orig), changes, delay)
        cal = None
        if name.endswith("aci"):
            cal = ConformalRecalibrator(panel.series, H, "aci", **cfg["aci"])
        elif name.startswith(
            "policy"
        ):  # the policy's "recalibrate" action refreshes a split corrector
            cal = ConformalRecalibrator(panel.series, H, "split", window=cfg["aci"]["window"])
        res = run_backtest(
            model_factory(),
            panel,
            orig,
            H,
            strat,
            cal,
            fit_window=fit_window,
            halflife=cfg["halflife"],
            reset_calibrator_on_retrain=cfg.get("reset_calibrator_on_retrain", True),
            name=name,
        )
        out[name] = res
    return out


def _daily(res, scales) -> pd.DataFrame:
    sc = score(res.records, scales)
    return sc.groupby("date")[["scrps", "cov80", "cov90"]].mean()


def _synthetic(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = cfg["synthetic"]
    H = cfg["horizon"]
    spec = SyntheticSpec(**s["spec"])
    rows, logs = [], []
    lo, hi = (pd.Timestamp(d) for d in s["change_range"])
    for scen, drift in s["scenarios"].items():
        for rep in range(s["n_reps"]):
            seed = s["seed_offset"] + rep
            rng = np.random.default_rng(seed)
            latent = make_latent(spec, rng)
            tau = lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days + 1)))
            if drift is not None:
                latent, _ = inject(latent, [{**drift, "start": tau}])
            panel = sample_panel(latent, rng, name=f"adapt_{scen}_{rep}")
            orig = origins(s["first_origin"], panel.y.index[-1], H, 1)
            scales = seasonal_naive_scale(panel.y, s["first_origin"])
            results = _run_all(
                lambda: make_model(s["model"], H),
                panel,
                orig,
                cfg,
                scales,
                s["budget"],
                [tau] if drift is not None else [],
                s["oracle_delays"],
                cfg["fit_window"],
            )
            daily = {k: _daily(v, scales) for k, v in results.items()}
            steady = (
                daily["oracle"]["scrps"]
                .loc[tau + pd.Timedelta(days=60) : tau + pd.Timedelta(days=119)]
                .mean()
            )
            for name, d in daily.items():
                rel = (d.index - tau).days
                roll = d["scrps"].rolling(14).mean()
                ok = (rel >= 14) & (roll <= 1.2 * steady).to_numpy()
                rec = {
                    "scenario": scen,
                    "rep": rep,
                    "strategy": name,
                    "retrains": results[name].timing["n_fits"] - 1,
                    "recalibrations": int(
                        (results[name].actions.get("action", pd.Series()) == "recalibrate").sum()
                    ),
                    "scrps_all": d["scrps"].mean(),
                    "scrps_pre": d["scrps"][(rel >= -60) & (rel < 0)].mean(),
                    "scrps_0_28": d["scrps"][(rel >= 0) & (rel < 28)].mean(),
                    "scrps_28_91": d["scrps"][(rel >= 28) & (rel < 91)].mean(),
                    "scrps_91_end": d["scrps"][rel >= 91].mean(),
                    "cov80_0_91": d["cov80"][(rel >= 0) & (rel < 91)].mean(),
                    "cov90_0_91": d["cov90"][(rel >= 0) & (rel < 91)].mean(),
                    "recovery_days": (
                        float(rel[ok][0]) if drift is not None and ok.any() else np.nan
                    ),
                }
                rows.append(rec)
                if name.startswith("policy") and len(results[name].actions):
                    logs.append(
                        results[name].actions.assign(
                            scenario=scen, rep=rep, strategy=name, change=tau
                        )
                    )
            print(f"  synthetic {scen} rep {rep} done", flush=True)
    return pd.DataFrame(rows), (pd.concat(logs, ignore_index=True) if logs else pd.DataFrame())


def _melbourne(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = cfg["melbourne"]
    mcfg = load_config(m["config"])
    panel, splits = load_dataset(mcfg)
    H = cfg["horizon"]
    orig = origins(*splits.period("val"), H, 1)
    scales = seasonal_naive_scale(panel.y, splits.train_end)
    tuning = RESULTS / "melbourne_tuning.json"
    tuned = json.loads(tuning.read_text())["best"] if tuning.exists() else {}
    rows, logs = [], []
    for spec in m["models"]:
        label = spec["kind"] + ("_" + spec["mode"] if "mode" in spec else "")
        results = _run_all(
            lambda spec=spec: make_model(spec, H, 0, tuned),
            panel,
            orig,
            cfg,
            scales,
            m["budget"],
            m["change_dates"],
            m["oracle_delays"],
            m["fit_window"],
        )
        for name, res in results.items():
            sc = score(res.records, scales)
            sc["regime"] = regimes(panel, sc)
            g = sc.groupby("regime")[["scrps", "cov80", "cov90"]].mean()
            rec = {
                "model": label,
                "strategy": name,
                "retrains": res.timing["n_fits"] - 1,
                "recalibrations": int(
                    (res.actions.get("action", pd.Series()) == "recalibrate").sum()
                ),
                "scrps_all": sc["scrps"].mean(),
                "cov90_all": sc["cov90"].mean(),
                "fit_seconds": res.timing["fit_seconds"],
            }
            for reg in g.index:
                rec.update({f"{k}_{reg}": g.loc[reg, k] for k in g.columns})
            rows.append(rec)
            if len(res.actions):
                logs.append(res.actions.assign(model=label, strategy=name))
            daily = sc.groupby("date")["scrps"].mean().rename(f"{label}|{name}")
            daily.to_frame().to_csv(RESULTS / f"adapt_melbourne_daily_{label}_{name}.csv")
        print(f"  melbourne {label} done", flush=True)
    return pd.DataFrame(rows), (pd.concat(logs, ignore_index=True) if logs else pd.DataFrame())


def run(config_path: str = "configs/adapt.yaml", part: str = "all") -> dict[str, pd.DataFrame]:
    """part: 'synthetic', 'melbourne' or 'all'. Melbourne uses the tuned LightGBM parameters, so run it
    after `forecast benchmark --config configs/melbourne.yaml` has tuned."""
    cfg = yaml.safe_load(open(config_path))
    t0 = time.perf_counter()
    tables = {}
    if part in ("synthetic", "all"):
        syn, syn_logs = _synthetic(cfg)
        summary = (
            syn.groupby(["scenario", "strategy"])
            .agg(["mean", "sem"])
            .drop(columns=["rep"], level=0)
        )
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        tables.update(
            adapt_synthetic_reps=syn,
            adapt_synthetic=summary.reset_index(),
            adapt_synthetic_decisions=syn_logs,
        )
    if part in ("melbourne", "all"):
        if not (RESULTS / "melbourne_tuning.json").exists():
            raise RuntimeError("run the Melbourne benchmark first (it tunes LightGBM)")
        mel, mel_logs = _melbourne(cfg)
        tables.update(adapt_melbourne=mel, adapt_melbourne_decisions=mel_logs)
    for k, v in tables.items():
        save_table(v, k)
    print(f"adaptation ({part}) done in {time.perf_counter() - t0:.0f}s")
    return tables
