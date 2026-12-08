"""E1 benchmark and E2 calibration study: every model, one walk-forward protocol.

Daily origins across the period, refit every `refit_every` days (the same schedule for every model),
3 seeds for learned models, tuned hyperparameters from the inner tuning window.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from forecast.backtest.harness import replay_recalibration, run_backtest
from forecast.data.splits import origins
from forecast.eval.metrics import (
    crossing_rate,
    pit_histogram,
    score,
    seasonal_naive_scale,
    summarize,
)
from forecast.eval.significance import block_bootstrap_ci, diebold_mariano, holm
from forecast.experiments.config import is_learned, load_dataset, make_model, regimes
from forecast.experiments.tuning import tune
from forecast.policy.strategies import Scheduled
from forecast.probabilistic.conformal import ConformalRecalibrator
from forecast.reporting.store import RESULTS, run_dir, save_run, save_table

BASELINE = "seasonal_naive"


def run_models(cfg: dict, period: str = "val", only: list[str] | None = None) -> None:
    panel, splits = load_dataset(cfg)
    name = panel.name
    tuned = tune(cfg, panel, splits, RESULTS / f"{name}_tuning.json")
    H = cfg["horizon"]
    orig = origins(*splits.period(period), H, 1)
    out = run_dir(name, period)
    for spec in cfg["models"]:
        if only and spec["name"] not in only:
            continue
        for seed in cfg["seeds"] if is_learned(spec) else [0]:
            path = out / f"{spec['name']}_s{seed}"
            if path.with_suffix(".parquet").exists():
                continue
            print(f"[{name}/{period}] {spec['name']} seed {seed}: {len(orig)} origins", flush=True)
            t0 = time.perf_counter()
            model = make_model(spec, H, seed, tuned)
            res = run_backtest(
                model,
                panel,
                orig,
                H,
                Scheduled(cfg["refit_every"]),
                name=spec["name"],
                verbose=True,
            )
            meta = {
                "model": spec,
                "seed": seed,
                "tuned": tuned.get(spec.get("tune")),
                "period": period,
                "timing": res.timing,
                "wall_seconds": time.perf_counter() - t0,
                "config": cfg["_path"],
                "train_log": getattr(model, "train_log", None),
                "raw_crossing_rate": (
                    float(np.mean(model.crossings)) if getattr(model, "crossings", None) else None
                ),
            }
            save_run(path, res.records, meta)


def _load_runs(name: str, period: str) -> dict[str, list[tuple[int, pd.DataFrame, dict]]]:
    runs: dict[str, list] = {}
    for p in sorted(run_dir(name, period).glob("*.parquet")):
        meta = json.loads(p.with_suffix(".json").read_text())
        runs.setdefault(meta["model"]["name"], []).append((meta["seed"], pd.read_parquet(p), meta))
    return runs


def evaluate(cfg: dict, period: str = "val") -> dict[str, pd.DataFrame]:
    panel, splits = load_dataset(cfg)
    name, H = panel.name, cfg["horizon"]
    scales = seasonal_naive_scale(panel.y, splits.train_end)
    runs = _load_runs(name, period)
    order = [m["name"] for m in cfg["models"] if m["name"] in runs]

    by_h, by_regime, overall, calib, pits, losses, costs = [], [], [], [], [], {}, []
    for model in order:
        for seed, rec, meta in runs[model]:
            for variant, r in (("raw", rec), ("aci", None)):
                if variant == "aci":
                    cal = ConformalRecalibrator(panel.series, H, "aci", gamma=0.01, window=120)
                    r = replay_recalibration(rec, cal, H)
                sc = score(r, scales)
                sc["regime"] = regimes(panel, sc)
                tag = dict(model=model, seed=seed, variant=variant)
                by_h.append(summarize(sc, ["h"]).assign(**tag).reset_index())
                by_regime.append(summarize(sc, ["regime"]).assign(**tag).reset_index())
                overall.append(summarize(sc, []).assign(**tag).reset_index(drop=True))
                if seed == min(s for s, _, _ in runs[model]):
                    hist = pit_histogram(sc["pit"].to_numpy())
                    pits.append(
                        {
                            "model": model,
                            "variant": variant,
                            **{f"bin{i}": v for i, v in enumerate(hist)},
                        }
                    )
                if variant == "raw":
                    per_origin = sc.groupby(["h", "origin"])["scrps"].mean()
                    losses.setdefault(model, []).append(per_origin)
                    q = rec[[c for c in rec.columns if c.startswith("q")]].to_numpy()
                    calib.append(
                        {
                            "model": model,
                            "seed": seed,
                            "issued_crossing_rate": crossing_rate(q),
                            "raw_crossing_rate": meta.get("raw_crossing_rate"),
                        }
                    )
            costs.append(
                {
                    "model": model,
                    "seed": seed,
                    **meta["timing"],
                    "wall_seconds": meta["wall_seconds"],
                    "train_epochs": (
                        np.mean([t["epochs"] for t in meta["train_log"]])
                        if meta.get("train_log")
                        else None
                    ),
                    "n_params": (meta["train_log"][0]["params"] if meta.get("train_log") else None),
                }
            )

    gamma_rows = []
    for model in order:  # ACI step-size sensitivity, first seed only
        seed, rec, _ = runs[model][0]
        for gamma in (0.002, 0.01, 0.03):
            cal = ConformalRecalibrator(panel.series, H, "aci", gamma=gamma, window=120)
            s = summarize(score(replay_recalibration(rec, cal, H), scales), [])
            gamma_rows.append(
                {
                    "model": model,
                    "gamma": gamma,
                    **s[["scrps", "cov80", "cov90", "width90"]].iloc[0].to_dict(),
                }
            )

    tables = {
        "aci_gamma": pd.DataFrame(gamma_rows),
        "by_h": pd.concat(by_h, ignore_index=True),
        "by_regime": pd.concat(by_regime, ignore_index=True),
        "overall": pd.concat(overall, ignore_index=True),
        "pit": pd.DataFrame(pits),
        "crossing": pd.DataFrame(calib),
        "cost": pd.DataFrame(costs),
        "dm": dm_table({m: pd.concat(v, axis=1).mean(1) for m, v in losses.items()}, H),
    }
    for k, df in tables.items():
        save_table(df, f"{name}_{period}_{k}")
    return tables


def dm_table(losses: dict[str, pd.Series], H: int) -> pd.DataFrame:
    """DM test of each model against seasonal naive per horizon (seed-averaged per-origin loss)."""
    base = losses[BASELINE]
    rows = []
    for model, loss in losses.items():
        if model == BASELINE:
            continue
        for h in range(1, H + 1):
            a, b = loss.loc[h].to_numpy(), base.loc[h].to_numpy()
            stat, p = diebold_mariano(a, b, h)
            lo, hi = block_bootstrap_ci(a - b, block=28, n_boot=1000, seed=h)
            rows.append(
                {
                    "model": model,
                    "h": h,
                    "loss": a.mean(),
                    "baseline_loss": b.mean(),
                    "rel_improvement": 1 - a.mean() / b.mean(),
                    "dm_stat": stat,
                    "p": p,
                    "diff_ci_lo": lo,
                    "diff_ci_hi": hi,
                }
            )
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].to_numpy())
    df["beats_baseline"] = (df["dm_stat"] < 0) & (df["p_holm"] < 0.05)
    return df


def final_test(cfg: dict, models: list[str], force: bool = False) -> dict[str, pd.DataFrame]:
    """Score the frozen test period once (E5). Writes the lock before anything runs."""
    from forecast.data.splits import TestLock

    TestLock().acquire(cfg["dataset"]["name"], force=force)
    run_models(cfg, "test", only=sorted(set(models) | {BASELINE}))
    return evaluate(cfg, "test")


def results_path(name: str, period: str, table: str) -> Path:
    return RESULTS / f"{name}_{period}_{table}.csv"
