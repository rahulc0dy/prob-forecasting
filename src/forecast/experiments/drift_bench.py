"""E3: which detector is sensitive but stable, per drift type?

Each replicate simulates one synthetic series (no holidays or promotions, so calendar spikes don't
masquerade as drift), fits AR(p) on the first `fit_days`, and produces frozen 1-step forecasts after that.
Streams fed to the detectors:
    z    standardised 1-step residual = Phi^-1(PIT)     (forecast-error detectors)
    pit  PIT of the 1-step forecast                     (calibration detector)
    raw  log1p(y)                                       (input-drift baselines)
    des  log1p(y) - log1p(y 7 days earlier)             (deseasonalised input-drift baselines)
Thresholds are calibrated on separate null seeds to `target_fa_per_1000`, then everything is measured on
fresh seeds: detection rate within `post_window`, median delay, false alarms per 1,000 null steps, and AUROC
of the max statistic in the post-change window vs the same window in null runs (threshold-free).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

from forecast.data.synthetic import SyntheticSpec, make_latent, sample_panel
from forecast.drift.detectors import (
    CUSUM,
    EWMA,
    PageHinkley,
    RollingKSUniform,
    ScaleCUSUM,
    WindowTest,
    run_alarms,
    stat_stream,
)
from forecast.drift.injector import inject
from forecast.reporting.store import RESULTS, save_table
from forecast.statistics.ar import fit_ols, lag_matrix, select_order

DETECTORS = {
    "cusum_mean": (lambda: CUSUM(0.5), "z"),
    "page_hinkley": (lambda: PageHinkley(0.1), "z"),
    "ewma": (lambda: EWMA(0.1), "z"),
    "cusum_scale": (lambda: ScaleCUSUM(0.5), "z"),
    "ks_pit": (lambda: RollingKSUniform(28), "pit"),
    "ks_input_raw": (lambda: WindowTest("ks", 112, 28), "raw"),
    "psi_input_raw": (lambda: WindowTest("psi", 112, 28), "raw"),
    "ks_input_deseason": (lambda: WindowTest("ks", 112, 28), "des"),
}


def simulate(cfg: dict, seed: int, drift: dict | None) -> tuple[dict, int]:
    """Streams over the monitored days, and the change index within them (-1 for null runs)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2016-01-01")
    n = cfg["length"]
    spec = SyntheticSpec(
        n_series=1,
        start=str(start.date()),
        end=str((start + pd.Timedelta(days=n - 1)).date()),
        holidays=False,
        promotions=False,
    )
    latent = make_latent(spec, rng)
    tau = -1
    if drift is not None:
        tau = int(rng.integers(*cfg["change_window"]))
        latent, _ = inject(latent, [{**drift, "start": start + pd.Timedelta(days=tau)}])
    z = np.log1p(sample_panel(latent, rng).y.iloc[:, 0].to_numpy())
    f = cfg["fit_days"]
    p = select_order(z[:f], 14)
    coef, sigma2, _ = fit_ols(z[:f], p)
    X, target = lag_matrix(z, p, start=f)
    zstd = (target - X @ coef) / np.sqrt(sigma2)
    streams = {"z": zstd, "pit": stats.norm.cdf(zstd), "raw": z[f:], "des": z[f:] - z[f - 7 : -7]}
    return streams, (tau - f if tau >= 0 else -1)


def calibrate_threshold(name: str, null_streams: list[dict], target: float) -> float:
    make, key = DETECTORS[name]
    det = make()
    pre = [stat_stream(det, s[key]) for s in null_streams]
    steps = sum(len(s[key]) for s in null_streams)

    def rate(th):
        return (
            1000
            * sum(len(run_alarms(det, s[key], th, p)) for s, p in zip(null_streams, pre))
            / steps
        )

    lo, hi = 0.0, max(float(np.max(p)) for p in pre) + 1e-9
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rate(mid) > target else (lo, mid)
    return hi


def run(config_path: str = "configs/drift_bench.yaml") -> dict[str, pd.DataFrame]:
    cfg = yaml.safe_load(open(config_path))
    off = cfg["seed_offsets"]
    t0 = time.perf_counter()
    calib = [
        simulate(cfg, off["calibration"] + i, None)[0] for i in range(cfg["n_null_calibration"])
    ]
    thresholds = {d: calibrate_threshold(d, calib, cfg["target_fa_per_1000"]) for d in DETECTORS}
    print("thresholds:", {k: round(v, 3) for k, v in thresholds.items()}, flush=True)
    (RESULTS / "drift_thresholds.json").write_text(json.dumps(thresholds, indent=2))

    null = [
        simulate(cfg, off["null_evaluation"] + i, None)[0] for i in range(cfg["n_null_evaluation"])
    ]
    rng = np.random.default_rng(0)
    null_tau = rng.integers(*cfg["change_window"], size=len(null)) - cfg["fit_days"]
    D = cfg["post_window"]
    null_steps = sum(len(s["z"]) for s in null)
    null_stats = {
        d: [stat_stream(DETECTORS[d][0](), s[DETECTORS[d][1]]) for s in null] for d in DETECTORS
    }

    rows, sens = [], []
    fa = {}
    for d, (make, key) in DETECTORS.items():
        for m in cfg["threshold_multipliers"]:
            th = thresholds[d] * m
            n_alarms = sum(
                len(run_alarms(make(), s[key], th, p)) for s, p in zip(null, null_stats[d])
            )
            fa[(d, m)] = 1000 * n_alarms / null_steps
    null_scores = {
        d: np.array([p[t : t + D].max() for p, t in zip(null_stats[d], null_tau)])
        for d in DETECTORS
    }

    seed = off["evaluation"]
    for dtype, variants in cfg["scenarios"].items():
        for size, params in zip(("small", "large"), variants):
            reps = []
            for _ in range(cfg["n_reps"]):
                reps.append(simulate(cfg, seed, {"type": dtype, **params}))
                seed += 1
            for d, (make, key) in DETECTORS.items():
                st = [stat_stream(make(), s[key]) for s, _ in reps]
                scores = np.array([p[t : t + D].max() for p, (_, t) in zip(st, reps)])
                auroc = roc_auc_score(
                    np.r_[np.ones(len(scores)), np.zeros(len(null_scores[d]))],
                    np.r_[scores, null_scores[d]],
                )
                for m in cfg["threshold_multipliers"]:
                    th = thresholds[d] * m
                    delays = []
                    for (s, t), p in zip(reps, st):
                        al = run_alarms(make(), s[key], th, p)
                        post = al[(al >= t) & (al < t + D)]
                        delays.append(post[0] - t if len(post) else np.nan)
                    delays = np.array(delays, float)
                    rec = {
                        "detector": d,
                        "drift": dtype,
                        "size": size,
                        "multiplier": m,
                        "detection_rate": float(np.mean(np.isfinite(delays))),
                        "median_delay": (
                            float(np.nanmedian(delays)) if np.isfinite(delays).any() else np.nan
                        ),
                        "fa_per_1000": fa[(d, m)],
                        "auroc": auroc,
                    }
                    (rows if m == 1.0 else sens).append(rec)
                    if m == 1.0:
                        sens.append(rec)
            print(f"  {dtype}/{size} done ({time.perf_counter() - t0:.0f}s)", flush=True)

    tables = {
        "drift_detectors": pd.DataFrame(rows),
        "drift_threshold_sensitivity": pd.DataFrame(sens),
    }
    for k, v in tables.items():
        save_table(v, k)
    return tables
