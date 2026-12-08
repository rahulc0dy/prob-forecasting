"""Equal-budget random search for learned models, on the inner tuning window only.

Every learned family gets the same number of trials. A trial fits once at the start of the tuning window
(the last `tune_days` of the training period) and forecasts across it without refitting. The score is
mean scaled CRPS. Validation and test periods are never touched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from forecast.backtest.harness import run_backtest
from forecast.data.splits import origins
from forecast.eval.metrics import score, seasonal_naive_scale
from forecast.experiments.config import make_model


def _sample(space: dict, rng: np.random.Generator, n: int) -> list[dict]:
    seen, out = set(), []
    while len(out) < n and len(seen) < np.prod([len(v) for v in space.values()]):
        trial = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = json.dumps(trial, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(trial)
    return out


def tune(cfg: dict, panel, splits, cache: Path) -> dict:
    """Best params per search space ('lgbm', 'dlinear', 'lstm'). Cached in `cache` (JSON)."""
    if cache.exists():
        return json.loads(cache.read_text())["best"]
    H = cfg["horizon"]
    t = cfg["tuning"]
    first, last = splits.period("tune")
    orig = origins(first, last, H, t["stride"])
    scales = seasonal_naive_scale(panel.y, first)
    rng = np.random.default_rng(t["seed"])
    # One representative model per space: the point/gaussian variant, so heads share tuned params.
    reps = {
        "lgbm": {"kind": "lgbm", "mode": "point"},
        "dlinear": {"kind": "deep", "arch": "dlinear", "head": "gaussian"},
        "lstm": {"kind": "deep", "arch": "lstm", "head": "gaussian"},
    }
    best, log = {}, []
    for space, values in cfg["search_spaces"].items():
        scores = []
        for trial in _sample(values, rng, t["trials"]):
            t0 = time.perf_counter()
            model = make_model({**reps[space], "params": trial}, H, seed=0)
            res = run_backtest(model, panel, orig, H)
            s = float(score(res.records, scales)["scrps"].mean())
            scores.append((s, trial))
            log.append(
                {"space": space, "params": trial, "scrps": s, "seconds": time.perf_counter() - t0}
            )
            print(f"  tune {space} {trial} -> scaled CRPS {s:.4f}", flush=True)
        best[space] = min(scores, key=lambda x: x[0])[1]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"best": best, "trials": log}, indent=2, default=str))
    return best
