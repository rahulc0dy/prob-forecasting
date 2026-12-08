"""Run store: every run writes its records, config and metadata, so each reported number maps to a run."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path("experiments")
RUNS = ROOT / "runs"  # large per-run records (git-ignored)
RESULTS = ROOT / "results"  # small summary tables (committed)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


def environment() -> dict:
    import lightgbm
    import numpy
    import statsmodels

    env = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "lightgbm": lightgbm.__version__,
        "statsmodels": statsmodels.__version__,
        "platform": platform.platform(),
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return env


def run_dir(dataset: str, period: str) -> Path:
    p = RUNS / dataset / period
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_run(path: Path, records: pd.DataFrame, meta: dict) -> None:
    records.to_parquet(path.with_suffix(".parquet"), index=False)
    meta = {
        **meta,
        "commit": git_commit(),
        "saved": datetime.now().isoformat(timespec="seconds"),
        "env": environment(),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))


def save_table(df: pd.DataFrame, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.csv"
    df.to_csv(path, float_format="%.6g")
    return path
