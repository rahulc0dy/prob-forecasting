"""Time-ordered splits, forecast origins, and the one-time lock on the final test period."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Splits:
    train_end: pd.Timestamp
    val_end: pd.Timestamp
    test_end: pd.Timestamp
    tune_days: int = 182  # inner tuning window = last `tune_days` of train

    @classmethod
    def from_dict(cls, d: dict) -> Splits:
        return cls(
            pd.Timestamp(d["train_end"]),
            pd.Timestamp(d["val_end"]),
            pd.Timestamp(d["test_end"]),
            d.get("tune_days", 182),
        )

    @property
    def tune_start(self) -> pd.Timestamp:
        return self.train_end - (self.tune_days - 1) * DAY

    def period(self, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        """(first origin, last target date) for 'tune', 'val' or 'test'.

        Origins start the day before the period, so the first target is the period's first day.
        """
        if name == "tune":
            return self.tune_start - DAY, self.train_end
        if name == "val":
            return self.train_end, self.val_end
        if name == "test":
            return self.val_end, self.test_end
        raise ValueError(name)


def origins(first_origin, last_target, horizon: int, stride: int = 1) -> pd.DatetimeIndex:
    """Origins whose whole horizon lands on or before last_target."""
    last_origin = pd.Timestamp(last_target) - horizon * DAY
    return pd.date_range(pd.Timestamp(first_origin), last_origin, freq=f"{stride}D")


class TestLock:
    """Records that the frozen test period was scored, and refuses a second scoring without force."""

    def __init__(self, path="experiments/test_lock.json"):
        self.path = Path(path)

    def acquire(self, dataset: str, force: bool = False) -> None:
        locks = json.loads(self.path.read_text()) if self.path.exists() else {}
        if dataset in locks and not force:
            raise RuntimeError(
                f"the {dataset} test period was already scored on {locks[dataset]['at']}. "
                "Scoring it again turns the test set into a validation set; pass --force only if "
                "you accept that and say so in the report."
            )
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
        except OSError:
            commit = "unknown"
        locks[dataset] = {
            "at": datetime.now().isoformat(timespec="seconds"),
            "commit": commit,
            "forced": force,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(locks, indent=2))
