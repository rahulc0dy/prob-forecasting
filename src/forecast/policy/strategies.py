"""Adaptation strategies. The harness asks a strategy what to do at each origin, passing only matured
outcomes. Budgets count retrains after the initial fit.

    Static      never retrain (parameters frozen after the first fit)
    Scheduled   retrain every `every` days
    Oracle      retrain at fixed delays after each true change point (an upper bound)
    DriftPolicy state machine driven by drift detectors and the rolling error ratio
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from forecast.core import LEVELS, qcol_names
from forecast.drift.detectors import CUSUM, RollingErrorRatio, ScaleCUSUM
from forecast.eval.metrics import crps_from_quantiles, pit_values


@dataclass
class Action:
    kind: str  # no_op | monitor | recalibrate | retrain
    reason: str
    evidence: dict = field(default_factory=dict)


class Strategy:
    name = "static"

    def __init__(self, budget: int | None = None):
        self.budget = budget
        self.retrains = 0
        self.last_fit: pd.Timestamp | None = None

    def can_retrain(self) -> bool:
        return self.budget is None or self.retrains < self.budget

    def decide(self, origin: pd.Timestamp, matured: pd.DataFrame) -> list[Action]:
        return []

    def on_retrain(self, origin: pd.Timestamp) -> None:
        if self.last_fit is not None:
            self.retrains += 1
        self.last_fit = origin


class Static(Strategy):
    name = "none"


class Scheduled(Strategy):
    name = "periodic"

    def __init__(self, every: int, budget: int | None = None):
        super().__init__(budget)
        self.every = every

    def decide(self, origin, matured):
        if (origin - self.last_fit).days >= self.every and self.can_retrain():
            return [Action("retrain", f"scheduled every {self.every} days")]
        return []


class Oracle(Strategy):
    name = "oracle"

    def __init__(self, change_dates, delays=(28,), budget: int | None = None):
        super().__init__(budget)
        delays = [delays] if isinstance(delays, int) else list(delays)
        self.due = sorted(
            pd.Timestamp(d) + pd.Timedelta(days=k) for d in change_dates for k in delays
        )

    def decide(self, origin, matured):
        if self.due and origin >= self.due[0]:
            while self.due and origin >= self.due[0]:
                self.due.pop(0)
            if self.can_retrain():
                return [Action("retrain", "known change point")]
        return []


def one_step_stats(matured: pd.DataFrame, scales: pd.Series):
    """Per-series z = Phi^-1(PIT), PIT and log-scale CRPS of the raw 1-step forecasts in a batch.

    The monitored loss is CRPS on the log1p scale: it is invariant to multiplicative level shifts. A
    count-scale loss divided by a fixed pre-change scale shrinks after a downward shift and hides the
    degradation (the first version of this policy used it, and never retrained again after one retrain).
    """
    m = matured[(matured["h"] == 1) & matured["scored"]]
    if m.empty:
        return m.assign(z=[], pit=[], lcrps=[])
    raw = m[["r" + n for n in qcol_names()]].to_numpy(float)
    y = m["y"].to_numpy(float)
    has_density = "loc" in m and m["loc"].notna().all()
    pit = pit_values(
        y,
        raw,
        m["loc"].to_numpy(float) if has_density else None,
        m["scale"].to_numpy(float) if has_density else None,
        LEVELS,
    )
    z = stats.norm.ppf(np.clip(pit, 1e-3, 1 - 1e-3))
    lcrps = crps_from_quantiles(np.log1p(y), np.log1p(raw))
    return m.assign(z=z, pit=pit, lcrps=lcrps)


class DriftPolicy(Strategy):
    """no_op / monitor / recalibrate / retrain from per-series detectors on 1-step outcomes.

    STABLE --(alarms on >= frac of series, or error ratio >= ratio_retrain)--> WATCH
    WATCH: after the cooldown, retrain (if budget allows) when the panel error ratio has been >=
           ratio_retrain for `confirm` days, or alarms have persisted `confirm` days and the ratio is
           high now -> STABLE with detectors restarted. The error reference stays the healthy
           baseline from the first fit, so an unhelpful retrain can be followed by another;
           alarms without enough error degradation -> recalibrate (at most every recal_cooldown days);
           `clear` quiet days -> STABLE.
    """

    name = "policy"

    def __init__(
        self,
        scales: pd.Series,
        budget: int | None = None,
        mean_threshold: float = 8.0,
        scale_threshold: float = 12.0,
        frac: float = 0.3,
        confirm: int = 7,
        clear: int = 14,
        persist: int = 14,
        ratio_retrain: float = 1.3,
        cooldown: int = 28,
        recal_cooldown: int = 7,
        error_window: int = 28,
        error_ref: int = 28,
    ):
        super().__init__(budget)
        self.scales = scales
        self.th_mean, self.th_scale = mean_threshold, scale_threshold
        self.frac, self.confirm, self.clear, self.persist = frac, confirm, clear, persist
        self.ratio_retrain, self.cooldown, self.recal_cooldown = (
            ratio_retrain,
            cooldown,
            recal_cooldown,
        )
        self.error_window, self.error_ref = error_window, error_ref
        self.series = list(scales.index)
        self._reset_detectors()
        self.state = "STABLE"
        self.alarm_days = self.quiet_days = self.degraded_days = 0
        self.last_recal: pd.Timestamp | None = None

    def _reset_detectors(self, keep_error_reference: bool = False):
        """Restart detectors. After a retrain the error reference is kept: it is the healthy baseline
        from the first fit, so a retrain that did not help still counts as degraded."""
        self.mean_det = {s: CUSUM(0.5) for s in self.series}
        self.scale_det = {s: ScaleCUSUM(0.5) for s in self.series}
        if keep_error_reference:
            for e in self.err.values():
                e.buf.clear()
        else:
            self.err = {
                s: RollingErrorRatio(self.error_window, self.error_ref) for s in self.series
            }
        self.mean_until = {s: pd.Timestamp.min for s in self.series}
        self.scale_until = {s: pd.Timestamp.min for s in self.series}
        self.ratio = {s: 0.0 for s in self.series}

    def on_retrain(self, origin):
        first = self.last_fit is None
        super().on_retrain(origin)
        if not first:
            self._reset_detectors(keep_error_reference=True)
        self.state = "STABLE"
        self.alarm_days = self.quiet_days = self.degraded_days = 0

    def decide(self, origin, matured):
        obs = one_step_stats(matured, self.scales) if not matured.empty else matured
        hold = pd.Timedelta(days=self.persist)
        for row in obs.itertuples():
            s = row.series
            if self.mean_det[s].update(row.z) > self.th_mean:
                self.mean_until[s] = origin + hold
                self.mean_det[s].reset()
            if self.scale_det[s].update(row.z) > self.th_scale:
                self.scale_until[s] = origin + hold
                self.scale_det[s].reset()
            self.ratio[s] = self.err[s].update(row.lcrps)

        f_mean = np.mean([self.mean_until[s] >= origin for s in self.series])
        f_scale = np.mean([self.scale_until[s] >= origin for s in self.series])
        ratios = [r for r in self.ratio.values() if r > 0]
        ratio = float(np.median(ratios)) if ratios else 0.0
        alarmed = max(f_mean, f_scale) >= self.frac
        ev = {
            "state": self.state,
            "frac_mean": round(f_mean, 3),
            "frac_scale": round(f_scale, 3),
            "error_ratio": round(ratio, 3),
            "alarm_days": self.alarm_days,
            "retrains_left": None if self.budget is None else self.budget - self.retrains,
        }

        degraded = ratio >= self.ratio_retrain
        self.alarm_days = self.alarm_days + 1 if alarmed else 0
        self.degraded_days = self.degraded_days + 1 if degraded else 0
        self.quiet_days = 0 if (alarmed or degraded) else self.quiet_days + 1
        ev["degraded_days"] = self.degraded_days
        if self.state == "STABLE":
            if alarmed or degraded:
                self.state = "WATCH"
                return [Action("monitor", "detectors alarmed or error degraded", ev)]
            return []
        # WATCH
        since_fit = (origin - self.last_fit).days
        if since_fit >= self.cooldown and (
            (self.alarm_days >= self.confirm and degraded) or self.degraded_days >= self.confirm
        ):
            if self.can_retrain():
                return [Action("retrain", "sustained degradation (alarms and/or error ratio)", ev)]
            ev["note"] = "budget exhausted"
        if alarmed and (
            self.last_recal is None or (origin - self.last_recal).days >= self.recal_cooldown
        ):
            self.last_recal = origin
            return [Action("recalibrate", "alarms without (or before) sustained degradation", ev)]
        if self.quiet_days >= self.clear:
            self.state = "STABLE"
            return [Action("no_op", "quiet: back to stable", ev)]
        return [Action("monitor", "watching", ev)]
