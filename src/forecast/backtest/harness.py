"""Walk-forward backtest: roll the origin through time, fit/adapt as the strategy says, forecast, record.

Leak-proofing:
  * models only ever receive History objects (data up to the origin; known-future covariates to
    origin + horizon);
  * calibrators and strategies only receive *matured* outcomes, i.e. forecasts whose target date is on or
    before the current origin. A forecast for date d is never seen by the monitor before origin d.
tests/test_leakage.py perturbs everything after a date and checks that earlier forecasts don't change.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forecast.core import DAY, LEVELS, History, Panel, qcol_names
from forecast.models.base import Forecaster
from forecast.policy.strategies import Action, Static, Strategy

QN = qcol_names()
RQN = ["r" + n for n in QN]


@dataclass
class BacktestResult:
    model: str
    records: pd.DataFrame
    actions: pd.DataFrame
    timing: dict = field(default_factory=dict)


class _Truth:
    """Numpy view of the panel for fast lookups of matured outcomes (dates <= origin only)."""

    def __init__(self, panel: Panel):
        self.start = panel.y.index[0]
        self.series = np.array(panel.series)
        self.y = panel.y.to_numpy(float)
        self.scored = panel.scored.to_numpy(bool)

    def pos(self, date) -> int:
        return (pd.Timestamp(date) - self.start).days


def _matured(pending, prev_pos: int, cur_pos: int, truth: _Truth) -> pd.DataFrame:
    """Rows of pending forecasts whose target position is in (prev_pos, cur_pos]."""
    cols = {k: [] for k in ("origin", "si", "h", "tpos")}
    q, rq, loc, scale = [], [], [], []
    has_loc = True
    for o_pos, origin, raw, issued in pending:
        hs = np.arange(1, raw.q.shape[1] + 1)
        hs = hs[(o_pos + hs > prev_pos) & (o_pos + hs <= cur_pos)]
        if len(hs) == 0:
            continue
        S = raw.q.shape[0]
        idx = hs - 1
        cols["origin"].append(np.full(S * len(hs), origin))
        cols["si"].append(np.repeat(np.arange(S), len(hs)))
        cols["h"].append(np.tile(hs, S))
        cols["tpos"].append(np.tile(o_pos + hs, S))
        q.append(issued.q[:, idx].reshape(S * len(hs), -1))
        rq.append(raw.q[:, idx].reshape(S * len(hs), -1))
        if raw.loc is None:
            has_loc = False
        else:
            loc.append(raw.loc[:, idx].ravel())
            scale.append(raw.scale[:, idx].ravel())
    if not q:
        return pd.DataFrame()
    si = np.concatenate(cols["si"])
    tpos = np.concatenate(cols["tpos"])
    out = pd.DataFrame(
        {
            "origin": np.concatenate(cols["origin"]),
            "series": truth.series[si],
            "date": truth.start + pd.to_timedelta(tpos, unit="D"),
            "h": np.concatenate(cols["h"]),
            "y": truth.y[tpos, si],
            "scored": truth.scored[tpos, si],
        }
    )
    out = pd.concat(
        [out, pd.DataFrame(np.vstack(q), columns=QN), pd.DataFrame(np.vstack(rq), columns=RQN)],
        axis=1,
    )
    if has_loc:
        out["loc"] = np.concatenate(loc)
        out["scale"] = np.concatenate(scale)
    return out


def run_backtest(
    model: Forecaster,
    panel: Panel,
    origins: pd.DatetimeIndex,
    horizon: int,
    strategy: Strategy | None = None,
    calibrator=None,
    fit_window: int | None = None,
    halflife: float | None = None,
    reset_calibrator_on_retrain: bool = False,
    name: str | None = None,
    verbose: bool = False,
) -> BacktestResult:
    strategy = strategy or Static()
    truth = _Truth(panel)
    pending: deque = deque()
    store = []
    actions_log = []
    fit_s = pred_s = 0.0
    n_fits = 0
    prev_pos = -1
    for i, origin in enumerate(origins):
        cur_pos = truth.pos(origin)
        matured = _matured(pending, prev_pos, cur_pos, truth)
        if calibrator is not None:
            calibrator.update(matured)
        actions = (
            [Action("retrain", "initial fit", {})]
            if n_fits == 0
            else strategy.decide(origin, matured)
        )
        for a in actions:
            if a.kind != "no_op":
                actions_log.append(
                    {
                        "origin": origin,
                        "action": a.kind,
                        "reason": a.reason,
                        **{f"ev_{k}": v for k, v in a.evidence.items()},
                    }
                )
            if a.kind == "retrain":
                t0 = time.perf_counter()
                model.fit(History.from_panel(panel, origin, horizon, fit_window, halflife))
                fit_s += time.perf_counter() - t0
                n_fits += 1
                strategy.on_retrain(origin)
                if reset_calibrator_on_retrain and calibrator is not None and n_fits > 1:
                    calibrator.reset(since=origin)
            elif a.kind == "recalibrate" and calibrator is not None:
                calibrator.refresh()

        t0 = time.perf_counter()
        raw = model.predict(panel.history(origin, horizon))
        pred_s += time.perf_counter() - t0
        if list(raw.series) != list(truth.series):
            raise ValueError("forecast series must follow panel column order")
        issued = calibrator.adjust(raw) if calibrator is not None else raw
        pending.append((cur_pos, origin, raw, issued))
        while pending and pending[0][0] + horizon <= cur_pos:
            pending.popleft()
        store.append((origin, raw, issued))
        prev_pos = cur_pos
        if verbose and i % 100 == 0:
            print(
                f"  {name or model.name}: origin {origin.date()} ({i + 1}/{len(origins)})",
                flush=True,
            )

    return BacktestResult(
        model=name or model.name,
        records=_records(store, truth, horizon, calibrator is not None),
        actions=pd.DataFrame(actions_log),
        timing={
            "fit_seconds": fit_s,
            "predict_seconds": pred_s,
            "n_fits": n_fits,
            "n_origins": len(origins),
        },
    )


def _records(store, truth: _Truth, horizon: int, keep_raw: bool) -> pd.DataFrame:
    """One row per (origin, series, horizon) with outcome, issued quantiles and, if recalibrated, raw."""
    S = len(truth.series)
    n = len(store)
    o_pos = np.array([truth.pos(o) for o, _, _ in store])
    hs = np.arange(1, horizon + 1)
    tpos = (o_pos[:, None, None] + np.zeros((1, S, 1), int) + hs[None, None, :]).ravel()
    si = np.broadcast_to(np.arange(S)[None, :, None], (n, S, horizon)).ravel()
    in_range = tpos < len(truth.y)
    tp = np.where(in_range, tpos, 0)
    rec = pd.DataFrame(
        {
            "origin": np.repeat(np.array([o for o, _, _ in store]), S * horizon),
            "series": truth.series[si],
            "date": truth.start + pd.to_timedelta(tpos, unit="D"),
            "h": np.tile(hs, n * S),
            "y": np.where(in_range, truth.y[tp, si], np.nan),
            "scored": np.where(in_range, truth.scored[tp, si], False),
            "mean": np.concatenate([iss.mean.ravel() for _, _, iss in store]),
        }
    )
    q = np.concatenate([iss.q.reshape(-1, len(LEVELS)) for _, _, iss in store]).astype(np.float32)
    parts = [rec, pd.DataFrame(q, columns=QN)]
    if keep_raw:
        rq = np.concatenate([raw.q.reshape(-1, len(LEVELS)) for _, raw, _ in store])
        parts.append(pd.DataFrame(rq.astype(np.float32), columns=RQN))
    rec = pd.concat(parts, axis=1)
    if not keep_raw and store[0][1].loc is not None:
        rec["loc"] = np.concatenate([raw.loc.ravel() for _, raw, _ in store])
        rec["scale"] = np.concatenate([raw.scale.ravel() for _, raw, _ in store])
    return rec


def replay_recalibration(records: pd.DataFrame, calibrator, horizon: int) -> pd.DataFrame:
    """Apply a recalibrator to stored raw forecasts, replaying maturity exactly as the harness does.

    Equivalent to running the harness with the calibrator when the strategy does not depend on it, and
    much cheaper (no refitting). Returns records with recalibrated q-columns and raw r-columns.
    """
    from forecast.core import Forecast

    rec = records.sort_values(["origin", "series", "h"], kind="stable").reset_index(drop=True)
    series = list(dict.fromkeys(rec["series"]))
    S = len(series)
    origins = rec["origin"].unique()
    if len(origins) > 1 and not (np.diff(origins) == np.timedelta64(1, "D")).all():
        raise ValueError("replay_recalibration needs consecutive daily origins")
    q_all = rec[QN].to_numpy(float).reshape(len(origins), S, horizon, -1)
    y_all = rec["y"].to_numpy(float).reshape(len(origins), S, horizon)
    sc_all = rec["scored"].to_numpy(bool).reshape(len(origins), S, horizon)
    out_q = np.empty_like(q_all)
    for k, origin in enumerate(origins):
        rows = []
        for j in range(max(0, k - horizon), k):  # past origins with targets maturing now
            h = k - j  # daily origins: the target of origin j at horizon h is origin k's date
            if h > horizon:
                continue
            rows.append(
                pd.DataFrame(
                    {
                        "series": series,
                        "h": h,
                        "y": y_all[j, :, h - 1],
                        "scored": sc_all[j, :, h - 1],
                        **{c: out_q[j, :, h - 1, i] for i, c in enumerate(QN)},
                        **{c: q_all[j, :, h - 1, i] for i, c in enumerate(RQN)},
                    }
                )
            )
        if rows:
            calibrator.update(pd.concat(rows, ignore_index=True))
        dates = pd.date_range(pd.Timestamp(origin) + DAY, periods=horizon)
        raw = Forecast(pd.Timestamp(origin), series, dates, q_all[k], np.zeros((S, horizon)))
        out_q[k] = calibrator.adjust(raw).q
    res = rec.drop(columns=[c for c in ("loc", "scale") if c in rec]).copy()
    res[RQN] = rec[QN].to_numpy(np.float32)
    res[QN] = out_q.reshape(-1, len(LEVELS)).astype(np.float32)
    return res
