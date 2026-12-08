"""Global deep forecasters (PyTorch) in the shared interface.

Training: Adam, early stopping on a temporal holdout (the last `holdout_days` of history), best
checkpoint kept. The MSE head gets its quantiles from holdout residuals per horizon.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from forecast.core import LEVELS, Forecast, History
from forecast.models.base import Forecaster, empirical_quantiles
from forecast.models.deep.nets import DLinear, Head, LSTMNet
from forecast.models.deep.windows import make_windows
from forecast.probabilistic.losses import gaussian_nll, pinball


class _Model(torch.nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, past, future):
        return self.head(self.backbone(past, future))


class DeepForecaster(Forecaster):
    def __init__(
        self,
        horizon: int,
        arch: str = "dlinear",
        head: str = "gaussian",
        lookback: int = 56,
        d: int = 16,
        hidden: int = 64,
        dropout: float = 0.1,
        lr: float = 1e-3,
        batch_size: int = 512,
        max_epochs: int = 60,
        patience: int = 6,
        holdout_days: int = 91,
        train_window: int | None = 1095,
        seed: int = 0,
        device: str | None = None,
    ):
        self.horizon, self.arch, self.head_kind = horizon, arch, head
        self.lookback, self.d, self.hidden, self.dropout = lookback, d, hidden, dropout
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience, self.holdout_days = max_epochs, patience, holdout_days
        self.train_window, self.seed = train_window, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = f"{arch}_{head}"
        self.levels_t = torch.tensor(LEVELS, dtype=torch.float32)
        self.train_log: list[dict] = []

    def _build(self, n_past, n_future):
        if self.arch == "dlinear":
            bb = DLinear(self.lookback, self.horizon, n_future, self.d)
        elif self.arch == "lstm":
            bb = LSTMNet(
                self.lookback, self.horizon, n_past, n_future, self.d, self.hidden, self.dropout
            )
        else:
            raise ValueError(self.arch)
        return _Model(bb, Head(self.d, self.head_kind, len(LEVELS))).to(self.device)

    def _loss(self, out, y):
        if self.head_kind == "mse":
            return torch.mean((out - y) ** 2)
        if self.head_kind == "gaussian":
            return gaussian_nll(y, *out)
        return pinball(y, out, self.levels_t.to(y.device))

    def _batches(self, arrays, shuffle, gen):
        n = len(arrays[0])
        idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            b = idx[i : i + self.batch_size]
            yield [a[b].to(self.device) for a in arrays]

    def fit(self, hist: History) -> DeepForecaster:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        if self.train_window and len(hist.y) > self.train_window:
            hist = History(
                hist.y.iloc[-self.train_window :],
                hist.origin,
                hist.horizon,
                hist.holidays,
                hist.promo,
                hist.weights_halflife,
            )
        past, fut, tgt, _, _, pos = make_windows(hist, self.lookback)
        T, H = len(hist.y), self.horizon
        tr = pos <= T - 1 - self.holdout_days - H  # targets entirely before the holdout
        ho = pos >= T - 1 - self.holdout_days
        A = [torch.from_numpy(a) for a in (past, fut, tgt)]
        train = [a[torch.from_numpy(tr)] for a in A]
        hold = [a[torch.from_numpy(ho)] for a in A]

        self.net = self._build(past.shape[-1], fut.shape[-1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, best_state, bad = np.inf, None, 0
        t0 = time.perf_counter()
        epochs_run = 0
        for _ in range(self.max_epochs):
            epochs_run += 1
            self.net.train()
            for p, f, y in self._batches(train, True, gen):
                opt.zero_grad()
                loss = self._loss(self.net(p, f), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
            val = self._eval_loss(hold)
            if val < best - 1e-5:
                best, best_state, bad = val, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.train_log.append(
            {
                "epochs": epochs_run,
                "holdout_loss": best,
                "seconds": time.perf_counter() - t0,
                "params": sum(p.numel() for p in self.net.parameters()),
            }
        )
        if self.head_kind == "mse":
            pred = self._predict_arrays(hold[0], hold[1])
            resid = hold[2].numpy() - pred
            self.rq = np.zeros((H, len(LEVELS)))
            self.eexp = np.zeros(H)
            for h in range(H):
                self.rq[h], self.eexp[h] = empirical_quantiles(resid[:, h])
        return self

    @torch.no_grad()
    def _eval_loss(self, arrays) -> float:
        self.net.eval()
        tot, n = 0.0, 0
        for p, f, y in self._batches(arrays, False, None):
            tot += self._loss(self.net(p, f), y).item() * len(y)
            n += len(y)
        return tot / n

    @torch.no_grad()
    def _predict_arrays(self, past, fut):
        self.net.eval()
        out = self.net(past.to(self.device), fut.to(self.device))
        if self.head_kind == "gaussian":
            return tuple(o.cpu().numpy() for o in out)
        return out.cpu().numpy()

    def predict(self, hist: History) -> Forecast:
        past, fut, _, level, _, _ = make_windows(hist, self.lookback, with_target=False)
        out = self._predict_arrays(torch.from_numpy(past), torch.from_numpy(fut))
        lv = level[:, None]
        if self.head_kind == "gaussian":
            mu, sigma = out
            return Forecast.from_log_normal(hist, mu + lv, sigma)
        if self.head_kind == "quantile":
            return Forecast.from_log_quantiles(hist, out + lv[..., None])
        pred = out + lv
        fc = Forecast.from_log_quantiles(hist, pred[..., None] + self.rq[None])
        fc.mean = np.maximum(np.exp(pred) * self.eexp[None] - 1, 0.0)
        return fc
