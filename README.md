# Probabilistic forecasting with drift detection

Forecasts a full distribution for daily demand, watches whether the forecast is still trustworthy, and
adapts when it isn't. It doubles as a benchmark: every model, detector and adaptation strategy runs
through one leak-free walk-forward protocol, so the results show where each approach wins and loses.

- **13 models, one interface:** naive and seasonal naive; AR(p) and a Kalman state-space model written
  from scratch; ETS; global LightGBM (point and quantile heads); global DLinear and LSTM (MSE, Gaussian
  and monotone-quantile heads). Every model outputs the same 13-level quantile grid.
- **Honest evaluation:** daily walk-forward origins, models only ever see a truncated `History`, and
  monitors only see *matured* outcomes. Tests perturb the future and check that nothing before the cut
  changes. Diebold-Mariano tests with HAC variance and Holm correction. A frozen test period behind a
  one-time lock.
- **Calibrated uncertainty under drift:** per-quantile Adaptive Conformal Inference with winsorized scores.
- **Drift detection:** CUSUM, Page-Hinkley, EWMA, scale-CUSUM and PIT-KS on forecast residuals, plus
  KS/PSI input tests as baselines. Benchmarked on replicated synthetic drift with thresholds
  calibrated on separate seeds.
- **Adaptation:** a drift-triggered policy (`no_op` / `monitor` / `recalibrate` / `retrain`) with
  hysteresis, cooldown and a retrain budget, compared with no adaptation, periodic retraining, always-on
  ACI and an oracle, all at the same budget.

Data: a synthetic restaurant panel with exact drift labels, and the City of Melbourne pedestrian counts
(CC BY, 23 sensors, 2015-2022), where the 2020-2021 COVID-19 lockdowns are real, dated regime changes. Sensor outages (recorded in the
archive as days of zero counts) are detected, imputed from past weeks only, and never scored.

## Results

Validation-period results; the Melbourne test period (2021-01 to 2022-10) is frozen and not yet scored.
Scores are scaled CRPS (CRPS divided by each series' in-sample seasonal-naive MAE; lower is better).

**Accuracy and calibration (E1, E2)**

| | synthetic panel | Melbourne pedestrians |
|---|---|---|
| seasonal naive | 0.753 | 0.824 |
| best statistical | ETS 0.596 | ETS 0.730 |
| best gradient boosting | LightGBM quantile 0.530 | LightGBM quantile 0.679 |
| best deep (3 seeds) | LSTM Gaussian 0.520 | LSTM quantile 0.712 |
| 90% coverage of the most accurate model | 89.4% | 70.6% |

- **On real data the most accurate model has the worst intervals.** LightGBM quantile is best on
  Melbourne by CRPS and RMSE, but its 90% interval covers 70.6% of outcomes; ACI lifts it to 87.7%.
  Its separately trained quantile models also cross in 64% of forecasts before sorting.
- **The ranking flips when the regime breaks.** Before COVID, global models win (LightGBM 0.680 vs ETS
  0.885). During lockdowns and the reopening, local state-space models win (Kalman 0.287 and ETS 0.297 in
  lockdowns vs 0.42-0.47 for LightGBM and LSTM), because their state tracks a new level within days while
  a global model waits for its next refit.
- **Deep learning helps only a little, and only on the synthetic data**, where almost all of its gain
  comes from the drift regime. On Melbourne the best deep model trails LightGBM by 0.032, against a seed
  spread of 0.005.
- **ACI fixes coverage for over-confident models and costs a little sharpness.** On synthetic data it
  brings the over-covering statistical models from 97-98% down to 90% and improves their CRPS. On
  Melbourne, at the default step 0.01, it worsens CRPS for every model except AR (by 0.003 to 0.06); the
  smallest step tried (0.002) is best for all 13 models.

**Drift detection (E3)**, at 1 false alarm per 1,000 days (calibrated on separate seeds):

- Detectors on forecast residuals beat tests on the raw input. CUSUM on standardized residuals reaches
  AUROC 1.00 on large abrupt, gradual and recurring drift, with a median delay of 3 days on abrupt drift.
- A scale CUSUM on squared residuals is the most robust single detector (mean AUROC 0.95), including on the
  held-out drift type it was not designed for (weekly phase shift: 0.94).
- Seasonal drift is the hard case: no residual detector exceeds AUROC 0.84 there, and a PSI test on the
  raw input does better (0.88).

**Adaptation (E4)**

Synthetic (20 replicates per scenario, AR model, 2 retrains allowed), days 28-91 after the change:

| strategy | abrupt drop | gradual drop | 90% coverage, abrupt |
|---|---|---|---|
| no adaptation | 0.582 | 0.662 | 60% |
| periodic retraining | 0.586 | 0.647 | 63% |
| drift policy | 0.477 | 0.532 | 73% |
| oracle (knows the change date) | 0.443 | 0.541 | 72% |
| ACI only, no retraining | **0.409** | **0.492** | 89% |

- **The drift policy beats periodic retraining in 20/20 replicates** of both drift types, with the same
  budget. It never retrained in 20 runs without drift, and on gradual drift it matches the oracle.
- **Recalibrating beats retraining after a break.** ACI alone beats the oracle in 19/20 replicates: a
  model refitted soon after a change has little post-change data, while ACI shifts the existing forecast
  within days. Adding retraining on top of ACI does not help (policy + ACI beats ACI alone in 0/20 abrupt
  and 7/20 gradual replicates).
- **On Melbourne, adaptation matters most for the local AR model.** Without it, AR's lockdown CRPS is
  3.25 and its 90% interval covers 24% of outcomes. The policy cuts the overall score from 1.77 to 0.91
  with 2 retrains, better than periodic retraining (1.08) and the oracle (0.95) with 4 each; periodic
  retraining + ACI is best (0.85). Unlike the synthetic case, ACI alone (0.96) does not beat the oracle
  here. For LightGBM, whose lag features already track the level, the three retraining strategies tie
  (0.723-0.725), the policy has the best coverage of the three, and every ACI variant is worse
  (0.75-0.77). These are single runs over one period, not replicates.

Full tables, figures and significance tests: [reports/REPORT.md](reports/REPORT.md). Plan and the
reasoning behind each design choice: [docs/PLAN.md](docs/PLAN.md).

## Quick start

```bash
uv sync --extra deep          # Python 3.14; drop --extra deep to skip PyTorch
uv run forecast prepare-data  # downloads the Melbourne archive (42 MB, SHA-256 pinned)
uv run pytest                 # 60 tests, ~2 minutes
uv run forecast reproduce     # E1-E4 + report (about 2-3 hours with a laptop GPU)
```

Individual experiments:

| Command | What it does |
| --- | --- |
| `forecast benchmark --config configs/melbourne.yaml` | E1/E2: all models on the validation period, scored (resumable) |
| `forecast evaluate --config ...` | Re-score stored runs |
| `forecast drift-bench` | E3: detector x drift-type benchmark |
| `forecast adapt` | E4: adaptation strategies at equal retrain budget |
| `forecast report` | Rebuild `reports/REPORT.md` from `experiments/results/` |
| `forecast final-test MODEL...` | E5: score the frozen Melbourne test period **once** |

The final test period (Melbourne 2021-01 to 2022-10) has **not** been scored. Pick models on the
validation results first, then run `forecast final-test` once.

## Layout

```text
src/forecast/
  core.py            Panel, History (leak-proof view), Forecast (quantile grid + optional density)
  data/              synthetic generator, Melbourne loader, splits and the test lock
  features/          calendar (known-future) and direct-strategy lag features
  models/            baselines, ml/lgbm.py, deep/ (windows, nets, forecaster)
  statistics/        ar.py and kalman.py from scratch, ets.py (statsmodels)
  probabilistic/     losses, conformal.py (per-quantile ACI)
  backtest/          walk-forward harness, recalibration replay
  drift/             injector.py, detectors.py
  policy/            strategies.py (static, periodic, oracle, drift policy)
  eval/              metrics (CRPS, PIT, coverage, NLL), significance (DM, Holm, bootstrap)
  experiments/       configs -> runs: benchmark, tuning, drift_bench, adaptation
  reporting/         run store, report generator
configs/             YAML for datasets, models, search spaces, drift scenarios, adaptation
tests/               correctness (AR vs statsmodels, Kalman covariance), leakage, metrics, drift, policy
experiments/results/ summary tables behind every reported number (per-run records are git-ignored)
```

Data licence: Melbourne pedestrian counts © City of Melbourne, CC BY.
