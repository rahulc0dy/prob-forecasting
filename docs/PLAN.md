# Probabilistic Forecasting with Drift Detection: Plan v2

Revised Dec 8, 2026. v1 is the original project plan. This version fixes the flaws found in review and cuts
scope to a version that can be finished. "Changes from v1" at the end lists every fix.

## Central question

When daily demand drifts, what restores forecast quality and calibration fastest and cheapest:
online recalibration, drift-triggered retraining, or periodic retraining? And when is extra model
complexity worth paying for at all?

The model benchmark answers the second question. The calibration, drift and adaptation studies answer
the first one, and they are the main contribution of the project.

## Data

| Dataset | Use | Properties |
| --- | --- | --- |
| Synthetic restaurant panel (20 series) | Ground truth for models, detectors and policies | Negative-binomial counts; trend, weekly and yearly seasonality, holidays (incl. a Christmas closure, so zeros occur), planned promotions; drift injected into the latent mean with exact labels |
| Melbourne pedestrian counts (City of Melbourne, CC BY) | Real data with a documented regime change | Hourly sensor counts May 2009 to Oct 2022, aggregated to daily; the ~20 sensors with >=95% complete days in 2015-2022; COVID-19 lockdowns in 2020-2021 are real, dated abrupt and recurring drift |

The real dataset is a frozen archive with a fixed SHA-256 hash, downloaded by `forecast prepare-data` with
no login. Kaggle data (Recruit, M5) was rejected: Recruit covers only ~16 months, both need credentials, and
neither has a documented regime change.

**Cleaning (Melbourne).** A day is valid only if all 24 hourly readings exist. Some sensor outages are
recorded as complete days of zero (or near-zero) counts, so a day is also treated as missing if its total
is 0 or below 5% of the median of the same weekday in the previous four weeks (past days only). That flags
42 sensor-days, all clear outages. Missing days are imputed from the same weekday one week earlier (repeated
for long gaps); only gaps at the start of 2015, before any valid week, are filled backward. Imputed days
are never scored.

**Splits (Melbourne).** Train 2015-01-01 to 2018-12-31; validation 2019-01-01 to 2020-12-31 (includes
lockdowns 1-2); test 2021-01-01 to 2022-10-31 (lockdowns 3-6 and the reopening). Hyperparameter tuning uses
an inner window: the last 182 days of train. The test period is scored once through `forecast final-test`,
which writes a lock file and refuses to run again without `--force`.

**Covariates.** Calendar features and holidays are *known-future*. Synthetic promotions are treated as
planned in advance (known-future). No other covariate may be read beyond the forecast origin.

## Models (one interface)

Every model implements `fit(history)` and `predict(history) -> Forecast`. The harness builds a `History`
object, a copy of the data truncated at the origin. Models never receive the full series, so there is no
separate `cutoff` argument that could disagree with the data.

| Family | Models |
| --- | --- |
| Baselines | Naive, seasonal naive (weekly), both with empirical per-horizon residual quantiles |
| Statistical | AR(p) from scratch (OLS, AIC order selection, psi-weight variance); ETS (statsmodels, damped trend, weekly season) |
| State space | Local level + weekly seasonal Kalman filter from scratch, MLE with concentrated scale |
| Gradient boosting | Global LightGBM over all series, direct strategy with horizon as a feature, per-series level normalisation; two heads: point + empirical residual quantiles, and multi-quantile loss |
| Deep | Global DLinear and LSTM (PyTorch), each with MSE, Gaussian-NLL and monotone multi-quantile heads; 3 seeds each |

All models work on the `log1p` scale and output the same quantile grid
`0.025 0.05 0.1 ... 0.9 0.95 0.975` (95/90/80% intervals). Models with a density (Gaussian on `log1p`)
also report NLL. The transform is monotone, so quantiles map back to counts exactly and are never negative.

Dropped from v1: TCN, Transformer, ARIMA (AR covers it), MMD, domain classifier, MLflow, Hydra, Streamlit.
They can come back as extensions.

## Metrics and statistics

- Point: MAE, RMSE, MASE (scaled by in-sample seasonal-naive MAE per series), sMAPE with zero-safe
  definition (reported, not used for decisions).
- Probabilistic: CRPS approximated by the quantile-weighted pinball loss on the common grid (the same
  approximation for every model, so comparisons are fair), scaled CRPS (CRPS / seasonal-naive MAE scale)
  for averaging across series, NLL where a density exists.
- Calibration: coverage and width of 80/90/95% intervals by horizon; PIT histograms; quantile-crossing rate.
- Significance: Diebold-Mariano with Newey-West variance (lag h-1) and Harvey small-sample correction on
  per-origin panel-average losses; Holm correction across all comparisons; moving-block bootstrap CI
  of the mean loss difference.
- Imputed target days are excluded from scoring.

## Calibration and recalibration

Split conformal assumes exchangeable data, which drift breaks. The recalibrator applies **Adaptive
Conformal Inference** (Gibbs & Candès, 2021) to each quantile level separately (one-sided, on signed log
residuals), per series and horizon: the target level moves with every matured outcome. Scores are
winsorized at Tukey fences so one-off calendar outliers don't inflate the tails for a whole window. It can
run always-on, or frozen and refreshed only when the policy asks.

**Delayed feedback.** A forecast for date `d` only "matures" when the origin reaches `d`. The harness only
gives recalibrators, monitors and policies matured outcomes. A leakage test covers this path too.

## Drift detection

Detectors run on what the forecast got wrong, not on raw inputs. Raw-input tests fire on ordinary
seasonality.

- Streamed per series on matured 1-step outcomes: standardized residual `z = Phi^-1(PIT)`, which works for
  every model, and the PIT itself.
- Detectors: CUSUM on `z` (mean shift), CUSUM on `z^2 - 1` (scale shift), Page-Hinkley, EWMA chart,
  rolling KS of PIT against Uniform(0,1), rolling error ratio.
- Input-drift baselines: KS and PSI between reference and recent windows, on raw and on deseasonalized
  `log1p` values. Included to measure the false-alarm problem directly.

**Benchmark protocol.** Monte-Carlo replicates for each drift type and magnitude (abrupt, gradual,
seasonal-profile, recurring, variance, and a held-out weekly phase shift none of the detectors was designed
for), plus null runs. Drift scenarios are fixed in code before detector tuning. Thresholds are calibrated on
**separate null seeds** to a target of 1 false alarm per 1,000 steps, then evaluated on fresh seeds. Reported:
detection rate within 100 days, median delay, false alarms per 1,000 steps, and AUROC (max statistic in the
post-change window vs. the same window in null runs; threshold-free).

## Adaptation

Strategies, all sharing one model and data stream:

1. `none`: parameters frozen after the first fit. State-space and AR models still read new data
   (state updates), and that is documented as part of the definition.
2. `periodic`: retrain every K days.
3. `aci`: never retrain; always-on adaptive conformal recalibration.
4. `policy`: drift-triggered state machine (`no_op`, `monitor`, `recalibrate`, `retrain`) with
   persistence (hysteresis), cooldown and budget; every decision logged with its evidence.
5. `policy+aci`.
6. `oracle`: retrain a fixed delay after each true change point (upper bound).

**Budget.** The budget counts retrains, not compute. Periodic, policy and oracle get the same number of
retrains. Retraining uses a sliding window with exponential recency weights, so a retrain after a change
actually forgets the old regime.

**Metrics.** Scaled CRPS and 80/90% coverage in post-change windows ([0, 28) and [28, 91) days), recovery
time (days until the rolling 14-day scaled CRPS is within 20% of the oracle's), retrains and
recalibrations used. Synthetic: 20 replicates for abrupt and gradual drift plus null runs. Real: COVID
lockdowns in the Melbourne validation period (approximate dates, annotated in code).

## Experiments

| ID | Experiment | Output |
| --- | --- | --- |
| E1 | Benchmark: all models, validation period, synthetic and Melbourne | Per-horizon table of scaled CRPS / MASE with DM vs seasonal naive |
| E2 | Calibration: coverage by horizon raw vs ACI; MSE vs NLL vs quantile heads | Coverage table, PIT plots, a good-RMSE/bad-coverage example |
| E3 | Drift detection benchmark | Detector x drift-type table and threshold sensitivity |
| E4 | Adaptation | Strategy table at equal budget, decision logs |
| E5 | Final test (run once, by the user) | Test-period tables for the chosen models |

`forecast reproduce` runs E1-E4 and regenerates `reports/REPORT.md`.

## Phases and exit criteria

| Phase | Build | Exit criterion |
| --- | --- | --- |
| 1 | Data, splits, harness, baselines, metrics | Leakage tests pass; baseline table |
| 2 | AR, Kalman, ETS, LightGBM, conformal/ACI | AR matches statsmodels; Kalman covariance matches empirical error; coverage table |
| 3 | Injector, detectors, drift benchmark | Detector table from replicated runs |
| 4 | Policy, adaptation study, deep models | Strategy table at equal budget |
| 5 | CLI, report, README | One command reproduces every number |

Extensions after phase 5: a time-series foundation model as a zero-shot baseline (e.g. Chronos), a
Streamlit dashboard, TCN/Transformer models.

## Changes made during implementation

The first runs exposed nine problems. Each one is fixed and explained in the code:

| Found | Fix |
| --- | --- |
| Interval-wise CQR restored coverage but inflated CRPS under drift (AR: 0.80 -> 1.28): symmetric widening cannot move a biased forecast | Per-quantile, one-sided ACI: a level shift moves all quantiles together |
| A closure day copied by seasonal naive put +/-6 log-unit scores in the window; 90% width doubled for 120 days | Winsorize scores at quartiles +/- 3 IQR of the window |
| The policy's error ratio used count-scale CRPS over a fixed pre-change scale: after a downward shift errors shrink with the level, so degradation was invisible | Monitor CRPS on the log1p scale (invariant to multiplicative shifts) |
| After one premature retrain, the policy re-referenced its error baseline to the degraded period and never retrained again | Keep the healthy baseline from the first fit; sustained error degradation alone can trigger a retrain |
| An oracle that retrains 14 days after a break fits across the break and hurts the AR model | Oracle retrains at 28 and 91 days after the change (same budget) |
| Retrain + ACI was worse than ACI alone in 20/20 abrupt replicates: the score window still held the replaced model's residuals, so ACI kept correcting a bias the new model no longer had | Reset the recalibrator on every retrain (kept as an ablation in the report) |
| Melbourne DLinear with the quantile head scored 1.56 scaled CRPS (seed sd 0.76) with upper quantiles up to 3e10: sensor outages are stored as complete zero-count days, and a zero in the lookback window drives the unbounded monotone head (cumulative softplus gaps) far out of range | Treat zero and near-zero days as outages (missing, imputed, unscored). The head is left unbounded on purpose; its sensitivity to out-of-range inputs is reported as a finding |
| Imputation filled gaps from one week *later* as well as earlier, leaking future values into the history | Impute from past weeks only; backward fill only for gaps before the first valid week of 2015; a leakage test covers it |
| On Melbourne, AR with policy + ACI scored 2.0 in June 2020 against 0.45 without ACI: after a reset, forecasts the replaced model had issued in the previous 14 days kept maturing and refilled the empty score window. The replaced model had been fitted during the March 2020 collapse, so its residuals were several log units and moved the corrected median 200-fold at h = 14 | The reset records the retrain origin; outcomes of forecasts issued before it are ignored. A regression test counts the scores learned after a reset |

## Changes from v1

| v1 flaw | Fix |
| --- | --- |
| One series: deep-learning comparison decided before starting, and significance tests have no power | Panels of ~20 series; ML and deep models are trained across all series |
| Candidate datasets too short, needed a Kaggle login, or had no documented drift | Melbourne pedestrian archive: CC BY, 2009-2022, COVID lockdowns |
| Input-drift tests fire on seasonality; MMD/domain classifier pointless for univariate data | Detectors on PIT and standardized residuals; raw-input tests kept only as a measured baseline |
| Delayed feedback could leak future into monitoring | Harness gives monitors only matured outcomes; leakage test covers it |
| Residual detectors assume independence; DM tests on overlapping forecasts | Detectors on 1-step outcomes; DM with HAC variance, Holm correction, block bootstrap |
| Split conformal invalid under drift | Adaptive Conformal Inference |
| 3 quantiles cannot give 90% intervals; NLL not comparable across heads | 13-level grid; CRPS is the common metric; NLL only where a density exists |
| Gaussian on counts puts mass below zero | Gaussian on `log1p`, exact quantile back-transform |
| "No adaptation", "budget" and "compute" undefined | Defined per strategy; budget = number of retrains |
| No oracle; too few drift events for stable statistics | Oracle strategy; Monte-Carlo replicates; thresholds calibrated on separate seeds |
| Circular evaluation (same author designs drift and detectors) | Scenarios fixed before tuning; held-out drift type |
| `forecast(history, horizon, cutoff)` allows disagreement | `History` view built by harness |
| Promotions' availability unclear | Known-future vs past-only covariates stated |
| Too much scope, no milestones | Cut list and phases above |
