# Probabilistic forecasting with drift detection: results

_Generated 2026-12-08 by `forecast report` from `experiments/results/`. Do not edit by hand; rerun the experiments instead. Plan: `docs/PLAN.md`._

## Benchmark and calibration: synthetic panel (E1, E2)

Validation period, daily origins, horizons 1-14, refit every 91 days, 3 seeds for learned models (mean ± sd across seeds). Scaled CRPS divides by each series' in-sample seasonal-naive MAE. Lower is better; coverage should match 0.80 / 0.90.

| model | seeds | MASE | RMSE | scaled CRPS | cov80 | cov90 | NLL | scaled CRPS +ACI | cov90 +ACI |
|---|---|---|---|---|---|---|---|---|---|
| naive | 1 | 1.620 | 310.785 | 1.144 | 0.797 | 0.897 |  | 1.169 | 0.899 |
| seasonal_naive | 1 | 1.051 | 180.783 | 0.753 | 0.795 | 0.895 |  | 0.777 | 0.899 |
| ar | 1 | 0.897 | 69.706 | 0.678 | 0.933 | 0.972 | 5.655 | 0.650 | 0.900 |
| kalman | 1 | 0.816 | 64.851 | 0.630 | 0.940 | 0.976 | 5.622 | 0.608 | 0.900 |
| ets | 1 | 0.775 | 60.730 | 0.596 | 0.948 | 0.983 | 5.582 | 0.574 | 0.897 |
| lgbm_point | 3 | 0.740 ± 0.000 | 59.119 | 0.534 ± 0.000 | 0.815 | 0.909 |  | 0.544 | 0.906 |
| lgbm_quantile | 3 | 0.743 ± 0.001 | 58.055 | 0.530 ± 0.001 | 0.788 | 0.884 |  | 0.543 | 0.899 |
| dlinear_mse | 3 | 0.780 ± 0.003 | 60.226 | 0.563 ± 0.002 | 0.798 | 0.898 |  | 0.581 | 0.898 |
| dlinear_gaussian | 3 | 0.741 ± 0.002 | 65.897 | 0.529 ± 0.002 | 0.794 | 0.893 | 5.143 | 0.545 | 0.897 |
| dlinear_quantile | 3 | 0.736 ± 0.001 | 56.838 | 0.523 ± 0.001 | 0.776 | 0.886 |  | 0.538 | 0.896 |
| lstm_mse | 3 | 0.741 ± 0.016 | 58.014 | 0.531 ± 0.014 | 0.794 | 0.895 |  | 0.547 | 0.898 |
| lstm_gaussian | 3 | 0.730 ± 0.004 | 61.874 | 0.520 ± 0.003 | 0.796 | 0.894 | 5.122 | 0.535 | 0.898 |
| lstm_quantile | 3 | 0.734 ± 0.012 | 57.764 | 0.521 ± 0.007 | 0.792 | 0.896 |  | 0.535 | 0.897 |

Best overall: **lstm_gaussian** (scaled CRPS 0.520 vs 0.753 for seasonal naive, 31% better). Best statistical model: **ets** (0.596). Best deep model: **lstm_gaussian** (0.520); best non-deep: **lgbm_quantile** (0.530). The deep-minus-non-deep gap is -0.010 against a seed spread of 0.003, so deep learning **adds** accuracy here.

No model in the top half on RMSE misses 90% coverage by 4 points or more here; the largest miss is ets (98.3%, RMSE rank 7 of 13).

![scaled CRPS by horizon](figures/synthetic_crps_by_h.png)

### Significance against seasonal naive
Diebold-Mariano on per-origin panel-mean scaled CRPS (seed-averaged), Newey-West lag h-1, Harvey correction, Holm-adjusted across all models and horizons.

| model | horizons beating snaive (of 14) | rel_impr_h1 | rel_impr_h7 | rel_impr_h14 |
|---|---|---|---|---|
| naive | 0 | -24.2% | 0.0% | 0.0% |
| ar | 14 | 11.7% | 10.7% | 9.4% |
| kalman | 14 | 17.1% | 16.1% | 16.3% |
| ets | 14 | 21.3% | 20.2% | 20.7% |
| lgbm_point | 14 | 29.6% | 28.8% | 29.0% |
| lgbm_quantile | 14 | 30.3% | 29.1% | 29.4% |
| dlinear_mse | 14 | 24.7% | 24.2% | 25.6% |
| dlinear_gaussian | 14 | 30.5% | 29.4% | 29.1% |
| dlinear_quantile | 14 | 31.5% | 30.2% | 29.9% |
| lstm_mse | 14 | 30.4% | 28.7% | 29.7% |
| lstm_gaussian | 14 | 32.0% | 30.5% | 30.8% |
| lstm_quantile | 14 | 31.5% | 30.5% | 30.7% |

### By regime

| model | sCRPS drift | sCRPS stable | cov90 drift | cov90 stable |
|---|---|---|---|---|
| naive | 1.232 | 1.118 | 0.886 | 0.900 |
| seasonal_naive | 0.826 | 0.732 | 0.877 | 0.900 |
| ar | 0.797 | 0.644 | 0.957 | 0.976 |
| kalman | 0.715 | 0.606 | 0.977 | 0.976 |
| ets | 0.663 | 0.577 | 0.980 | 0.984 |
| lgbm_point | 0.638 | 0.504 | 0.919 | 0.906 |
| lgbm_quantile | 0.626 | 0.503 | 0.890 | 0.883 |
| dlinear_mse | 0.631 | 0.544 | 0.895 | 0.898 |
| dlinear_gaussian | 0.590 | 0.512 | 0.890 | 0.893 |
| dlinear_quantile | 0.579 | 0.507 | 0.881 | 0.887 |
| lstm_mse | 0.607 | 0.509 | 0.891 | 0.896 |
| lstm_gaussian | 0.587 | 0.501 | 0.884 | 0.897 |
| lstm_quantile | 0.586 | 0.503 | 0.890 | 0.897 |

Best model per regime: drift: **dlinear_quantile** (0.579); stable: **lstm_gaussian** (0.501). Scaled CRPS divides by one pre-period scale per series, so compare models within a regime, not regimes with each other: a regime's score level reflects its counts as well as its difficulty.

### Calibration
![coverage by horizon](figures/synthetic_coverage.png)

![PIT histograms](figures/synthetic_pit.png)

ACI step-size sensitivity (first seed):

| model | gamma | scrps | cov80 | cov90 | width90 |
|---|---|---|---|---|---|
| naive | 0.002 | 1.158 | 0.792 | 0.890 | 6.969 |
| naive | 0.010 | 1.169 | 0.799 | 0.899 | 7.297 |
| naive | 0.030 | 1.199 | 0.796 | 0.898 | 8.501 |
| seasonal_naive | 0.002 | 0.766 | 0.791 | 0.890 | 4.530 |
| seasonal_naive | 0.010 | 0.777 | 0.800 | 0.899 | 4.891 |
| seasonal_naive | 0.030 | 0.814 | 0.798 | 0.899 | 6.868 |
| ar | 0.002 | 0.644 | 0.794 | 0.893 | 3.954 |
| ar | 0.010 | 0.650 | 0.801 | 0.900 | 4.454 |
| ar | 0.030 | 0.660 | 0.798 | 0.899 | 4.730 |
| kalman | 0.002 | 0.603 | 0.795 | 0.891 | 3.753 |
| kalman | 0.010 | 0.608 | 0.802 | 0.900 | 4.040 |
| kalman | 0.030 | 0.618 | 0.799 | 0.900 | 4.301 |
| ets | 0.002 | 0.570 | 0.787 | 0.886 | 3.327 |
| ets | 0.010 | 0.574 | 0.798 | 0.897 | 3.549 |
| ets | 0.030 | 0.585 | 0.798 | 0.898 | 3.765 |
| lgbm_point | 0.002 | 0.540 | 0.803 | 0.897 | 3.225 |
| lgbm_point | 0.010 | 0.545 | 0.811 | 0.906 | 3.396 |
| lgbm_point | 0.030 | 0.557 | 0.806 | 0.905 | 3.513 |
| lgbm_quantile | 0.002 | 0.537 | 0.795 | 0.892 | 3.204 |
| lgbm_quantile | 0.010 | 0.543 | 0.801 | 0.899 | 3.384 |
| lgbm_quantile | 0.030 | 0.556 | 0.797 | 0.898 | 3.524 |
| dlinear_mse | 0.002 | 0.574 | 0.784 | 0.882 | 3.362 |
| dlinear_mse | 0.010 | 0.579 | 0.800 | 0.898 | 3.690 |
| dlinear_mse | 0.030 | 0.589 | 0.795 | 0.898 | 4.041 |
| dlinear_gaussian | 0.002 | 0.540 | 0.785 | 0.884 | 3.243 |
| dlinear_gaussian | 0.010 | 0.544 | 0.797 | 0.897 | 3.453 |
| dlinear_gaussian | 0.030 | 0.555 | 0.797 | 0.898 | 3.640 |
| dlinear_quantile | 0.002 | 0.533 | 0.782 | 0.884 | 3.065 |
| dlinear_quantile | 0.010 | 0.538 | 0.795 | 0.897 | 3.278 |
| dlinear_quantile | 0.030 | 0.547 | 0.796 | 0.899 | 3.458 |
| lstm_mse | 0.002 | 0.532 | 0.791 | 0.887 | 3.132 |
| lstm_mse | 0.010 | 0.537 | 0.801 | 0.899 | 3.366 |
| lstm_mse | 0.030 | 0.549 | 0.797 | 0.898 | 3.571 |
| lstm_gaussian | 0.002 | 0.531 | 0.787 | 0.886 | 3.173 |
| lstm_gaussian | 0.010 | 0.536 | 0.799 | 0.898 | 3.375 |
| lstm_gaussian | 0.030 | 0.550 | 0.797 | 0.898 | 3.558 |
| lstm_quantile | 0.002 | 0.531 | 0.787 | 0.886 | 3.169 |
| lstm_quantile | 0.010 | 0.536 | 0.797 | 0.897 | 3.364 |
| lstm_quantile | 0.030 | 0.548 | 0.796 | 0.897 | 3.542 |

Lowest scaled CRPS at gamma = 0.002 for 13 of 13 models, the smallest step tried: it gives up a little coverage for sharper intervals.

Quantile crossing before sorting (share of forecasts with any crossing): lgbm_quantile 9.0%. Deep quantile heads are monotone by construction (0%).

### Cost

| model | fit_s | predict_ms_per_origin | n_fits | params |
|---|---|---|---|---|
| naive | 0.1 | 1.3 | 6.0 |  |
| seasonal_naive | 0.1 | 1.3 | 6.0 |  |
| ar | 0.8 | 3.9 | 6.0 |  |
| kalman | 289.7 | 11.7 | 6.0 |  |
| ets | 17.6 | 411.4 | 6.0 |  |
| lgbm_point | 18.3 | 21.9 | 6.0 |  |
| lgbm_quantile | 146.2 | 30.3 | 6.0 |  |
| dlinear_mse | 24.1 | 5.6 | 6.0 | 101729.0 |
| dlinear_gaussian | 32.7 | 5.8 | 6.0 | 101762.0 |
| dlinear_quantile | 50.7 | 5.5 | 6.0 | 102125.0 |
| lstm_mse | 57.2 | 5.5 | 6.0 | 100065.0 |
| lstm_gaussian | 91.9 | 5.8 | 6.0 | 100082.0 |
| lstm_quantile | 116.3 | 5.5 | 6.0 | 100269.0 |


## Benchmark and calibration: Melbourne pedestrians (E1, E2)

Validation period, daily origins, horizons 1-14, refit every 91 days, 3 seeds for learned models (mean ± sd across seeds). Scaled CRPS divides by each series' in-sample seasonal-naive MAE. Lower is better; coverage should match 0.80 / 0.90.

| model | seeds | MASE | RMSE | scaled CRPS | cov80 | cov90 | NLL | scaled CRPS +ACI | cov90 +ACI |
|---|---|---|---|---|---|---|---|---|---|
| naive | 1 | 1.727 | 10012.600 | 1.398 | 0.779 | 0.873 |  | 1.456 | 0.891 |
| seasonal_naive | 1 | 1.056 | 4152.380 | 0.824 | 0.735 | 0.856 |  | 0.883 | 0.887 |
| ar | 1 | 1.071 | 3587.130 | 0.825 | 0.743 | 0.819 | 9.598 | 0.815 | 0.876 |
| kalman | 1 | 0.939 | 3555.290 | 0.738 | 0.830 | 0.890 | 8.947 | 0.764 | 0.887 |
| ets | 1 | 0.945 | 3398.770 | 0.730 | 0.801 | 0.869 | 8.983 | 0.764 | 0.887 |
| lgbm_point | 3 | 0.920 ± 0.002 | 3350.583 | 0.709 ± 0.001 | 0.722 | 0.832 |  | 0.735 | 0.872 |
| lgbm_quantile | 3 | 0.867 ± 0.001 | 3312.313 | 0.679 ± 0.001 | 0.580 | 0.706 |  | 0.696 | 0.877 |
| dlinear_mse | 3 | 0.975 ± 0.004 | 3422.400 | 0.752 ± 0.004 | 0.729 | 0.842 |  | 0.772 | 0.877 |
| dlinear_gaussian | 3 | 0.978 ± 0.019 | 3519.773 | 0.764 ± 0.011 | 0.793 | 0.854 | 9.094 | 0.767 | 0.884 |
| dlinear_quantile | 3 | 0.957 ± 0.002 | 3543.043 | 0.732 ± 0.006 | 0.712 | 0.820 |  | 0.749 | 0.882 |
| lstm_mse | 3 | 0.980 ± 0.012 | 3518.433 | 0.745 ± 0.009 | 0.705 | 0.827 |  | 0.779 | 0.877 |
| lstm_gaussian | 3 | 0.982 ± 0.005 | 3538.050 | 0.743 ± 0.008 | 0.758 | 0.841 | 9.510 | 0.779 | 0.882 |
| lstm_quantile | 3 | 0.954 ± 0.011 | 3455.430 | 0.712 ± 0.005 | 0.669 | 0.795 |  | 0.748 | 0.881 |

Best overall: **lgbm_quantile** (scaled CRPS 0.679 vs 0.824 for seasonal naive, 18% better). Best statistical model: **ets** (0.730). Best deep model: **lstm_quantile** (0.712); best non-deep: **lgbm_quantile** (0.679). The deep-minus-non-deep gap is +0.032 against a seed spread of 0.005, so deep learning **does not clearly add** accuracy here.

**Good RMSE, poor coverage:** lgbm_quantile ranks 1 of 13 on RMSE, but its 90% interval covers 70.6% of outcomes.

![scaled CRPS by horizon](figures/melbourne_crps_by_h.png)

### Significance against seasonal naive
Diebold-Mariano on per-origin panel-mean scaled CRPS (seed-averaged), Newey-West lag h-1, Harvey correction, Holm-adjusted across all models and horizons.

| model | horizons beating snaive (of 14) | rel_impr_h1 | rel_impr_h7 | rel_impr_h14 |
|---|---|---|---|---|
| naive | 0 | -38.2% | 0.0% | 0.0% |
| ar | 1 | 17.0% | -5.6% | -7.2% |
| kalman | 10 | 24.5% | 3.2% | 3.7% |
| ets | 12 | 24.3% | 4.1% | 5.3% |
| lgbm_point | 4 | 20.0% | 9.2% | 10.1% |
| lgbm_quantile | 6 | 24.4% | 13.0% | 13.0% |
| dlinear_mse | 5 | 24.4% | 1.4% | 1.3% |
| dlinear_gaussian | 3 | 19.8% | -0.2% | 2.5% |
| dlinear_quantile | 6 | 27.1% | 4.6% | 3.5% |
| lstm_mse | 4 | 26.5% | 2.4% | 2.3% |
| lstm_gaussian | 3 | 21.6% | 5.0% | 5.6% |
| lstm_quantile | 7 | 28.8% | 7.8% | 6.6% |

### By regime

| model | sCRPS covid_open | sCRPS lockdown | sCRPS pre_covid | cov90 covid_open | cov90 lockdown | cov90 pre_covid |
|---|---|---|---|---|---|---|
| naive | 0.989 | 0.335 | 1.934 | 0.823 | 0.902 | 0.880 |
| seasonal_naive | 0.802 | 0.308 | 1.022 | 0.788 | 0.869 | 0.875 |
| ar | 0.937 | 0.477 | 0.914 | 0.695 | 0.747 | 0.888 |
| kalman | 0.745 | 0.287 | 0.903 | 0.836 | 0.887 | 0.909 |
| ets | 0.744 | 0.297 | 0.885 | 0.799 | 0.844 | 0.902 |
| lgbm_point | 0.986 | 0.465 | 0.702 | 0.631 | 0.866 | 0.889 |
| lgbm_quantile | 0.928 | 0.443 | 0.680 | 0.559 | 0.632 | 0.785 |
| dlinear_mse | 0.876 | 0.369 | 0.850 | 0.715 | 0.872 | 0.875 |
| dlinear_gaussian | 0.848 | 0.385 | 0.876 | 0.817 | 0.758 | 0.903 |
| dlinear_quantile | 0.832 | 0.417 | 0.814 | 0.730 | 0.801 | 0.858 |
| lstm_mse | 0.935 | 0.456 | 0.786 | 0.670 | 0.839 | 0.878 |
| lstm_gaussian | 0.924 | 0.444 | 0.792 | 0.736 | 0.783 | 0.899 |
| lstm_quantile | 0.847 | 0.420 | 0.772 | 0.675 | 0.698 | 0.872 |

Best model per regime: covid_open: **ets** (0.744); lockdown: **kalman** (0.287); pre_covid: **lgbm_quantile** (0.680). Scaled CRPS divides by one pre-period scale per series, so compare models within a regime, not regimes with each other: a regime's score level reflects its counts as well as its difficulty.

### Calibration
![coverage by horizon](figures/melbourne_coverage.png)

![PIT histograms](figures/melbourne_pit.png)

ACI step-size sensitivity (first seed):

| model | gamma | scrps | cov80 | cov90 | width90 |
|---|---|---|---|---|---|
| naive | 0.002 | 1.428 | 0.784 | 0.881 | 10.777 |
| naive | 0.010 | 1.456 | 0.793 | 0.891 | 11.519 |
| naive | 0.030 | 1.526 | 0.793 | 0.892 | 12.110 |
| seasonal_naive | 0.002 | 0.854 | 0.778 | 0.871 | 5.578 |
| seasonal_naive | 0.010 | 0.883 | 0.795 | 0.887 | 6.729 |
| seasonal_naive | 0.030 | 0.966 | 0.797 | 0.890 | 7.586 |
| ar | 0.002 | 0.807 | 0.761 | 0.856 | 4.650 |
| ar | 0.010 | 0.815 | 0.789 | 0.876 | 5.206 |
| ar | 0.030 | 0.845 | 0.795 | 0.879 | 5.539 |
| kalman | 0.002 | 0.743 | 0.780 | 0.873 | 4.556 |
| kalman | 0.010 | 0.764 | 0.795 | 0.887 | 5.282 |
| kalman | 0.030 | 0.822 | 0.795 | 0.890 | 5.770 |
| ets | 0.002 | 0.742 | 0.777 | 0.871 | 4.483 |
| ets | 0.010 | 0.764 | 0.795 | 0.887 | 5.209 |
| ets | 0.030 | 0.823 | 0.795 | 0.890 | 5.724 |
| lgbm_point | 0.002 | 0.720 | 0.758 | 0.851 | 4.060 |
| lgbm_point | 0.010 | 0.736 | 0.787 | 0.872 | 4.568 |
| lgbm_point | 0.030 | 0.787 | 0.792 | 0.876 | 4.879 |
| lgbm_quantile | 0.002 | 0.680 | 0.759 | 0.855 | 4.006 |
| lgbm_quantile | 0.010 | 0.696 | 0.790 | 0.877 | 4.566 |
| lgbm_quantile | 0.030 | 0.744 | 0.795 | 0.881 | 4.838 |
| dlinear_mse | 0.002 | 0.753 | 0.758 | 0.855 | 4.435 |
| dlinear_mse | 0.010 | 0.769 | 0.787 | 0.877 | 5.266 |
| dlinear_mse | 0.030 | 0.827 | 0.792 | 0.881 | 5.614 |
| dlinear_gaussian | 0.002 | 0.748 | 0.766 | 0.863 | 4.465 |
| dlinear_gaussian | 0.010 | 0.758 | 0.792 | 0.883 | 5.064 |
| dlinear_gaussian | 0.030 | 0.795 | 0.798 | 0.887 | 5.354 |
| dlinear_quantile | 0.002 | 0.731 | 0.766 | 0.863 | 4.281 |
| dlinear_quantile | 0.010 | 0.742 | 0.792 | 0.883 | 4.818 |
| dlinear_quantile | 0.030 | 0.774 | 0.799 | 0.889 | 5.104 |
| lstm_mse | 0.002 | 0.752 | 0.761 | 0.856 | 4.369 |
| lstm_mse | 0.010 | 0.771 | 0.791 | 0.878 | 5.007 |
| lstm_mse | 0.030 | 0.829 | 0.795 | 0.882 | 5.297 |
| lstm_gaussian | 0.002 | 0.757 | 0.766 | 0.864 | 4.415 |
| lstm_gaussian | 0.010 | 0.778 | 0.793 | 0.883 | 5.088 |
| lstm_gaussian | 0.030 | 0.832 | 0.798 | 0.887 | 5.435 |
| lstm_quantile | 0.002 | 0.734 | 0.763 | 0.859 | 4.352 |
| lstm_quantile | 0.010 | 0.754 | 0.792 | 0.881 | 5.040 |
| lstm_quantile | 0.030 | 0.810 | 0.797 | 0.886 | 5.358 |

Lowest scaled CRPS at gamma = 0.002 for 13 of 13 models, the smallest step tried: it gives up a little coverage for sharper intervals.

Quantile crossing before sorting (share of forecasts with any crossing): lgbm_quantile 64.0%. Deep quantile heads are monotone by construction (0%).

### Cost

| model | fit_s | predict_ms_per_origin | n_fits | params |
|---|---|---|---|---|
| naive | 0.2 | 1.2 | 8.0 |  |
| seasonal_naive | 0.2 | 1.2 | 8.0 |  |
| ar | 1.2 | 4.2 | 8.0 |  |
| kalman | 373.9 | 11.6 | 8.0 |  |
| ets | 14.3 | 431.4 | 8.0 |  |
| lgbm_point | 34.6 | 21.6 | 8.0 |  |
| lgbm_quantile | 243.1 | 31.6 | 8.0 |  |
| dlinear_mse | 20.7 | 4.5 | 8.0 | 101697.0 |
| dlinear_gaussian | 19.3 | 4.6 | 8.0 | 101730.0 |
| dlinear_quantile | 60.5 | 4.6 | 8.0 | 102093.0 |
| lstm_mse | 28.8 | 4.6 | 8.0 | 49569.0 |
| lstm_gaussian | 22.3 | 4.8 | 8.0 | 49602.0 |
| lstm_quantile | 86.4 | 4.7 | 8.0 | 49965.0 |


## Drift detection (E3)

Replicated synthetic series (100 per drift type and size, 200 null runs for evaluation, 200 separate null runs for threshold calibration). Thresholds target 1 false alarm per 1,000 steps on the calibration seeds; all numbers below come from fresh seeds. AUROC compares the max statistic in the 100 days after the change with the same window in null runs. `phase` (weekly pattern shifted) is the held-out type.

| detector | threshold | false alarms / 1000 steps | mean AUROC (large) | mean AUROC (small) | mean detection rate (large) |
|---|---|---|---|---|---|
| cusum_mean | 6.330 | 0.900 | 0.918 | 0.777 | 0.757 |
| page_hinkley | 19.101 | 1.025 | 0.794 | 0.665 | 0.617 |
| ewma | 3.169 | 0.688 | 0.874 | 0.768 | 0.717 |
| cusum_scale | 17.190 | 0.950 | 0.953 | 0.752 | 0.862 |
| ks_pit | 1.666 | 0.938 | 0.832 | 0.692 | 0.608 |
| ks_input_raw | 2.028 | 0.925 | 0.749 | 0.641 | 0.505 |
| psi_input_raw | 2.841 | 0.838 | 0.771 | 0.641 | 0.592 |
| ks_input_deseason | 1.352 | 0.812 | 0.737 | 0.588 | 0.507 |

**Sensitive but stable:** cusum_scale has the highest mean AUROC on large drifts (0.953) among detectors at <= 2 false alarms per 1,000 steps (0.95). Best detector per drift type (AUROC, large): abrupt: cusum_mean, gradual: cusum_mean, seasonal: psi_input_raw, recurring: cusum_mean, variance: cusum_scale, phase: cusum_scale.

AUROC, large drifts:

| detector | abrupt | gradual | seasonal | recurring | variance | phase |
|---|---|---|---|---|---|---|
| cusum_mean | 0.999 | 1.000 | 0.661 | 1.000 | 0.996 | 0.851 |
| page_hinkley | 0.982 | 1.000 | 0.547 | 0.849 | 0.774 | 0.612 |
| ewma | 0.998 | 1.000 | 0.540 | 0.995 | 0.986 | 0.723 |
| cusum_scale | 0.968 | 0.989 | 0.834 | 0.988 | 1.000 | 0.937 |
| ks_pit | 0.998 | 1.000 | 0.507 | 0.912 | 0.966 | 0.610 |
| ks_input_raw | 0.956 | 1.000 | 0.653 | 0.651 | 0.601 | 0.631 |
| psi_input_raw | 0.946 | 1.000 | 0.880 | 0.619 | 0.575 | 0.608 |
| ks_input_deseason | 0.798 | 0.873 | 0.464 | 0.755 | 0.979 | 0.555 |

AUROC, small drifts:

| detector | abrupt | gradual | seasonal | recurring | variance | phase |
|---|---|---|---|---|---|---|
| cusum_mean | 0.803 | 0.927 | 0.555 | 0.901 | 0.860 | 0.614 |
| page_hinkley | 0.714 | 0.880 | 0.554 | 0.645 | 0.611 | 0.584 |
| ewma | 0.848 | 0.962 | 0.546 | 0.869 | 0.821 | 0.562 |
| cusum_scale | 0.660 | 0.752 | 0.616 | 0.790 | 0.991 | 0.699 |
| ks_pit | 0.796 | 0.955 | 0.513 | 0.671 | 0.653 | 0.565 |
| ks_input_raw | 0.702 | 0.851 | 0.556 | 0.595 | 0.577 | 0.566 |
| psi_input_raw | 0.706 | 0.846 | 0.609 | 0.546 | 0.564 | 0.575 |
| ks_input_deseason | 0.561 | 0.647 | 0.506 | 0.589 | 0.721 | 0.504 |

Detection rate within 100 days, large drifts:

| detector | abrupt | gradual | seasonal | recurring | variance | phase |
|---|---|---|---|---|---|---|
| cusum_mean | 100% | 100% | 14% | 100% | 100% | 40% |
| page_hinkley | 97% | 100% | 19% | 67% | 58% | 29% |
| ewma | 100% | 100% | 7% | 100% | 91% | 32% |
| cusum_scale | 93% | 98% | 46% | 98% | 100% | 82% |
| ks_pit | 100% | 100% | 5% | 61% | 82% | 17% |
| ks_input_raw | 89% | 100% | 18% | 47% | 24% | 25% |
| psi_input_raw | 88% | 100% | 75% | 45% | 18% | 29% |
| ks_input_deseason | 54% | 75% | 14% | 47% | 95% | 19% |

Median detection delay (days), large drifts:

| detector | abrupt | gradual | seasonal | recurring | variance | phase |
|---|---|---|---|---|---|---|
| cusum_mean | 3 | 28 | 16 | 5 | 17 | 4 |
| page_hinkley | 12 | 38 | 34 | 10 | 46 | 30 |
| ewma | 4 | 28 | 38 | 5 | 26 | 3 |
| cusum_scale | 4 | 48 | 12 | 15 | 7 | 4 |
| ks_pit | 12 | 33 | 9 | 9 | 44 | 58 |
| ks_input_raw | 21 | 44 | 36 | 13 | 35 | 23 |
| psi_input_raw | 24 | 48 | 48 | 21 | 29 | 43 |
| ks_input_deseason | 8 | 37 | 42 | 9 | 34 | 25 |

![AUROC heatmap](figures/drift_auroc.png)

Threshold sensitivity (large drifts, threshold x multiplier):

| detector | multiplier | detection_rate | fa_per_1000 |
|---|---|---|---|
| cusum_mean | 0.800 | 0.850 | 2.775 |
| cusum_mean | 1.000 | 0.757 | 0.900 |
| cusum_mean | 1.250 | 0.675 | 0.175 |
| cusum_scale | 0.800 | 0.918 | 2.125 |
| cusum_scale | 1.000 | 0.862 | 0.950 |
| cusum_scale | 1.250 | 0.800 | 0.412 |
| ewma | 0.800 | 0.838 | 4.575 |
| ewma | 1.000 | 0.717 | 0.688 |
| ewma | 1.250 | 0.583 | 0.037 |
| ks_input_deseason | 0.800 | 0.867 | 6.588 |
| ks_input_deseason | 1.000 | 0.507 | 0.812 |
| ks_input_deseason | 1.250 | 0.125 | 0.025 |
| ks_input_raw | 0.800 | 0.772 | 4.575 |
| ks_input_raw | 1.000 | 0.505 | 0.925 |
| ks_input_raw | 1.250 | 0.322 | 0.000 |
| ks_pit | 0.800 | 0.828 | 6.300 |
| ks_pit | 1.000 | 0.608 | 0.938 |
| ks_pit | 1.250 | 0.350 | 0.050 |
| page_hinkley | 0.800 | 0.718 | 1.950 |
| page_hinkley | 1.000 | 0.617 | 1.025 |
| page_hinkley | 1.250 | 0.505 | 0.412 |
| psi_input_raw | 0.800 | 0.800 | 4.062 |
| psi_input_raw | 1.000 | 0.592 | 0.838 |
| psi_input_raw | 1.250 | 0.383 | 0.100 |


## Adaptation (E4)

Synthetic: 20 replicated 10-series panels per scenario, AR(p) model, one change at a random date (none in the null scenario), retrain budget 2, sliding 365-day fit window with 60-day recency half-life for every strategy. Mean ± standard error across replicates. Post-change windows are measured from the true change. Recovery = first day (>= 14) the rolling 14-day scaled CRPS is within 20% of the oracle's steady state (days 60-119).

| scenario | strategy | retrains | recalibrations | sCRPS 0-28d | sCRPS 28-91d | sCRPS all | cov90 0-91d | recovery days |
|---|---|---|---|---|---|---|---|---|
| abrupt | none | 0.000 | 0.000 | 1.075 ± 0.014 | 0.582 ± 0.014 | 0.630 ± 0.009 | 0.603 | 89.000 |
| abrupt | aci | 0.000 | 0.000 | 0.992 ± 0.018 | 0.409 ± 0.005 | 0.509 ± 0.006 | 0.891 | 35.350 |
| abrupt | periodic | 2.000 | 0.000 | 1.085 ± 0.016 | 0.586 ± 0.021 | 0.563 ± 0.008 | 0.628 | 100.300 |
| abrupt | periodic+aci | 2.000 | 0.000 | 0.989 ± 0.026 | 0.427 ± 0.009 | 0.514 ± 0.005 | 0.815 | 41.650 |
| abrupt | policy | 1.950 | 6.950 | 1.076 ± 0.016 | 0.477 ± 0.006 | 0.535 ± 0.006 | 0.730 | 60.450 |
| abrupt | policy+aci | 1.950 | 6.950 | 1.066 ± 0.021 | 0.466 ± 0.007 | 0.527 ± 0.006 | 0.762 | 54.900 |
| abrupt | oracle | 2.000 | 0.000 | 1.075 ± 0.014 | 0.443 ± 0.005 | 0.523 ± 0.005 | 0.724 | 43.500 |
| gradual | none | 0.000 | 0.000 | 0.621 ± 0.009 | 0.662 ± 0.012 | 0.609 ± 0.008 | 0.706 | 66.529 |
| gradual | aci | 0.000 | 0.000 | 0.626 ± 0.013 | 0.492 ± 0.008 | 0.496 ± 0.006 | 0.898 | 46.050 |
| gradual | periodic | 2.000 | 0.000 | 0.628 ± 0.010 | 0.647 ± 0.019 | 0.539 ± 0.008 | 0.720 | 72.750 |
| gradual | periodic+aci | 2.000 | 0.000 | 0.624 ± 0.012 | 0.461 ± 0.006 | 0.492 ± 0.006 | 0.861 | 39.850 |
| gradual | policy | 1.500 | 15.600 | 0.621 ± 0.011 | 0.532 ± 0.008 | 0.506 ± 0.006 | 0.796 | 45.900 |
| gradual | policy+aci | 1.500 | 15.600 | 0.626 ± 0.013 | 0.498 ± 0.008 | 0.500 ± 0.006 | 0.850 | 44.300 |
| gradual | oracle | 2.000 | 0.000 | 0.621 ± 0.009 | 0.541 ± 0.012 | 0.511 ± 0.007 | 0.778 | 38.900 |
| none | none | 0.000 | 0.000 | 0.618 ± 0.010 | 0.590 ± 0.005 | 0.591 ± 0.004 | 0.868 |  |
| none | aci | 0.000 | 0.000 | 0.617 ± 0.010 | 0.594 ± 0.006 | 0.597 ± 0.004 | 0.907 |  |
| none | periodic | 2.000 | 0.000 | 0.618 ± 0.010 | 0.600 ± 0.007 | 0.600 ± 0.005 | 0.865 |  |
| none | periodic+aci | 2.000 | 0.000 | 0.623 ± 0.010 | 0.597 ± 0.007 | 0.599 ± 0.004 | 0.880 |  |
| none | policy | 0.000 | 1.650 | 0.616 ± 0.010 | 0.596 ± 0.006 | 0.598 ± 0.005 | 0.872 |  |
| none | policy+aci | 0.000 | 1.650 | 0.617 ± 0.010 | 0.594 ± 0.006 | 0.597 ± 0.004 | 0.907 |  |
| none | oracle | 0.000 | 0.000 | 0.618 ± 0.010 | 0.590 ± 0.005 | 0.591 ± 0.004 | 0.868 |  |

Policy vs periodic on abrupt drift, days 28-91: 0.477 vs 0.586 (oracle 0.443, ACI without retraining 0.409).

Paired over replicates (days 28-91, lower wins): policy beats periodic in 20/20 abrupt and 20/20 gradual replicates; ACI without retraining beats the oracle in 19/20 abrupt and 19/20 gradual; policy + ACI beats ACI alone in 0/20 abrupt and 7/20 gradual. With no change, the policy retrained 0 times across 20 null replicates.

Ablation: keeping vs resetting the conformal scores when the model is retrained (the first version kept them). After a reset the corrections stay off until the new model has 20 matured outcomes per horizon, and outcomes of forecasts the replaced model issued are ignored:

| scenario | strategy | sCRPS 28-91d, scores kept | sCRPS 28-91d, reset on retrain | cov90 0-91d, kept | cov90 0-91d, reset |
|---|---|---|---|---|---|
| abrupt | periodic+aci | 0.454 | 0.427 | 0.879 | 0.815 |
| abrupt | policy+aci | 0.511 | 0.466 | 0.860 | 0.762 |
| gradual | periodic+aci | 0.500 | 0.461 | 0.893 | 0.861 |
| gradual | policy+aci | 0.538 | 0.498 | 0.863 | 0.850 |

Resetting lowers scaled CRPS in 4 of 4 cases and lowers 90% coverage in 4: the stale scores widened the intervals, which bought coverage at the cost of sharpness.

### Melbourne, validation period (lockdowns 1 and 2)

Retrain budget 4; oracle retrains 14 days after each lockdown start and end (approximate public dates).

| model | strategy | retrains | recalibrations | scrps_all | cov90_all | scrps_covid_open | cov90_covid_open | scrps_lockdown | cov90_lockdown | scrps_pre_covid | cov90_pre_covid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ar | none | 0 | 0 | 1.769 | 0.654 | 2.347 | 0.453 | 3.247 | 0.244 | 1.020 | 0.877 |
| ar | aci | 0 | 0 | 0.961 | 0.865 | 1.095 | 0.808 | 0.621 | 0.877 | 1.040 | 0.881 |
| ar | periodic | 4 | 0 | 1.077 | 0.756 | 1.313 | 0.606 | 1.083 | 0.610 | 0.993 | 0.862 |
| ar | periodic+aci | 4 | 0 | 0.853 | 0.854 | 0.849 | 0.814 | 0.441 | 0.866 | 1.008 | 0.864 |
| ar | policy | 2 | 17 | 0.906 | 0.843 | 0.900 | 0.826 | 0.424 | 0.824 | 1.087 | 0.857 |
| ar | policy+aci | 2 | 17 | 0.869 | 0.853 | 0.890 | 0.826 | 0.391 | 0.805 | 1.040 | 0.881 |
| ar | oracle | 4 | 0 | 0.950 | 0.836 | 0.946 | 0.773 | 0.768 | 0.783 | 1.020 | 0.877 |
| lgbm_point | none | 0 | 0 | 0.738 | 0.792 | 0.919 | 0.650 | 0.525 | 0.637 | 0.755 | 0.898 |
| lgbm_point | aci | 0 | 0 | 0.753 | 0.873 | 0.929 | 0.846 | 0.460 | 0.869 | 0.801 | 0.884 |
| lgbm_point | periodic | 4 | 0 | 0.724 | 0.822 | 0.877 | 0.713 | 0.472 | 0.779 | 0.765 | 0.875 |
| lgbm_point | periodic+aci | 4 | 0 | 0.774 | 0.839 | 0.945 | 0.824 | 0.525 | 0.783 | 0.807 | 0.865 |
| lgbm_point | policy | 4 | 21 | 0.725 | 0.863 | 0.901 | 0.774 | 0.451 | 0.882 | 0.765 | 0.887 |
| lgbm_point | policy+aci | 4 | 21 | 0.750 | 0.841 | 0.944 | 0.809 | 0.430 | 0.756 | 0.801 | 0.884 |
| lgbm_point | oracle | 4 | 0 | 0.723 | 0.858 | 0.895 | 0.758 | 0.477 | 0.843 | 0.755 | 0.898 |

**ar**: no adaptation 1.769; best is **periodic+aci** (0.853, 4 retrains). The policy scores 0.906 with 2 retrains, against 1.077 for periodic and 0.950 for the oracle (4 each), with 90% coverage 0.843 vs 0.756 and 0.836. **lgbm_point**: no adaptation 0.738; best is **oracle** (0.723, 4 retrains). The policy scores 0.725 with 4 retrains, against 0.724 for periodic and 0.723 for the oracle (4 each), with 90% coverage 0.863 vs 0.822 and 0.858. One validation period with four change dates: these are single runs, not replicates, so read differences under about 0.02 as ties.

![Melbourne adaptation](figures/adapt_melbourne.png)


## Final test (E5)

**Not scored yet.** The frozen test period (Melbourne 2021-01-01 to 2022-10-31) is scored once, by the user, with `forecast final-test <models...>` after choosing models from the validation results above.

## Limitations

- Single real dataset; lockdown dates are approximate change points from public reporting.
- CRPS is approximated on a 13-level quantile grid (same for every model; checked against the exact Gaussian CRPS in tests to within 5%).
- The drift benchmark uses series without holidays or promotions and an AR model, so detector rankings describe residual monitoring for a well-specified model.
- Timings in the cost tables were measured while other experiments shared the machine (12-core CPU, GTX 1650); compare them within a table, not as absolute numbers.
- Tuning budget: 6 random-search trials per learned family; heads share tuned parameters with the point/Gaussian variant.
- Not built (see plan extensions): TCN/Transformer, a foundation-model baseline, Streamlit dashboard.
