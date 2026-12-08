"""Build reports/REPORT.md and its figures from experiments/results. Every number comes from a table there.

The narrative sentences are generated from the numbers, so rerunning the experiments rewrites them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from forecast.reporting.store import RESULTS  # noqa: E402

OUT = Path("reports")
FIG = OUT / "figures"
# Reference categorical palette, fixed order (validated for adjacent-pair CVD separation).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
FAMILIES = ["seasonal_naive", "ar", "ets", "kalman", "lgbm", "dlinear", "lstm"]
# figures show one model per family (tables list every model); a family's colour is fixed by its slot


def _figure_models(name) -> list[str]:
    """Per family, the variant with the lowest raw scaled CRPS on this dataset."""
    ov = _read(f"{name}_val_overall")
    means = ov[ov["variant"] == "raw"].groupby("model")["scrps"].mean()
    out = []
    for fam in FAMILIES:
        cands = means[[m == fam or m.startswith(fam + "_") for m in means.index]]
        out.append(cands.idxmin() if len(cands) else None)
    return out


def _style():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT2,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "axes.titlesize": 10,
            "axes.titlecolor": TEXT,
            "figure.dpi": 150,
            "lines.linewidth": 2,
        }
    )


def _read(name: str) -> pd.DataFrame | None:
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p, index_col=0) if p.exists() else None


def md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _pm(mean, sd):
    return f"{mean:.3f}" if not np.isfinite(sd) or sd == 0 else f"{mean:.3f} ± {sd:.3f}"


# ---------------------------------------------------------------- E1 / E2 ------------------------
def benchmark_section(name: str, title: str) -> str:
    ov = _read(f"{name}_val_overall")
    if ov is None:
        return f"## {title}\n\n_Not run yet: `forecast benchmark --config configs/{name}.yaml`._\n"
    order = list(dict.fromkeys(ov["model"]))
    raw = ov[ov["variant"] == "raw"]
    aci = ov[ov["variant"] == "aci"]
    g = raw.groupby("model", sort=False)
    ga = aci.groupby("model", sort=False)
    table = pd.DataFrame(
        {
            "model": order,
            "seeds": [len(g.get_group(m)) for m in order],
            "MASE": [
                _pm(g.get_group(m)["mase"].mean(), g.get_group(m)["mase"].std()) for m in order
            ],
            "RMSE": [g.get_group(m)["rmse"].mean() for m in order],
            "scaled CRPS": [
                _pm(g.get_group(m)["scrps"].mean(), g.get_group(m)["scrps"].std()) for m in order
            ],
            "cov80": [g.get_group(m)["cov80"].mean() for m in order],
            "cov90": [g.get_group(m)["cov90"].mean() for m in order],
            "NLL": [g.get_group(m)["nll"].mean() for m in order],
            "scaled CRPS +ACI": [ga.get_group(m)["scrps"].mean() for m in order],
            "cov90 +ACI": [ga.get_group(m)["cov90"].mean() for m in order],
        }
    )
    means = g["scrps"].mean()
    best = means.idxmin()
    base = means["seasonal_naive"]
    stat_best = means[[m for m in ("ar", "ets", "kalman") if m in means]].idxmin()
    deep = [m for m in order if m.startswith(("dlinear", "lstm"))]
    nondeep_best = means[[m for m in order if m not in deep]].idxmin()
    deep_best = means[deep].idxmin() if deep else None

    dm = _read(f"{name}_val_dm")
    wins = (
        dm.groupby("model", sort=False)
        .agg(
            horizons_beating_snaive=("beats_baseline", "sum"),
            rel_impr_h1=("rel_improvement", lambda s: s.iloc[0]),
            rel_impr_h7=("rel_improvement", lambda s: s.iloc[6]),
            rel_impr_h14=("rel_improvement", lambda s: s.iloc[-1]),
        )
        .reset_index()
    )

    reg = _read(f"{name}_val_by_regime")
    rr = (
        reg[reg["variant"] == "raw"]
        .groupby(["model", "regime"])["scrps"]
        .mean()
        .unstack()
        .reindex(order)
    )
    rr_cov = (
        reg[reg["variant"] == "raw"]
        .groupby(["model", "regime"])["cov90"]
        .mean()
        .unstack()
        .reindex(order)
    )
    regime_tab = rr.add_prefix("sCRPS ").join(rr_cov.add_prefix("cov90 ")).reset_index()
    regime_best = "; ".join(
        f"{reg}: **{rr[reg].idxmin()}** ({rr[reg].min():.3f})" for reg in rr.columns
    )

    cost = _read(f"{name}_val_cost")
    cost_tab = (
        cost.groupby("model", sort=False)
        .agg(
            fit_s=("fit_seconds", "mean"),
            predict_ms_per_origin=("predict_seconds", "mean"),
            n_fits=("n_fits", "mean"),
            params=("n_params", "mean"),
        )
        .reset_index()
    )
    cost_tab["predict_ms_per_origin"] *= (
        1000 / cost.groupby("model", sort=False)["n_origins"].mean().values
    )

    gamma = _read(f"{name}_val_aci_gamma")
    cross = _read(f"{name}_val_crossing")

    _fig_by_h(name)
    _fig_coverage(name)
    _fig_pit(name)

    d_deep = (means[deep_best] - means[nondeep_best]) if deep_best else np.nan
    sd_deep = g.get_group(deep_best)["scrps"].std() if deep_best else np.nan
    sd_deep = 0.0 if not np.isfinite(sd_deep) else sd_deep
    verdict = (
        f"Best overall: **{best}** (scaled CRPS {means[best]:.3f} vs {base:.3f} for seasonal "
        f"naive, {1 - means[best] / base:.0%} better). Best statistical model: **{stat_best}** "
        f"({means[stat_best]:.3f}). Best deep model: **{deep_best}** ({means[deep_best]:.3f}); "
        f"best non-deep: **{nondeep_best}** ({means[nondeep_best]:.3f}). The deep-minus-non-deep "
        f"gap is {d_deep:+.3f} against a seed spread of {sd_deep:.3f}, so "
        + (
            "deep learning **adds** accuracy here."
            if d_deep < -2 * sd_deep
            else "deep learning **does not clearly add** accuracy here."
        )
    )
    # good-RMSE / bad-coverage example
    t = table.assign(rmse_rank=table["RMSE"].rank(), cov_err=(table["cov90"] - 0.9).abs())
    bad = t[(t["cov_err"] >= 0.04) & (t["rmse_rank"] <= len(t) / 2)].sort_values("rmse_rank")
    if len(bad):
        good = bad.iloc[0]
        example = (
            f"**Good RMSE, poor coverage:** {good['model']} ranks "
            f"{int(good['rmse_rank'])} of {len(t)} on RMSE, but its 90% interval covers "
            f"{good['cov90']:.1%} of outcomes."
        )
    else:
        worst = t.sort_values("cov_err", ascending=False).iloc[0]
        example = (
            "No model in the top half on RMSE misses 90% coverage by 4 points or more here; "
            f"the largest miss is {worst['model']} ({worst['cov90']:.1%}, RMSE rank "
            f"{int(worst['rmse_rank'])} of {len(t)})."
        )

    parts = [
        f"## {title}",
        "",
        "Validation period, daily origins, horizons 1-14, refit every 91 days, "
        "3 seeds for learned models (mean ± sd across seeds). Scaled CRPS divides by each series' "
        "in-sample seasonal-naive MAE. Lower is better; coverage should match 0.80 / 0.90.",
        "",
        md(table),
        "",
        verdict,
        "",
        example,
        "",
        f"![scaled CRPS by horizon](figures/{name}_crps_by_h.png)",
        "",
        "### Significance against seasonal naive",
        "Diebold-Mariano on per-origin panel-mean scaled CRPS (seed-averaged), Newey-West lag "
        "h-1, Harvey correction, Holm-adjusted across all models and horizons.",
        "",
        md(wins, "{:.1%}").replace(
            "| horizons_beating_snaive", "| horizons beating snaive (of 14)"
        ),
        "",
        "### By regime",
        "",
        md(regime_tab),
        "",
        f"Best model per regime: {regime_best}. Scaled CRPS divides by one pre-period scale per "
        "series, so compare models within a regime, not regimes with each other: a regime's score "
        "level reflects its counts as well as its difficulty.",
        "",
        "### Calibration",
        f"![coverage by horizon](figures/{name}_coverage.png)",
        "",
        f"![PIT histograms](figures/{name}_pit.png)",
        "",
        "ACI step-size sensitivity (first seed):",
        "",
        md(gamma),
        "",
    ]
    best_g = gamma.loc[gamma.groupby("model")["scrps"].idxmin(), "gamma"]
    if len(best_g):
        top = best_g.value_counts()
        parts += [
            f"Lowest scaled CRPS at gamma = {top.index[0]:g} for {top.iloc[0]} of {len(best_g)} "
            "models"
            + (
                ", the smallest step tried: it gives up a little coverage for sharper intervals."
                if top.index[0] == gamma["gamma"].min()
                else "."
            ),
            "",
        ]
    if cross is not None and cross["raw_crossing_rate"].notna().any():
        c = cross.dropna(subset=["raw_crossing_rate"]).groupby("model")["raw_crossing_rate"].mean()
        parts += [
            "Quantile crossing before sorting (share of forecasts with any crossing): "
            + ", ".join(f"{m} {v:.1%}" for m, v in c.items())
            + ". Deep quantile heads are "
            "monotone by construction (0%).",
            "",
        ]
    parts += ["### Cost", "", md(cost_tab, "{:.1f}"), ""]
    return "\n".join(parts)


def _fig_by_h(name):
    bh = _read(f"{name}_val_by_h")
    bh = bh[bh["variant"] == "raw"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, m in enumerate(_figure_models(name)):
        if m is None:
            continue
        s = bh[bh["model"] == m].groupby("h")["scrps"].mean()
        ax.plot(s.index, s.values, color=SERIES[i], label=m, marker="o", markersize=3)
    ax.set_xlabel("horizon (days)")
    ax.set_ylabel("scaled CRPS")
    ax.set_title(f"{name}: scaled CRPS by horizon (validation)", loc="left")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}_crps_by_h.png")
    plt.close(fig)


def _fig_coverage(name):
    bh = _read(f"{name}_val_by_h")
    models = _figure_models(name)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
    for ax, variant, ttl in zip(axes, ("raw", "aci"), ("raw", "with ACI")):
        for i, m in enumerate(models):
            if m is None:
                continue
            s = bh[(bh["model"] == m) & (bh["variant"] == variant)].groupby("h")["cov90"].mean()
            ax.plot(s.index, s.values, color=SERIES[i], label=m)
        ax.axhline(0.9, color=TEXT2, linewidth=1, linestyle="--")
        ax.text(14, 0.902, "nominal 90%", color=TEXT2, fontsize=7, ha="right", va="bottom")
        ax.set_title(f"90% interval coverage, {ttl}", loc="left")
        ax.set_xlabel("horizon (days)")
    axes[0].set_ylabel("coverage")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / f"{name}_coverage.png")
    plt.close(fig)


def _fig_pit(name):
    pit = _read(f"{name}_val_pit")
    models = [m for m in _figure_models(name) if m is not None]
    fig, axes = plt.subplots(
        2, len(models), figsize=(1.5 * len(models), 3.2), sharex=True, sharey=True
    )
    bins = [c for c in pit.columns if c.startswith("bin")]
    for j, m in enumerate(models):
        for i, variant in enumerate(("raw", "aci")):
            ax = axes[i, j]
            v = pit[(pit["model"] == m) & (pit["variant"] == variant)][bins].to_numpy()[0]
            ax.bar(np.arange(len(v)) / 10 + 0.05, v, width=0.09, color=SERIES[0])
            ax.axhline(1, color=TEXT2, linewidth=0.8, linestyle="--")
            ax.set_xticks([0, 0.5, 1])
            if i == 0:
                ax.set_title(m, fontsize=7, loc="left")
        axes[0, 0].set_ylabel("raw", fontsize=8)
        axes[1, 0].set_ylabel("ACI", fontsize=8)
    fig.suptitle(f"{name}: PIT histograms (flat at 1 = calibrated)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}_pit.png")
    plt.close(fig)


# ---------------------------------------------------------------- E3 -----------------------------
def drift_section() -> str:
    t = _read("drift_detectors")
    if t is None:
        return "## Drift detection\n\n_Not run yet: `forecast drift-bench`._\n"
    sens = _read("drift_threshold_sensitivity")
    th = json.loads((RESULTS / "drift_thresholds.json").read_text())
    det_order = list(dict.fromkeys(t["detector"]))
    drift_order = list(dict.fromkeys(t["drift"]))

    def pivot(col, size):
        p = t[t["size"] == size].pivot_table(index="detector", columns="drift", values=col)
        return p.reindex(index=det_order, columns=drift_order)

    auroc_l, auroc_s = pivot("auroc", "large"), pivot("auroc", "small")
    rate_l, delay_l = pivot("detection_rate", "large"), pivot("median_delay", "large")
    fa = t.groupby("detector")["fa_per_1000"].first().reindex(det_order)
    summary = pd.DataFrame(
        {
            "detector": det_order,
            "threshold": [th[d] for d in det_order],
            "false alarms / 1000 steps": fa.values,
            "mean AUROC (large)": auroc_l.mean(1).values,
            "mean AUROC (small)": auroc_s.mean(1).values,
            "mean detection rate (large)": rate_l.mean(1).values,
        }
    )
    stable = summary[summary["false alarms / 1000 steps"] <= 2.0]
    pick = stable.sort_values("mean AUROC (large)", ascending=False).iloc[0]
    best_per_type = auroc_l.idxmax().to_dict()
    _fig_auroc(auroc_l)
    s = (
        sens[sens["size"] == "large"]
        .groupby(["detector", "multiplier"])
        .agg(detection_rate=("detection_rate", "mean"), fa_per_1000=("fa_per_1000", "first"))
        .reset_index()
    )
    return "\n".join(
        [
            "## Drift detection (E3)",
            "",
            "Replicated synthetic series (100 per drift type and size, 200 null runs for evaluation, "
            "200 separate null runs for threshold calibration). Thresholds target 1 false alarm per "
            "1,000 steps on the calibration seeds; all numbers below come from fresh seeds. AUROC "
            "compares the max statistic in the 100 days after the change with the same window in null "
            "runs. `phase` (weekly pattern shifted) is the held-out type.",
            "",
            md(summary),
            "",
            f"**Sensitive but stable:** {pick['detector']} has the highest mean AUROC on large "
            f"drifts ({pick['mean AUROC (large)']:.3f}) among detectors at <= 2 false alarms per "
            f"1,000 steps ({pick['false alarms / 1000 steps']:.2f}). Best detector per drift type "
            "(AUROC, large): " + ", ".join(f"{k}: {v}" for k, v in best_per_type.items()) + ".",
            "",
            "AUROC, large drifts:",
            "",
            md(auroc_l.reset_index()),
            "",
            "AUROC, small drifts:",
            "",
            md(auroc_s.reset_index()),
            "",
            "Detection rate within 100 days, large drifts:",
            "",
            md(rate_l.reset_index(), "{:.0%}"),
            "",
            "Median detection delay (days), large drifts:",
            "",
            md(delay_l.reset_index(), "{:.0f}"),
            "",
            "![AUROC heatmap](figures/drift_auroc.png)",
            "",
            "Threshold sensitivity (large drifts, threshold x multiplier):",
            "",
            md(s),
            "",
        ]
    )


def _fig_auroc(p: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    im = ax.imshow(p.to_numpy(), cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(p.shape[1]), p.columns, rotation=0)
    ax.set_yticks(range(p.shape[0]), p.index)
    ax.grid(False)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > 0.8 else TEXT,
            )
    ax.set_title("AUROC by detector and drift type (large drifts; 0.5 = chance)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIG / "drift_auroc.png")
    plt.close(fig)


# ---------------------------------------------------------------- E4 -----------------------------
def _melbourne_adapt_summary(mel: pd.DataFrame) -> str:
    """One sentence per model: best strategy, and the policy against periodic and the oracle."""
    out = []
    for model, d in mel.groupby("model", sort=False):
        d = d.set_index("strategy")
        best = d["scrps_all"].idxmin()
        pol, per, ora = (d.loc[k] for k in ("policy", "periodic", "oracle"))
        out.append(
            f"**{model}**: no adaptation {d.loc['none', 'scrps_all']:.3f}; best is **{best}** "
            f"({d.loc[best, 'scrps_all']:.3f}, {int(d.loc[best, 'retrains'])} retrains). The policy "
            f"scores {pol['scrps_all']:.3f} with {int(pol['retrains'])} retrains, against "
            f"{per['scrps_all']:.3f} for periodic and {ora['scrps_all']:.3f} for the oracle "
            f"({int(per['retrains'])} each), with 90% coverage {pol['cov90_all']:.3f} vs "
            f"{per['cov90_all']:.3f} and {ora['cov90_all']:.3f}."
        )
    return (
        " ".join(out) + " One validation period with four change dates: these are single runs, not "
        "replicates, so read differences under about 0.02 as ties."
    )


def adapt_section() -> str:
    syn = _read("adapt_synthetic")
    if syn is None:
        return "## Adaptation\n\n_Not run yet: `forecast adapt`._\n"
    order = ["none", "aci", "periodic", "periodic+aci", "policy", "policy+aci", "oracle"]
    rows = []
    for scen in ("abrupt", "gradual", "none"):
        d = syn[syn["scenario"] == scen].set_index("strategy").reindex(order)
        for strat, r in d.iterrows():
            rows.append(
                {
                    "scenario": scen,
                    "strategy": strat,
                    "retrains": r["retrains_mean"],
                    "recalibrations": r["recalibrations_mean"],
                    "sCRPS 0-28d": _pm(r["scrps_0_28_mean"], r["scrps_0_28_sem"]),
                    "sCRPS 28-91d": _pm(r["scrps_28_91_mean"], r["scrps_28_91_sem"]),
                    "sCRPS all": _pm(r["scrps_all_mean"], r["scrps_all_sem"]),
                    "cov90 0-91d": r["cov90_0_91_mean"],
                    "recovery days": r["recovery_days_mean"],
                }
            )
    tab = pd.DataFrame(rows)
    ab = syn[syn["scenario"] == "abrupt"].set_index("strategy")
    lines = [
        "## Adaptation (E4)",
        "",
        "Synthetic: 20 replicated 10-series panels per scenario, AR(p) model, one change at a "
        "random date (none in the null scenario), retrain budget 2, sliding 365-day fit window "
        "with 60-day recency half-life for every strategy. Mean ± standard error across "
        "replicates. Post-change windows are measured from the true change. Recovery = first day "
        "(>= 14) the rolling 14-day scaled CRPS is within 20% of the oracle's steady state "
        "(days 60-119).",
        "",
        md(tab),
        "",
        "Policy vs periodic on abrupt drift, days 28-91: "
        f"{ab.loc['policy', 'scrps_28_91_mean']:.3f} vs {ab.loc['periodic', 'scrps_28_91_mean']:.3f}"
        f" (oracle {ab.loc['oracle', 'scrps_28_91_mean']:.3f}, ACI without retraining "
        f"{ab.loc['aci', 'scrps_28_91_mean']:.3f}).",
        "",
    ]
    reps = _read("adapt_synthetic_reps")
    if reps is not None:
        w = reps.pivot_table(index=["scenario", "rep"], columns="strategy", values="scrps_28_91")
        n_rep = reps["rep"].nunique()

        def wins(scen, a, b):
            d = w.loc[scen]
            return f"{int((d[a] < d[b]).sum())}/{len(d)}"

        null = reps[(reps["scenario"] == "none") & (reps["strategy"] == "policy")]
        lines += [
            f"Paired over replicates (days 28-91, lower wins): policy beats periodic in "
            f"{wins('abrupt', 'policy', 'periodic')} abrupt and "
            f"{wins('gradual', 'policy', 'periodic')} gradual replicates; ACI without retraining "
            f"beats the oracle in {wins('abrupt', 'aci', 'oracle')} abrupt and "
            f"{wins('gradual', 'aci', 'oracle')} gradual; policy + ACI beats ACI alone in "
            f"{wins('abrupt', 'policy+aci', 'aci')} abrupt and "
            f"{wins('gradual', 'policy+aci', 'aci')} gradual. With no change, the policy retrained "
            f"{int(null['retrains'].sum())} times across {n_rep} null replicates.",
            "",
        ]
    nr = _read("adapt_synthetic_noreset")
    if nr is not None:
        comp = []
        for scen in ("abrupt", "gradual"):
            for strat in ("periodic+aci", "policy+aci"):
                a = syn[(syn["scenario"] == scen) & (syn["strategy"] == strat)].iloc[0]
                b = nr[(nr["scenario"] == scen) & (nr["strategy"] == strat)].iloc[0]
                comp.append(
                    {
                        "scenario": scen,
                        "strategy": strat,
                        "sCRPS 28-91d, scores kept": b["scrps_28_91_mean"],
                        "sCRPS 28-91d, reset on retrain": a["scrps_28_91_mean"],
                        "cov90 0-91d, kept": b["cov90_0_91_mean"],
                        "cov90 0-91d, reset": a["cov90_0_91_mean"],
                    }
                )
        comp = pd.DataFrame(comp)
        better = comp["sCRPS 28-91d, reset on retrain"] < comp["sCRPS 28-91d, scores kept"]
        lower_cov = comp["cov90 0-91d, reset"] < comp["cov90 0-91d, kept"]
        lines += [
            "Ablation: keeping vs resetting the conformal scores when the model is retrained "
            "(the first version kept them). After a reset the corrections stay off until the "
            "new model has 20 matured outcomes per horizon, and outcomes of forecasts the "
            "replaced model issued are ignored:",
            "",
            md(comp),
            "",
            f"Resetting lowers scaled CRPS in {int(better.sum())} of {len(comp)} cases"
            + (
                f" and lowers 90% coverage in {int(lower_cov.sum())}: the stale scores widened "
                "the intervals, which bought coverage at the cost of sharpness."
                if lower_cov.any()
                else "."
            ),
            "",
        ]
    mel = _read("adapt_melbourne")
    if mel is not None:
        cols = ["model", "strategy", "retrains", "recalibrations", "scrps_all", "cov90_all"]
        cols += [c for c in mel.columns if c.startswith(("scrps_", "cov90_")) and c not in cols]
        lines += [
            "### Melbourne, validation period (lockdowns 1 and 2)",
            "",
            "Retrain budget 4; oracle retrains 14 days after each lockdown start and end "
            "(approximate public dates).",
            "",
            md(mel[cols]),
            "",
            _melbourne_adapt_summary(mel),
            "",
            "![Melbourne adaptation](figures/adapt_melbourne.png)",
            "",
        ]
        _fig_adapt_melbourne()
    return "\n".join(lines)


def _fig_adapt_melbourne():
    from forecast.data.melbourne import LOCKDOWNS

    files = sorted(RESULTS.glob("adapt_melbourne_daily_*.csv"))
    if not files:
        return
    models = sorted({f.stem.split("_daily_")[1].rsplit("_", 1)[0] for f in files})
    show = ["none", "aci", "periodic", "policy", "oracle"]
    fig, axes = plt.subplots(len(models), 1, figsize=(7.6, 2.6 * len(models)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models):
        for i, strat in enumerate(show):
            f = RESULTS / f"adapt_melbourne_daily_{model}_{strat}.csv"
            if not f.exists():
                continue
            s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0].rolling(14).mean()
            ax.plot(s.index, s.values, color=SERIES[i], label=strat, linewidth=1.6)
        for a, b in LOCKDOWNS:
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#efefef", zorder=0)
        ax.set_xlim(s.index[0], s.index[-1])
        ax.set_yscale("log")
        ax.set_ylabel("scaled CRPS (14d mean)")
        ax.set_title(f"{model}: grey bands = lockdowns", loc="left")
    axes[0].legend(ncol=5, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "adapt_melbourne.png")
    plt.close(fig)


# ---------------------------------------------------------------- assemble -----------------------
def build() -> Path:
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    lock = Path("experiments/test_lock.json")
    test_note = (
        f"Scored once; lock: `{lock.read_text().strip()}`"
        if lock.exists()
        else "**Not scored yet.** The frozen test period (Melbourne 2021-01-01 to 2022-10-31) "
        "is scored once, by the user, with `forecast final-test <models...>` after "
        "choosing models from the validation results above."
    )
    text = "\n\n".join(
        [
            "# Probabilistic forecasting with drift detection: results",
            f"_Generated {date.today().isoformat()} by `forecast report` from `experiments/results/`. "
            "Do not edit by hand; rerun the experiments instead. Plan: `docs/PLAN.md`._",
            benchmark_section("synthetic", "Benchmark and calibration: synthetic panel (E1, E2)"),
            benchmark_section(
                "melbourne", "Benchmark and calibration: Melbourne pedestrians (E1, E2)"
            ),
            drift_section(),
            adapt_section(),
            "## Final test (E5)\n\n" + test_note,
            "## Limitations\n\n"
            "- Single real dataset; lockdown dates are approximate change points from public reporting.\n"
            "- CRPS is approximated on a 13-level quantile grid (same for every model; checked "
            "against the exact Gaussian CRPS in tests to within 5%).\n"
            "- The drift benchmark uses series without holidays or promotions and an AR model, so "
            "detector rankings describe residual monitoring for a well-specified model.\n"
            "- Timings in the cost tables were measured while other experiments shared the machine "
            "(12-core CPU, GTX 1650); compare them within a table, not as absolute numbers.\n"
            "- Tuning budget: 6 random-search trials per learned family; heads share tuned "
            "parameters with the point/Gaussian variant.\n"
            "- Not built (see plan extensions): TCN/Transformer, a foundation-model baseline, "
            "Streamlit dashboard.",
        ]
    )
    path = OUT / "REPORT.md"
    path.write_text(text + "\n")
    return path
