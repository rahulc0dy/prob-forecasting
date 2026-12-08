"""Command-line entry points: `forecast <command> --help` for options."""

from __future__ import annotations

import typer

from forecast import __version__

app = typer.Typer(
    help="Probabilistic forecasting with drift detection",
    no_args_is_help=True,
    add_completion=False,
)

SYN, MEL = "configs/synthetic.yaml", "configs/melbourne.yaml"


def _version(value: bool):
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True),
):
    pass


@app.command("prepare-data")
def prepare_data():
    """Download (pinned by SHA-256) and preprocess the Melbourne archive; build the synthetic panel."""
    from forecast.experiments.config import load_config, load_dataset

    for path in (SYN, MEL):
        panel, splits = load_dataset(load_config(path))
        typer.echo(
            f"{panel.name}: {panel.y.shape[1]} series, {panel.y.index[0].date()} to "
            f"{panel.y.index[-1].date()}, train ends {splits.train_end.date()}"
        )


@app.command()
def benchmark(config: str = SYN, period: str = "val", only: list[str] | None = None):
    """E1/E2: run every model through the walk-forward harness, then score them."""
    from forecast.experiments.benchmark import evaluate, run_models
    from forecast.experiments.config import load_config

    if period == "test":
        raise typer.BadParameter("the test period is scored only through `forecast final-test`")
    cfg = load_config(config)
    run_models(cfg, period, only)
    evaluate(cfg, period)


@app.command()
def evaluate(config: str = SYN, period: str = "val"):
    """Re-score stored runs without re-running models."""
    from forecast.experiments.benchmark import evaluate as ev
    from forecast.experiments.config import load_config

    ev(load_config(config), period)


@app.command("drift-bench")
def drift_bench(config: str = "configs/drift_bench.yaml"):
    """E3: detector x drift-type benchmark on replicated synthetic series."""
    from forecast.experiments.drift_bench import run

    run(config)


@app.command()
def adapt(config: str = "configs/adapt.yaml", part: str = "all"):
    """E4: adaptation strategies at equal retrain budget (part: synthetic, melbourne or all)."""
    from forecast.experiments.adaptation import run

    run(config, part)


@app.command()
def report():
    """Regenerate reports/REPORT.md and figures from experiments/results."""
    from forecast.reporting.report import build

    typer.echo(f"wrote {build()}")


@app.command("final-test")
def final_test(models: list[str], config: str = MEL, force: bool = False):
    """E5: score the frozen test period ONCE for the chosen models (writes a lock file)."""
    from forecast.experiments.benchmark import final_test as ft
    from forecast.experiments.config import load_config

    ft(load_config(config), models, force)


@app.command()
def reproduce():
    """Run E1-E4 and rebuild the report (several hours on a laptop GPU)."""
    for cfg in (SYN, MEL):
        benchmark(cfg, "val", None)
    drift_bench()
    adapt(part="all")
    report()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
