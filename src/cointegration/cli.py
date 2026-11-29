"""Command line entry point: run the article's unit-root and cointegration example."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from cointegration.analysis import (
    check_cointegration,
    check_unit_root,
    log_cointegration,
    log_unit_root,
)
from cointegration.config import (
    FIGURES_DIR,
    OUTPUT_LOG,
    REPO_ROOT,
    RESIDUALS_FIGURE,
    SERIES_FIGURE,
    Y1_COL,
    Y2_COL,
    AnalysisConfig,
    DecisionConfig,
)
from cointegration.fred import run_fred_scenario
from cointegration.plotting import plot_residuals, plot_series, use_article_style
from cointegration.simulation import simulate_series

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the article's value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = AnalysisConfig()
    parser = argparse.ArgumentParser(prog="cointegration", description=__doc__)
    parser.add_argument("--seed", type=int, default=defaults.simulation.seed)
    parser.add_argument("--n-obs", type=int, default=defaults.simulation.n_obs)
    parser.add_argument(
        "--significance",
        type=float,
        default=defaults.decision.significance,
        help="Significance level for the ADF and Engle-Granger decisions.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Folder for the two article figures.",
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip writing figures.")
    parser.add_argument(
        "--fred",
        action="store_true",
        help="Also run the FRED examples (downloads data; results change as FRED updates).",
    )
    parser.add_argument("--fred-end", default=defaults.fred_end, help="Last FRED date, YYYY-MM-DD.")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed options into an ``AnalysisConfig``.

    Args:
        args: Output of ``parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = AnalysisConfig()
    return replace(
        defaults,
        decision=DecisionConfig(significance=args.significance),
        simulation=replace(defaults.simulation, seed=args.seed, n_obs=args.n_obs),
        fred_end=args.fred_end,
    )


def display_path(path: Path) -> str:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to display.

    Returns:
        Repo-relative POSIX path, or the path as given when outside the repository.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return str(path)


def run_simulation_example(
    config: AnalysisConfig, figures_dir: Path | None = None
) -> dict[str, float]:
    """Run the article's practical example and log its results.

    Args:
        config: Run settings.
        figures_dir: Folder for the two figures; no figures when None.

    Returns:
        Key numbers keyed by ``<series>_adf_stat``, ``<series>_adf_p``, ``coint_stat``,
        ``coint_p``.
    """
    data = simulate_series(config.simulation)
    numbers: dict[str, float] = {}
    for column in data.columns:
        adf = check_unit_root(data[column], column, config.decision)
        log_unit_root(adf)
        numbers[f"{column}_adf_stat"] = adf.statistic
        numbers[f"{column}_adf_p"] = adf.p_value
    result = check_cointegration(data[Y1_COL], data[Y2_COL], Y1_COL, Y2_COL, config.decision)
    log_cointegration(result)
    numbers["residual_adf_stat"] = result.residual_adf.statistic
    numbers["residual_adf_p"] = result.residual_adf.p_value
    numbers["coint_stat"] = result.statistic
    numbers["coint_p"] = result.p_value

    if figures_dir is not None:
        use_article_style()
        for path in (
            plot_series(data, figures_dir / SERIES_FIGURE),
            plot_residuals(
                result.residuals,
                f"Residuals of Linear Regression ({Y1_COL} ~ {Y2_COL})",
                figures_dir / RESIDUALS_FIGURE,
            ),
        ):
            logger.info("Saved figure: %s", display_path(path))
    return numbers


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> None:
    """Run the article's example (and optionally the FRED examples) from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    args = parse_args(argv)
    config = build_config(args)
    file_handler = configure_logging(args.output_log)
    try:
        run_simulation_example(config, None if args.no_figures else args.figures_dir)
        if args.fred:
            for scenario in config.fred_scenarios:
                run_fred_scenario(scenario, config.fred_end, config.decision)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
