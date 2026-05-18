"""FRED-based unit-root and cointegration scenarios."""

from __future__ import annotations

import logging
from pathlib import Path

from cointegration.analysis import adf_test, analyze_series_triplet
from cointegration.data import fetch_fred

logger = logging.getLogger(__name__)


def run_treasury_monthly(end: str, *, show_plot: bool, plots_dir: Path | None) -> None:
    data = fetch_fred(["TB3MS", "GS10", "UNRATE"], start="1990-01-01", end=end)
    analyze_series_triplet(
        data,
        "TB3MS",
        "GS10",
        "UNRATE",
        "Monthly Treasury yields (3M vs 10Y) with unemployment contrast",
        show_plot=show_plot,
        plots_dir=plots_dir,
    )


def run_treasury_daily(end: str, *, show_plot: bool, plots_dir: Path | None) -> None:
    data = fetch_fred(["DGS3MO", "DGS10", "VIXCLS"], start="2000-01-01", end=end)
    analyze_series_triplet(
        data,
        "DGS3MO",
        "DGS10",
        "VIXCLS",
        "Daily Treasury yields (3M vs 10Y) with VIX contrast",
        show_plot=show_plot,
        plots_dir=plots_dir,
    )


def run_equity_daily(end: str, *, show_plot: bool, plots_dir: Path | None) -> None:
    data = fetch_fred(["NASDAQCOM", "DGS10", "VIXCLS"], start="2000-01-01", end=end)
    analyze_series_triplet(
        data,
        "NASDAQCOM",
        "DGS10",
        "VIXCLS",
        "NASDAQ composite vs 10Y Treasury yield with VIX contrast",
        show_plot=show_plot,
        plots_dir=plots_dir,
    )


def run_cpi_monthly(end: str, *, show_plot: bool, plots_dir: Path | None) -> None:
    data = fetch_fred(["CPIAUCSL", "CPILFESL", "UNRATE"], start="1990-01-01", end=end)
    analyze_series_triplet(
        data,
        "CPIAUCSL",
        "CPILFESL",
        "UNRATE",
        "Headline vs core CPI with unemployment contrast",
        show_plot=show_plot,
        plots_dir=plots_dir,
    )


def run_spurious_monthly(end: str, *, show_plot: bool, plots_dir: Path | None) -> None:
    data = fetch_fred(["CPIAUCSL", "INDPRO", "UNRATE"], start="1990-01-01", end=end)
    analyze_series_triplet(
        data,
        "CPIAUCSL",
        "INDPRO",
        "UNRATE",
        "Spurious-regression demo (CPI vs industrial production)",
        show_plot=show_plot,
        plots_dir=plots_dir,
    )


def run_stationary_audit(end: str) -> None:
    logger.info("=" * 72)
    logger.info("Scenario: Stationary-series audit (ADF only)")
    logger.info("=" * 72)
    monthly = fetch_fred(["UNRATE"], start="1990-01-01", end=end)
    logger.info(
        "UNRATE (monthly): %s to %s, n=%d", monthly.index.min(), monthly.index.max(), len(monthly)
    )
    adf_test(monthly["UNRATE"], "UNRATE")
    daily_start = "2000-01-01"
    vix = fetch_fred(["VIXCLS"], start=daily_start, end=end)
    logger.info("VIXCLS (daily): %s to %s, n=%d", vix.index.min(), vix.index.max(), len(vix))
    adf_test(vix["VIXCLS"], "VIXCLS")
    fed_funds = fetch_fred(["DFF"], start=daily_start, end=end)
    logger.info(
        "DFF (daily): %s to %s, n=%d", fed_funds.index.min(), fed_funds.index.max(), len(fed_funds)
    )
    adf_test(fed_funds["DFF"], "DFF")


def run_all_fred_scenarios(
    end: str,
    *,
    show_plot: bool = False,
    save_plots: bool = False,
    plots_dir: Path | None = None,
) -> None:
    """Run every FRED scenario in sequence."""
    out = plots_dir if save_plots else None
    if save_plots and out is not None:
        out.mkdir(parents=True, exist_ok=True)

    run_treasury_monthly(end, show_plot=show_plot, plots_dir=out)
    run_treasury_daily(end, show_plot=show_plot, plots_dir=out)
    run_equity_daily(end, show_plot=show_plot, plots_dir=out)
    run_cpi_monthly(end, show_plot=show_plot, plots_dir=out)
    run_spurious_monthly(end, show_plot=show_plot, plots_dir=out)
    run_stationary_audit(end)
    logger.info("=" * 72)
    logger.info("All FRED scenarios complete.")
    logger.info("=" * 72)
