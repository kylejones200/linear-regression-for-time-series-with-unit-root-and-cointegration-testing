"""
Unit-root and cointegration analysis on real FRED data (pandas-datareader).

Scenarios:
  1. Monthly Treasury yields (TB3MS, GS10) vs UNRATE
  2. Daily Treasury yields (DGS3MO, DGS10) vs VIXCLS
  3. NASDAQ vs 10Y Treasury (NASDAQCOM, DGS10) vs VIXCLS
  4. Headline vs core CPI vs UNRATE
  5. Spurious-regression demo (CPIAUCSL vs INDPRO) — typically not cointegrated
  6. Stationary-series audit (UNRATE, VIXCLS, DFF) — ADF only
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime

from fred_data import fetch_fred
from time_series_tests import adf_test, analyze_series_triplet

logger = logging.getLogger(__name__)

DEFAULT_END = datetime.today().strftime("%Y-%m-%d")


def run_treasury_monthly(end: str, show_plot: bool) -> None:
    data = fetch_fred(["TB3MS", "GS10", "UNRATE"], start="1990-01-01", end=end)
    analyze_series_triplet(
        data, "TB3MS", "GS10", "UNRATE",
        "Monthly Treasury yields (3M vs 10Y) with unemployment contrast",
        show_plot=show_plot,
    )


def run_treasury_daily(end: str, show_plot: bool) -> None:
    data = fetch_fred(["DGS3MO", "DGS10", "VIXCLS"], start="2000-01-01", end=end)
    analyze_series_triplet(
        data, "DGS3MO", "DGS10", "VIXCLS",
        "Daily Treasury yields (3M vs 10Y) with VIX contrast",
        show_plot=show_plot,
    )


def run_equity_daily(end: str, show_plot: bool) -> None:
    data = fetch_fred(["NASDAQCOM", "DGS10", "VIXCLS"], start="2000-01-01", end=end)
    analyze_series_triplet(
        data, "NASDAQCOM", "DGS10", "VIXCLS",
        "NASDAQ composite vs 10Y Treasury yield with VIX contrast",
        show_plot=show_plot,
    )


def run_cpi_monthly(end: str, show_plot: bool) -> None:
    data = fetch_fred(["CPIAUCSL", "CPILFESL", "UNRATE"], start="1990-01-01", end=end)
    analyze_series_triplet(
        data, "CPIAUCSL", "CPILFESL", "UNRATE",
        "Headline vs core CPI with unemployment contrast",
        show_plot=show_plot,
    )


def run_spurious_monthly(end: str, show_plot: bool) -> None:
    data = fetch_fred(["CPIAUCSL", "INDPRO", "UNRATE"], start="1990-01-01", end=end)
    analyze_series_triplet(
        data, "CPIAUCSL", "INDPRO", "UNRATE",
        "Spurious-regression demo (CPI vs industrial production)",
        show_plot=show_plot,
    )


def run_stationary_audit(end: str) -> None:
    logger.info("=" * 72)
    logger.info("Scenario: Stationary-series audit (ADF only)")
    logger.info("=" * 72)

    monthly = fetch_fred(["UNRATE"], start="1990-01-01", end=end)
    logger.info("UNRATE (monthly): %s to %s, n=%d", monthly.index.min(), monthly.index.max(), len(monthly))
    adf_test(monthly["UNRATE"], "UNRATE")

    daily_start = "2000-01-01"
    vix = fetch_fred(["VIXCLS"], start=daily_start, end=end)
    logger.info("VIXCLS (daily): %s to %s, n=%d", vix.index.min(), vix.index.max(), len(vix))
    adf_test(vix["VIXCLS"], "VIXCLS")

    fed_funds = fetch_fred(["DFF"], start=daily_start, end=end)
    logger.info("DFF (daily): %s to %s, n=%d", fed_funds.index.min(), fed_funds.index.max(), len(fed_funds))
    adf_test(fed_funds["DFF"], "DFF")


def main() -> None:
    parser = argparse.ArgumentParser(description="FRED cointegration examples")
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        help="End date for FRED downloads (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show residual plots for each cointegration pair",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    run_treasury_monthly(args.end, args.plot)
    run_treasury_daily(args.end, args.plot)
    run_equity_daily(args.end, args.plot)
    run_cpi_monthly(args.end, args.plot)
    run_spurious_monthly(args.end, args.plot)
    run_stationary_audit(args.end)

    logger.info("=" * 72)
    logger.info("All FRED scenarios complete.")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
