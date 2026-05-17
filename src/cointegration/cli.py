"""Command-line interface."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from cointegration.config import OUTPUT_DIR, PLOTS_DIR, ensure_output_dirs
from cointegration.scenarios.fred import run_all_fred_scenarios
from cointegration.scenarios.simulation import run_simulation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Unit-root and cointegration tests on FRED time series",
    )
    parser.add_argument(
        "--end",
        default=datetime.today().strftime("%Y-%m-%d"),
        help="End date for FRED downloads (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display residual plots interactively",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Write plots under output/plots/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output root (default: project output/)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run simulated random-walk demo instead of FRED data",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    output_root = args.output_dir or OUTPUT_DIR
    plots_dir = output_root / "plots" if args.save_plots else None
    if args.save_plots:
        ensure_output_dirs()
        if args.output_dir:
            plots_dir.mkdir(parents=True, exist_ok=True)

    if args.simulate:
        run_simulation(show_plot=args.plot, plots_dir=plots_dir)
    else:
        run_all_fred_scenarios(
            args.end,
            show_plot=args.plot,
            save_plots=args.save_plots,
            plots_dir=plots_dir,
        )


if __name__ == "__main__":
    main()
