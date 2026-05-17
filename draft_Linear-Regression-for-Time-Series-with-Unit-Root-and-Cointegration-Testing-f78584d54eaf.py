# Simulated toy example from the Medium article.
# For real FRED data, run:  python main.py

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from time_series_tests import adf_test, cointegration_analysis

np.random.seed(42)

logger = logging.getLogger(__name__)


def run_simulation(*, show_plot: bool) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    n = 200
    t = np.arange(n)

    y1 = np.cumsum(np.random.normal(size=n))
    y2 = 0.5 * np.cumsum(np.random.normal(size=n)) + 10
    y3 = np.sin(t / 10) + np.random.normal(scale=0.5, size=n)

    data = pd.DataFrame({"y1": y1, "y2": y2, "y3": y3})
    if show_plot:
        data.plot(subplots=True, figsize=(10, 8), title="Simulated Time Series")
        plt.show()

    adf_test(data["y1"], "y1")
    adf_test(data["y2"], "y2")
    adf_test(data["y3"], "y3")

    cointegration_analysis(
        data["y1"],
        data["y2"],
        "y1",
        "y2",
        show_plot=show_plot,
        plot_title="Residuals of Linear Regression (y1 ~ y2)",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run simulated random-walk demo instead of FRED data",
    )
    parser.add_argument("--plot", action="store_true", help="Show plots (simulation only)")
    args = parser.parse_args()

    if args.simulate:
        run_simulation(show_plot=args.plot)
    else:
        from fred_cointegration_examples import main as run_fred

        run_fred()
