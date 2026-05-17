"""Simulated random-walk demo from the Medium article."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cointegration.analysis import adf_test, cointegration_analysis

logger = logging.getLogger(__name__)


def run_simulation(
    *,
    show_plot: bool = False,
    plots_dir: Path | None = None,
    seed: int = 42,
) -> None:
    np.random.seed(seed)

    n = 200
    t = np.arange(n)

    y1 = np.cumsum(np.random.normal(size=n))
    y2 = 0.5 * np.cumsum(np.random.normal(size=n)) + 10
    y3 = np.sin(t / 10) + np.random.normal(scale=0.5, size=n)

    data = pd.DataFrame({"y1": y1, "y2": y2, "y3": y3})

    series_plot = plots_dir / "simulated_series.png" if plots_dir else None
    if show_plot or series_plot is not None:
        axes = data.plot(subplots=True, figsize=(10, 8), title="Simulated Time Series")
        fig = axes[0].figure
        fig.tight_layout()
        if series_plot is not None:
            series_plot.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(series_plot, dpi=150)
            logger.info("Saved plot: %s", series_plot)
            plt.close(fig)
        else:
            plt.show()

    adf_test(data["y1"], "y1")
    adf_test(data["y2"], "y2")
    adf_test(data["y3"], "y3")

    residual_plot = plots_dir / "simulated_residuals.png" if plots_dir else None
    cointegration_analysis(
        data["y1"],
        data["y2"],
        "y1",
        "y2",
        show_plot=show_plot and residual_plot is None,
        plot_path=residual_plot,
        plot_title="Residuals of Linear Regression (y1 ~ y2)",
    )
