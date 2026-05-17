"""ADF and Engle–Granger cointegration helpers for time-series regression checks."""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.api import OLS
from statsmodels.tsa.stattools import adfuller, coint

logger = logging.getLogger(__name__)


def adf_test(series: pd.Series, name: str) -> float:
    """Run ADF test; log interpretation. Returns p-value."""
    result = adfuller(series.dropna())
    p_value = result[1]
    logger.info("ADF Test for %s:", name)
    logger.info("  Test Statistic: %.4f", result[0])
    logger.info("  P-Value: %.4f", p_value)
    if p_value > 0.05:
        logger.info("  %s has a unit root (non-stationary).", name)
    else:
        logger.info("  %s is stationary.", name)
    return p_value


def cointegration_analysis(
    y1: pd.Series,
    y2: pd.Series,
    name1: str,
    name2: str,
    *,
    show_plot: bool = False,
    plot_title: Optional[str] = None,
) -> float:
    """OLS y1 ~ y2, ADF on residuals, Engle–Granger coint test. Returns coint p-value."""
    aligned = pd.concat([y1, y2], axis=1, join="inner").dropna()
    s1, s2 = aligned.iloc[:, 0], aligned.iloc[:, 1]

    model = OLS(s1, s2).fit()
    residuals = model.resid
    adf_test(residuals, f"Residuals of {name1} ~ {name2}")

    coint_stat, p_value, critical_values = coint(s1, s2)
    logger.info("Engle-Granger Cointegration Test (%s vs %s):", name1, name2)
    logger.info("  Test Statistic: %.4f", coint_stat)
    logger.info("  P-Value: %.4f", p_value)
    logger.info("  Critical Values: %s", critical_values)
    if p_value < 0.05:
        logger.info("  %s and %s are cointegrated.", name1, name2)
    else:
        logger.info("  %s and %s are not cointegrated.", name1, name2)

    if show_plot:
        plt.figure(figsize=(10, 6))
        plt.plot(residuals.index, residuals.values, label="Residuals", color="blue")
        plt.axhline(0, linestyle="--", color="red", label="Zero Line")
        plt.title(plot_title or f"Residuals: {name1} ~ {name2}")
        plt.xlabel("Time")
        plt.ylabel("Residual")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return p_value


def analyze_series_triplet(
    data: pd.DataFrame,
    coint_col_a: str,
    coint_col_b: str,
    contrast_col: str,
    scenario_name: str,
    *,
    show_plot: bool = False,
) -> None:
    """ADF on three series; cointegration on the pair; contrast is the third (often I(0))."""
    logger.info("=" * 72)
    logger.info("Scenario: %s", scenario_name)
    logger.info("Sample: %s to %s (%d observations)", data.index.min(), data.index.max(), len(data))
    logger.info("=" * 72)

    adf_test(data[coint_col_a], coint_col_a)
    adf_test(data[coint_col_b], coint_col_b)
    adf_test(data[contrast_col], contrast_col)

    cointegration_analysis(
        data[coint_col_a],
        data[coint_col_b],
        coint_col_a,
        coint_col_b,
        show_plot=show_plot,
        plot_title=f"{scenario_name}: residuals ({coint_col_a} ~ {coint_col_b})",
    )
