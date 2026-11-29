"""Augmented Dickey-Fuller and Engle-Granger cointegration tests."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.api import OLS
from statsmodels.tsa.stattools import adfuller, coint

from cointegration.config import DecisionConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdfResult:
    """Outcome of an ADF unit-root test.

    Attributes:
        name: Label of the tested series.
        statistic: ADF test statistic.
        p_value: MacKinnon p-value of the statistic.
        has_unit_root: True when the p-value is above the significance level.
    """

    name: str
    statistic: float
    p_value: float
    has_unit_root: bool


@dataclass(frozen=True)
class CointegrationResult:
    """Outcome of the Engle-Granger two-step test for ``y ~ x``.

    Attributes:
        y_name: Label of the dependent series.
        x_name: Label of the regressor.
        residuals: Residuals of the OLS regression of ``y`` on ``x`` (no intercept).
        residual_adf: ADF test on those residuals.
        statistic: Engle-Granger test statistic from ``statsmodels.tsa.stattools.coint``.
        p_value: Engle-Granger p-value.
        critical_values: Critical values at 1 %, 5 % and 10 %.
        cointegrated: True when the p-value is below the significance level.
    """

    y_name: str
    x_name: str
    residuals: pd.Series
    residual_adf: AdfResult
    statistic: float
    p_value: float
    critical_values: np.ndarray
    cointegrated: bool


def check_unit_root(
    series: pd.Series, name: str, config: DecisionConfig | None = None
) -> AdfResult:
    """Run the ADF test; the null hypothesis is a unit root.

    Args:
        series: Series to test; missing values are dropped first.
        name: Label used in the result and the log.
        config: Significance level; 0.05 when None.

    Returns:
        Test statistic, p-value and decision.
    """
    config = config or DecisionConfig()
    statistic, p_value, *_ = adfuller(series.dropna())
    return AdfResult(name, float(statistic), float(p_value), bool(p_value > config.significance))


def check_cointegration(
    y: pd.Series,
    x: pd.Series,
    y_name: str,
    x_name: str,
    config: DecisionConfig | None = None,
) -> CointegrationResult:
    """Run the Engle-Granger test of ``y`` on ``x``.

    Step one regresses ``y`` on ``x`` by OLS without an intercept, as the article does, and
    tests the residuals with ADF. ``coint`` then gives the Engle-Granger statistic, whose
    p-value uses the critical values for estimated residuals.

    Args:
        y: Dependent series.
        x: Regressor; rows are aligned with ``y`` and missing values dropped.
        y_name: Label of ``y``.
        x_name: Label of ``x``.
        config: Significance level; 0.05 when None.

    Returns:
        Residuals, residual ADF test and Engle-Granger result.
    """
    config = config or DecisionConfig()
    aligned = pd.concat([y, x], axis=1, join="inner").dropna()
    y_aligned, x_aligned = aligned.iloc[:, 0], aligned.iloc[:, 1]
    residuals = OLS(y_aligned, x_aligned).fit().resid
    residual_adf = check_unit_root(residuals, f"Residuals of {y_name} ~ {x_name}", config)
    statistic, p_value, critical_values = coint(y_aligned, x_aligned)
    return CointegrationResult(
        y_name=y_name,
        x_name=x_name,
        residuals=residuals,
        residual_adf=residual_adf,
        statistic=float(statistic),
        p_value=float(p_value),
        critical_values=critical_values,
        cointegrated=bool(p_value < config.significance),
    )


def log_unit_root(result: AdfResult) -> None:
    """Log an ADF result in the article's wording.

    Args:
        result: Output of :func:`check_unit_root`.
    """
    logger.info("ADF Test for %s:", result.name)
    logger.info("Test Statistic: %.4f", result.statistic)
    logger.info("P-Value: %.4f", result.p_value)
    if result.has_unit_root:
        logger.info("%s has a unit root (non-stationary).", result.name)
    else:
        logger.info("%s is stationary.", result.name)
    logger.info("")


def log_cointegration(result: CointegrationResult) -> None:
    """Log the residual ADF test and the Engle-Granger result in the article's wording.

    Args:
        result: Output of :func:`check_cointegration`.
    """
    log_unit_root(result.residual_adf)
    logger.info("Engle-Granger Cointegration Test:")
    logger.info("Test Statistic: %.4f", result.statistic)
    logger.info("P-Value: %.4f", result.p_value)
    logger.info("Critical Values: %s", result.critical_values)
    verdict = "are cointegrated" if result.cointegrated else "are not cointegrated"
    logger.info("%s and %s %s.", result.y_name, result.x_name, verdict)
    logger.info("")
