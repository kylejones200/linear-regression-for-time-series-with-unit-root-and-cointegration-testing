"""Tests for the ADF and Engle-Granger helpers on seeded synthetic series."""

import numpy as np
import pandas as pd
import pytest

from cointegration.analysis import check_cointegration, check_unit_root
from cointegration.config import DecisionConfig

N_OBS = 500


@pytest.fixture
def random_walk() -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(np.cumsum(rng.normal(size=N_OBS)))


def test_random_walk_has_unit_root(random_walk):
    assert check_unit_root(random_walk, "walk").has_unit_root


def test_white_noise_is_stationary():
    noise = pd.Series(np.random.default_rng(1).normal(size=N_OBS))
    result = check_unit_root(noise, "noise")
    assert not result.has_unit_root
    assert result.p_value < 0.01


def test_unit_root_drops_missing_values(random_walk):
    gappy = random_walk.copy()
    gappy.iloc[::50] = np.nan
    assert np.isfinite(check_unit_root(gappy, "gappy").statistic)


def test_shared_trend_is_cointegrated(random_walk):
    noise = np.random.default_rng(2).normal(scale=0.5, size=N_OBS)
    y = 2.0 * random_walk + noise
    result = check_cointegration(y, random_walk, "y", "x")
    assert result.cointegrated
    assert not result.residual_adf.has_unit_root
    assert len(result.residuals) == N_OBS


def test_independent_walks_are_not_cointegrated(random_walk):
    other = pd.Series(np.cumsum(np.random.default_rng(3).normal(size=N_OBS)))
    assert not check_cointegration(other, random_walk, "a", "b").cointegrated


def test_significance_level_drives_decision():
    noise = pd.Series(np.random.default_rng(1).normal(size=N_OBS))
    assert check_unit_root(noise, "noise", DecisionConfig(significance=0.0)).has_unit_root
