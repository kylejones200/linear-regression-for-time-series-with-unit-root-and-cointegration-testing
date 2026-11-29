"""Tests for the simulated series."""

import numpy as np

from cointegration.config import SimulationConfig
from cointegration.simulation import simulate_series


def test_simulation_matches_legacy_global_stream():
    # The article seeds the global NumPy stream; RandomState must give the same draws.
    np.random.seed(42)
    n = 200
    expected_y1 = np.cumsum(np.random.normal(size=n))
    expected_y2 = 0.5 * np.cumsum(np.random.normal(size=n)) + 10
    data = simulate_series()
    np.testing.assert_array_equal(data["y1"], expected_y1)
    np.testing.assert_array_equal(data["y2"], expected_y2)


def test_simulation_respects_config():
    data = simulate_series(SimulationConfig(seed=1, n_obs=30))
    assert data.shape == (30, 3)
    assert list(data.columns) == ["y1", "y2", "y3"]
