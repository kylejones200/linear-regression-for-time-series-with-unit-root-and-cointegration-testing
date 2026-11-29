"""Simulated series from the article's practical example."""

import numpy as np
import pandas as pd

from cointegration.config import Y1_COL, Y2_COL, Y3_COL, SimulationConfig


def simulate_series(config: SimulationConfig | None = None) -> pd.DataFrame:
    """Simulate two independent random walks and one stationary noisy sine wave.

    Draws happen in the article's order (y1 steps, y2 steps, y3 noise) from a legacy
    ``RandomState``, which yields the same numbers as ``np.random.seed`` followed by
    ``np.random.normal``.

    Args:
        config: Simulation settings; the article's values when None.

    Returns:
        Frame with columns ``y1``, ``y2``, ``y3`` on a 0..n-1 integer index.
    """
    config = config or SimulationConfig()
    rng = np.random.RandomState(config.seed)
    n = config.n_obs
    t = np.arange(n)
    y1 = np.cumsum(rng.normal(size=n))
    y2 = config.y2_step_scale * np.cumsum(rng.normal(size=n)) + config.y2_offset
    y3 = np.sin(t / config.y3_period_steps) + rng.normal(scale=config.y3_noise_sd, size=n)
    return pd.DataFrame({Y1_COL: y1, Y2_COL: y2, Y3_COL: y3})
