"""FRED examples: the same tests on public macro and market series (needs network)."""

import logging
from urllib.parse import urlencode

import pandas as pd

from cointegration.analysis import (
    check_cointegration,
    check_unit_root,
    log_cointegration,
    log_unit_root,
)
from cointegration.config import (
    FRED_DATE_COLUMNS,
    FRED_GRAPH_CSV,
    FRED_MISSING,
    DecisionConfig,
    FredScenario,
)

logger = logging.getLogger(__name__)


def parse_fred_csv(frame: pd.DataFrame, series_id: str) -> pd.Series:
    """Turn a FRED graph CSV table into a float series indexed by date.

    Args:
        frame: Table as read from the FRED graph CSV endpoint.
        series_id: FRED id; names the value column and the returned series.

    Returns:
        Sorted series; FRED's ``.`` markers become NaN.

    Raises:
        ValueError: If the table has no recognised date column.
    """
    date_col = next((col for col in FRED_DATE_COLUMNS if col in frame.columns), None)
    if date_col is None:
        raise ValueError(f"No date column in FRED CSV for {series_id}: {list(frame.columns)}")
    values = frame[series_id] if series_id in frame.columns else frame.iloc[:, 1]
    series = pd.to_numeric(values.replace(FRED_MISSING, pd.NA), errors="coerce")
    series.index = pd.to_datetime(frame[date_col])
    return series.sort_index().rename(series_id)


def fetch_fred(series_ids: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download FRED series and keep the dates where all of them have values.

    Args:
        series_ids: FRED ids.
        start: First date, ``YYYY-MM-DD``.
        end: Last date, ``YYYY-MM-DD``; latest available when None.

    Returns:
        One column per id, rows with any missing value dropped.

    Raises:
        ValueError: If the series share no observations in the range.
    """
    columns = [
        parse_fred_csv(pd.read_csv(f"{FRED_GRAPH_CSV}?{urlencode({'id': sid})}"), sid)
        for sid in series_ids
    ]
    data = pd.concat(columns, axis=1, join="inner").loc[start:end].dropna(how="any")
    if data.empty:
        raise ValueError(f"No overlapping data for {series_ids} from {start} to {end}")
    return data


def run_fred_scenario(
    scenario: FredScenario, end: str | None = None, config: DecisionConfig | None = None
) -> None:
    """Fetch one scenario's series, run ADF on all three and Engle-Granger on the pair.

    Args:
        scenario: Series ids, title and start date.
        end: Last date, ``YYYY-MM-DD``; latest available when None.
        config: Significance level; 0.05 when None.
    """
    y_id, x_id = scenario.pair
    data = fetch_fred([y_id, x_id, scenario.contrast], scenario.start, end)
    logger.info("Scenario: %s", scenario.title)
    logger.info(
        "Sample: %s to %s (%d observations)",
        data.index.min().date(),
        data.index.max().date(),
        len(data),
    )
    logger.info("")
    for series_id in (y_id, x_id, scenario.contrast):
        log_unit_root(check_unit_root(data[series_id], series_id, config))
    log_cointegration(check_cointegration(data[y_id], data[x_id], y_id, x_id, config))
