"""Tests for FRED parsing and the scenario wiring (network mocked)."""

import logging
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from cointegration import fred
from cointegration.config import FredScenario


def make_csv(series_id: str, values: list) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=len(values), freq="MS").strftime("%Y-%m-%d")
    return pd.DataFrame({"observation_date": dates, series_id: values})


def test_parse_fred_csv_turns_dots_into_nan():
    series = fred.parse_fred_csv(make_csv("GS10", ["1.5", ".", "1.7"]), "GS10")
    assert series.name == "GS10"
    assert series.isna().tolist() == [False, True, False]
    assert series.index[0] == pd.Timestamp("2020-01-01")


def test_parse_fred_csv_rejects_unknown_layout():
    with pytest.raises(ValueError, match="No date column"):
        fred.parse_fred_csv(pd.DataFrame({"when": ["2020-01-01"], "X": [1.0]}), "X")


def test_fetch_fred_aligns_and_slices():
    tables = {"A": make_csv("A", [1.0, 2.0, 3.0]), "B": make_csv("B", [4.0, ".", 6.0])}

    def fake_read_csv(url):
        return tables[url.rsplit("=", 1)[1]]

    with patch.object(fred.pd, "read_csv", side_effect=fake_read_csv):
        data = fred.fetch_fred(["A", "B"], "2020-01-01", "2020-12-31")
    assert list(data.columns) == ["A", "B"]
    assert len(data) == 2  # the February row has a missing B value


def test_run_fred_scenario_logs_all_tests(caplog):
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(size=300))
    frame = pd.DataFrame(
        {"Y": 2 * walk + rng.normal(size=300), "X": walk, "Z": rng.normal(size=300)},
        index=pd.date_range("2000-01-01", periods=300, freq="D"),
    )
    scenario = FredScenario("demo", ("Y", "X"), "Z", "2000-01-01")
    caplog.set_level(logging.INFO)
    with patch.object(fred, "fetch_fred", return_value=frame):
        fred.run_fred_scenario(scenario)
    text = caplog.text
    assert "Scenario: demo" in text
    assert "ADF Test for Z:" in text
    assert "Y and X are cointegrated." in text
