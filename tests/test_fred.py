from unittest.mock import patch

import pandas as pd

from cointegration.data.fred import _fetch_fred_csv


def test_fetch_fred_csv_parses_and_aligns():
    sample = pd.DataFrame(
        {
            "observation_date": ["2020-01-01", "2020-02-01"],
            "TB3MS": [1.5, 1.6],
        }
    )
    sample2 = pd.DataFrame(
        {
            "observation_date": ["2020-01-01", "2020-02-01"],
            "GS10": [2.0, 2.1],
        }
    )

    def fake_read_csv(url):
        if "TB3MS" in url:
            return sample
        return sample2

    with patch("cointegration.data.fred.pd.read_csv", side_effect=fake_read_csv):
        df = _fetch_fred_csv(["TB3MS", "GS10"], "2020-01-01", "2020-12-31")

    assert list(df.columns) == ["TB3MS", "GS10"]
    assert len(df) == 2
