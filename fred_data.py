"""Download FRED series via pandas-datareader, with per-series CSV fallback."""

from __future__ import annotations

from urllib.parse import urlencode

import pandas as pd

FRED_GRAPH_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _fetch_one_csv(series_id: str) -> pd.Series:
    query = urlencode({"id": series_id})
    url = f"{FRED_GRAPH_CSV}?{query}"
    df = pd.read_csv(url)
    date_col = "observation_date" if "observation_date" in df.columns else "DATE"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    col = series_id if series_id in df.columns else df.columns[0]
    series = df[col].replace(".", pd.NA)
    return pd.to_numeric(series, errors="coerce")


def _fetch_fred_csv(
    series_ids: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Public FRED graph CSV (no API key). One request per series for reliable parsing."""
    frames = [_fetch_one_csv(sid).rename(sid) for sid in series_ids]
    df = pd.concat(frames, axis=1, join="inner")
    return df.loc[start:end].dropna(how="any")


def fetch_fred(
    series_ids: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Load FRED series. Uses pandas-datareader when available; otherwise FRED graph CSV."""
    try:
        import pandas_datareader.data as web

        df = web.get_data_fred(series_ids, start=start, end=end)
        df = df.dropna(how="any")
        if not df.empty:
            return df
    except Exception:
        pass  # e.g. Python 3.12+ / broken pandas-datareader → CSV fallback

    df = _fetch_fred_csv(series_ids, start, end)
    if df.empty:
        raise ValueError(f"No overlapping data for {series_ids} from {start} to {end}")
    return df
