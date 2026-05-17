# Linear Regression for Time Series with Unit Root and Cointegration Testing

Published: draft  
Medium: [Linear Regression for Time Series with Unit Root and Cointegration Testing](https://medium.com/@kyle-t-jones/linear-regression-for-time-series-with-unit-root-and-cointegration-testing-f78584d54eaf)

## Quick start (real FRED data)

This repo’s main entry point is **`main.py`** (same as `fred_cointegration_examples.py`). It downloads macro and market series from [FRED](https://fred.stlouisfed.org), runs Augmented Dickey–Fuller (ADF) unit-root tests, and Engle–Granger cointegration tests—the same workflow as the article, on live data.

### 1. Clone and enter the repo

```bash
cd linear-regression-for-time-series-with-unit-root-and-cointegration-testing
```

### 2. Install dependencies with [uv](https://docs.astral.sh/uv/)

```bash
uv sync
```

This creates `.venv` and installs pinned packages from `uv.lock` (declared in `pyproject.toml`).

No FRED API key is required. Data is loaded via `pandas-datareader` when that works on your Python version; otherwise the script falls back to FRED’s public graph CSV (same series, same source).

### 3. Run all scenarios

```bash
uv run python main.py
```

You’ll see log output for each scenario: ADF on each series, ADF on OLS residuals, then the Engle–Granger cointegration test.

Optional flags:

```bash
# End sample at a specific date (default: today)
uv run python main.py --end 2020-12-31

# Show a residual plot after each cointegration pair (blocks until you close each window)
uv run python main.py --plot
```

Requires network access on first run (downloads from FRED).

---

## What runs (six scenarios)

| # | Scenario | FRED series | Cointegration pair | Contrast (3rd series) |
|---|----------|-------------|--------------------|------------------------|
| 1 | Monthly Treasury yields | `TB3MS`, `GS10`, `UNRATE` | 3M vs 10Y bill | Unemployment |
| 2 | Daily Treasury yields | `DGS3MO`, `DGS10`, `VIXCLS` | 3M vs 10Y constant maturity | VIX |
| 3 | NASDAQ vs 10Y yield | `NASDAQCOM`, `DGS10`, `VIXCLS` | NASDAQ vs 10Y Treasury | VIX |
| 4 | Inflation | `CPIAUCSL`, `CPILFESL`, `UNRATE` | Headline vs core CPI | Unemployment |
| 5 | Spurious-regression demo | `CPIAUCSL`, `INDPRO`, `UNRATE` | CPI vs industrial production | Unemployment |
| 6 | Stationary audit | `UNRATE`, `VIXCLS`, `DFF` | — (ADF only on each) | — |

Sample windows are set in code: monthly series from **1990-01-01**, daily from **2000-01-01**, unless you pass `--end`.

---

## Project layout

| File | Purpose |
|------|---------|
| **`main.py`** | **Run this** — all FRED scenarios |
| `fred_cointegration_examples.py` | Same as `main.py` |
| `pyproject.toml` / `uv.lock` | Dependencies (use `uv sync`) |
| `fred_data.py` | FRED download (`pandas-datareader` + CSV fallback) |
| `time_series_tests.py` | ADF and Engle–Granger helpers |
| `draft_Linear-Regression-...py` | Simulated random-walk demo (optional) |
| `article.md` | Medium article export |

---

## Simulated data (optional)

The draft script uses synthetic random walks to mirror the article’s toy example:

```bash
python draft_Linear-Regression-for-Time-Series-with-Unit-Root-and-Cointegration-Testing-f78584d54eaf.py --simulate --plot
```

Running the draft file **without** `--simulate` runs FRED data (same as `main.py`).

---

## Troubleshooting

| Issue | What to do |
|-------|------------|
| `uv` not found | Install from [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/) |
| Lock out of date after editing `pyproject.toml` | Run `uv lock` then `uv sync` |
| `pandas_datareader` import errors (e.g. Python 3.14) | Normal — CSV fallback is used automatically |
| Empty or failed download | Check internet; retry; narrow `--end` if a series has gaps |
| Plots don’t appear in SSH/headless | Omit `--plot`; rely on log output |

---

## Interpreting output (short)

- **ADF p-value > 0.05** — fail to reject unit root → treat as non-stationary in levels.
- **ADF p-value ≤ 0.05** — stationary (for that test specification).
- **Engle–Granger p-value < 0.05** — cointegrated → linear regression in levels can be meaningful if both series are I(1).
- **Engle–Granger p-value ≥ 0.05** — not cointegrated → regression in levels is risky (see scenario 5).

Results depend on the sample period; try `--end 2019-12-31` vs full sample to see sensitivity.
