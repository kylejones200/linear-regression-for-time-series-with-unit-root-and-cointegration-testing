# Linear Regression for Time Series with Unit Root and Cointegration Testing

Published: draft  
Medium: [Linear Regression for Time Series with Unit Root and Cointegration Testing](https://medium.com/@kyle-t-jones/linear-regression-for-time-series-with-unit-root-and-cointegration-testing-f78584d54eaf)

Unit-root (ADF) and Engle–Granger cointegration tests on [FRED](https://fred.stlouisfed.org) data, packaged for reuse in scripts and notebooks.

## Quick start

```bash
uv sync
uv run cointegration
```

Plots and exports go under `output/` (gitignored contents; directories are tracked).

```bash
# Save residual plots to output/plots/
uv run cointegration --save-plots

# Interactive plots
uv run cointegration --plot

# Simulated random-walk demo (article toy example)
uv run cointegration --simulate --save-plots

# End sample at a fixed date
uv run cointegration --end 2020-12-31
```

Equivalent: `uv run python -m cointegration`

## Project layout

```
.
├── src/cointegration/          # installable package
│   ├── cli.py                  # CLI entry point
│   ├── config.py               # paths (output/, data/)
│   ├── data/fred.py            # FRED download
│   ├── analysis/tests.py       # ADF & cointegration
│   └── scenarios/              # FRED + simulation workflows
├── notebooks/                  # exploratory work (e.g. gold/oil)
├── scripts/simulate.py         # shortcut: --simulate
├── tests/                      # pytest
├── output/                     # generated plots (gitignored)
├── data/                       # optional local cache (gitignored)
├── docs/article.md             # Medium export
├── pyproject.toml
└── uv.lock
```

## FRED scenarios

| # | Scenario | Series | Cointegration pair |
|---|----------|--------|-------------------|
| 1 | Monthly Treasuries | `TB3MS`, `GS10`, `UNRATE` | 3M vs 10Y |
| 2 | Daily Treasuries | `DGS3MO`, `DGS10`, `VIXCLS` | 3M vs 10Y |
| 3 | NASDAQ vs 10Y | `NASDAQCOM`, `DGS10`, `VIXCLS` | NASDAQ vs yield |
| 4 | CPI | `CPIAUCSL`, `CPILFESL`, `UNRATE` | Headline vs core |
| 5 | Spurious demo | `CPIAUCSL`, `INDPRO`, `UNRATE` | CPI vs IP |
| 6 | Stationary audit | `UNRATE`, `VIXCLS`, `DFF` | ADF only |

## Use in Python or notebooks

```python
from cointegration.data import fetch_fred
from cointegration.analysis import adf_test, cointegration_analysis

gold_oil = fetch_fred(["GOLDAMGBD228NLBM", "DCOILWTICO"], start="2000-01-01", end="2024-12-31")
adf_test(gold_oil.iloc[:, 0], "gold")
cointegration_analysis(gold_oil.iloc[:, 0], gold_oil.iloc[:, 1], "gold", "oil")
```

Run `uv sync` first so the package is installed in the project environment.

## Development

```bash
uv sync --all-groups
uv run pytest
```

## Troubleshooting

| Issue | What to do |
|-------|------------|
| `uv` not found | [Install uv](https://docs.astral.sh/uv/getting-started/installation/) |
| Dependency changes | `uv lock` then `uv sync` |
| `pandas_datareader` fails | CSV fallback runs automatically |
| Headless / SSH | Use `--save-plots` instead of `--plot` |

## Interpreting results

- **ADF p > 0.05** — non-stationary in levels (unit root not rejected).
- **ADF p ≤ 0.05** — stationary.
- **Engle–Granger p < 0.05** — cointegrated; levels regression may be valid if both series are I(1).
- **Engle–Granger p ≥ 0.05** — not cointegrated; avoid naive levels regression (see scenario 5).

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).
