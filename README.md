# Linear Regression for Time Series with Unit Root and Cointegration Testing

Companion code for the Medium article
[Linear Regression for Time Series with Unit Root and Cointegration Testing](https://medium.com/@kyle-t-jones/linear-regression-for-time-series-with-unit-root-and-cointegration-testing-f78584d54eaf)
(published 2026-05-20). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

A levels regression between two time series is only meaningful when both series are
stationary, or when both have unit roots and are cointegrated. The article checks this on
three simulated series:

- `y1`, `y2`: independent random walks (unit roots);
- `y3`: a noisy sine wave (stationary).

It runs the Augmented Dickey-Fuller (ADF) test on each series, then the Engle-Granger
two-step test on `y1 ~ y2`: OLS of `y1` on `y2`, ADF on the residuals, and
`statsmodels.tsa.stattools.coint`. The random walks are independent, so the residuals keep
a unit root and the pair is not cointegrated: regressing one on the other would be spurious.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m cointegration          # article example, writes output.log and figures/
uv run python -m cointegration --fred   # also the FRED examples (downloads data)
uv run pytest -q
```

Options (defaults are the article's values): `--seed`, `--n-obs`, `--significance`,
`--figures-dir`, `--no-figures`, `--fred`, `--fred-end`, `--output-log`. Settings live in
`src/cointegration/config.py`.

## Results

`uv run python -m cointegration` prints:

```
ADF Test for y1:          Test Statistic: -2.3073   P-Value: 0.1696   unit root
ADF Test for y2:          Test Statistic: -1.8198   P-Value: 0.3707   unit root
ADF Test for y3:          Test Statistic: -4.4490   P-Value: 0.0002   stationary
Residuals of y1 ~ y2:     Test Statistic: -2.1540   P-Value: 0.2233   unit root
Engle-Granger (y1, y2):   Test Statistic: -2.1745   P-Value: 0.4376   not cointegrated
```

The full lines, in the article's wording, are in [`output.log`](output.log). They equal the
output of the article's code fences (checked by `tests/test_article_parity.py`).

Figures: [`figures/simulated_series.png`](figures/simulated_series.png) and
[`figures/simulated_residuals.png`](figures/simulated_residuals.png).

## Article section to code

| Article section | Code |
|---|---|
| Practical Example: simulate the series | `simulation.simulate_series`, `plotting.plot_series` |
| Testing for Unit Roots (ADF) | `analysis.check_unit_root`, `analysis.log_unit_root` |
| Cointegration (Engle-Granger) | `analysis.check_cointegration`, `analysis.log_cointegration` |
| Visualize the residuals | `plotting.plot_residuals` |
| Applications (macro and market series) | `fred.run_fred_scenario`, `config.FRED_SCENARIOS` |
| All sections | `cli.run_simulation_example`, `config.AnalysisConfig` |

## Data

The article's example uses seeded simulated data (seed 42, 200 steps); nothing is
downloaded. The optional `--fred` examples read public series from the
[FRED](https://fred.stlouisfed.org) graph CSV endpoint (Treasury yields, NASDAQ, CPI,
industrial production, unemployment, VIX). Their results change as FRED adds observations,
so they are not part of `output.log`; pass `--fred-end YYYY-MM-DD` to fix the sample end.

## Layout

```
article.md            the post as published
src/cointegration/    config.py, simulation.py, analysis.py, fred.py, plotting.py, cli.py
tests/                analysis, simulation, FRED parsing (mocked), CLI, article parity
figures/              figures written by the CLI
output.log            results written by the CLI
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
