# Notebooks

Run notebooks with the project environment:

```bash
uv sync
uv run jupyter lab
```

Import the package (after `uv sync`):

```python
from cointegration.data import fetch_fred
from cointegration.analysis import adf_test, analyze_series_triplet
```

`gold_oil_cointegration.ipynb` — gold vs oil cointegration exploration.
