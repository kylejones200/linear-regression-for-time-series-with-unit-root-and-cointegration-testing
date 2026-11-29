"""Run settings, paths and fixed names for the unit-root and cointegration examples.

Every default is the value used in the article's code, so ``python -m cointegration``
reproduces the article. Simulated series are unitless; FRED series keep their source units
(percent for yields and rates, index points for CPI, NASDAQ and industrial production).
"""

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/cointegration/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
FIGURES_DIR = REPO_ROOT / "figures"  # figures written by the CLI
SERIES_FIGURE = "simulated_series.png"  # article figure 1: the three simulated series
RESIDUALS_FIGURE = "simulated_residuals.png"  # article figure 2: residuals of y1 ~ y2

# Column names of the simulated frame, as in the article.
Y1_COL = "y1"
Y2_COL = "y2"
Y3_COL = "y3"

FRED_GRAPH_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"  # public CSV endpoint
FRED_DATE_COLUMNS = ("observation_date", "DATE")  # date header, current and older CSV layout
FRED_MISSING = "."  # FRED's marker for a missing observation


@dataclass(frozen=True)
class DecisionConfig:
    """Decision rule shared by the ADF and Engle-Granger tests.

    Attributes:
        significance: Significance level (probability). ADF p-values above it mean a unit
            root; Engle-Granger p-values below it mean cointegration.
    """

    significance: float = 0.05


@dataclass(frozen=True)
class SimulationConfig:
    """Settings for the article's simulated series.

    ``y1`` and ``y2`` are independent random walks (unit roots, not cointegrated); ``y3`` is a
    noisy sine wave (stationary). Draws come from the legacy NumPy global stream the article
    seeds with ``np.random.seed``.

    Attributes:
        seed: Seed for ``numpy.random.RandomState``.
        n_obs: Number of time steps.
        y2_step_scale: Multiplier on the cumulative sum of ``y2``'s standard normal steps.
        y2_offset: Constant level added to ``y2``.
        y3_period_steps: Divisor of the time index inside ``sin`` (period is 2*pi times this).
        y3_noise_sd: Standard deviation of the normal noise added to ``y3``.
    """

    seed: int = 42
    n_obs: int = 200
    y2_step_scale: float = 0.5
    y2_offset: float = 10.0
    y3_period_steps: float = 10.0
    y3_noise_sd: float = 0.5


@dataclass(frozen=True)
class FredScenario:
    """One FRED example: ADF on three series, Engle-Granger on a pair.

    Attributes:
        title: Heading written to the log.
        pair: Two FRED series ids tested for cointegration (first regressed on second).
        contrast: Series id tested with ADF only, as a comparison.
        start: First date of the sample, ``YYYY-MM-DD``.
    """

    title: str
    pair: tuple[str, str]
    contrast: str
    start: str


MONTHLY_START = "1990-01-01"  # first month of the monthly FRED samples
DAILY_START = "2000-01-01"  # first day of the daily FRED samples

FRED_SCENARIOS = (
    FredScenario(
        "Monthly Treasury yields (3M vs 10Y), unemployment contrast",
        ("TB3MS", "GS10"),
        "UNRATE",
        MONTHLY_START,
    ),
    FredScenario(
        "Daily Treasury yields (3M vs 10Y), VIX contrast",
        ("DGS3MO", "DGS10"),
        "VIXCLS",
        DAILY_START,
    ),
    FredScenario(
        "NASDAQ composite vs 10Y Treasury yield, VIX contrast",
        ("NASDAQCOM", "DGS10"),
        "VIXCLS",
        DAILY_START,
    ),
    FredScenario(
        "Headline vs core CPI, unemployment contrast",
        ("CPIAUCSL", "CPILFESL"),
        "UNRATE",
        MONTHLY_START,
    ),
    FredScenario(
        "CPI vs industrial production (spurious-regression check)",
        ("CPIAUCSL", "INDPRO"),
        "UNRATE",
        MONTHLY_START,
    ),
)


@dataclass(frozen=True)
class AnalysisConfig:
    """All settings for one run.

    Attributes:
        decision: Significance level for the decisions.
        simulation: Simulated-series settings.
        fred_scenarios: FRED examples run with ``--fred``.
        fred_end: Last date of the FRED samples, ``YYYY-MM-DD``; None means latest available.
    """

    decision: DecisionConfig = field(default_factory=DecisionConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    fred_scenarios: tuple[FredScenario, ...] = FRED_SCENARIOS
    fred_end: str | None = None
