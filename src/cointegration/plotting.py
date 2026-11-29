"""Article figures in the shared companion-repo style."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
SERIES_FIGSIZE_INCHES = (10.0, 8.0)  # article: three stacked panels
RESIDUALS_FIGSIZE_INCHES = (10.0, 6.0)  # article: single residual panel
REFERENCE_GRAY = "0.6"  # zero line, behind the data


def use_article_style() -> None:
    """Apply the shared plot style; call once before drawing."""
    plt.style.use(STYLE_PATH)


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Write a figure (creating its folder) and close it.

    Args:
        fig: Figure to write.
        path: Image path.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed metadata keeps the PNG bytes identical across runs and matplotlib versions.
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path


def plot_series(data: pd.DataFrame, path: Path) -> Path:
    """Plot each simulated series in its own panel (article figure 1).

    Args:
        data: Output of :func:`cointegration.simulation.simulate_series`.
        path: Image path.

    Returns:
        The path written.
    """
    fig, axes = plt.subplots(len(data.columns), 1, figsize=SERIES_FIGSIZE_INCHES, sharex=True)
    for ax, column in zip(axes, data.columns, strict=True):
        ax.plot(data.index, data[column], color="black")
        ax.set_ylabel(column)
    axes[0].set_title("Simulated Time Series")
    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    return save_figure(fig, path)


def plot_residuals(residuals: pd.Series, title: str, path: Path) -> Path:
    """Plot regression residuals around zero (article figure 2).

    Args:
        residuals: Residuals of the levels regression.
        title: Figure title.
        path: Image path.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=RESIDUALS_FIGSIZE_INCHES)
    ax.plot(residuals.index, residuals.to_numpy(), color="black", label="Residuals")
    ax.axhline(0, linestyle="--", color=REFERENCE_GRAY, label="Zero Line")
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Residual Value")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)
