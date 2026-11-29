"""Parity: the article's published code fences and the package give the same numbers."""

import contextlib
import io
import re
import warnings
from pathlib import Path

import matplotlib
import pytest

from cointegration.cli import run_simulation_example
from cointegration.config import AnalysisConfig

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"
# Medium tagged the fences with guessed languages (kotlin, python, scss); run them all.
FENCE = re.compile(r"```[a-z]*\n(.*?)```", re.S)


@pytest.fixture(scope="module")
def article_namespace() -> dict:
    """Execute every fence of article.md in one namespace, as a reader would."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()) as out, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # plt.show() on the Agg backend
        for block in FENCE.findall(ARTICLE.read_text(encoding="utf-8")):
            exec(block, namespace)  # noqa: S102 - trusted, repo-local article code
    plt.close("all")
    namespace["stdout"] = out.getvalue()
    return namespace


@pytest.fixture(scope="module")
def package_numbers() -> dict[str, float]:
    return run_simulation_example(AnalysisConfig())


def test_article_has_four_code_fences():
    assert len(FENCE.findall(ARTICLE.read_text(encoding="utf-8"))) == 4


def test_cointegration_parity(article_namespace, package_numbers):
    assert package_numbers["coint_stat"] == pytest.approx(article_namespace["coint_stat"])
    assert package_numbers["coint_p"] == pytest.approx(article_namespace["p_value"])


def test_adf_lines_parity(article_namespace, package_numbers):
    stdout = article_namespace["stdout"]
    for name in ("y1", "y2", "y3"):
        block = stdout.split(f"ADF Test for {name}:\n", 1)[1]
        assert f"Test Statistic: {package_numbers[f'{name}_adf_stat']:.4f}" in block
        assert f"P-Value: {package_numbers[f'{name}_adf_p']:.4f}" in block
    assert f"Test Statistic: {package_numbers['residual_adf_stat']:.4f}" in stdout
