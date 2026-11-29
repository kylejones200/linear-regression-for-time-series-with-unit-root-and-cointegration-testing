"""Tests for the command line entry point."""

import logging

from cointegration.cli import build_config, main, parse_args


def test_cli_writes_reported_lines_and_figures(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    output_log = tmp_path / "logs" / "output.log"
    figures = tmp_path / "figures"
    main(["--output-log", str(output_log), "--figures-dir", str(figures)])
    text = output_log.read_text(encoding="utf-8")
    assert "ADF Test for y1:" in text
    assert "Engle-Granger Cointegration Test:" in text
    assert "y1 and y2 are not cointegrated." in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
    assert (figures / "simulated_series.png").stat().st_size > 0
    assert (figures / "simulated_residuals.png").stat().st_size > 0


def test_cli_output_is_reproducible(tmp_path):
    first, second = tmp_path / "a.log", tmp_path / "b.log"
    main(["--no-figures", "--output-log", str(first)])
    main(["--no-figures", "--output-log", str(second)])
    assert first.read_bytes() == second.read_bytes()


def test_cli_overrides_reach_config():
    cfg = build_config(
        parse_args(["--seed", "7", "--n-obs", "50", "--significance", "0.1", "--fred-end", "2020"])
    )
    assert cfg.simulation.seed == 7
    assert cfg.simulation.n_obs == 50
    assert cfg.decision.significance == 0.1
    assert cfg.fred_end == "2020"
