"""Tests for evidence-based report generation."""

import json

import pytest

from src.eval.report import generate_report


def test_report_uses_supplied_metrics(tmp_path):
    source = tmp_path / "metrics.json"
    output = tmp_path / "report.html"
    source.write_text(json.dumps({"backtest_f1": 0.75, "backtest_inzone": 0.5}))
    generate_report(source, output)
    content = output.read_text()
    assert "0.750000" in content
    assert "0.500000" in content
    assert "metrics.json" in content


def test_report_rejects_missing_or_invalid_metrics(tmp_path):
    source = tmp_path / "metrics.json"
    source.write_text("{}")
    with pytest.raises(TypeError, match="numeric"):
        generate_report(source, tmp_path / "report.html")
    source.write_text(json.dumps({"backtest_f1": 2, "backtest_inzone": 0.5}))
    with pytest.raises(ValueError, match="between 0 and 1"):
        generate_report(source, tmp_path / "report.html")
