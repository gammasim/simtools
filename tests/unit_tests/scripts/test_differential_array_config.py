"""Check reporting of pull-request model validation."""

import pytest
from integration_tests.differential_array_config import _cases, _report_validation


def test_validation_success(tmp_test_directory):
    report = tmp_test_directory / "array_report.md"
    _report_validation(report, _cases(["8.0.0"]), [None, None])
    assert report.read_text(encoding="utf-8").count("Passed") == 2


def test_validation_failure_keeps_comparison_and_other_site(tmp_test_directory):
    report = tmp_test_directory / "array_report.md"
    report.write_text("Comparison failed\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="model generation failed"):
        _report_validation(report, _cases(["8.0.0"]), ["Missing telescope", None])
    text = report.read_text(encoding="utf-8")
    assert text.startswith("Comparison failed")
    assert "8.0.0 North: Failed: Missing telescope" in text
    assert "8.0.0 South: Passed" in text
