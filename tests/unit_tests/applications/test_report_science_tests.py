"""Tests for the science-test report application."""

import sys

import pytest

from simtools.applications import report_science_tests


def test_parser_requires_release_and_defaults_output(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["report_science_tests.py", "--release_dir", "release"])
    args = report_science_tests.APPLICATION._parse()
    assert args["release_dir"] == "release"
    assert args["output_dir"] is None


def test_missing_release_reports_error(monkeypatch, tmp_test_directory):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "report_science_tests.py",
            "--release_dir",
            str(tmp_test_directory),
            "--disable_log_file",
        ],
    )
    with pytest.raises(SystemExit, match="science-test-template"):
        report_science_tests.main()
