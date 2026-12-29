"""Tests for the science review application."""

import sys

import pytest

from simtools.applications import review_science_tests


def test_parser_requires_both_paths(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["review_science_tests.py", "--release_dir", "release"])
    with pytest.raises(SystemExit, match="2"):
        review_science_tests.APPLICATION._parse()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--output_dir", "review"])
    args = review_science_tests.APPLICATION._parse()
    assert args["release_dir"] == "release"
    assert args["output_dir"] == "review"


def test_missing_release_reports_error(monkeypatch, tmp_test_directory):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_science_tests.py",
            "--release_dir",
            str(tmp_test_directory),
            "--output_dir",
            "review",
            "--disable_log_file",
        ],
    )
    with pytest.raises(SystemExit, match="science-test-template"):
        review_science_tests.main()
