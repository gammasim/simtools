"""Tests for checking obdeect reference defaults against sim_telarray source."""

import os
import subprocess
from pathlib import Path

import pytest

from simtools.camera.backends.obdeect import reference_defaults_check as checker
from simtools.camera.backends.obdeect.reference_defaults import (
    SIM_DEFAULT_REVISION,
    SIM_TELARRAY_DEFAULTS,
)
from simtools.camera.backends.obdeect.reference_defaults_check import (
    _CONFIG_NAMES,
    _compare_defaults,
    _default_value,
    check_reference_defaults,
)


def _header_for_defaults():
    """Build config items from the recorded defaults for comparison tests."""
    entries = []
    for parameter, config_name in _CONFIG_NAMES.items():
        value = SIM_TELARRAY_DEFAULTS[parameter][0]
        if isinstance(value, list):
            value = ",".join(str(item) for item in value)
        entries.append(f'{{ "{config_name}", "Double", 1, &value, NULL, "{value}" }},')
    return "\n".join(entries)


def _create_source_checkout(source_path):
    """Create a local source checkout with the recorded default values."""
    source_path = Path(source_path)
    header_path = source_path / "hess" / "cta_defaults.h"
    header_path.parent.mkdir(parents=True)
    header_path.write_text(_header_for_defaults(), encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(source_path)], check=True)
    subprocess.run(["git", "-C", str(source_path), "add", "hess/cta_defaults.h"], check=True)
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Unit Test",
        "GIT_AUTHOR_EMAIL": "unit-test@example.invalid",
        "GIT_COMMITTER_NAME": "Unit Test",
        "GIT_COMMITTER_EMAIL": "unit-test@example.invalid",
    }
    subprocess.run(
        ["git", "-C", str(source_path), "commit", "--quiet", "-m", "reference"],
        check=True,
        env=git_env,
    )
    revision = subprocess.run(
        ["git", "-C", str(source_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return source_path, header_path, revision


def test_default_value_reads_scalar_and_vector_entries():
    header = """
    { "MIN_PHOTOELECTRONS", "Int", 1, &setup.min_photoelectrons, NULL, "-1" },
    { "PM_TRANSIT_TIME", "Double", 4, setup.pm_transit_time, NULL,
      "20.,9.7,300.,1100." },
    """

    assert _default_value(header, "MIN_PHOTOELECTRONS", -1) == -1
    assert _default_value(header, "PM_TRANSIT_TIME", [20.0, 9.7, 300.0, 1100.0]) == [
        20.0,
        9.7,
        300.0,
        1100.0,
    ]


def test_default_value_reports_missing_config_item():
    with pytest.raises(ValueError, match="Configuration item MISSING is missing"):
        _default_value("", "MISSING", 1.0)


def test_default_value_rejects_nonliteral_default():
    header = '{ "ADJUST_GAIN", "Double", 1, &setup.adjust_gain, NULL, default_gain\n},'

    with pytest.raises(ValueError, match="Default for ADJUST_GAIN is not a literal string"):
        _default_value(header, "ADJUST_GAIN", 1.0)


def test_compare_defaults_accepts_matching_values_and_revision():
    assert _compare_defaults(_header_for_defaults(), SIM_DEFAULT_REVISION) == []


def test_compare_defaults_reports_revision_and_value_differences():
    header = _header_for_defaults().replace('"1.0"', '"2.0"', 1)

    errors = _compare_defaults(header, "other-revision")

    assert len(errors) == 2
    assert "checkout revision other-revision differs" in errors[0]
    assert "ADJUST_GAIN: source default 2.0, recorded 1.0" in errors[1]


def test_compare_defaults_reports_missing_and_malformed_items():
    errors = _compare_defaults('{ "ADJUST_GAIN", "Double", 1, &value, NULL, "bad" },', "")

    assert any("CAMERA_DEGRADED_EFFICIENCY is missing" in error for error in errors)
    assert any("could not convert string to float" in error for error in errors)


def test_check_reference_defaults_requires_header(tmp_test_directory):
    with pytest.raises(ValueError, match="sim_telarray header not found"):
        check_reference_defaults(tmp_test_directory)


def test_check_reference_defaults_requires_git_checkout(tmp_test_directory):
    header_path = Path(tmp_test_directory) / "hess" / "cta_defaults.h"
    header_path.parent.mkdir(parents=True)
    header_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot read sim_telarray git revision"):
        check_reference_defaults(tmp_test_directory)


def test_check_reference_defaults_accepts_matching_source(tmp_test_directory, monkeypatch):
    source_path, _, revision = _create_source_checkout(Path(tmp_test_directory) / "sim_telarray")
    monkeypatch.setattr(checker, "SIM_DEFAULT_REVISION", revision)

    assert check_reference_defaults(source_path) == revision


def test_main_reports_matching_source_revision(tmp_test_directory, monkeypatch, capsys):
    source_path, _, revision = _create_source_checkout(Path(tmp_test_directory) / "sim_telarray")
    monkeypatch.setattr(checker, "SIM_DEFAULT_REVISION", revision)
    monkeypatch.setattr("sys.argv", ["reference_defaults_check", "--source-path", str(source_path)])

    with pytest.raises(SystemExit, match="0"):
        checker.main()

    assert f"sim_telarray reference defaults match {revision}" in capsys.readouterr().err


def test_main_reports_default_mismatch(tmp_test_directory, monkeypatch):
    source_path, header_path, revision = _create_source_checkout(
        Path(tmp_test_directory) / "sim_telarray"
    )
    monkeypatch.setattr(checker, "SIM_DEFAULT_REVISION", revision)
    header_path.write_text('{ "ADJUST_GAIN", "Double", 1, &value, NULL, "3.0" },', encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["reference_defaults_check", "--source-path", str(source_path)])

    with pytest.raises(SystemExit, match="2"):
        checker.main()
