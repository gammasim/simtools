"""Tests for the differential array configuration helpers."""

from pathlib import Path

import pytest
from integration_tests import array_config_comparison, differential_array_config


def _write_case(root, *, array="# include <CTAO-LSTN-01.cfg>", telescope="telescope"):
    """Write a minimal single-case output tree."""
    output = root / "model" / "5.0.0"
    output.mkdir(parents=True)
    (output / "CTAO-North-alpha.cfg").write_text(
        f"% ARRAY CONFIGURATION FILE\n{array}\n", encoding="utf-8"
    )
    (output / "CTAO-LSTN-01.cfg").write_text(
        f"% TELESCOPE CONFIGURATION FILE\n{telescope}\n", encoding="utf-8"
    )
    (output / "InvalidTelescope.cfg").write_text(
        "% TELESCOPE CONFIGURATION FILE\n", encoding="utf-8"
    )


def test_compare_configs_returns_empty_list_for_identical_files(tmp_test_directory):
    root = Path(tmp_test_directory)
    base = root / "base"
    head = root / "head"
    _write_case(base)
    _write_case(head)

    assert array_config_comparison.compare_configs(base, head) == []


def test_compare_configs_reports_changed_configuration(tmp_test_directory):
    root = Path(tmp_test_directory)
    base = root / "base"
    head = root / "head"
    _write_case(base)
    _write_case(head, telescope="changed parameter")

    report = array_config_comparison.compare_configs(base, head)

    assert report
    assert any("CTAO-LSTN-01.cfg" in line for line in report)
    assert any("telescope" in line for line in report)
    assert any("changed parameter" in line for line in report)


@pytest.mark.parametrize("change", ["added", "removed"])
def test_compare_configs_reports_added_or_removed_files(tmp_test_directory, change):
    root = Path(tmp_test_directory)
    base = root / "base"
    head = root / "head"
    _write_case(base)
    _write_case(head)
    relative = Path("model/5.0.0/CTAO-MSTN-01.cfg")
    if change == "added":
        (head / relative).write_text("% TELESCOPE CONFIGURATION FILE\n", encoding="utf-8")
    else:
        (base / relative).write_text("% TELESCOPE CONFIGURATION FILE\n", encoding="utf-8")

    report = array_config_comparison.compare_configs(base, head)

    assert any(relative.name in line for line in report)
    assert any(line.startswith("+% TELESCOPE") for line in report) is (change == "added")
    assert any(line.startswith("-% TELESCOPE") for line in report) is (change == "removed")


@pytest.mark.parametrize("missing_side", ["base", "head"])
@pytest.mark.parametrize("missing_kind", ["array", "telescope"])
def test_compare_configs_raises_when_required_configuration_is_missing(
    tmp_test_directory, missing_side, missing_kind
):
    root = Path(tmp_test_directory)
    roots = {"base": root / "base", "head": root / "head"}
    for root in roots.values():
        _write_case(root)
    output = roots[missing_side] / "model" / "5.0.0"
    filename = "CTAO-North-alpha.cfg" if missing_kind == "array" else "CTAO-LSTN-01.cfg"
    (output / filename).unlink()

    with pytest.raises(ValueError, match=missing_kind):
        array_config_comparison.compare_configs(roots["base"], roots["head"])


def test_compare_configs_raises_when_array_includes_missing_telescope(tmp_test_directory):
    root = Path(tmp_test_directory)
    base = root / "base"
    head = root / "head"
    _write_case(base, array="#include <CTAO-LSTN-02.cfg>")
    _write_case(head, array="#include <CTAO-LSTN-02.cfg>")

    with pytest.raises(ValueError, match=r"CTAO-LSTN-02\.cfg"):
        array_config_comparison.compare_configs(base, head)


def test_cases_select_both_sites_and_version_appropriate_alpha_layouts():
    assert differential_array_config._cases(["6.0.2", "7.0.0", "9.1.3"]) == [
        ("6.0.2", "North", "alpha"),
        ("6.0.2", "South", "alpha"),
        ("7.0.0", "North", "CTAO-North-Alpha"),
        ("7.0.0", "South", "CTAO-South-Alpha"),
        ("9.1.3", "North", "CTAO-North-Alpha"),
        ("9.1.3", "South", "CTAO-South-Alpha"),
    ]


def test_cases_rejects_empty_version_discovery():
    with pytest.raises(ValueError, match="No production versions found"):
        differential_array_config._cases([])


def test_compare_configs_detects_line_ending_changes(tmp_test_directory):
    base = Path(tmp_test_directory) / "base"
    head = Path(tmp_test_directory) / "head"
    _write_case(base)
    _write_case(head)
    path = head / "model/5.0.0/CTAO-LSTN-01.cfg"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))

    assert "line endings differ" in "\n".join(array_config_comparison.compare_configs(base, head))


def test_compare_configs_limits_large_diffs(tmp_test_directory):
    base = Path(tmp_test_directory) / "base"
    head = Path(tmp_test_directory) / "head"
    _write_case(base)
    _write_case(head, telescope="new parameter\n" * 100)

    report = array_config_comparison.compare_configs(base, head)
    assert any("diff truncated" in line for line in report)
    assert report.count("+new parameter") < 100


def test_compare_configs_rejects_multiple_arrays(tmp_test_directory):
    root = Path(tmp_test_directory)
    _write_case(root / "base")
    _write_case(root / "head")
    (root / "head" / "second.cfg").write_text("% ARRAY CONFIGURATION FILE\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Expected one array configuration .*found 2"):
        array_config_comparison.compare_configs(root / "base", root / "head")
