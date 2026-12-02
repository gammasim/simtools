"""Tests for reference-file comparison validators."""

import json
from pathlib import Path

import pytest
from astropy import units as u
from astropy.table import Table

from simtools.testing.output_validation import reference


def _write_table(path, metadata=None):
    """Write a small ECSV table for reference comparisons."""
    output = Table({"id": [1, 2], "value": [1.0, 2.0], "label": ["a", "b"]})
    output["value"].unit = u.m
    output.meta = metadata or {"summary": {"rows": 2, "total": 3.0}}
    output.write(path, format="ascii.ecsv", overwrite=True)


def test_compare_files_rejects_different_suffixes(tmp_test_directory):
    """Reject reference files with different suffixes."""
    first = Path(tmp_test_directory) / "first.json"
    second = Path(tmp_test_directory) / "second.yaml"
    first.write_text(json.dumps({"value": [1.0]}), encoding="utf-8")
    second.write_text("value: [1.0]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="suffixes do not match"):
        reference.compare_files(first, second)


def test_reference_comparison_all_column_types_and_metadata(tmp_test_directory):
    """Compare ECSV columns, values, and metadata."""
    first = Path(tmp_test_directory) / "first.ecsv"
    second = Path(tmp_test_directory) / "second.ecsv"
    _write_table(first)
    _write_table(second)
    assert reference.compare_files(first, second, metadata=True)
    changed = Table.read(second, format="ascii.ecsv")
    changed["label"][1] = "x"
    changed.write(second, format="ascii.ecsv", overwrite=True)
    assert not reference.compare_files(first, second)


def test_reference_comparison_rejects_different_column_dtypes(tmp_test_directory):
    """Reject ECSV columns with different data types."""
    first = Path(tmp_test_directory) / "first.ecsv"
    second = Path(tmp_test_directory) / "second.ecsv"
    Table({"id": [1, 2]}).write(first, format="ascii.ecsv")
    Table({"id": [1.0, 2.0]}).write(second, format="ascii.ecsv")

    assert not reference.compare_files(first, second)


def test_reference_comparison_typed_filters_and_key_order(tmp_test_directory):
    """Apply typed filters and deterministic key ordering before comparison."""
    first = Path(tmp_test_directory) / "first.ecsv"
    second = Path(tmp_test_directory) / "second.ecsv"
    Table({"id": [2, 1, 3], "group": ["keep", "keep", "drop"], "value": [2.0, 1.0, 9.0]}).write(
        first, format="ascii.ecsv"
    )
    Table({"id": [1, 2, 4], "group": ["keep", "keep", "drop"], "value": [1.0, 2.0, 8.0]}).write(
        second, format="ascii.ecsv"
    )

    assert reference.compare_files(
        first,
        second,
        filters=[{"column": "group", "operator": "equal", "value": "keep"}],
        key_columns=["id"],
    )


def test_reference_comparison_rejects_duplicate_keys(tmp_test_directory):
    """Reject non-unique reference key columns."""
    first = Path(tmp_test_directory) / "first.ecsv"
    second = Path(tmp_test_directory) / "second.ecsv"
    Table({"id": [1, 1]}).write(first, format="ascii.ecsv")
    Table({"id": [1, 1]}).write(second, format="ascii.ecsv")

    with pytest.raises(ValueError, match="not unique"):
        reference.compare_files(first, second, key_columns=["id"])


def test_json_reference_comparison_ignores_schema_version(tmp_test_directory):
    """Ignore schema-version changes when comparing JSON references."""
    first = Path(tmp_test_directory) / "first.json"
    second = Path(tmp_test_directory) / "second.json"
    first.write_text(json.dumps({"schema_version": "1", "value": [1.0]}), encoding="utf-8")
    second.write_text(json.dumps({"schema_version": "2", "value": [1.0]}), encoding="utf-8")
    assert reference.compare_json_or_yaml_files(first, second)


def test_json_reference_comparison_accepts_generated_uuid(tmp_test_directory):
    """Accept a valid generated identifier when the reference has none."""
    first = Path(tmp_test_directory) / "reference.json"
    second = Path(tmp_test_directory) / "output.json"
    first.write_text(json.dumps({"unique_id": None, "value": [221.68]}), encoding="utf-8")
    second.write_text(
        json.dumps({"unique_id": "01a22cfc-f3a7-7300-801d-d25dba47b1e9", "value": [221.682]}),
        encoding="utf-8",
    )
    assert reference.compare_json_or_yaml_files(first, second, tolerance=0.01)
    second.write_text(json.dumps({"unique_id": "invalid", "value": [221.682]}), encoding="utf-8")
    assert not reference.compare_json_or_yaml_files(first, second, tolerance=0.01)
    second.write_text(
        json.dumps({"unique_id": "01a22cfc-f3a7-7300-801d-d25dba47b1e9", "value": [250]}),
        encoding="utf-8",
    )
    assert not reference.compare_json_or_yaml_files(first, second, tolerance=0.01)


def test_json_difference_report_identifies_generated_values(tmp_test_directory):
    """Report generated and reference lines in a unified diff."""
    reference_file = Path(tmp_test_directory) / "reference.json"
    output_file = Path(tmp_test_directory) / "output.json"
    reference_file.write_text(json.dumps({"value": 1.0}, indent=2) + "\n", encoding="utf-8")
    output_file.write_text(json.dumps({"value": 2.0}, indent=2) + "\n", encoding="utf-8")

    report = reference.difference_report(reference_file, output_file)

    assert "--- reference:" in report
    assert "+++ generated:" in report
    assert '-  "value": 1.0' in report
    assert '+  "value": 2.0' in report


def test_ecsv_difference_report_is_compact_and_includes_paths(tmp_test_directory):
    """Summarize ECSV differences without dumping the complete table."""
    reference_file = Path(tmp_test_directory) / "reference.ecsv"
    output_file = Path(tmp_test_directory) / "output.ecsv"
    Table({"amplitude": [0.0, 0.02, 0.04], "response": [1.0, 0.8, 0.6]}).write(
        reference_file, format="ascii.ecsv"
    )
    Table({"amplitude": [0.0, 0.02, 0.04], "response": [1.0, 0.9, 0.6]}).write(
        output_file, format="ascii.ecsv"
    )

    report = reference.difference_report(
        reference_file,
        output_file,
        columns=["amplitude", "response"],
        tolerance=1.0e-5,
    )

    assert f"reference: {reference_file}" in report
    assert f"generated: {output_file}" in report
    assert "response: 1 differing row(s)" in report
    assert "generated preview:" in report
    assert len(report.splitlines()) < 20


def test_ecsv_difference_report_identifies_column_list_differences(tmp_test_directory):
    """Report extra or reordered columns when comparing all ECSV columns."""
    reference_file = Path(tmp_test_directory) / "reference.ecsv"
    output_file = Path(tmp_test_directory) / "output.ecsv"
    Table({"id": [1], "value": [2.0]}).write(reference_file, format="ascii.ecsv")
    Table({"value": [2.0], "id": [1], "extra": [3]}).write(output_file, format="ascii.ecsv")

    report = reference.difference_report(reference_file, output_file)

    assert "columns differ:" in report
    assert "differences:" in report
    assert "none detected" not in report


def test_reference_resolve_path_handles_absolute_and_repository_relative_paths():
    """Resolve absolute paths unchanged and relative paths from the repository root."""
    absolute = Path.cwd() / "reference.json"

    assert reference.resolve_path(absolute) == absolute
    assert reference.resolve_path("tests/reference.json") == Path.cwd() / "tests/reference.json"


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        ("not_equal", [True, False, True]),
        ("less", [True, False, False]),
        ("less_equal", [True, True, False]),
        ("greater", [False, False, True]),
        ("greater_equal", [False, True, True]),
        ("in", [True, False, True]),
        ("not_in", [False, True, False]),
    ],
)
def test_reference_filter_operators(operator, expected):
    """Apply every supported typed reference-table filter operator."""
    source = Table({"value": [1, 2, 3]})
    value = [1, 3] if operator in ("in", "not_in") else 2

    assert (
        reference._filter_mask(
            source, {"column": "value", "operator": operator, "value": value}
        ).tolist()
        == expected
    )


def test_reference_filter_rejects_unknown_operator():
    """Reject an unsupported reference-table filter operator."""
    with pytest.raises(ValueError, match="Unknown reference filter operator"):
        reference._filter_mask(
            Table({"value": [1]}),
            {"column": "value", "operator": "unknown", "value": 1},
        )


def test_reference_value_comparison_handles_model_and_resource_values():
    """Compare nested model values and equivalent resource paths."""
    assert reference.compare_values({"value": "1.0"}, {"value": [1.0]}, 1.0e-5)
    assert reference.compare_values([1, 2], (1, 2), 1.0e-5)
    assert reference.compare_values(
        "tests/generated/model.json", "/work/tests/generated/model.json", 1.0e-5
    )
    assert reference.compare_values("plain", "plain", 1.0e-5)
    assert not reference.compare_values("plain", "other", 1.0e-5)
    assert reference._compare_model_values("not numeric", "different", 1.0e-5) is False


def test_reference_ecsv_comparison_rejects_columns_and_names_not_present(tmp_test_directory):
    """Reject ECSV files with different columns or missing selected columns."""
    first = Path(tmp_test_directory) / "first.ecsv"
    second = Path(tmp_test_directory) / "second.ecsv"
    Table({"id": [1]}).write(first, format="ascii.ecsv")
    Table({"other": [1]}).write(second, format="ascii.ecsv")

    assert not reference.compare_ecsv_files(first, second)
    assert not reference.compare_ecsv_files(first, first, columns=["missing"])


def test_reference_comparison_returns_false_for_unknown_file_type(tmp_test_directory):
    """Return false for unsupported file suffixes."""
    first = Path(tmp_test_directory) / "first.txt"
    second = Path(tmp_test_directory) / "second.txt"
    first.write_text("one", encoding="utf-8")
    second.write_text("one", encoding="utf-8")

    assert not reference.compare_files(first, second)
