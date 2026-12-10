"""Tests for sim_telarray output inspection."""

from pathlib import Path

import pytest

from simtools.simtel.file_inspector import (
    _format_simtel_report,
    _is_truncated,
    inspect_sim_telarray_file,
)


def _report(tmp_test_directory, **overrides):
    report = {
        "file_path": Path(tmp_test_directory) / "run.simtel.zst",
        "file_type": "sim_telarray",
        "file_size_bytes": 6,
        "telescope_count": 1,
        "telescope_ids": [7],
        "global_metadata": {"site": "North"},
        "global_metadata_truncated": False,
        "telescope_ids_truncated": False,
        "telescope_names": [(7, "LSTN-01")],
        "telescope_names_truncated": False,
    }
    report.update(overrides)
    return report


def test_inspect_sim_telarray_file_rejects_unsupported_suffix(tmp_test_directory):
    file_path = Path(tmp_test_directory) / "run.txt"
    file_path.write_text("not a sim_telarray file", encoding="utf-8")

    with pytest.raises(ValueError, match=r"has unsupported suffix, expected one of"):
        inspect_sim_telarray_file(file_path)


def test_format_simtel_report_lists_metadata_and_telescopes(tmp_test_directory):
    report = _format_simtel_report(_report(tmp_test_directory))

    assert "Detected file type: sim_telarray" in report
    assert "global_metadata:" in report
    assert "- site: North" in report
    assert "telescope_count: 1" in report
    assert "telescope_ids: [7]" in report
    assert "telescope_names:\n- 7: LSTN-01" in report
    assert "truncated" not in report


def test_format_simtel_report_without_metadata(tmp_test_directory):
    report = _format_simtel_report(_report(tmp_test_directory, global_metadata={}))

    assert "global_metadata:\n- none" in report


def test_format_simtel_report_formats_truncated_metadata(tmp_test_directory):
    report = _format_simtel_report(
        _report(
            tmp_test_directory,
            telescope_count=3,
            telescope_ids=[1, 2],
            global_metadata_truncated=True,
            telescope_ids_truncated=True,
        )
    )

    assert "- ... metadata truncated ..." in report
    assert "telescope_ids_truncated: True" in report


@pytest.mark.parametrize(
    ("max_entries", "expected"),
    [(None, False), (0, False), (2, True), (3, False)],
)
def test_is_truncated(max_entries, expected):
    assert _is_truncated([1, 2, 3], max_entries) is expected


def test_format_simtel_report_names_telescopes_without_name(tmp_test_directory):
    report = _format_simtel_report(
        _report(
            tmp_test_directory,
            telescope_names=[(1, "LSTN-01"), (2, None)],
            telescope_names_truncated=True,
        )
    )

    assert "telescope_names:\n- 1: LSTN-01\n- 2: unknown" in report
    assert "telescope_names_truncated: True" in report


def test_format_simtel_report_without_telescopes(tmp_test_directory):
    report = _format_simtel_report(_report(tmp_test_directory, telescope_names=[]))

    assert "telescope_names:\n- none" in report


def test_inspect_sim_telarray_file_reports_telescope_names(tmp_test_directory, mocker):
    file_path = Path(tmp_test_directory) / "run.simtel.zst"
    file_path.write_bytes(b"x")
    mocker.patch(
        "simtools.simtel.file_inspector.simtel_io_metadata.read_sim_telarray_metadata",
        return_value=(
            {"array_config_name": "CTAO-North-Alpha"},
            {
                2: {"optics_config_variant": "LSTN-02", "camera_config_variant": "LSTN-02"},
                1: {"camera_config_variant": "LSTN-01"},
            },
        ),
    )
    mocker.patch(
        "simtools.simtel.file_inspector.validate_file_type",
        return_value=file_path,
    )

    report = inspect_sim_telarray_file(file_path, format_report=False)

    assert report["telescope_names"] == [(1, "LSTN-01"), (2, "LSTN-02")]
    assert report["telescope_count"] == 2
