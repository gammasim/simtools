"""Tests for generic simulation-file inspection helpers."""

import json
from compression import zstd
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.io import ascii_handler
from simtools.io.file_inspector import (
    _format_fits_report,
    _format_key_value_report,
    _format_table_report,
    _format_text_report,
    _hdu_kind,
    _is_metadata_hdu,
    _is_truncated,
    _normalize_max_entries,
    _select_inspector,
    inspect_file,
    inspect_json_or_yaml_file,
    inspect_sim_telarray_file,
    inspect_table_file,
    inspect_text_file,
)


def test_inspect_file_reports_json_structure(tmp_path):
    file_path = tmp_path / "data.json"
    ascii_handler.write_data_to_file({"a": 1, "b": 2}, file_path, sort_keys=False)

    reports = inspect_file(file_path, format_report=False)

    assert len(reports) == 1
    assert reports[0]["file_type"] == "json"
    assert reports[0]["top_level_type"] == "dict"
    assert reports[0]["top_level_keys"] == ["a", "b"]


def test_inspect_file_reports_ecsv_structure(tmp_path):
    file_path = tmp_path / "table.ecsv"
    Table({"alpha": [1, 2], "beta": [3, 4]}).write(file_path, format="ascii.ecsv")

    reports = inspect_file(file_path, format_report=False)

    assert len(reports) == 1
    assert reports[0]["file_type"] == "ecsv"
    assert reports[0]["row_count"] == 2
    assert reports[0]["columns"] == ["alpha", "beta"]


def test_inspect_file_reports_fits_gz_structure(tmp_path):
    file_path = tmp_path / "table.fits.gz"
    Table({"alpha": [1, 2], "beta": [3, 4]}).write(file_path)

    reports = inspect_file(file_path, format_report=False)

    assert len(reports) == 1
    assert reports[0]["file_type"] == "fits"
    assert reports[0]["entries"][1]["rows"] == 2
    assert reports[0]["entries"][1]["columns"] == ["alpha", "beta"]


def test_inspect_file_reports_simtel_file_size(tmp_path):
    file_path = tmp_path / "run.simtel.zst"
    file_path.write_bytes(b"simtel")

    with patch(
        "simtools.simtel.file_inspector.simtel_io_metadata.read_sim_telarray_metadata",
        return_value=(
            {"corsika_iact_options": "123", "site": "North"},
            {1: {"camera": "LST"}, 2: {"camera": "MST"}},
        ),
    ):
        reports = inspect_file(file_path, format_report=False)

    assert len(reports) == 1
    assert reports[0]["file_type"] == "sim_telarray"
    assert reports[0]["file_size_bytes"] == 6
    assert reports[0]["global_metadata"] == {
        "corsika_iact_options": "123",
        "site": "North",
    }
    assert reports[0]["telescope_count"] == 2
    assert reports[0]["telescope_ids"] == [1, 2]


def test_inspect_file_formats_simtel_metadata(tmp_path):
    file_path = tmp_path / "run.simtel.zst"
    file_path.write_bytes(b"simtel")

    with patch(
        "simtools.simtel.file_inspector.simtel_io_metadata.read_sim_telarray_metadata",
        return_value=({"site": "North"}, {7: {"camera": "LST"}}),
    ):
        reports = inspect_file(file_path, format_report=True)

    assert "global_metadata:" in reports[0]
    assert "- site: North" in reports[0]
    assert "telescope_count: 1" in reports[0]
    assert "telescope_ids: [7]" in reports[0]


def test_inspect_file_reports_text_preview(tmp_path):
    file_path = tmp_path / "run.cfg"
    file_path.write_text("line-1\nline-2\nline-3\n", encoding="utf-8")

    reports = inspect_file(file_path, max_entries=2, format_report=False)

    assert len(reports) == 1
    assert reports[0]["file_type"] == "text"
    assert reports[0]["line_count"] == 3
    assert reports[0]["preview_lines"] == ["line-1", "line-2"]
    assert reports[0]["preview_truncated"] is True


def test_inspect_file_unlimits_entries_for_non_positive_max_entries(tmp_path):
    file_path = tmp_path / "run.cfg"
    file_path.write_text("line-1\nline-2\nline-3\n", encoding="utf-8")

    reports = inspect_file(file_path, max_entries=0, format_report=False)

    assert reports[0]["preview_lines"] == ["line-1", "line-2", "line-3"]
    assert reports[0]["preview_truncated"] is False


def test_normalize_and_truncation_helpers():
    assert _normalize_max_entries(None) is None
    assert _normalize_max_entries(0) is None
    assert _normalize_max_entries(-1) is None
    assert _normalize_max_entries(3) == 3
    assert _is_truncated([1, 2, 3], None) is False
    assert _is_truncated([1, 2, 3], 3) is False
    assert _is_truncated([1, 2, 3], 2) is True


def test_select_inspector_rejects_unknown_binary_file(tmp_path):
    file_path = tmp_path / "unknown.bin"
    file_path.write_bytes(b"\x00\x01\x02")

    with pytest.raises(ValueError, match="Unsupported file type"):
        _select_inspector(file_path)


def test_inspect_json_or_yaml_file_formats_list_payload(tmp_path):
    file_path = tmp_path / "data.yaml"
    ascii_handler.write_data_to_file([1, 2, 3], file_path, sort_keys=False)

    report = inspect_json_or_yaml_file(file_path, format_report=True)

    assert "Detected file type: yaml" in report
    assert "top_level_type: list" in report
    assert "item_count: 3" in report
    assert "top_level_keys" not in report


def test_inspect_table_file_formats_truncated_columns(tmp_path):
    file_path = tmp_path / "table.ecsv"
    Table({"alpha": [1], "beta": [2], "gamma": [3]}).write(file_path, format="ascii.ecsv")

    report = inspect_table_file(file_path, max_entries=2, format_report=True)

    assert "Columns (3): alpha, beta" in report
    assert "Column list truncated." in report


def test_inspect_sim_telarray_file_formats_empty_metadata(tmp_path):
    file_path = tmp_path / "run.simtel.zst"
    file_path.write_bytes(b"simtel")

    with patch(
        "simtools.simtel.file_inspector.simtel_io_metadata.read_sim_telarray_metadata",
        return_value=(None, {}),
    ):
        report = inspect_sim_telarray_file(file_path, format_report=True)

    assert "global_metadata:" in report
    assert "- none" in report


def test_inspect_text_file_formats_truncated_preview(tmp_path):
    file_path = tmp_path / "run.cfg"
    file_path.write_text("line-1\nline-2\nline-3\n", encoding="utf-8")

    report = inspect_text_file(file_path, max_entries=2, format_report=True)

    assert "Preview (2 lines):" in report
    assert "- ... output truncated ..." in report


def test_format_helpers_cover_optional_branches(tmp_path):
    fits_report = _format_fits_report(
        {
            "file_path": tmp_path / "data.fits",
            "hdu_count": 2,
            "entries": [
                {"index": 1, "name": "SHOWERS", "kind": "table", "rows": 2, "columns": ["x"]}
            ],
            "entries_truncated": True,
        }
    )
    assert "rows=2" in fits_report
    assert "output truncated" in fits_report

    key_value_report = _format_key_value_report(
        {
            "file_path": tmp_path / "data.json",
            "file_type": "json",
            "top_level_type": "dict",
            "top_level_keys": None,
            "item_count": 2,
        }
    )
    assert "top_level_type: dict" in key_value_report
    assert "top_level_keys" not in key_value_report

    table_report = _format_table_report(
        {
            "file_path": tmp_path / "table.ecsv",
            "file_type": "ecsv",
            "row_count": 1,
            "column_count": 2,
            "columns": ["alpha", "beta"],
            "columns_truncated": True,
        }
    )
    assert "Column list truncated." in table_report

    text_report = _format_text_report(
        {
            "file_path": tmp_path / "run.cfg",
            "file_type": "text",
            "line_count": 2,
            "preview_lines": ["a", "b"],
            "preview_truncated": True,
        }
    )
    assert "- ... output truncated ..." in text_report


def test_inspect_file_reports_fits_hdus(tmp_test_directory):
    path = tmp_test_directory / "generic.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.BinTableHDU(Table({"x": [1, 2]}), name="SHOWERS")]
    ).writeto(path)
    report = inspect_file(path, format_report=False)[0]
    assert report["file_type"] == "fits"
    assert report["hdu_count"] == 2
    assert report["entries"][1]["name"] == "SHOWERS"
    assert report["entries"][1]["rows"] == 2


def test_inspect_fits_entry_formats_table(tmp_test_directory):
    path = tmp_test_directory / "table.fits"
    fits.BinTableHDU(Table({"first": [1, 2]}), name="SHOWERS").writeto(path)
    result = inspect_file(path, entry_name="SHOWERS")[0]
    assert "first" in result
    assert "1" in result
    assert "2" in result
    preview = inspect_file(path, entry_name="SHOWERS", max_entries=1)[0]
    assert "2" not in preview


def test_inspect_fits_entry_rejects_missing_extension(tmp_test_directory):
    path = tmp_test_directory / "empty.fits"
    fits.PrimaryHDU().writeto(path)
    with pytest.raises(KeyError, match="FITS extension 'MISSING' not found"):
        inspect_file(path, entry_name="MISSING")


def test_inspect_fits_entry_returns_image_data(tmp_test_directory):
    path = tmp_test_directory / "image.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data=[1, 2, 3], name="IMAGE")]).writeto(path)
    result = inspect_file(path, entry_name="IMAGE")[0]
    assert "1" in result
    assert "3" in result


def test_inspect_fits_entry_returns_empty_string_for_empty_hdu(tmp_test_directory):
    path = tmp_test_directory / "empty_primary.fits"
    fits.PrimaryHDU().writeto(path)
    assert inspect_file(path, entry_name="PRIMARY")[0] == ""


def test_is_metadata_hdu(tmp_test_directory):
    path = tmp_test_directory / "mixed.fits"
    metadata_hdu = fits.BinTableHDU(Table({"JSON": [b"{}"]}), name="META")
    metadata_hdu.header["ENCODING"] = "UTF-8"
    table_hdu = fits.BinTableHDU(Table({"x": [1]}), name="SHOWERS")
    fits.HDUList([fits.PrimaryHDU(), metadata_hdu, table_hdu]).writeto(path)
    with fits.open(path) as hdus:
        assert _is_metadata_hdu(hdus["META"]) is True
        assert _is_metadata_hdu(hdus["SHOWERS"]) is False
        assert _is_metadata_hdu(hdus[0]) is False


def test_hdu_kind(tmp_test_directory):
    path = tmp_test_directory / "kinds.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(data=[1], name="IMAGE"),
            fits.BinTableHDU(Table({"x": [1]}), name="TABLE"),
        ]
    ).writeto(path)
    with fits.open(path) as hdus:
        assert [_hdu_kind(hdu) for hdu in hdus] == ["primary", "image", "table"]


def _metadata_hdu(name, metadata):
    """Build a one-record UTF-8 JSON metadata HDU as stored in simtools FITS products."""
    payload = json.dumps(metadata).encode("utf-8")
    column = fits.Column(
        name="JSON",
        format=f"{len(payload)}B",
        array=np.frombuffer(payload, dtype=np.uint8)[np.newaxis, :],
    )
    hdu = fits.BinTableHDU.from_columns([column], name=name)
    hdu.header["ENCODING"] = "UTF-8"
    hdu.header["CODEC"] = "NONE"
    hdu.header["JSONLEN"] = len(payload)
    return hdu


def test_inspect_zstd_metadata(tmp_test_directory, mocker):
    path = tmp_test_directory / "events.reduced_event_data.fits.zst"
    metadata = {"run": 42, "name": "\u03b1"}
    plain_path = Path(tmp_test_directory) / "plain.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU(Table({"id": [1]}), name="SHOWERS"),
            _metadata_hdu("SIMULATION_METADATA", metadata),
        ]
    ).writeto(plain_path)
    Path(path).write_bytes(zstd.compress(plain_path.read_bytes()))
    assert json.loads(inspect_file(path, entry_name="SIMULATION_METADATA")[0]) == metadata
    decompress = mocker.spy(zstd, "open")
    assert "SHOWERS" in inspect_file(path)[0]
    assert decompress.call_count == 1


def test_inspect_corrupt_zstd_stream(tmp_test_directory):
    path = Path(tmp_test_directory) / "corrupt.fits.zst"
    path.write_bytes(b"invalid")
    with pytest.raises(OSError, match="Invalid Zstandard FITS"):
        inspect_file(path)
