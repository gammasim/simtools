"""Read-side checks for FITS products written by fits_stream_writer."""

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.io.fits_stream_writer import write_table_chunks
from simtools.io.table_handler import (
    group_table_rows,
    metadata_from_hdu,
    open_fits,
    read_event_counts,
    read_metadata_document,
    read_table_list,
    read_tables,
    validate_table_path,
)


def test_group_table_rows():
    table = Table(
        rows=[
            {"reference_id": "ref-1", "axis_index": 0, "value": 1},
            {"reference_id": "ref-1", "axis_index": 1, "value": 2},
            {"reference_id": "ref-2", "axis_index": 0, "value": 3},
        ]
    )

    grouped_by_reference = group_table_rows(table, "reference_id")
    grouped_by_reference_axis = group_table_rows(table, ["reference_id", "axis_index"])

    assert set(grouped_by_reference) == {"ref-1", "ref-2"}
    assert list(grouped_by_reference["ref-1"]["value"]) == [1, 2]
    assert set(grouped_by_reference_axis) == {("ref-1", 0), ("ref-1", 1), ("ref-2", 0)}
    assert grouped_by_reference_axis[("ref-1", 1)]["value"][0] == 2


@pytest.fixture
def product(tmp_test_directory):
    return Path(tmp_test_directory) / "events.reduced_event_data.fits.zst"


def _table(extname="SHOWERS", **columns):
    return Table(columns or {"value": [1]}, meta={"EXTNAME": extname})


@pytest.mark.parametrize("suffix", [".fits", ".fits.gz", ".fits.zst"])
def test_read_table_list_and_counts(product, suffix):
    path = product.with_name("test" + suffix)
    write_table_chunks(
        [[_table(), _table("SHOWERS_2"), _table("SHOWERS_TEST"), _table("TRIGGERS")]], path
    )
    assert read_table_list(path, ["SHOWERS", "MISSING"]) == {"SHOWERS": ["SHOWERS"], "MISSING": []}
    assert read_table_list(path, ["SHOWERS"], True)["SHOWERS"] == ["SHOWERS", "SHOWERS_2"]
    assert read_event_counts(path) == (1, 1)


def test_validate_table_path():
    for name in ("a.fits", "a.fits.gz", "a.FITS.ZST"):
        validate_table_path(name)
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_table_path("bad.csv")


def test_read_tables_rejects_unsupported_suffix(product):
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_tables(product.with_name("data.csv"), ["A"])
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_table_list(product.with_name("data.csv"), ["A"])


def test_read_tables_round_trip(product):
    write_table_chunks(
        [
            [
                Table(
                    {
                        "id": np.array([0, 2**31, 2**32 - 1], dtype="u4"),
                        "name": np.array(["a", "longer", "last"], dtype=object),
                        "energy": [np.pi] * 3 * u.TeV,
                    },
                    meta={"EXTNAME": "SHOWERS"},
                )
            ]
        ],
        product,
    )
    table = read_tables(product, ["SHOWERS"])["SHOWERS"]
    np.testing.assert_array_equal(table["id"], [0, 2**31, 2**32 - 1])
    assert table["id"].dtype == np.uint32
    assert list(table["name"]) == ["a", "longer", "last"]
    assert table["energy"].unit == u.TeV
    np.testing.assert_array_equal(table["energy"], [np.pi] * 3)

    selected = read_tables(product, ["SHOWERS"], table_columns={"SHOWERS": ["name", "id"]})
    assert selected["SHOWERS"].colnames == ["name", "id"]
    with pytest.raises(KeyError, match="not found"):
        read_tables(product, ["SHOWERS"], table_columns={"SHOWERS": ["absent"]})


def test_metadata_documents(product):
    write_table_chunks(
        [[_table()]], product, metadata_documents={"METADATA": {"a": 1}, "OTHER": {"b": [2]}}
    )
    assert read_metadata_document(product, "METADATA") == {"a": 1}
    with pytest.raises(KeyError, match="not found"):
        read_metadata_document(product, "MISSING")
    with open_fits(product) as hdus:
        with pytest.raises(ValueError, match="one record"):
            metadata_from_hdu(hdus[0])
        hdu = hdus["METADATA"]
        hdu.header["JSONLEN"] = 0
        with pytest.raises(ValueError, match="length"):
            metadata_from_hdu(hdu)
        hdu.header["CODEC"] = "UNKNOWN"
        with pytest.raises(ValueError, match="encoding"):
            metadata_from_hdu(hdu)


def test_open_fits_reads_zstd_with_incomplete_marker(product):
    write_table_chunks([[_table()]], product)
    incomplete = product.with_name(product.name + ".incomplete-abc")
    incomplete.write_bytes(product.read_bytes())
    with open_fits(incomplete) as hdus:
        hdus.verify("exception")
        assert hdus["SHOWERS"].header["NAXIS2"] == 1


def test_open_fits_rejects_invalid_zstd(product):
    product.write_bytes(b"not a zstd stream")
    with pytest.raises(OSError, match="Invalid Zstandard FITS stream"):
        with open_fits(product):
            pass
