"""Round trips and publication checks for FITS products."""

import json
from compression import zstd
from io import BytesIO
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.io.table_handler import (
    group_table_rows,
    metadata_from_hdu,
    open_fits,
    read_metadata_document,
    read_table_file_type,
    read_table_from_fits,
    read_table_list,
    read_tables,
    write_table_chunks,
    write_tables,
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
def test_formats(product, suffix):
    path = product.with_name("test" + suffix)
    write_tables({"a": _table(), "b": _table("SHOWERS_2"), "c": _table("SHOWERS_TEST")}, path)
    assert read_table_file_type([product, path]) == "FITS"
    assert read_table_list(path, ["SHOWERS", "MISSING"]) == {"SHOWERS": ["SHOWERS"], "MISSING": []}
    assert read_table_list(path, ["SHOWERS"], True)["SHOWERS"] == ["SHOWERS", "SHOWERS_2"]
    with pytest.raises(FileExistsError, match="already exists"):
        write_tables([_table()], path, overwrite_existing=False)


def test_invalid_type(product):
    with pytest.raises(ValueError, match="No input"):
        read_table_file_type([])
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_table_file_type([product, "bad.csv"])
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_tables(product, ["A"], file_type="CSV")
    with pytest.raises(ValueError, match="Unsupported file format"):
        write_tables([_table()], product, file_type="CSV")


def test_chunks(product):
    seen = []

    def chunks():
        for number, name in [(0, "a"), (2**31, "longer"), (2**32 - 1, "last")]:
            seen.append(number)
            yield [
                _table(
                    id=np.array([number], dtype="u4"),
                    name=np.array([name], dtype=object),
                    energy=[np.pi] * u.TeV,
                )
            ]
        yield _table("TRIGGERS", id=np.array([], dtype="u4"))

    write_table_chunks(
        chunks(),
        product,
        metadata_documents=lambda: {
            "METADATA": {"ids": seen, "label": "\u03b1"},
            "SIMULATION_METADATA": {"n": np.int64(len(seen))},
        },
    )
    assert read_metadata_document(product, "SIMULATION_METADATA") == {"n": 3}
    with zstd.open(product, "rb") as stream, fits.open(BytesIO(stream.read())) as hdus:
        hdus.verify("exception")
        assert hdus["TRIGGERS"].header["NAXIS2"] == 0
        assert hdus["SHOWERS"].columns["name"].format == "6A"
        assert json.loads(hdus["METADATA"].data["JSON"][0].tobytes()) == {
            "ids": seen,
            "label": "\u03b1",
        }
    table = read_table_from_fits(product, "SHOWERS")
    np.testing.assert_array_equal(table["id"], [0, 2**31, 2**32 - 1])
    assert table["id"].dtype == np.uint32
    assert list(table["name"]) == ["a", "longer", "last"]
    assert table["energy"].unit == u.TeV
    np.testing.assert_array_equal(table["energy"], [np.pi] * 3)
    assert read_table_from_fits(product, "SHOWERS", ["name", "id"]).colnames == ["name", "id"]
    with pytest.raises(KeyError, match="not found"):
        read_table_from_fits(product, "SHOWERS", ["absent"])


def test_metadata_validation(product):
    write_tables([_table()], product, metadata_documents={"METADATA": {"a": 1}})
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


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        ([], "without tables"),
        ([Table({"x": [1]})], "EXTNAME"),
        ([_table(), _table()], "Duplicate output"),
        ([_table("FILE_INFO", file_id=[0]), _table(file_id=[1])], "Unknown file_id"),
    ],
)
def test_invalid_tables(product, tables, message):
    with pytest.raises(ValueError, match=message):
        write_tables(tables, product)
    assert not product.exists()


def test_invalid_chunks(product):
    with pytest.raises(TypeError, match="non-string or missing"):
        write_tables([_table(text=np.array(["x", None], dtype=object))], product)
    with pytest.raises(ValueError, match="Inconsistent type"):
        write_table_chunks([_table(), _table(value=[1.5])], product)
    with pytest.raises(ValueError, match="Inconsistent columns or units"):
        write_table_chunks([_table(), _table(value=[1] * u.m)], product)


@pytest.mark.parametrize(
    ("documents", "error"),
    [([], TypeError), ({"SHOWERS": {}}, ValueError), ({"a/b": {}}, ValueError)],
)
def test_invalid_documents(product, documents, error):
    with pytest.raises(error, match="metadata"):
        write_tables([_table()], product, metadata_documents=documents)


def test_interrupted_write(product):
    product.write_bytes(b"existing")

    def failing_chunks():
        yield [_table()]
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_table_chunks(failing_chunks(), product, activity_id="abc/123")
    assert product.read_bytes() == b"existing"
    assert len(list(product.parent.glob(product.name + ".incomplete-abc_123-*"))) == 1
