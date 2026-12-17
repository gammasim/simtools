"""Publication checks for FITS products written by fits_stream_writer."""

import json
from compression import zstd
from io import BytesIO
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.io.fits_stream_writer import write_table_chunks
from simtools.io.table_handler import read_metadata_document, read_tables


@pytest.fixture
def product(tmp_test_directory):
    return Path(tmp_test_directory) / "events.reduced_event_data.fits.zst"


def _table(extname="SHOWERS", **columns):
    return Table(columns or {"value": [1]}, meta={"EXTNAME": extname})


@pytest.mark.parametrize("suffix", [".fits", ".fits.gz", ".fits.zst"])
def test_formats(tmp_test_directory, suffix):
    path = Path(tmp_test_directory) / ("test" + suffix)
    write_table_chunks([[_table(), _table("SHOWERS_2"), _table("SHOWERS_TEST")]], path)
    assert sorted(read_tables(path, ["SHOWERS"])) == ["SHOWERS"]
    with pytest.raises(FileExistsError, match="already exists"):
        write_table_chunks([[_table()]], path, overwrite_existing=False)


def test_rejects_unsupported_output_suffix(tmp_test_directory):
    with pytest.raises(ValueError, match="Unsupported file type"):
        write_table_chunks([[_table()]], Path(tmp_test_directory) / "events.csv")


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
        yield [_table("TRIGGERS", id=np.array([], dtype="u4"))]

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
    table = read_tables(product, ["SHOWERS"])["SHOWERS"]
    np.testing.assert_array_equal(table["id"], [0, 2**31, 2**32 - 1])
    assert table["id"].dtype == np.uint32
    assert list(table["name"]) == ["a", "longer", "last"]
    assert table["energy"].unit == u.TeV
    np.testing.assert_array_equal(table["energy"], [np.pi] * 3)


def test_chunks_keep_rows_across_batches_and_padding(product):
    values = np.arange(7, dtype="i8")
    batches = [
        [Table({"value": values[:3], "name": ["ab", "c", "d"]}, meta={"EXTNAME": "SHOWERS"})],
        [
            Table(
                {"value": values[3:], "name": ["efghij", "k", "l", "m"]},
                meta={"EXTNAME": "SHOWERS"},
            )
        ],
    ]
    write_table_chunks(batches, product)
    with zstd.open(product, "rb") as stream:
        raw = stream.read()
    with fits.open(BytesIO(raw)) as hdus:
        hdus.verify("exception")
        assert hdus["SHOWERS"].header["NAXIS2"] == 7
        np.testing.assert_array_equal(hdus["SHOWERS"].data["value"], values)
        assert list(hdus["SHOWERS"].data["name"]) == ["ab", "c", "d", "efghij", "k", "l", "m"]
    assert len(raw) % 2880 == 0


def test_metadata_and_empty_tables(product):
    write_table_chunks(
        [[_table(), _table("EMPTY", id=np.array([], dtype="u4"))]],
        product,
        metadata_documents={"METADATA": {"a": 1}},
    )
    assert read_metadata_document(product, "METADATA") == {"a": 1}
    assert len(read_tables(product, ["EMPTY"])["EMPTY"]) == 0


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        ([], "without tables"),
        ([Table({"x": [1]})], "EXTNAME"),
        ([_table(), _table()], "Duplicate output"),
    ],
)
def test_invalid_tables(product, tables, message):
    with pytest.raises(ValueError, match=message):
        write_table_chunks([tables], product)
    assert not product.exists()


def test_invalid_chunks(product):
    with pytest.raises(TypeError, match="non-string or missing"):
        write_table_chunks([[_table(text=np.array(["x", None], dtype=object))]], product)
    with pytest.raises(ValueError, match="Inconsistent type"):
        write_table_chunks([[_table()], [_table(value=[1.5])]], product)
    with pytest.raises(ValueError, match="Inconsistent columns or units"):
        write_table_chunks([[_table()], [_table(value=[1] * u.m)]], product)


@pytest.mark.parametrize(
    ("documents", "error"),
    [([], TypeError), ({"SHOWERS": {}}, ValueError), ({"a/b": {}}, ValueError)],
)
def test_invalid_documents(product, documents, error):
    with pytest.raises(error, match="metadata"):
        write_table_chunks([[_table()]], product, metadata_documents=documents)


def test_interrupted_write(product):
    product.write_bytes(b"existing")

    def failing_chunks():
        yield [_table()]
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_table_chunks(failing_chunks(), product, activity_id="abc/123")
    assert product.read_bytes() == b"existing"
    assert len(list(product.parent.glob(product.name + ".incomplete-abc_123-*"))) == 1
