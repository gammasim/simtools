"""Publication checks for FITS products written by fits_stream_writer."""

import json
import tempfile
from compression import zstd
from io import BytesIO
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.io import fits_stream_writer, table_handler
from simtools.io.fits_stream_writer import write_table_chunks
from simtools.io.table_handler import read_event_counts, read_metadata_document, read_tables


@pytest.fixture
def product(tmp_test_directory):
    return Path(tmp_test_directory) / "events.reduced_event_data.fits.zst"


def _table(extname="SHOWERS", **columns):
    return Table(columns or {"value": [1]}, meta={"EXTNAME": extname})


@pytest.mark.parametrize("suffix", [".fits", ".fits.gz", ".fits.zst"])
def test_formats(tmp_test_directory, suffix):
    path = Path(tmp_test_directory) / ("test" + suffix)
    tables = [_table(), _table("SHOWERS_2"), _table("SHOWERS_TEST")]
    write_table_chunks([tables], path, overwrite_existing=False)
    assert not list(path.parent.glob(f"{path.name}.incomplete*"))
    assert sorted(read_tables(path, ["SHOWERS"])) == ["SHOWERS"]
    with pytest.raises(FileExistsError, match="already exists"):
        write_table_chunks([[_table()]], path, overwrite_existing=False)


def test_no_overwrite_keeps_output_published_during_write(tmp_test_directory):
    path = Path(tmp_test_directory) / "raced.fits"

    def chunks():
        yield [_table()]
        path.write_bytes(b"other worker")  # published while this writer streams

    with pytest.raises(FileExistsError, match="already exists"):
        write_table_chunks(chunks(), path, overwrite_existing=False)
    assert path.read_bytes() == b"other worker"
    assert not list(path.parent.glob(f"{path.name}.incomplete*"))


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


@pytest.mark.parametrize("limit", [1, 32 * 1024**2])
def test_direct_zstd_writer_interleaved_tables_and_spill(product, monkeypatch, mocker, limit):
    scratch = product.parent / "scratch"
    scratch.mkdir()
    spills = mocker.spy(tempfile, "TemporaryFile")
    scratch_dirs = mocker.spy(table_handler, "TemporaryDirectory")
    monkeypatch.setattr(fits_stream_writer, "SPOOL_LIMIT", limit)
    seen = []

    def chunks():
        yield [_table(event_id=np.array([], dtype="u4")), _table("TRIGGERS", label=["a"])]
        for number, name in [(0, "b"), (2**31, "longer"), (2**32 - 1, "z")]:
            seen.append(number)
            yield [
                _table(event_id=np.array([number], dtype="u4")),
                _table("TRIGGERS", label=[name]),
            ]
        yield [_table("FILE_INFO", file_name=["input"])]

    write_table_chunks(
        chunks(),
        product,
        tmpdir=scratch,
        metadata_documents=lambda: {"LATE_METADATA": {"ids": seen, "label": "\u03b1"}},
    )
    assert read_event_counts(product) == (3, 4)
    scratch_dirs.assert_not_called()
    if limit == 1:
        assert spills.call_count == 1
        assert spills.call_args.kwargs["dir"] == scratch
    else:
        spills.assert_not_called()
    assert list(scratch.iterdir()) == []
    with zstd.open(product, "rb") as stream, fits.open(BytesIO(stream.read())) as hdus:
        hdus.verify("exception")
        assert hdus[1].name == "SHOWERS"
        assert list(hdus["SHOWERS"].data["event_id"]) == [0, 2**31, 2**32 - 1]
        assert list(hdus["TRIGGERS"].data["label"]) == ["a", "b", "longer", "z"]
        assert list(hdus["FILE_INFO"].data["file_name"]) == ["input"]
        assert json.loads(hdus["LATE_METADATA"].data["JSON"][0].tobytes()) == {
            "ids": seen,
            "label": "\u03b1",
        }


@pytest.mark.parametrize("source", ["explicit", "worker", "output"])
def test_spill_directory_precedence(product, monkeypatch, mocker, source):
    monkeypatch.setattr(fits_stream_writer, "SPOOL_LIMIT", 1)
    monkeypatch.setenv("TMPDIR", "/unused")
    monkeypatch.delenv("SIMTOOLS_WORKER_SCRATCH_DIRECTORY", raising=False)
    roots = {"output": product.parent}
    for name in ("worker", "explicit"):
        roots[name] = product.parent / name
        roots[name].mkdir()
    if source in ("explicit", "worker"):
        monkeypatch.setenv("SIMTOOLS_WORKER_SCRATCH_DIRECTORY", str(roots["worker"]))
    spills = mocker.spy(tempfile, "TemporaryFile")
    tmpdir = roots["explicit"] if source == "explicit" else None
    write_table_chunks([_table(), _table("TRIGGERS")], product, tmpdir=tmpdir)
    assert spills.call_count == 1
    assert Path(spills.call_args.kwargs["dir"]) == roots[source]


def test_empty_triggers_need_no_scratch(product, monkeypatch, mocker):
    monkeypatch.setattr(fits_stream_writer, "SPOOL_LIMIT", 1)
    spills = mocker.spy(tempfile, "TemporaryFile")
    write_table_chunks([_table(), _table("TRIGGERS", id=np.array([], dtype="u4"))], product)
    assert read_event_counts(product) == (1, 0)
    spills.assert_not_called()


def test_reject_truncated_payload(product):
    write_table_chunks([_table()], product)
    data = zstd.decompress(product.read_bytes())
    product.write_bytes(zstd.compress(data[:-1]))
    with pytest.raises(OSError, match="Truncated FITS payload"):
        read_event_counts(product)


@pytest.mark.parametrize("block_size", [1, 20, 32 * 1024**2])
def test_chunks_keep_rows_across_batches_and_padding(product, monkeypatch, block_size):
    monkeypatch.setattr(fits_stream_writer, "ENCODING_BLOCK_SIZE", block_size)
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


def test_rejects_masked_values(product):
    with pytest.raises(TypeError, match="masked values"):
        write_table_chunks([_table(value=np.ma.array([1, 2], mask=[False, True]))], product)


def test_invalid_chunks(product):
    with pytest.raises(TypeError, match="non-string or missing"):
        write_table_chunks([[_table(text=np.array(["x", None], dtype=object))]], product)
    with pytest.raises(ValueError, match="Inconsistent type"):
        write_table_chunks([[_table()], [_table(value=[1.5])]], product)
    with pytest.raises(ValueError, match="Inconsistent columns or units"):
        write_table_chunks([[_table()], [_table(value=[1] * u.m)]], product)


@pytest.mark.parametrize(
    "values",
    [np.array([1], dtype=dtype) for dtype in ("?", "i1", "f2", "c8", "datetime64[D]")]
    + [np.array([[1, 2]])],
)
def test_rejects_unsafe_dtypes(product, values):
    with pytest.raises(TypeError, match="Unsupported FITS column dtype"):
        write_table_chunks([[_table(value=values)]], product)


@pytest.mark.parametrize(
    ("documents", "error"),
    [([], TypeError), ({"SHOWERS": {}}, ValueError), ({"a/b": {}}, ValueError)],
)
def test_invalid_documents(product, documents, error):
    with pytest.raises(error, match="metadata"):
        write_table_chunks([[_table()]], product, metadata_documents=documents)


def test_missing_spill_directory_preserves_product(product, monkeypatch):
    product.write_bytes(b"existing")
    monkeypatch.setattr(fits_stream_writer, "SPOOL_LIMIT", 1)
    with pytest.raises(FileNotFoundError):
        write_table_chunks(
            [_table(), _table("TRIGGERS")], product, tmpdir=product.parent / "missing"
        )
    assert product.read_bytes() == b"existing"


def test_interrupted_write(product, monkeypatch):
    product.write_bytes(b"existing")
    scratch = product.parent / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(fits_stream_writer, "SPOOL_LIMIT", 1)

    def failing_chunks():
        yield [_table(), _table("TRIGGERS")]
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_table_chunks(failing_chunks(), product, activity_id="abc/123", tmpdir=scratch)
    assert list(scratch.iterdir()) == []
    assert product.read_bytes() == b"existing"
    assert len(list(product.parent.glob(product.name + ".incomplete-abc_123-*"))) == 1
