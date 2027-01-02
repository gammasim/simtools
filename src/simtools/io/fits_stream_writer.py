"""Write named FITS tables with bounded buffering and atomic publication."""

import gzip
import json
import os
import struct
import tempfile
from compression import zstd
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from simtools.io import ascii_handler
from simtools.io.ascii_handler import to_builtin
from simtools.io.table_handler import (
    INCOMPLETE_SUFFIX,
    iter_fits_headers,
    metadata_from_hdu,
    validate_table_path,
)
from simtools.utils import general

FITS_BLOCK_SIZE = 2880
SPOOL_LIMIT = 32 * 1024**2
# Rows are encoded in blocks of this size to limit the copies held in memory.
ENCODING_BLOCK_SIZE = 32 * 1024**2
# Space for one 80-byte FITS card, Zstd framing and a skippable frame.
_COUNT_SLOT = 128


class CorruptInputError(EOFError):
    """An input stream ended prematurely or failed a format integrity check."""

    def __init__(self, file, reason):
        self.file = file
        self.reason = reason
        super().__init__(file, reason)

    def __str__(self):
        """Identify the input and the original decoder failure."""
        return f"Corrupt input '{self.file}': {self.reason}"


@contextmanager
def _discard_corrupt_attempt(incomplete):
    """Remove only the partial output of this attempt after a corrupt input."""
    try:
        yield
    except CorruptInputError:
        incomplete.unlink(missing_ok=True)
        raise


def _metadata_hdus(documents, names):
    """Store JSON as bytes so FITS header character restrictions do not apply."""
    if documents is None:
        return
    if not isinstance(documents, dict):
        raise TypeError("metadata_documents must be a mapping or callable returning a mapping.")
    for name, document in documents.items():
        if not isinstance(name, str) or not name or "/" in name or name.upper() in names:
            raise ValueError(f"Invalid or duplicate metadata document name '{name}'.")
        names.add(name.upper())
        data = json.dumps(
            to_builtin(document),
            cls=ascii_handler.JsonNumpyEncoder,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        column = fits.Column(name="JSON", format=f"{len(data)}B", array=[np.frombuffer(data, "u1")])
        hdu = fits.BinTableHDU.from_columns([column], name=name)
        hdu.header.update(ENCODING="UTF-8", CODEC="NONE", JSONLEN=len(data))
        yield hdu


def _packed_table(table):
    """Encode fixed-width ASCII fields without mutating input tables."""
    table = table.copy(copy_data=False)
    for name, column in table.columns.items():
        if np.ma.is_masked(column):
            raise TypeError(f"Cannot serialize masked values in FITS column '{name}'.")
        if column.ndim != 1 or (
            column.dtype.kind not in "USO"
            and column.dtype.str[1:] not in {"u1", "u2", "u4", "u8", "i2", "i4", "i8", "f4", "f8"}
        ):
            raise TypeError(f"Unsupported FITS column dtype '{column.dtype}' for '{name}'.")
        if column.dtype.kind == "O" and not all(isinstance(v, str | bytes) for v in column):
            raise TypeError(f"Object-dtype column '{name}' contains non-string or missing values.")
        if column.dtype.kind in "UO":
            table[name] = np.asarray(column).astype("S")
    return table.as_array()


def _register_table(table, layouts):
    """Track schema and final dimensions while consuming each input chunk once."""
    name = table.meta["EXTNAME"].upper()
    data = _packed_table(table)
    units = {
        key: col.unit.to_string("fits")
        for key, col in table.columns.items()
        if col.unit is not None
    }
    layout = layouts.setdefault(
        name, {"units": units, "dtype": data.dtype, "rows": 0, "chunks": []}
    )
    if units != layout["units"] or data.dtype.names != layout["dtype"].names:
        raise ValueError(f"Inconsistent columns or units for table '{name}'.")
    for key in data.dtype.names:
        before, after = layout["dtype"][key], data.dtype[key]
        if before != after and {before.kind, after.kind} != {"S"}:
            raise ValueError(f"Inconsistent type for '{name}.{key}'.")
    layout["dtype"] = np.promote_types(layout["dtype"], data.dtype)
    layout["rows"] += len(data)
    return layout, data


def _tables(chunks):
    """Reject duplicate names within a batch, allowing multiple batches per table."""
    for chunk in chunks:
        seen = set()
        for table in [chunk] if isinstance(chunk, Table) else chunk:
            name = table.meta.get("EXTNAME")
            if not name:
                raise ValueError("Cannot write table without an 'EXTNAME' metadata value.")
            name = name.upper()
            if name in seen:
                raise ValueError(f"Duplicate output table name '{name}'.")
            seen.add(name)
            yield name, table


def _raw_field(field):
    """Return the on-disk FITS type of a field: big-endian, unsigned integers stored as signed."""
    if field.kind == "u" and field.itemsize > 1:
        return np.dtype(f"i{field.itemsize}").newbyteorder(">")
    return field.newbyteorder(">")


def _fits_rows(data, dtype):
    """Encode rows as FITS stores them: big-endian, with unsigned columns offset by 2**(bits-1)."""
    data = data.astype(dtype, copy=False)
    raw = np.empty(len(data), dtype=[(name, _raw_field(dtype[name])) for name in dtype.names])
    for name in dtype.names:
        column = data[name]
        if column.dtype.kind == "u" and column.dtype.itemsize > 1:
            sign_bit = np.asarray(1 << (8 * column.dtype.itemsize - 1), dtype=column.dtype)
            column = (column ^ sign_bit).view(f"i{column.dtype.itemsize}")
        raw[name] = column
    return raw.tobytes()


def _table_header(name, layout):
    """Build the final FITS header from the packed dtype and units."""
    dtype = layout["dtype"]
    table_hdu = fits.BinTableHDU.from_columns(
        np.empty(0, dtype=dtype), name=name, character_as_bytes=True
    )
    for key, unit in layout["units"].items():
        table_hdu.columns[key].unit = unit
    header = table_hdu.header
    if header["NAXIS1"] != dtype.itemsize:
        raise ValueError(f"Expected fixed-width, packed rows in '{name}'.")
    header["NAXIS2"] = layout["rows"]
    return header


def _pad(stream, size):
    stream.write(bytes(-size % FITS_BLOCK_SIZE))


def _write_extension(stream, name, layout, spool):
    """Promote buffered string columns to their final widths on replay."""
    header = _table_header(name, layout)
    stream.write(header.tostring().encode("ascii"))
    for chunk in layout["chunks"]:
        if isinstance(chunk, np.ndarray):
            data = chunk
        else:
            offset, dtype, size = chunk
            spool.seek(offset)
            data = np.frombuffer(spool.read(size), dtype=dtype)
        block_rows = max(1, ENCODING_BLOCK_SIZE // layout["dtype"].itemsize)
        for start in range(0, len(data), block_rows):
            stream.write(_fits_rows(data[start : start + block_rows], layout["dtype"]))
    _pad(stream, header.data_size)


def _output_stream(file, suffix):
    if suffix == ".zst":
        return zstd.open(file, "wb", level=1)
    if suffix == ".gz":
        return gzip.GzipFile(fileobj=file, mode="wb")
    return nullcontext(file)


def _start_showers(file, stream, layout):
    """Leave a fixed slot for the only card that changes as showers arrive."""
    primary = fits.PrimaryHDU()
    primary.header["EXTEND"] = True
    header = _table_header("SHOWERS", layout)
    raw = header.tostring()
    start = header.index("NAXIS2") * fits.Card.length
    prefix = (primary.header.tostring() + raw[:start]).encode("ascii")
    file.write(zstd.compress(prefix, level=1))
    offset = file.tell()
    file.seek(offset + _COUNT_SLOT)
    stream.write(raw[start + fits.Card.length :].encode("ascii"))
    return offset


def _seal_showers(file, layout, offset):
    """Fill the row count slot and pad with a Zstd skippable frame (RFC 8878)."""
    card = _table_header("SHOWERS", layout).cards["NAXIS2"]
    frame = zstd.compress(card.image.encode("ascii"), level=1)
    gap = _COUNT_SLOT - len(frame) - 8
    if gap < 0:
        raise ValueError("Compressed FITS row count exceeds reserved space.")
    file.seek(offset)
    file.write(frame + struct.pack("<II", 0x184D2A50, gap) + bytes(gap))


def _buffer_chunk(spool, layout, data):
    """Record packed offsets and original widths for later string promotion."""
    offset = spool.tell()
    if offset <= SPOOL_LIMIT < offset + data.nbytes:
        # Roll before writing so even a single wide trigger chunk cannot overfill RAM.
        spool.rollover()
    layout["chunks"].append((offset, data.dtype, data.nbytes))
    spool.write(memoryview(data).cast("B"))


def _collect(chunks, layouts, spool, file, stream, direct):
    """Stream fixed-width showers and retain one shared spool for growing tables."""
    count_offset = 0
    single_batch = isinstance(chunks, (list, tuple)) and len(chunks) == 1
    for name, table in _tables(chunks):
        layout, data = _register_table(table, layouts)
        if (
            direct
            and name == "SHOWERS"
            and all(data.dtype[k].kind != "S" for k in data.dtype.names)
        ):
            if not count_offset:
                count_offset = _start_showers(file, stream, layout)
            stream.write(_fits_rows(data, layout["dtype"]))
        elif len(data):
            if name == "FILE_INFO" or (single_batch and name != "TRIGGERS"):
                layout["chunks"].append(data)
            else:
                _buffer_chunk(spool, layout, data)
    if not layouts:
        raise ValueError("Cannot publish a FITS file without tables.")
    return count_offset


def _finish_stream(stream, layouts, spool, documents, extras, count_offset):
    if count_offset:
        showers = layouts["SHOWERS"]
        _pad(stream, showers["rows"] * showers["dtype"].itemsize)
    else:
        fits.HDUList([fits.PrimaryHDU(), *documents, *extras]).writeto(stream)
    for name, layout in layouts.items():
        if not (count_offset and name == "SHOWERS"):
            _write_extension(stream, name, layout, spool)
    if count_offset:
        # Metadata HDUs contain exactly one unscaled vector of UTF-8 bytes.
        for document in documents:
            stream.write(document.header.tostring().encode("ascii"))
            stream.write(document.data.tobytes())
            _pad(stream, document.data.nbytes)


def _validate_output(path, suffix, layouts, documents, extras):
    """Check headers, metadata and payload lengths in one sequential pass."""
    opener = {".zst": zstd.open, ".gz": gzip.open}.get(suffix, open)
    expected = {name: _table_header(name, layout) for name, layout in layouts.items()}
    metadata = {doc.name: doc for doc in documents}
    with opener(path, "rb") as stream:
        headers = iter_fits_headers(stream)
        if not next(headers, {}).get("SIMPLE"):
            raise ValueError(f"Invalid primary FITS header in {path}.")
        count = 0
        for header in headers:
            count += 1
            name = header.get("EXTNAME")
            if name in expected and header != expected.pop(name):
                raise ValueError(f"Invalid output table '{name}'.")
            if name in metadata:
                document = metadata.pop(name)
                if (
                    header != document.header
                    or stream.read(header.data_size) != document.data.tobytes()
                ):
                    raise ValueError(f"Invalid output metadata '{name}'.")
                metadata_from_hdu(document)
        if expected or metadata or count != len(layouts) + len(documents) + len(extras):
            raise ValueError(f"Unexpected FITS extensions in {path}.")


def write_table_chunks(
    table_chunks,
    output_file,
    overwrite_existing=True,
    metadata_documents=None,
    activity_id=None,
    extra_hdus=None,
    tmpdir=None,
):
    """Stream table chunks, finalize metadata and atomically publish verified FITS output.

    Each item of ``table_chunks`` is either a single table or a list of tables that share
    the same ``EXTNAME`` values across chunks. Tables with the same name are concatenated.
    Spill buffered rows above 32 MiB into ``tmpdir``, configured worker scratch,
    or the output directory, in that order. The incomplete output stays beside its target.
    """
    output_file = Path(output_file)
    validate_table_path(output_file)
    if not overwrite_existing and output_file.exists():
        raise FileExistsError(f"Output file {output_file} already exists.")
    activity = ""
    if activity_id is not None:
        activity = str(activity_id).replace("/", "_").replace("\\", "_") + "-"
    incomplete = output_file.with_name(
        f"{output_file.name}{INCOMPLETE_SUFFIX}{activity}{general.get_uuid()}"
    )
    scratch = tmpdir or os.environ.get("SIMTOOLS_WORKER_SCRATCH_DIRECTORY") or output_file.parent
    layouts = {}
    extras = list(extra_hdus or [])
    suffix = output_file.suffix.lower()
    with (
        _discard_corrupt_attempt(incomplete),
        incomplete.open("wb") as file,
        tempfile.SpooledTemporaryFile(max_size=SPOOL_LIMIT, dir=scratch) as spool,
    ):
        with _output_stream(file, suffix) as stream:
            count_offset = _collect(
                table_chunks, layouts, spool, file, stream, suffix == ".zst" and not extras
            )
            names = set(layouts) | {hdu.name for hdu in extras}
            payload = metadata_documents() if callable(metadata_documents) else metadata_documents
            documents = list(_metadata_hdus(payload, names))
            _finish_stream(stream, layouts, spool, documents, extras, count_offset)
        if count_offset:
            _seal_showers(file, layouts["SHOWERS"], count_offset)
    _validate_output(incomplete, suffix, layouts, documents, extras)
    _publish(incomplete, output_file, overwrite_existing)


def _publish(incomplete, output_file, overwrite_existing):
    """Move validated output to its target; without overwrite, never replace an existing file."""
    if overwrite_existing:
        incomplete.replace(output_file)
        return
    try:
        output_file.hardlink_to(incomplete)
    except FileExistsError as exc:
        raise FileExistsError(f"Output file {output_file} already exists.") from exc
    finally:
        incomplete.unlink()
