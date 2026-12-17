"""Stream named FITS tables and JSON documents into a non-seekable Zstandard, gzip or FITS product.

Table chunks are staged on disk as NumPy files first, so that the final row count is known
before each binary table header is written. The product is published under its final name
only after it has been reopened and checked.
"""

import gzip
import json
from compression import zstd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from astropy.table import Table

from simtools.io import ascii_handler
from simtools.io.ascii_handler import to_builtin
from simtools.io.table_handler import (
    INCOMPLETE_SUFFIX,
    metadata_from_hdu,
    open_fits,
    validate_table_path,
)
from simtools.utils import general

FITS_BLOCK_SIZE = 2880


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
        if column.dtype.kind == "O" and not all(isinstance(v, str | bytes) for v in column):
            raise TypeError(f"Object-dtype column '{name}' contains non-string or missing values.")
        if column.dtype.kind in "UO":
            table[name] = np.asarray(column).astype("S")
    return table.as_array()


def _stage_table(table, layouts, directory):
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
    if len(data):
        path = directory / f"{list(layouts).index(name)}-{len(layout['chunks'])}.npy"
        np.save(path, data, allow_pickle=False)
        layout["chunks"].append(path)


def _stage_chunks(chunks, directory):
    """Keep empty tables and reject duplicate names within a batch."""
    layouts = {}
    for chunk in chunks:
        seen = set()
        for table in [chunk] if isinstance(chunk, Table) else chunk:
            name = table.meta.get("EXTNAME")
            if not name:
                raise ValueError("Cannot write table without an 'EXTNAME' metadata value.")
            if name.upper() in seen:
                raise ValueError(f"Duplicate output table name '{name}'.")
            seen.add(name.upper())
            _stage_table(table, layouts, directory)
    if not layouts:
        raise ValueError("Cannot publish a FITS file without tables.")
    return layouts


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


def _write_extension(stream, name, layout):
    """Write a binary table header with the final row count, then the staged rows."""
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
    stream.write(header.tostring().encode("ascii"))

    for path in layout["chunks"]:
        stream.write(_fits_rows(np.load(path, allow_pickle=False), dtype))
    stream.write(bytes((-layout["rows"] * dtype.itemsize) % FITS_BLOCK_SIZE))


def _output_stream(path, output_file):
    """Select the compression of the final path for the temporary sibling."""
    suffix = output_file.suffix.lower()
    if suffix == ".zst":
        return zstd.open(path, "wb", level=1)
    if suffix == ".gz":
        return gzip.open(path, "wb")
    return path.open("wb")


def _validate_output(path, layouts, documents, extras):
    """Reopen the completed stream and check its structure before exposing it."""
    with open_fits(path) as hdus:
        hdus.verify("exception")
        if len(hdus) != 1 + len(layouts) + len(documents) + len(extras):
            raise ValueError(f"Unexpected FITS extension count in {path}.")
        for name, layout in layouts.items():
            hdu = hdus[name]
            if (
                hdu.header["NAXIS2"] != layout["rows"]
                or tuple(hdu.columns.names) != layout["dtype"].names
            ):
                raise ValueError(f"Invalid output table '{name}'.")
        for document in documents:
            metadata_from_hdu(hdus[document.name])


def write_table_chunks(
    table_chunks,
    output_file,
    overwrite_existing=True,
    metadata_documents=None,
    activity_id=None,
    extra_hdus=None,
):
    """Stage table chunks, finalize metadata and atomically publish verified FITS output.

    Each item of ``table_chunks`` is either a single table or a list of tables that share
    the same ``EXTNAME`` values across chunks. Tables with the same name are concatenated.
    """
    output_file = Path(output_file)
    validate_table_path(output_file)
    if output_file.exists() and not overwrite_existing:
        raise FileExistsError(f"Output file {output_file} already exists.")
    activity = ""
    if activity_id is not None:
        activity = str(activity_id).replace("/", "_").replace("\\", "_") + "-"
    incomplete = output_file.with_name(
        f"{output_file.name}{INCOMPLETE_SUFFIX}{activity}{general.get_uuid()}"
    )
    with TemporaryDirectory() as directory, _output_stream(incomplete, output_file) as stream:
        layouts = _stage_chunks(table_chunks, Path(directory))
        extras = list(extra_hdus or [])
        names = set(layouts) | {hdu.name for hdu in extras}
        payload = metadata_documents() if callable(metadata_documents) else metadata_documents
        documents = list(_metadata_hdus(payload, names))
        fits.HDUList([fits.PrimaryHDU(), *documents, *extras]).writeto(stream)
        for name, layout in layouts.items():
            _write_extension(stream, name, layout)
    _validate_output(incomplete, layouts, documents, extras)
    incomplete.replace(output_file)
