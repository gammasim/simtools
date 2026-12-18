"""IO operations on astropy tables."""

import json
import shutil
from compression import zstd
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table

from simtools.utils import value_conversion

INCOMPLETE_SUFFIX = ".incomplete-"
FITS_SUFFIXES = (".fits", ".fits.gz", ".fits.zst")


def group_table_rows(table, column_names):
    """Group astropy table rows by one or more columns.

    Parameters
    ----------
    table : astropy.table.Table
        Table to group.
    column_names : str or sequence[str]
        Column name or names used for grouping.

    Returns
    -------
    dict
        Mapping from group key to grouped sub-table. Single-column grouping returns
        scalar keys, multi-column grouping returns tuple keys.
    """
    column_names = value_conversion.ensure_list(column_names)
    if len(table) == 0:
        return {}

    grouped = table.group_by(column_names)
    grouped_rows = {}
    group_indices = grouped.groups.indices
    for group_index, start in enumerate(group_indices[:-1]):
        stop = group_indices[group_index + 1]
        key_row = grouped.groups.keys[group_index]
        if len(column_names) == 1:
            key = key_row[column_names[0]]
        else:
            key = tuple(key_row[name] for name in column_names)
        grouped_rows[key] = grouped[start:stop]
    return grouped_rows


@contextmanager
def open_fits(file):
    """Open FITS HDUs, spooling Zstandard streams to seekable worker-local scratch."""
    if isinstance(file, fits.HDUList):
        yield file
        return
    path = Path(file)
    with TemporaryDirectory() as scratch:
        if path.name.lower().endswith(".zst") or ".zst" + INCOMPLETE_SUFFIX in path.name.lower():
            unpacked = Path(scratch) / "product.fits"
            try:
                with zstd.open(path, "rb") as source, unpacked.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024**2)
            except (zstd.ZstdError, EOFError) as exc:
                raise OSError(f"Invalid Zstandard FITS stream in '{path}': {exc}") from exc
            path = unpacked
        with fits.open(path, uint=True, character_as_bytes=True) as hdus:
            yield hdus


def validate_table_path(path):
    """Raise ValueError if the path does not have a supported FITS table suffix."""
    if not str(path).lower().endswith(FITS_SUFFIXES):
        raise ValueError(f"Unsupported file type: {path}")


def iter_fits_headers(stream):
    """Yield each FITS header, consuming unread payload and padding in bounded blocks."""
    while stream.peek(1):
        header = fits.Header.fromfile(stream)
        end = stream.tell() + header.data_size_padded
        yield header
        while stream.tell() < end:
            if not stream.read(min(1024**2, end - stream.tell())):
                raise OSError("Truncated FITS payload or padding.")
        if stream.tell() != end:
            raise OSError("Invalid FITS payload size.")


def read_event_counts(file):
    """Return shower and trigger counts from binary table headers without loading rows."""
    if not isinstance(file, fits.HDUList) and Path(file).suffix.lower() == ".zst":
        try:
            with zstd.open(file, "rb") as stream:
                counts = {
                    header["EXTNAME"].upper(): header["NAXIS2"]
                    for header in iter_fits_headers(stream)
                    if header.get("XTENSION") == "BINTABLE" and "EXTNAME" in header
                }
        except (zstd.ZstdError, EOFError) as exc:
            raise OSError(f"Invalid Zstandard FITS stream in '{file}': {exc}") from exc
    else:
        with open_fits(file) as hdus:
            counts = {
                hdu.name: hdu.header["NAXIS2"] for hdu in hdus if isinstance(hdu, fits.BinTableHDU)
            }
    return counts["SHOWERS"], counts.get("TRIGGERS", 0)


def read_table_list(input_file, table_names, include_indexed_tables=False):
    """Find named binary tables, optionally including numeric suffixes."""
    if not isinstance(input_file, fits.HDUList):
        validate_table_path(input_file)
    result = {name: [] for name in table_names}
    with open_fits(input_file) as hdus:
        for hdu in hdus:
            if not isinstance(hdu, fits.BinTableHDU):
                continue
            base, _, suffix = hdu.name.rpartition("_")
            if hdu.name in result:
                result[hdu.name].append(hdu.name)
            elif include_indexed_tables and base in result and suffix.isdigit():
                result[base].append(hdu.name)
    return result


def _read_table(hdu, columns, rows=None):
    """Apply unsigned scaling before copying only requested fields out of the mapping."""
    if not isinstance(hdu, fits.BinTableHDU):
        raise ValueError(f"Expected binary table '{hdu.name}'.")
    fields = hdu.columns.names if columns is None else columns
    missing = [key for key in fields if key not in hdu.columns.names]
    if missing:
        raise KeyError(f"Columns {missing} not found in table '{hdu.name}'.")
    table = Table(meta={"EXTNAME": hdu.name})
    data = hdu.data if rows is None else hdu.data[rows]
    for key in fields:
        values = data[key]
        table[key] = values.astype(str) if values.dtype.kind == "S" else values
        if unit := hdu.columns[key].unit:
            table[key].unit = u.Unit(unit, format="fits")
    return table


def iter_table_chunks(hdu, chunk_size=100_000):
    """Read bounded row slices before unsigned scaling, including one slice for empty tables."""
    for start in range(0, max(1, hdu.header["NAXIS2"]), chunk_size):
        yield _read_table(hdu, None, slice(start, start + chunk_size))


def read_tables(file, table_names, table_columns=None):
    """Read named FITS tables with optional per-table column selections."""
    if not isinstance(file, fits.HDUList):
        validate_table_path(file)
    with open_fits(file) as hdus:
        return {
            name: _read_table(hdus[name], (table_columns or {}).get(name)) for name in table_names
        }


def metadata_from_hdu(hdu):
    """Decode a single UTF-8 JSON vector, checking the recorded byte length."""
    if not isinstance(hdu, fits.BinTableHDU) or hdu.header["NAXIS2"] != 1:
        raise ValueError(f"Metadata document '{hdu.name}' must contain one record.")
    if (
        hdu.header.get("ENCODING") != "UTF-8"
        or hdu.header.get("CODEC") != "NONE"
        or hdu.columns.names != ["JSON"]
    ):
        raise ValueError(f"Invalid metadata encoding for '{hdu.name}'.")
    data = np.asarray(hdu.data["JSON"][0]).tobytes()
    if hdu.header.get("JSONLEN") != len(data):
        raise ValueError(f"Invalid metadata length for '{hdu.name}'.")
    return json.loads(data.decode("utf-8"))


def read_metadata_document(file, document_name):
    """Read one named JSON document from a FITS product."""
    with open_fits(file) as hdus:
        if document_name not in hdus:
            raise KeyError(f"Metadata document '{document_name}' not found in {file}.")
        return metadata_from_hdu(hdus[document_name])
