"""IO operations on astropy tables."""

import gzip
import json
import logging
import shutil
from compression import zstd
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table

from simtools.io import ascii_handler
from simtools.io.ascii_handler import to_builtin
from simtools.utils import general, value_conversion

_logger = logging.getLogger(__name__)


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
    path = Path(file)
    with TemporaryDirectory() as scratch:
        if path.name.lower().endswith(".zst") or ".zst.incomplete-" in path.name.lower():
            unpacked = Path(scratch) / "product.fits"
            try:
                with zstd.open(path, "rb") as source, unpacked.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024**2)
            except (zstd.ZstdError, EOFError) as exc:
                raise OSError(f"Invalid Zstandard FITS stream in '{path}': {exc}") from exc
            path = unpacked
        with fits.open(path, uint=True, character_as_bytes=True) as hdus:
            yield hdus


def read_table_file_type(input_files):
    """Return FITS for supported table paths, rejecting empty or unsupported inputs."""
    if not input_files:
        raise ValueError("No input files provided.")
    for path in value_conversion.ensure_list(input_files):
        if not str(path).lower().endswith((".fits", ".fits.gz", ".fits.zst")):
            raise ValueError(f"Unsupported file type: {path}")
    return "FITS"


def read_event_counts(file):
    """Return shower and trigger counts from binary table headers without loading rows."""
    with open_fits(file) as hdus:
        counts = {
            hdu.name: hdu.header["NAXIS2"] for hdu in hdus if isinstance(hdu, fits.BinTableHDU)
        }
    return counts["SHOWERS"], counts.get("TRIGGERS", 0)


def read_table_list(input_file, table_names, include_indexed_tables=False):
    """Find named binary tables, optionally including numeric suffixes."""
    read_table_file_type(input_file)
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


def _read_table(hdu, columns):
    """Apply unsigned scaling before copying only requested fields out of the mapping."""
    if not isinstance(hdu, fits.BinTableHDU):
        raise ValueError(f"Expected binary table '{hdu.name}'.")
    fields = hdu.columns.names if columns is None else columns
    missing = [key for key in fields if key not in hdu.columns.names]
    if missing:
        raise KeyError(f"Columns {missing} not found in table '{hdu.name}'.")
    table = Table(meta={"EXTNAME": hdu.name})
    for key in fields:
        values = hdu.data[key]
        table[key] = values.astype(str) if values.dtype.kind == "S" else values
        if unit := hdu.columns[key].unit:
            table[key].unit = u.Unit(unit, format="fits")
    return table


def read_tables(file, table_names, file_type=None, table_columns=None):
    """Read named FITS tables with optional per-table column selections."""
    if (file_type or read_table_file_type(file)) != "FITS":
        raise ValueError(f"Unsupported file format: {file_type}. Expected FITS.")
    with open_fits(file) as hdus:
        return {
            name: _read_table(hdus[name], (table_columns or {}).get(name)) for name in table_names
        }


def read_table_from_fits(file, table_name, columns=None):
    """Read one FITS binary table, optionally selecting columns."""
    return read_tables(file, [table_name], table_columns={table_name: columns})[table_name]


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


def _write_extension(stream, name, layout):
    """Serialize each bounded slice with Astropy, padding only the complete extension."""
    for index, path in enumerate(layout["chunks"] or [None]):
        data = (
            np.load(path, allow_pickle=False).astype(layout["dtype"], copy=False)
            if path
            else np.empty(0, dtype=layout["dtype"])
        )
        hdu = fits.BinTableHDU.from_columns(data, name=name, character_as_bytes=True)
        for key, unit in layout["units"].items():
            hdu.columns[key].unit = unit
        with BytesIO() as buf:
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buf)
            buf.seek(0)
            fits.Header.fromfile(buf)
            header = fits.Header.fromfile(buf)
            if header["PCOUNT"] or header["NAXIS1"] != data.dtype.itemsize:
                raise ValueError(f"Expected fixed-width, packed rows in '{name}'.")
            if index == 0:
                header["NAXIS2"] = layout["rows"]
                stream.write(header.tostring().encode("ascii"))
            stream.write(buf.read(data.nbytes))
    stream.write(bytes((-layout["rows"] * layout["dtype"].itemsize) % 2880))


def _output_stream(path, output_file):
    """Select the compression of the final path for the temporary sibling."""
    suffix = output_file.suffix.lower()
    if suffix == ".zst":
        return zstd.open(path, "wb", level=1)
    if suffix == ".gz":
        return gzip.open(path, "wb")
    return path.open("wb")


def _validate_output(path, layouts, documents, extras):
    """Reopen the completed stream before exposing it under the final name."""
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
            stored = hdus[document.name]
            metadata_from_hdu(stored)
            np.testing.assert_array_equal(stored.data["JSON"], document.data["JSON"])
        for extra in extras:
            _validate_extra(hdus, extra)
        _validate_file_ids(hdus)


def _validate_extra(hdus, extra):
    """Check each indexed image and table against its original values."""
    stored = hdus[extra.name, extra.ver]
    if isinstance(extra, fits.BinTableHDU):
        for key in extra.columns.names:
            np.testing.assert_array_equal(
                stored.data[key], extra.data[key].astype(stored.data[key].dtype)
            )
    else:
        np.testing.assert_array_equal(stored.data, extra.data)


def _validate_file_ids(hdus):
    """Check reduced-event references without materializing all event columns."""
    if "FILE_INFO" not in hdus or "file_id" not in hdus["FILE_INFO"].columns.names:
        return
    ids = hdus["FILE_INFO"].data["file_id"]
    for name in ("SHOWERS", "TRIGGERS"):
        if name in hdus and "file_id" in hdus[name].columns.names:
            data = hdus[name].data
            for start in range(0, len(data), 100_000):
                if not np.isin(data[start : start + 100_000]["file_id"], ids).all():
                    raise ValueError(f"Unknown file_id in '{name}'.")


def write_tables(
    tables,
    output_file,
    overwrite_existing=True,
    file_type=None,
    metadata_documents=None,
    extra_hdus=None,
):
    """Publish named tables, JSON documents and optional histogram extensions together."""
    if (file_type or read_table_file_type(output_file)) != "FITS":
        raise ValueError(f"Unsupported file format: {file_type}. Expected FITS.")
    values = tables.values() if isinstance(tables, dict) else tables
    write_table_chunks(
        [values], output_file, overwrite_existing, metadata_documents, extra_hdus=extra_hdus
    )


def write_table_chunks(
    table_chunks,
    output_file,
    overwrite_existing=True,
    metadata_documents=None,
    activity_id=None,
    extra_hdus=None,
):
    """Stage table chunks, finalize metadata and atomically publish verified FITS output."""
    output_file = Path(output_file)
    read_table_file_type(output_file)
    if output_file.exists() and not overwrite_existing:
        raise FileExistsError(f"Output file {output_file} already exists.")
    activity = ""
    if activity_id is not None:
        activity = str(activity_id).replace("/", "_").replace("\\", "_") + "-"
    incomplete = output_file.with_name(
        f"{output_file.name}.incomplete-{activity}{general.get_uuid()}"
    )
    try:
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
    except Exception:
        _logger.exception(
            f"Failed to publish '{output_file}'. Incomplete output at '{incomplete}'."
        )
        raise
