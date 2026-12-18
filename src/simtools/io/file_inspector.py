"""Inspect simtools-related files and return structured summaries."""

import json
from importlib import import_module
from pathlib import Path

from astropy.io.fits import BinTableHDU, ImageHDU, PrimaryHDU
from astropy.table import Table

from simtools.io import ascii_handler
from simtools.io.file_type import (
    is_file_type,
    looks_like_text_file,
    matches_suffix,
    product_suffixes,
    validate_file_type,
)
from simtools.io.table_handler import metadata_from_hdu, open_fits

INSPECTORS = {
    "sim_telarray_output": ("simtools.simtel.file_inspector", "inspect_sim_telarray_file"),
    "production_sim_telarray": ("simtools.simtel.file_inspector", "inspect_sim_telarray_file"),
}


def inspect_file(file_path, max_entries=50, format_report=True, entry_name=None):
    """
    Inspect one supported file and return one or more reports.

    Parameters
    ----------
    file_path : str or Path
        Path to the file to inspect.
    max_entries : int, optional
        Maximum number of entries to include in collection-style summaries.
    format_report : bool, optional
        Return formatted strings instead of raw dictionaries.
    entry_name : str, optional
        Print one named FITS extension instead of the structure report.

    Returns
    -------
    list[str] or list[dict]
        Inspection reports. FITS trigger-histogram files may yield both a generic
        FITS report and a trigger-histogram-specific consistency report.
    """
    file_path = Path(file_path)
    max_entries = _normalize_max_entries(max_entries)
    if entry_name is not None:
        return [inspect_fits_entry(file_path, entry_name, max_entries)]
    inspector = _select_inspector(file_path)
    if inspector is not inspect_fits_file:
        return [inspector(file_path, max_entries=max_entries, format_report=format_report)]

    with open_fits(file_path) as hdus:
        reports = [_fits_report(hdus, file_path, max_entries, format_report)]
        trigger_histogram_report = _inspect_trigger_histogram_file(
            hdus, format_report=format_report
        )
        if trigger_histogram_report is not None:
            reports.append(trigger_histogram_report)
    return reports


def inspect_fits_file(file_path, max_entries=50, format_report=True):
    """Inspect the HDUs in one FITS product."""
    file_path = validate_file_type(file_path, "fits")
    with open_fits(file_path) as hdus:
        return _fits_report(hdus, file_path, max_entries, format_report)


def _fits_report(hdus, file_path, max_entries, format_report):
    """Describe an open product without re-reading its compressed stream."""
    entries = []
    for index, hdu in enumerate(hdus):
        entry = {"index": index, "name": hdu.name, "kind": _hdu_kind(hdu)}
        if isinstance(hdu, BinTableHDU):
            entry.update(rows=hdu.header["NAXIS2"], columns=hdu.columns.names)
        elif hdu.data is not None:
            entry["shape"] = tuple(hdu.data.shape)
        entries.append(entry)
    report = {
        "file_path": Path(file_path),
        "file_type": "fits",
        "hdu_count": len(entries),
        "entries": entries[:max_entries],
        "entries_truncated": _is_truncated(entries, max_entries),
    }
    return _format_fits_report(report) if format_report else report


def inspect_fits_entry(file_path, entry_name, max_entries=50):
    """Return the content of one named FITS extension."""
    file_path = validate_file_type(file_path, "fits")
    with open_fits(file_path) as hdus:
        try:
            hdu = hdus[entry_name]
        except KeyError as exc:
            raise KeyError(f"FITS extension '{entry_name}' not found in {file_path}.") from exc
        if _is_metadata_hdu(hdu):
            return json.dumps(metadata_from_hdu(hdu), indent=2, sort_keys=True)
        if isinstance(hdu, BinTableHDU):
            limit = _normalize_max_entries(max_entries)
            data = hdu.data[:limit]
            table = Table({name: data[name] for name in hdu.columns.names})
            return "\n".join(table.pformat(max_lines=-1, max_width=-1))
        return "" if hdu.data is None else str(hdu.data)


def inspect_json_or_yaml_file(file_path, max_entries=50, format_report=True):
    """Inspect one JSON or YAML file and return a report."""
    del max_entries
    suffix = Path(file_path).suffix.lower()
    file_path = validate_file_type(file_path, "json_or_yaml")
    data = ascii_handler.collect_data_from_file(file_path)
    report = {
        "file_path": Path(file_path),
        "file_type": "json" if suffix == ".json" else "yaml",
        "top_level_type": type(data).__name__,
        "top_level_keys": list(data.keys()) if isinstance(data, dict) else None,
        "item_count": len(data) if hasattr(data, "__len__") else None,
    }
    return _format_key_value_report(report) if format_report else report


def inspect_table_file(file_path, max_entries=50, format_report=True):
    """Inspect one tabular file and return a report."""
    file_path = validate_file_type(file_path, "table")
    table = Table.read(file_path)
    report = {
        "file_path": Path(file_path),
        "file_type": "fits" if str(file_path).lower().endswith((".fits", ".fits.gz")) else "ecsv",
        "row_count": len(table),
        "column_count": len(table.colnames),
        "columns": table.colnames[:max_entries],
        "columns_truncated": _is_truncated(table.colnames, max_entries),
    }
    return _format_table_report(report) if format_report else report


def inspect_text_file(file_path, max_entries=50, format_report=True):
    """Inspect one plain-text file and return a report."""
    file_path = Path(file_path)
    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    report = {
        "file_path": file_path,
        "file_type": "text",
        "line_count": len(lines),
        "preview_lines": lines[:max_entries],
        "preview_truncated": _is_truncated(lines, max_entries),
    }
    return _format_text_report(report) if format_report else report


def inspect_sim_telarray_file(file_path, max_entries=50, format_report=True):
    """Inspect one sim_telarray file and return a report."""
    module = import_module("simtools.simtel.file_inspector")
    return module.inspect_sim_telarray_file(
        file_path,
        max_entries=max_entries,
        format_report=format_report,
    )


def _select_inspector(file_path):
    """Return the inspector function appropriate for the file path."""
    inspector = _select_product_inspector(file_path)
    if inspector is not None:
        return inspector
    if is_file_type(file_path, "fits"):
        return inspect_fits_file
    if is_file_type(file_path, "json_or_yaml"):
        return inspect_json_or_yaml_file
    if is_file_type(file_path, "table"):
        return inspect_table_file
    if looks_like_text_file(file_path):
        return inspect_text_file
    raise ValueError(f"Unsupported file type for inspection: {file_path.suffix or '<no suffix>'}.")


def _select_product_inspector(file_path):
    """Load the inspector registered for a matching file product."""
    for product, (module_name, inspector_name) in INSPECTORS.items():
        if matches_suffix(file_path, product_suffixes(product)):
            module = import_module(module_name)
            return getattr(module, inspector_name)
    return None


def _inspect_trigger_histogram_file(file_path, format_report=True):
    """Import and run trigger-histogram inspection lazily to avoid import cycles."""
    module = import_module("simtools.production_configuration.trigger_histograms")
    return module.inspect_trigger_histogram_file(file_path, format_report=format_report)


def _normalize_max_entries(max_entries):
    """Normalize max_entries so non-positive values disable truncation."""
    if max_entries is None or max_entries <= 0:
        return None
    return max_entries


def _is_metadata_hdu(hdu):
    """Return whether an HDU is a UTF-8 JSON metadata document (binary table)."""
    return isinstance(hdu, BinTableHDU) and hdu.header.get("ENCODING") == "UTF-8"


def _hdu_kind(hdu):
    """Return the kind label used in FITS structure reports."""
    if isinstance(hdu, PrimaryHDU):
        return "primary"
    if isinstance(hdu, ImageHDU):
        return "image"
    return "table"


def _is_truncated(values, max_entries):
    """Return whether a collection exceeds the configured preview limit."""
    return max_entries is not None and len(values) > max_entries


def _format_fits_report(report):
    """Format a FITS extension report."""
    lines = [
        f"File: {report['file_path']}",
        "Detected file type: fits",
        f"HDUs ({report['hdu_count']}):",
    ]
    for entry in report["entries"]:
        details = f"{entry['index']}: {entry['name']} [{entry['kind']}]"
        if "rows" in entry:
            details += f" rows={entry['rows']} columns={entry['columns']}"
        elif "shape" in entry:
            details += f" shape={entry['shape']}"
        lines.append(details)
    if report["entries_truncated"]:
        lines.append("- ... output truncated ...")
    return "\n".join(lines)


def _format_key_value_report(report):
    """Format a generic key-value inspection report."""
    lines = [
        f"File: {report['file_path']}",
        f"Detected file type: {report['file_type']}",
    ]
    for key, value in report.items():
        if key in {"file_path", "file_type"}:
            continue
        if value is None:
            continue
        lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _format_table_report(report):
    """Format a tabular-file inspection report."""
    lines = [
        f"File: {report['file_path']}",
        f"Detected file type: {report['file_type']}",
        f"Rows: {report['row_count']}",
        f"Columns ({report['column_count']}): {', '.join(report['columns'])}",
    ]
    if report["columns_truncated"]:
        lines.append("Column list truncated.")
    return "\n".join(lines)


def _format_text_report(report):
    """Format a plain-text inspection report."""
    lines = [
        f"File: {report['file_path']}",
        f"Detected file type: {report['file_type']}",
        f"Lines: {report['line_count']}",
        f"Preview ({len(report['preview_lines'])} lines):",
    ]
    lines.extend(f"- {line}" for line in report["preview_lines"])
    if report["preview_truncated"]:
        lines.append("- ... output truncated ...")
    return "\n".join(lines)
