"""Compare and report optics ray-tracing results (PSF, effective area and focal length).

A result directory holds one subdirectory per telescope, each the output path of
``simtools-validate-optics`` with the field-angle table ``results/ray_tracing_*.ecsv``.
"""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import QTable

from simtools.visualization import plot_science_comparison as plots

TABLE_PATTERN = "results/ray_tracing_*.ecsv"
NO_REFERENCE = "no_reference"
COMPLETE = "complete"
INCOMPLETE = "incomplete"
DEFAULT_TOLERANCES = {"d80": 0.02, "eff_area": 0.005, "eff_flen": 0.0005}
# Metric name: table column, unit of the compared values.
_METRICS = {
    "d80": ("psf_cm", u.cm),
    "eff_area": ("eff_area", u.m**2),
    "eff_flen": ("eff_flen", u.cm),
}
_OFFSET_DECIMALS = 5
_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_TELESCOPES = "telescopes"
_STATUS = "status"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"
_CHANGES = "changes"


def compare(args, tolerances, result, pdf_pages):
    """Compare optics results telescope by telescope and off-axis angle by angle.

    Parameters
    ----------
    args : dict
        Application arguments.
    tolerances : dict
        Advisory relative tolerances overriding ``DEFAULT_TOLERANCES``.
    result : dict
        Comparison result to be filled. The status is set to ``no_reference`` if the
        baseline directory does not exist.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    bool
        True if all telescopes and off-axis angles are compared.

    Raises
    ------
    ValueError
        Unknown tolerance name or no telescope directories.
    """
    unknown = sorted(set(tolerances) - set(DEFAULT_TOLERANCES))
    if unknown:
        raise ValueError(f"Tolerance given for unknown metric(s): {', '.join(unknown)}.")
    tolerances = DEFAULT_TOLERANCES | tolerances
    baseline_path, candidate_path = Path(args[_BASELINE_PATH]), Path(args[_CANDIDATE_PATH])
    if not baseline_path.exists():
        result[_STATUS] = NO_REFERENCE
        result[_DIAGNOSTICS].append(f"No reference results: {baseline_path} does not exist.")
        plots.plot_notice(result[_DIAGNOSTICS][-1], pdf_pages)
        return False

    telescopes = args[_TELESCOPES] or sorted(
        {child.name for path in (baseline_path, candidate_path) for child in _subdirectories(path)}
    )
    if not telescopes:
        raise ValueError(f"No telescope directories in {baseline_path} or {candidate_path}.")
    labels = (args["baseline_label"], args["candidate_label"])
    for telescope in telescopes:
        comparison = _compare_telescope(
            baseline_path / telescope, candidate_path / telescope, tolerances
        )
        result[_COMPARISONS][telescope] = comparison
        result[_DIAGNOSTICS].extend(f"{telescope}: {text}" for text in comparison[_DIAGNOSTICS])
        if comparison[_CHANGES]:
            title = f"{telescope}: {labels[0]} vs {labels[1]}"
            _plot(comparison[_CHANGES], tolerances, title, pdf_pages)
    return not result[_DIAGNOSTICS]


def read_optics_table(directory):
    """Read the field-angle table of one telescope.

    Parameters
    ----------
    directory : str or pathlib.Path
        Output path of ``simtools-validate-optics`` for one telescope.

    Returns
    -------
    dict
        Metric values in the units of the comparison, keyed by (x, y) offset in degrees.

    Raises
    ------
    ValueError
        Missing or ambiguous table, missing column, incompatible unit or duplicate offset.
    """
    files = sorted(Path(directory).glob(TABLE_PATTERN))
    if len(files) != 1:
        raise ValueError(f"Expected one table matching {TABLE_PATTERN} in {directory}.")
    table = QTable.read(files[0], format="ascii.ecsv")
    missing = {"off_x", "off_y", *(column for column, _ in _METRICS.values())} - set(table.colnames)
    if missing:
        raise ValueError(f"Missing column(s) {', '.join(sorted(missing))} in {files[0]}.")
    off_x, off_y = (_values(table, column, u.deg) for column in ("off_x", "off_y"))
    values = {
        metric: _values(
            table,
            column,
            unit,
            # validate_optics writes the effective focal length in cm without a unit.
            default_unit=u.cm if metric == "eff_flen" else None,
        )
        for metric, (column, unit) in _METRICS.items()
    }
    rows = {}
    for index, offset in enumerate(zip(off_x, off_y, strict=True)):
        # Adding zero turns -0.0 into 0.0.
        key = tuple(float(np.round(angle, _OFFSET_DECIMALS)) + 0.0 for angle in offset)
        if key in rows:
            raise ValueError(f"Duplicate off-axis angle {key} in {files[0]}.")
        rows[key] = {metric: float(column[index]) for metric, column in values.items()}
    return rows


def _values(table, column, unit, default_unit=None):
    """Return a table column as numbers in the given unit."""
    data = table[column]
    data_unit = getattr(data, "unit", None) or default_unit
    if data_unit is None:
        raise ValueError(f"Column {column} has no unit.")
    values = np.asarray(getattr(data, "value", data), dtype=float)
    try:
        return values * data_unit.to(unit)
    except u.UnitConversionError as exc:
        raise ValueError(f"Column {column}: {exc}") from exc


def _subdirectories(path):
    """Return the subdirectories of a path, none if it is not a directory."""
    return [child for child in path.iterdir() if child.is_dir()] if path.is_dir() else []


def _compare_telescope(baseline_path, candidate_path, tolerances):
    """Compare the field-angle tables of one telescope."""
    diagnostics, changes, tables = [], {}, {}
    for side, path in (("baseline", baseline_path), ("candidate", candidate_path)):
        try:
            tables[side] = read_optics_table(path)
        except (OSError, ValueError) as exc:
            diagnostics.append(f"Cannot read {side} results: {exc}")
    if not diagnostics:
        for offset in sorted(set(tables["baseline"]) | set(tables["candidate"])):
            _compare_offset(offset, tables, tolerances, changes, diagnostics)
    return {
        _STATUS: INCOMPLETE if diagnostics else COMPLETE,
        _CHANGES: changes,
        _DIAGNOSTICS: diagnostics,
    }


def _compare_offset(offset, tables, tolerances, changes, diagnostics):
    """Add the metric changes, or the reasons for missing ones, at one off-axis angle."""
    name = f"off_x={offset[0]:g} deg, off_y={offset[1]:g} deg"
    missing = [side for side, rows in tables.items() if offset not in rows]
    if missing:
        diagnostics.append(f"Off-axis angle ({name}) missing in {missing[0]}.")
        return
    for metric, tolerance in tolerances.items():
        before = tables["baseline"][offset][metric]
        after = tables["candidate"][offset][metric]
        # Undefined on both sides, e.g. the effective focal length on axis.
        if np.isnan(before) and np.isnan(after):
            continue
        change = _change(metric, offset, before, after, tolerance)
        if change is None:
            diagnostics.append(f"{metric} ({name}): change is not finite.")
        else:
            changes[f"{metric} ({name})"] = change


def _change(metric, offset, before, after, tolerance):
    """Return the change of one metric at one offset, None if it is not finite."""
    if not (np.isfinite(before) and np.isfinite(after) and before):
        return None
    relative = (after - before) / before
    return {
        "metric": metric,
        "offset_deg": list(offset),
        "baseline": before,
        "candidate": after,
        "unit": _METRICS[metric][1].to_string(),
        "absolute": after - before,
        "relative": relative,
        "tolerance": tolerance,
        "advisory": bool(abs(relative) > tolerance),
    }


def _plot(changes, tolerances, title, pdf_pages):
    """Add the page of relative differences versus off-axis angle for one telescope."""
    curves = {
        metric: [
            (float(np.hypot(*change["offset_deg"])), 100 * change["relative"])
            for change in changes.values()
            if change["metric"] == metric
        ]
        for metric in tolerances
    }
    plots.plot_offset_changes(curves, tolerances, title, pdf_pages)
