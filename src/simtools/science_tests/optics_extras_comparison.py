"""Add D68, photon arrival times and incidence angles to the optics comparison.

The tables ``results/optics_extras_*.ecsv`` are written by
``simtools-validate-optics --optics_extras``. All limits are advisory. Metrics without a
limit are recorded only.
"""

from pathlib import Path

import numpy as np

from simtools.io import science_products
from simtools.visualization import plot_science_comparison as plots

TABLE_PATTERN = "results/optics_extras_*.ecsv"
# Relative limit of the arrival-time RMS; absolute limits of the delay [ns] and of the mean
# incidence angles [deg].
DEFAULT_TOLERANCES = {"time_rms": 0.03, "time_delay": 0.05, "incidence_mean": 0.05}
_RELATIVE = ("time_rms",)
# Written for every telescope; the secondary-mirror incidence angles only for dual-mirror
# telescopes.
REQUIRED_METRICS = (
    "d68",
    "time_rms",
    "time_delay",
    "incidence_focal_mean",
    "incidence_focal_rms",
    "incidence_primary_mean",
    "incidence_primary_rms",
)


def add(args, tolerances, result, pdf_pages):
    """Add the changes of the additional optics quantities to each compared telescope.

    A telescope without the table on either side is marked ``no_reference``.

    Parameters
    ----------
    args : dict
        Application arguments (baseline and candidate paths and labels).
    tolerances : dict
        Advisory limits overriding ``DEFAULT_TOLERANCES``.
    result : dict
        Comparison result with one entry per telescope; updated in place.
    pdf_pages : PDF report object
        Open PDF report.
    """
    limits = DEFAULT_TOLERANCES | tolerances
    for telescope, comparison in result["comparisons"].items():
        files = [
            sorted((Path(args[f"{side}_path"]) / telescope).glob(TABLE_PATTERN))
            for side in ("baseline", "candidate")
        ]
        if not all(files):
            comparison["extras_status"] = "no_reference"
            continue
        changes, messages = _compare_files(files, limits)
        comparison["extras_status"] = "incomplete" if messages else "complete"
        comparison["changes"].update(changes)
        for message in messages:
            comparison["status"] = "incomplete"
            comparison["diagnostics"].append(message)
            result["diagnostics"].append(f"{telescope}: {message}")
        title = f"{telescope}: {args['baseline_label']} vs {args['candidate_label']}"
        _plot(changes, title, pdf_pages)


def _compare_files(files, limits):
    """Return the changes between the baseline and candidate tables, and messages."""
    try:
        tables = [_read(found) for found in files]
    except (OSError, ValueError) as exc:
        return {}, [f"Cannot read optics extras: {exc}"]
    return _changes(*tables, limits)


def _read(files):
    if len(files) != 1:
        raise ValueError(f"Expected one table matching {TABLE_PATTERN}, found {len(files)}.")
    return science_products.read_optics_extras_file(files[0])


def _limit_name(column):
    """Return the tolerance name of a table column, None if it is recorded only."""
    if column.startswith("incidence_") and column.endswith("_mean"):
        return "incidence_mean"
    return column if column in DEFAULT_TOLERANCES else None


def _changes(baseline, candidate, limits):
    """Return the changes per quantity and offset, and messages on missing values."""
    changes, missing = {}, _missing_columns(baseline, candidate)
    for offset in sorted(baseline.keys() | candidate.keys()):
        name = f"off_x={offset[0]:g} deg, off_y={offset[1]:g} deg"
        if offset not in baseline or offset not in candidate:
            side = "baseline" if offset not in baseline else "candidate"
            missing.append(f"Optics extras: off-axis angle ({name}) missing in {side}.")
            continue
        found, invalid = _changes_at(offset, baseline[offset], candidate[offset], limits)
        changes.update(found)
        missing.extend(f"{column} ({name}): value is not finite." for column in invalid)
    return changes, missing


def _missing_columns(baseline, candidate):
    """Return messages on required metrics missing on either side and on asymmetric metrics."""
    columns = {
        "baseline": set().union(*baseline.values()),
        "candidate": set().union(*candidate.values()),
    }
    messages = []
    for column in sorted(columns["baseline"] | columns["candidate"] | set(REQUIRED_METRICS)):
        absent = [side for side, found in columns.items() if column not in found]
        required = column in REQUIRED_METRICS
        if absent and (required or len(absent) == 1):
            messages.append(f"Optics extras: column {column} missing in {' and '.join(absent)}.")
    return messages


def _changes_at(offset, baseline, candidate, limits):
    """Return the changes at one off-axis angle and the quantities without finite values."""
    name = f"off_x={offset[0]:g} deg, off_y={offset[1]:g} deg"
    changes, invalid = {}, []
    for column in sorted(baseline.keys() & candidate.keys()):
        # The delay is zero by construction on axis.
        if column == "time_delay" and not any(offset):
            continue
        before, after = baseline[column], candidate[column]
        if np.isfinite(before) and np.isfinite(after):
            changes[f"{column} ({name})"] = _change(column, offset, before, after, limits)
        else:
            invalid.append(column)
    return changes, invalid


def _change(column, offset, before, after, limits):
    limit_name = _limit_name(column)
    tolerance = limits.get(limit_name)
    relative = (after - before) / before if before else None
    value = relative if limit_name in _RELATIVE else after - before
    return {
        "metric": column,
        "offset_deg": list(offset),
        "baseline": before,
        "candidate": after,
        "unit": science_products.optics_extras_unit(column).to_string(),
        "absolute": after - before,
        "relative": relative,
        "tolerance": tolerance,
        "advisory": bool(None not in (tolerance, value) and abs(value) > tolerance),
    }


def _plot(changes, title, pdf_pages):
    """Add the page of differences versus off-axis angle of the quantities with a limit."""
    curves = {}
    for change in changes.values():
        if change["tolerance"] is None:
            continue
        metric = change["metric"]
        relative = _limit_name(metric) in _RELATIVE
        value = change["relative"] if relative else change["absolute"]
        if value is None:
            continue
        label = f"{metric} ({'relative' if relative else change['unit']})"
        curve = curves.setdefault(label, (change["tolerance"], []))
        curve[1].append((float(np.hypot(*change["offset_deg"])), value))
    if curves:
        plots.plot_offset_differences(curves, title, pdf_pages)
