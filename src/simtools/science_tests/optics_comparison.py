"""Compare and report optics ray-tracing results (PSF, effective area and focal length).

D68, arrival times and incidence angles are added by ``optics_extras_comparison``.

A result directory holds one subdirectory per telescope, each the output path of
``simtools-validate-optics`` with the field-angle table ``results/ray_tracing_*.ecsv``.
"""

from pathlib import Path

import numpy as np

from simtools.io import science_products
from simtools.science_tests import comparison_io, optics_extras_comparison
from simtools.visualization import plot_science_comparison as plots

TABLE_PATTERN = "results/ray_tracing_*.ecsv"
COMPLETE = comparison_io.COMPLETE
INCOMPLETE = comparison_io.INCOMPLETE
NO_REFERENCE = comparison_io.NO_REFERENCE
DEFAULT_TOLERANCES = {"d80": 0.02, "eff_area": 0.005, "eff_flen": 0.0005}


def compare(args, tolerances, result, pdf_pages):
    """Compare optics results telescope by telescope and off-axis angle by angle.

    Parameters
    ----------
    args : dict
        Application arguments.
    tolerances : dict
        Advisory tolerances overriding ``DEFAULT_TOLERANCES`` and
        ``optics_extras_comparison.DEFAULT_TOLERANCES``.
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
    extras = optics_extras_comparison.DEFAULT_TOLERANCES
    limits = comparison_io.compare_telescopes(
        args,
        {name: value for name, value in tolerances.items() if name not in extras},
        result,
        pdf_pages,
        defaults=DEFAULT_TOLERANCES,
        read=read_optics_table,
        compare=_compare_offset,
    )
    if limits is None:
        return False
    for telescope, comparison in result["comparisons"].items():
        if comparison["changes"]:
            title = f"{telescope}: {args['baseline_label']} vs {args['candidate_label']}"
            _plot(comparison["changes"], limits, title, pdf_pages)
    optics_extras_comparison.add(
        args, {k: v for k, v in tolerances.items() if k in extras}, result, pdf_pages
    )
    return not result["diagnostics"]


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
    return science_products.read_optics_file(files[0])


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
        if _undefined_on_axis(metric, offset):
            continue
        change = _change(metric, offset, before, after, tolerance)
        if change is None:
            diagnostics.append(f"{metric} ({name}): change is not finite.")
        else:
            changes[f"{metric} ({name})"] = change


def _undefined_on_axis(metric, offset):
    """Return whether a metric is undefined by construction: the focal length on axis."""
    return metric == "eff_flen" and not any(offset)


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
        "unit": science_products.OPTICS_METRICS[metric][1].to_string(),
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
