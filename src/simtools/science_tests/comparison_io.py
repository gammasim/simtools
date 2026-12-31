"""Shared telescope comparisons, output and tolerance parsing."""

import json
import math
from pathlib import Path

from simtools.visualization import plot_science_comparison as plots

NO_REFERENCE = "no_reference"
COMPLETE = "complete"
INCOMPLETE = "incomplete"


def parse_tolerances(values):
    """Parse ``METRIC=VALUE`` advisory relative tolerances.

    Parameters
    ----------
    values : iterable of str or list of str
        Tolerance strings, possibly nested by repeated command-line options.

    Returns
    -------
    dict
        Non-negative relative tolerances by metric name.
    """
    tolerances = {}
    for item in _flatten(values):
        name, separator, raw_value = item.partition("=")
        value = float(raw_value) if separator else math.nan
        if not name or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid tolerance {item!r}; expected METRIC=VALUE with VALUE >= 0.")
        tolerances[name] = value
    return tolerances


def write_json(path, value):
    """Write a JSON document, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _flatten(values):
    for value in values or []:
        if isinstance(value, list | tuple):
            yield from _flatten(value)
        else:
            yield value


def compare_telescopes(args, tolerances, result, pdf_pages, *, defaults, read, compare):
    """Compare corresponding rows of two sets of telescope products.

    Parameters
    ----------
    args : dict
        Baseline and candidate paths and optional telescope selection.
    tolerances, defaults : dict
        Overrides and default thresholds by metric.
    result : dict
        Destination for per-telescope comparisons and diagnostics.
    pdf_pages : PDF report object
        Report receiving a notice when no baseline exists.
    read : callable
        Read a telescope directory into rows keyed by offset or gain.
    compare : callable
        Compare one key across both tables using the thresholds and append changes
        and diagnostics.

    Returns
    -------
    dict or None
        Resolved thresholds for plotting, or None if the baseline (status ``no_reference``)
        or the candidate directory does not exist.

    Raises
    ------
    ValueError
        Unknown metric or no telescopes to compare.
    """
    unknown = sorted(tolerances.keys() - defaults.keys())
    if unknown:
        raise ValueError(f"Tolerance given for unknown metric(s): {', '.join(unknown)}.")
    limits = defaults | tolerances
    baseline, candidate = Path(args["baseline_path"]), Path(args["candidate_path"])
    if not baseline.exists():
        result["status"] = NO_REFERENCE
        message = f"No reference results: {baseline} does not exist."
        result["diagnostics"].append(message)
        plots.plot_notice(message, pdf_pages)
        return None
    if not candidate.exists():
        message = f"No candidate results: {candidate} does not exist."
        result["diagnostics"].append(message)
        plots.plot_notice(message, pdf_pages)
        return None

    paths = {"baseline": baseline, "candidate": candidate}
    telescopes = args["telescopes"] or sorted(
        {
            child.name
            for path in paths.values()
            if path.is_dir()
            for child in path.iterdir()
            if child.is_dir()
        }
    )
    if not telescopes:
        raise ValueError(f"No telescope directories in {baseline} or {candidate}.")
    for telescope in telescopes:
        comparison = _compare_telescope(paths, telescope, limits, read, compare)
        result["comparisons"][telescope] = comparison
        result["diagnostics"].extend(f"{telescope}: {text}" for text in comparison["diagnostics"])
    return limits


def _compare_telescope(paths, telescope, limits, read, compare):
    tables, changes, diagnostics = {}, {}, []
    for side, path in paths.items():
        try:
            tables[side] = read(path / telescope)
        except (OSError, ValueError) as exc:
            diagnostics.append(f"Cannot read {side} results: {exc}")
    if not diagnostics:
        for key in sorted(tables["baseline"].keys() | tables["candidate"].keys()):
            compare(key, tables, limits, changes, diagnostics)
    return {
        "status": INCOMPLETE if diagnostics else COMPLETE,
        "changes": changes,
        "diagnostics": diagnostics,
    }
