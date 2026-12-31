"""Compare mirror reflectivity and telescope structure of two releases.

A result directory holds one subdirectory per telescope, each the output path of
``simtools-validate-mirror-structure``.
"""

import math
from pathlib import Path

import yaml

from simtools.science_tests import comparison_io
from simtools.science_tests.mirror_structure import SUMMARY_PATTERN
from simtools.visualization import plot_science_comparison as plots

#: Advisory relative tolerances: ``reflectivity`` for the reflectivity means, ``structure`` for
#: all other values, which are model inputs.
DEFAULT_TOLERANCES = {"reflectivity": 0.05, "structure": 0.0}


def compare(args, tolerances, result, pdf_pages):
    """Compare mirror and structure summaries telescope by telescope.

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
        True if all telescopes and values are compared.

    Raises
    ------
    ValueError
        Unknown tolerance name or no telescope directories.
    """
    limits = comparison_io.compare_telescopes(
        args,
        tolerances,
        result,
        pdf_pages,
        defaults=DEFAULT_TOLERANCES,
        read=read_summary,
        compare=_compare_metric,
    )
    if limits is None:
        return False
    for telescope, comparison in result["comparisons"].items():
        if comparison["changes"]:
            title = f"{telescope}: {args['baseline_label']} vs {args['candidate_label']}"
            plots.plot_metric_changes(comparison["changes"], title, pdf_pages)
    return not result["diagnostics"]


def read_summary(directory):
    """Read the metrics of one telescope.

    Parameters
    ----------
    directory : str or pathlib.Path
        Output path of ``simtools-validate-mirror-structure`` for one telescope.

    Returns
    -------
    dict
        Value and unit by metric name.

    Raises
    ------
    ValueError
        Missing or ambiguous summary, or a summary without metrics.
    """
    files = sorted(Path(directory).glob(SUMMARY_PATTERN))
    if len(files) != 1:
        raise ValueError(f"Expected one file matching {SUMMARY_PATTERN} in {directory}.")
    metrics = (yaml.safe_load(files[0].read_text(encoding="utf-8")) or {}).get("metrics")
    if not metrics:
        raise ValueError(f"No metrics in {files[0]}.")
    return metrics


def _compare_metric(metric, tables, tolerances, changes, diagnostics):
    """Add the change of one metric, or the reason why there is none."""
    missing = [side for side, rows in tables.items() if metric not in rows]
    if missing:
        diagnostics.append(f"{metric} missing in {missing[0]}.")
        return
    before = tables["baseline"][metric]["value"]
    after = tables["candidate"][metric]["value"]
    unit = tables["candidate"][metric]["unit"]
    if unit != tables["baseline"][metric]["unit"]:
        diagnostics.append(f"{metric}: units differ.")
        return
    if not (math.isfinite(before) and math.isfinite(after)):
        diagnostics.append(f"{metric}: value is not finite.")
        return
    # Differences to measurements follow from the reflectivity mean.
    if metric.startswith("reflectivity_minus_"):
        return
    name = "reflectivity" if metric.endswith("reflectivity_mean") else "structure"
    tolerance = tolerances[name]
    relative = (after - before) / before if before else None
    changed = after != before if relative is None else abs(relative) > tolerance
    changes[metric] = {
        "baseline": before,
        "candidate": after,
        "unit": unit,
        "absolute": after - before,
        "relative": relative,
        "tolerance": tolerance,
        "advisory": bool(changed),
    }
