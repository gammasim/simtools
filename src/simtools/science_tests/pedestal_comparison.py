"""Compare and report pedestal summaries (pedestal level and NSB / electronics noise).

A result directory holds one subdirectory per telescope with the ``pedestal_summary.ecsv``
written by ``simtools-analyze-pedestals``. Telescope directories without this file are
reported as incomplete.
"""

from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.science_tests.pedestals import PEDESTAL_SUMMARY
from simtools.visualization import plot_science_comparison as plots

DEFAULT_TOLERANCES = {"pedestal_mean": 0.01, "pedestal_rms": 0.05, "rms_outlier_fraction": 0.05}
NO_REFERENCE = "no_reference"
COMPLETE = "complete"
INCOMPLETE = "incomplete"
_STATUS = "status"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"
_CHANGES = "changes"
_REQUIRED_COLUMNS = ("gain", "pixel", "pedestal_mean", "pedestal_std")


def compare(args, tolerances, result, pdf_pages):
    """Compare pedestal summaries telescope by telescope.

    Parameters
    ----------
    args : dict
        Application arguments.
    tolerances : dict
        Advisory tolerances overriding ``DEFAULT_TOLERANCES``: relative changes of the
        camera-median pedestal mean and RMS, and the largest accepted fraction of pixels
        whose RMS changes by more than the ``pedestal_rms`` tolerance.
    result : dict
        Comparison result to be filled. The status is set to ``no_reference`` if the
        baseline directory does not exist.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    bool
        True if all telescopes and gain channels are compared.

    Raises
    ------
    ValueError
        Unknown tolerance name or no telescope directories.
    """
    unknown = sorted(set(tolerances) - set(DEFAULT_TOLERANCES))
    if unknown:
        raise ValueError(f"Tolerance given for unknown metric(s): {', '.join(unknown)}.")
    tolerances = DEFAULT_TOLERANCES | tolerances
    baseline_path = Path(args["baseline_path"])
    candidate_path = Path(args["candidate_path"])
    if not baseline_path.exists():
        result[_STATUS] = NO_REFERENCE
        result[_DIAGNOSTICS].append(f"No reference results: {baseline_path} does not exist.")
        plots.plot_notice(result[_DIAGNOSTICS][-1], pdf_pages)
        return False

    telescopes = args["telescopes"] or sorted(
        {
            child.name
            for path in (baseline_path, candidate_path)
            if path.is_dir()
            for child in path.iterdir()
            if child.is_dir()
        }
    )
    if not telescopes:
        raise ValueError(f"No telescope directories in {baseline_path} or {candidate_path}.")
    for telescope in telescopes:
        comparison = _compare_telescope(
            baseline_path / telescope, candidate_path / telescope, tolerances
        )
        result[_COMPARISONS][telescope] = comparison
        result[_DIAGNOSTICS].extend(f"{telescope}: {text}" for text in comparison[_DIAGNOSTICS])
    plots.plot_pedestal_summary(
        result[_COMPARISONS], (args["baseline_label"], args["candidate_label"]), pdf_pages
    )
    return not result[_DIAGNOSTICS]


def _read_summary(directory):
    """Return ``{gain: (pixels, mean, std)}`` sorted by pixel."""
    path = Path(directory) / PEDESTAL_SUMMARY
    table = Table.read(path, format="ascii.ecsv")
    missing = sorted(set(_REQUIRED_COLUMNS) - set(table.colnames))
    if missing:
        raise ValueError(f"Missing column(s) {', '.join(missing)} in {path}.")
    table.sort(["gain", "pixel"])
    channels = {}
    for gain in np.unique(np.asarray(table["gain"], dtype=str)):
        rows = table[np.asarray(table["gain"], dtype=str) == gain]
        channels[str(gain)] = tuple(
            np.asarray(rows[column], dtype=float) for column in _REQUIRED_COLUMNS[1:]
        )
    if not channels:
        raise ValueError(f"Empty pedestal summary {path}.")
    return channels


def _compare_telescope(baseline_path, candidate_path, tolerances):
    """Compare all gain channels of one telescope."""
    diagnostics, changes, summaries = [], {}, {}
    for side, path in (("baseline", baseline_path), ("candidate", candidate_path)):
        try:
            summaries[side] = _read_summary(path)
        except (OSError, ValueError) as exc:
            diagnostics.append(f"Cannot read {side} results: {exc}")
    if not diagnostics:
        _compare_gains(summaries, tolerances, changes, diagnostics)
    return {
        _STATUS: INCOMPLETE if diagnostics else COMPLETE,
        _CHANGES: changes,
        _DIAGNOSTICS: diagnostics,
    }


def _compare_gains(summaries, tolerances, changes, diagnostics):
    """Add the metric changes, or the reasons for missing ones, of all gain channels."""
    baseline, candidate = summaries["baseline"], summaries["candidate"]
    for gain in sorted(set(baseline) | set(candidate)):
        if gain not in baseline or gain not in candidate:
            side = "baseline" if gain not in baseline else "candidate"
            diagnostics.append(f"Gain channel {gain} missing in {side}.")
            continue
        try:
            changes.update(_compare_gain(gain, baseline[gain], candidate[gain], tolerances))
        except ValueError as exc:
            diagnostics.append(f"{gain}: {exc}")


def _compare_gain(gain, baseline, candidate, tolerances):
    """Return the metric changes of one gain channel."""
    if not np.array_equal(baseline[0], candidate[0]):
        raise ValueError("Pixel lists differ between baseline and candidate.")
    if not all(np.all(np.isfinite(values)) for values in (*baseline, *candidate)):
        raise ValueError("Non-finite pedestal values.")
    changes = {}
    for metric, index in (("pedestal_mean", 1), ("pedestal_rms", 2)):
        before = float(np.median(baseline[index]))
        after = float(np.median(candidate[index]))
        if before == 0:
            raise ValueError(f"Baseline camera-median {metric} is zero.")
        relative = (after - before) / abs(before)
        changes[f"{metric} ({gain})"] = {
            "metric": metric,
            "gain": gain,
            "baseline": before,
            "candidate": after,
            "unit": "ct",
            "absolute": after - before,
            "relative": relative,
            "tolerance": tolerances[metric],
            "advisory": bool(abs(relative) > tolerances[metric]),
        }
    # A pixel without noise on the baseline side is an outlier if the candidate has noise.
    outliers = np.abs(candidate[2] - baseline[2]) > tolerances["pedestal_rms"] * baseline[2]
    fraction = float(np.mean(outliers))
    changes[f"rms_outlier_fraction ({gain})"] = {
        "metric": "rms_outlier_fraction",
        "gain": gain,
        "value": fraction,
        "n_pixels": int(outliers.size),
        "tolerance": tolerances["rms_outlier_fraction"],
        "advisory": bool(fraction > tolerances["rms_outlier_fraction"]),
    }
    return changes
