"""Compare and report pedestal summaries (pedestal level and NSB / electronics noise).

A result directory holds one subdirectory per telescope with the ``pedestal_summary.ecsv``
written by ``simtools-analyze-pedestals``. Telescope directories without this file are
reported as incomplete.
"""

import numpy as np

from simtools.io import science_products
from simtools.science_tests import comparison_io
from simtools.science_tests.pedestals import PEDESTAL_SUMMARY
from simtools.visualization import plot_science_comparison as plots

COMPLETE = comparison_io.COMPLETE
INCOMPLETE = comparison_io.INCOMPLETE
NO_REFERENCE = comparison_io.NO_REFERENCE
DEFAULT_TOLERANCES = {"pedestal_mean": 0.01, "pedestal_rms": 0.05, "rms_outlier_fraction": 0.05}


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
    limits = comparison_io.compare_telescopes(
        args,
        tolerances,
        result,
        pdf_pages,
        defaults=DEFAULT_TOLERANCES,
        read=lambda directory: science_products.read_summary(directory / PEDESTAL_SUMMARY),
        compare=_compare_channel,
    )
    if limits is None:
        return False
    plots.plot_pedestal_summary(
        result["comparisons"], (args["baseline_label"], args["candidate_label"]), pdf_pages
    )
    return not result["diagnostics"]


def _compare_channel(gain, summaries, tolerances, changes, diagnostics):
    baseline, candidate = summaries["baseline"], summaries["candidate"]
    if gain not in baseline or gain not in candidate:
        side = "baseline" if gain not in baseline else "candidate"
        diagnostics.append(f"Gain channel {gain} missing in {side}.")
        return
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
