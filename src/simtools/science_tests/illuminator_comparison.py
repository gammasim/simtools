"""Compare illuminator camera images of two releases or simulation chains.

A result directory holds one subdirectory per telescope with the ``illuminator_summary.ecsv``
and ``illuminator_pixels.ecsv`` of ``simtools-simulate-illuminator --image_summary``. The two
samples are independent. The advisory limits follow the obdeect-validation illuminator cases:

- ``pe_total``: relative difference of the photoelectrons per event, at least 5 standard errors.
- ``centroid``: centroid difference in pixel pitches, and at most 5 standard errors.
- ``length``, ``width``: relative difference. The event scatter does not bound the spread from
  the mirror realization, so there is no standard-error condition.

The reduced chi2 of the per-pixel image shares is recorded without a limit, as the two chains
draw different mirror realizations.
"""

import numpy as np
from astropy.table import QTable

from simtools.science_tests import comparison_io
from simtools.science_tests.illuminator import PIXEL_FILE, QUANTITIES, SUMMARY_FILE
from simtools.visualization import plot_illuminator

DEFAULT_TOLERANCES = {"pe_total": 0.01, "centroid": 0.1, "length": 0.01, "width": 0.01}
SIGMA = 5.0
MIN_PIXEL_PE = 10.0
_PIXELS = "pixels"


def compare(args, tolerances, result, pdf_pages):
    """Compare illuminator images telescope by telescope.

    Parameters
    ----------
    args : dict
        Application arguments.
    tolerances : dict
        Advisory tolerances overriding ``DEFAULT_TOLERANCES``.
    result : dict
        Comparison result to be filled. The status is set to ``no_reference`` if the
        baseline directory does not exist.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    bool
        True if all telescopes and quantities are compared.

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
        read=read_images,
        compare=_compare_quantity,
    )
    if limits is None:
        return False
    plot_illuminator.plot_comparison(result["comparisons"], pdf_pages)
    return not result["diagnostics"]


def read_images(directory):
    """Read the image summary and pixel table of one telescope.

    Parameters
    ----------
    directory : pathlib.Path
        Product directory of one telescope.

    Returns
    -------
    dict
        Mean, error and pixel pitch by quantity; the pixel table under ``pixels``.
    """
    summary = QTable.read(directory / SUMMARY_FILE, format="ascii.ecsv")
    missing = set(QUANTITIES).difference(summary["quantity"])
    if missing:
        raise ValueError(f"Missing summary quantities: {', '.join(sorted(missing))}")
    pitch = float(summary.meta["pixel_pitch"].to_value("cm"))
    rows = {
        str(row["quantity"]): {
            "mean": float(row["mean"]),
            "error": float(row["error"]),
            "unit": str(row["unit"]),
            "pitch": pitch,
        }
        for row in summary
    }
    rows[_PIXELS] = QTable.read(directory / PIXEL_FILE, format="ascii.ecsv")
    return rows


def _compare_quantity(key, tables, tolerances, changes, diagnostics):
    """Add the change of one quantity, or the reason why it is missing."""
    missing = [side for side, rows in tables.items() if key not in rows]
    if missing:
        diagnostics.append(f"{key} missing in {missing[0]}.")
        return
    baseline, candidate = tables["baseline"][key], tables["candidate"][key]
    if key == _PIXELS:
        _record_pixels(baseline, candidate, changes, diagnostics)
        return
    before, after = baseline["mean"], candidate["mean"]
    error = float(np.hypot(baseline["error"], candidate["error"]))
    if key not in QUANTITIES or not np.all(np.isfinite([before, after, error])):
        diagnostics.append(f"{key}: values are not comparable.")
        return
    difference = after - before
    change = {
        "metric": key,
        "baseline": before,
        "candidate": after,
        "unit": baseline["unit"],
        "absolute": difference,
        "error": error,
    }
    if key.startswith("centroid"):
        tolerance = tolerances["centroid"]
        limit = min(tolerance * baseline["pitch"], SIGMA * error)
        change["pixel_pitches"] = difference / baseline["pitch"]
    else:
        if before == 0:
            diagnostics.append(f"{key}: baseline is zero.")
            return
        tolerance = tolerances[key]
        limit = tolerance * abs(before)
        if key == "pe_total":
            limit = max(limit, SIGMA * error)
        change["relative"] = difference / before
    # A nonzero difference against a zero limit has no finite ratio.
    fraction = abs(difference) / limit if limit else None
    change["limit_fraction"] = fraction if difference else 0.0
    changes[key] = change | {"tolerance": tolerance, "advisory": bool(abs(difference) > limit)}


def _record_pixels(baseline, candidate, changes, diagnostics):
    """Record the reduced chi2 of the pixel shares of pixels with signal on both sides."""
    if not np.array_equal(baseline["pixel_id"], candidate["pixel_id"]):
        diagnostics.append("Pixel lists differ between baseline and candidate.")
        return
    error = np.hypot(baseline["share_error"], candidate["share_error"])
    selected = (
        (np.asarray(baseline["pe"]) >= MIN_PIXEL_PE)
        & (np.asarray(candidate["pe"]) >= MIN_PIXEL_PE)
        & (np.asarray(error) > 0)
    )
    if not selected.any():
        return
    significance = np.abs(candidate["share"] - baseline["share"])[selected] / error[selected]
    changes["pixel_share_reduced_chi2"] = {
        "metric": "pixel_share_reduced_chi2",
        "value": float(np.sum(np.asarray(significance) ** 2) / max(selected.sum() - 1, 1)),
        "n_pixels": int(selected.sum()),
        "advisory": False,
    }
