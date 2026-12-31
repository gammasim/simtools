"""Compare image parameters of two productions, telescope by telescope and zenith angle.

Margins and the distribution test are those of the obdeect-validation Hillas cases
(``cases/*/hillas*-8.0.0.json``). If both productions simulate the same showers (same seeds),
images are paired by run and event number; otherwise the samples are independent.
"""

import numpy as np
from scipy import stats

from simtools.camera.image_parameters import PARAMETERS
from simtools.io import science_products
from simtools.science_tests import comparison_io
from simtools.visualization import plot_image_parameters as plots

#: Relative equivalence margins of the mean image parameters.
DEFAULT_TOLERANCES = {"size": 0.01, "width": 0.01, "length": 0.01, "time_gradient": 0.01}
#: Family-wise significance level of the Holm-corrected Kolmogorov-Smirnov tests.
DISTRIBUTION_ALPHA = 0.001
#: Quantities recorded without a margin.
RECORDED = ("distance", "skewness", "multiplicity")
_Z90 = 1.6448536269514722
_UNITS = {
    "size": "p.e.",
    "width": "deg",
    "length": "deg",
    "distance": "deg",
    "time_gradient": "ns/deg",
}


def compare(args, tolerances, result, pdf_pages):
    """Compare the image parameters of all telescopes.

    Parameters
    ----------
    args : dict
        Application arguments.
    tolerances : dict
        Relative margins overriding ``DEFAULT_TOLERANCES``.
    result : dict
        Comparison result to be filled. The status is set to ``no_reference`` if the
        baseline directory does not exist.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    bool
        True if all telescopes and zenith angles are compared.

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
        read=read_by_zenith,
        compare=_compare_zenith,
    )
    if limits is None:
        return False
    for telescope, comparison in result["comparisons"].items():
        if comparison["changes"]:
            title = f"{telescope}: {args['baseline_label']} vs {args['candidate_label']}"
            plots.plot_relative_changes(comparison["changes"], limits, title, pdf_pages)
    return not result["diagnostics"]


def read_by_zenith(directory):
    """Return the image-parameter table of one telescope split by zenith angle (deg)."""
    table = science_products.read_image_parameters(directory)
    zenith = np.round(np.asarray(table["zenith"], dtype=float), 3)
    return {float(value): table[zenith == value] for value in np.unique(zenith)}


def _compare_zenith(zenith, tables, tolerances, changes, diagnostics):
    """Add the changes of all quantities at one zenith angle."""
    name = f"zenith={zenith:g} deg"
    missing = [side for side, rows in tables.items() if zenith not in rows]
    if missing:
        diagnostics.append(f"Zenith angle ({name}) missing in {missing[0]}.")
        return
    reference, candidate = tables["baseline"][zenith], tables["candidate"][zenith]
    pairs = matched_rows(reference, candidate)
    pvalues = {}
    for metric in (*PARAMETERS, "multiplicity"):
        before, after = (np.asarray(t[metric], dtype=float) for t in (reference, candidate))
        finite = before[np.isfinite(before)], after[np.isfinite(after)]
        if min(values.size for values in finite) < 2:
            diagnostics.append(f"{metric} ({name}): fewer than two images.")
            continue
        change = mean_change(before, after, pairs)
        if change is None:
            diagnostics.append(f"{metric} ({name}): no comparable images.")
            continue
        changes[f"{metric} ({name})"] = _judge(change, metric, zenith, tolerances.get(metric))
        if metric in PARAMETERS:
            pvalues[metric] = float(stats.ks_2samp(*finite).pvalue)
    if pvalues:
        rejected = holm_rejected(pvalues, DISTRIBUTION_ALPHA)
        changes[f"distributions ({name})"] = {
            "metric": "distributions",
            "zenith_deg": zenith,
            "ks_pvalues": pvalues,
            "rejected": rejected,
            "tolerance": 0,
            "advisory": bool(rejected),
        }


def matched_rows(reference, candidate):
    """Return the rows of images of the same telescope event in both tables.

    Parameters
    ----------
    reference, candidate : astropy.table.Table
        Image parameters of one telescope.

    Returns
    -------
    tuple or None
        Row indices of the reference and the candidate, or None if the productions do not
        simulate the same showers (no common event, or different shower energies).
    """
    keys = [
        np.asarray(table["run"], dtype=np.int64) * 10**10
        + np.asarray(table["event_id"], dtype=np.int64)
        for table in (reference, candidate)
    ]
    _, first, second = np.intersect1d(*keys, return_indices=True)
    if first.size == 0 or not np.allclose(
        reference["energy"][first], candidate["energy"][second], rtol=1e-5, atol=0
    ):
        return None
    return first, second


def mean_change(reference, candidate, pairs):
    """Return the difference of the means, relative to the mean magnitude of the reference.

    Parameters
    ----------
    reference, candidate : numpy.ndarray
        Values of all images; non-finite values are ignored.
    pairs : tuple or None
        Matched row indices for the paired standard error, None for independent samples.

    Returns
    -------
    dict or None
        Means, absolute and relative differences and standard errors; None without two values.
    """
    if pairs is not None:
        reference, candidate = reference[pairs[0]], candidate[pairs[1]]
        finite = np.isfinite(reference) & np.isfinite(candidate)
        reference, candidate = reference[finite], candidate[finite]
    else:
        reference = reference[np.isfinite(reference)]
        candidate = candidate[np.isfinite(candidate)]
    if min(reference.size, candidate.size) < 2:
        return None
    before, after = float(reference.mean()), float(candidate.mean())
    scale = float(np.abs(reference).mean())
    if pairs is not None:
        difference = candidate - reference
        error = float(difference.std(ddof=1) / np.sqrt(difference.size))
    else:
        error = float(
            np.sqrt(reference.var(ddof=1) / reference.size + candidate.var(ddof=1) / candidate.size)
        )
    return {
        "baseline": before,
        "candidate": after,
        "absolute": after - before,
        "standard_error": error,
        "relative": (after - before) / scale if scale else None,
        "relative_standard_error": error / scale if scale else None,
        "paired": pairs is not None,
        "count": int(min(reference.size, candidate.size)),
    }


def _judge(change, metric, zenith, tolerance):
    """Add the margin verdict: the 90 % interval of the relative difference lies inside it."""
    change |= {
        "metric": metric,
        "zenith_deg": zenith,
        "unit": _UNITS.get(metric, ""),
        "tolerance": tolerance,
        "advisory": False,
    }
    if tolerance is None:
        return change
    relative, error = change["relative"], change["relative_standard_error"]
    change["advisory"] = relative is None or bool(abs(relative) + _Z90 * error > tolerance)
    return change


def holm_rejected(pvalues, alpha):
    """Return the names rejected by the Holm-Bonferroni step-down test.

    Parameters
    ----------
    pvalues : dict
        p-value by name.
    alpha : float
        Family-wise significance level.

    Returns
    -------
    list of str
        Rejected names, smallest p-value first.
    """
    rejected = []
    for rank, name in enumerate(sorted(pvalues, key=pvalues.get)):
        if pvalues[name] > alpha / (len(pvalues) - rank):
            break
        rejected.append(name)
    return rejected
