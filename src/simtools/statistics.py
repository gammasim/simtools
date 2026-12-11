"""Generic statistical comparison helpers."""

import numpy as np
from scipy import stats
from scipy.spatial import distance


def ks_test_samples(samples1, samples2):
    """Compute the Kolmogorov-Smirnov (KS) statistic and p-value for two 1D sample arrays.

    Parameters
    ----------
    samples1 : np.ndarray
        First sample array.
    samples2 : np.ndarray
        Second sample array.

    Returns
    -------
    ks_statistic : float
        KS statistic value.
    ks_pvalue : float
        KS test p-value.
    """
    samples1 = np.asarray(samples1)
    samples2 = np.asarray(samples2)
    if samples1.size == 0 or samples2.size == 0:
        return None, None
    ks_test = stats.ks_2samp(samples1, samples2)
    return float(ks_test.statistic), float(ks_test.pvalue)


def compare_histogram_counts(counts1, counts2, metric="ks", bin_edges=None):
    """Compare two aligned count distributions with a selected metric.

    Parameters
    ----------
    counts1 : array-like
        Baseline distribution counts.
    counts2 : array-like
        Candidate distribution counts.
    metric : {"ks", "jensen_shannon", "wasserstein"}, optional
        Metric used for the comparison. ``"ks"`` compares cumulative counts,
        ``"jensen_shannon"`` compares unordered categories, and
        ``"wasserstein"`` compares ordered support values.
    bin_edges : array-like, optional
        Bin edges for the Wasserstein comparison. Required for that metric.

    Returns
    -------
    dict
        Metric result with ``valid`` and ``reason`` fields. Empty distributions
        return an invalid result; malformed distributions raise ``ValueError``.

    Raises
    ------
    ValueError
        If the count arrays, metric, or bin edges are invalid.
    """
    supported_metrics = {"ks", "jensen_shannon", "wasserstein"}
    if metric not in supported_metrics:
        raise ValueError(f"Unsupported histogram comparison metric: {metric}")

    counts1, counts2 = _validate_count_arrays(counts1, counts2)
    support = _validate_bin_edges(bin_edges, counts1.size) if metric == "wasserstein" else None
    if np.sum(counts1) <= 0 or np.sum(counts2) <= 0:
        return _comparison_result(metric)

    normalized1 = counts1 / np.sum(counts1)
    normalized2 = counts2 / np.sum(counts2)
    value = None
    if metric == "ks":
        value = np.max(np.abs(np.cumsum(normalized1) - np.cumsum(normalized2)))
    elif metric == "jensen_shannon":
        value = distance.jensenshannon(normalized1, normalized2, base=2.0)
    elif metric == "wasserstein":
        centers = 0.5 * (support[:-1] + support[1:])
        value = stats.wasserstein_distance(
            centers,
            centers,
            u_weights=counts1,
            v_weights=counts2,
        )
    return _comparison_result(metric, value=value)


def _comparison_result(metric, value=None, pvalue=None):
    """Build a serializable comparison result with one metric value."""
    result = {
        "metric": metric,
        "value": None if value is None else float(value),
        "valid": value is not None,
        "reason": "ok" if value is not None else "insufficient_data",
    }
    value_keys = {
        "ks": "ks_statistic",
        "jensen_shannon": "jensen_shannon_distance",
        "wasserstein": "wasserstein_distance",
    }
    if value is not None:
        result[value_keys[metric]] = float(value)
    if pvalue is not None:
        result["pvalue"] = float(pvalue)
        if metric == "ks":
            result["ks_pvalue"] = float(pvalue)
    return result


def _validate_count_arrays(counts1, counts2):
    """Return validated one-dimensional count arrays."""
    counts1 = np.asarray(counts1, dtype=float)
    counts2 = np.asarray(counts2, dtype=float)
    if counts1.ndim != 1 or counts2.ndim != 1 or counts1.shape != counts2.shape:
        raise ValueError("Histogram count arrays must be one-dimensional and have equal shape.")
    if not np.all(np.isfinite(counts1)) or not np.all(np.isfinite(counts2)):
        raise ValueError("Histogram count arrays must contain only finite values.")
    if np.any(counts1 < 0) or np.any(counts2 < 0):
        raise ValueError("Histogram count arrays must not contain negative values.")
    return counts1, counts2


def _validate_bin_edges(bin_edges, count_size):
    """Return validated bin edges for a histogram with ``count_size`` bins."""
    if bin_edges is None:
        raise ValueError("Bin edges are required for a Wasserstein histogram comparison.")
    bin_edges = np.asarray(bin_edges, dtype=float)
    if bin_edges.ndim != 1 or bin_edges.size != count_size + 1:
        raise ValueError("Bin edges must contain exactly one more value than histogram counts.")
    if not np.all(np.isfinite(bin_edges)) or np.any(np.diff(bin_edges) <= 0):
        raise ValueError("Bin edges must be finite and strictly increasing.")
    return bin_edges


def compare_samples_with_statistics(
    baseline_samples, candidate_samples, bin_edges=None, metric="ks"
):
    """Compare two sample arrays using the selected metric and optional bin edges.

    Parameters
    ----------
    baseline_samples : np.ndarray
        Baseline sample values.
    candidate_samples : np.ndarray
        Candidate sample values.
    bin_edges : np.ndarray
        Histogram bin edges used to include aligned count metadata. Required for
        non-KS metrics.
    metric : {"ks", "jensen_shannon", "wasserstein"}, optional
        Metric used for the comparison.

    Returns
    -------
    dict
        Comparison statistics and, when bin edges are provided, histogram metadata.
    """
    baseline_samples = np.asarray(baseline_samples)
    candidate_samples = np.asarray(candidate_samples)
    if metric != "ks":
        if bin_edges is None:
            raise ValueError("Bin edges are required for non-KS sample comparisons.")
        baseline_counts, _ = np.histogram(baseline_samples, bins=bin_edges)
        candidate_counts, _ = np.histogram(candidate_samples, bins=bin_edges)
        result = compare_histogram_counts(
            baseline_counts,
            candidate_counts,
            metric=metric,
            bin_edges=bin_edges,
        )
    elif baseline_samples.size == 0 or candidate_samples.size == 0:
        result = _comparison_result("ks")
        result["ks_statistic"] = None
        result["ks_pvalue"] = None
    else:
        ks_stat, ks_pval = ks_test_samples(baseline_samples, candidate_samples)
        result = _comparison_result("ks", value=ks_stat, pvalue=ks_pval)

    if bin_edges is not None:
        baseline_counts, _ = np.histogram(baseline_samples, bins=bin_edges)
        candidate_counts, _ = np.histogram(candidate_samples, bins=bin_edges)
        result["baseline_counts"] = baseline_counts.astype(int).tolist()
        result["candidate_counts"] = candidate_counts.astype(int).tolist()
        result["bin_edges"] = np.asarray(bin_edges, dtype=float).tolist()
    return result


def chi2_two_sample(counts1, counts2):
    """Compare two histograms with possibly different totals using a two-sample chi2.

    For each bin the pull is computed as::

        pull = (n1 * sqrt(N2 / N1) - n2 * sqrt(N1 / N2)) / sqrt(n1 + n2)

    where ``n1`` and ``n2`` are the bin counts and ``N1`` and ``N2`` the histogram
    totals. Bins with ``n1 + n2 == 0`` are skipped.

    Parameters
    ----------
    counts1 : array-like
        Counts of the first histogram (one-dimensional).
    counts2 : array-like
        Counts of the second histogram (one-dimensional, same length).

    Returns
    -------
    dict
        Dictionary with keys ``chi2`` (sum of squared pulls over used bins), ``ndf``
        (number of used bins minus one), ``pvalue`` (chi2 survival function for
        ``ndf``; NaN if ``ndf < 1``) and ``pulls`` (np.ndarray with one pull per bin,
        NaN for skipped bins).

    Raises
    ------
    ValueError
        If the inputs are not one-dimensional arrays of equal length, contain negative
        counts, or if either histogram has a zero total.
    """
    counts1 = np.asarray(counts1, dtype=float)
    counts2 = np.asarray(counts2, dtype=float)
    if counts1.ndim != 1 or counts1.shape != counts2.shape:
        raise ValueError("Histogram counts must be one-dimensional arrays of equal length.")
    if np.any(counts1 < 0) or np.any(counts2 < 0):
        raise ValueError("Histogram counts must not contain negative values.")
    total1 = np.sum(counts1)
    total2 = np.sum(counts2)
    if total1 == 0 or total2 == 0:
        raise ValueError("Both histograms must have a non-zero total to compute the chi2.")

    bin_sums = counts1 + counts2
    used = bin_sums > 0
    pulls = np.full(counts1.shape, np.nan)
    pulls[used] = (
        counts1[used] * np.sqrt(total2 / total1) - counts2[used] * np.sqrt(total1 / total2)
    ) / np.sqrt(bin_sums[used])

    chi2 = float(np.sum(pulls[used] ** 2))
    ndf = int(np.count_nonzero(used)) - 1
    pvalue = float(stats.chi2.sf(chi2, ndf)) if ndf >= 1 else np.nan
    return {"chi2": chi2, "ndf": ndf, "pvalue": pvalue, "pulls": pulls}


def ratio_with_binomial_error(passed, total):
    """Compute an efficiency and its binomial uncertainty.

    Parameters
    ----------
    passed : float
        Number of passing entries.
    total : float
        Total number of entries.

    Returns
    -------
    ratio : float
        Efficiency ``passed / total``, or NaN if ``total`` is zero.
    error : float
        Binomial uncertainty ``sqrt(p * (1 - p) / total)``, or NaN if ``total`` is zero.

    Raises
    ------
    ValueError
        If ``passed`` or ``total`` is negative, or if ``passed`` exceeds ``total``.
    """
    if passed < 0 or total < 0:
        raise ValueError("Passed and total counts must not be negative.")
    if passed > total:
        raise ValueError(f"Passed count ({passed}) must not exceed the total ({total}).")
    if total == 0:
        return np.nan, np.nan
    ratio = passed / total
    error = np.sqrt(ratio * (1.0 - ratio) / total)
    return float(ratio), float(error)


def max_curve_deviation(x1, y1, x2, y2, relative=False):
    """Return the maximum deviation between two curves over their common x range.

    Both curves are linearly interpolated onto the union of their x grids,
    restricted to the overlap range of the two curves.

    Parameters
    ----------
    x1, y1 : array-like
        x and y values of the first curve. ``x1`` must be strictly increasing.
    x2, y2 : array-like
        x and y values of the reference curve. ``x2`` must be strictly increasing.
    relative : bool, optional
        If True, return the maximum of ``|y1 - y2| / |y2|``, ignoring points where
        ``y2`` is zero. If False, return the maximum of ``|y1 - y2|``.

    Returns
    -------
    float
        Maximum deviation over the overlap range. NaN if ``relative`` is True and
        ``y2`` is zero on every grid point.

    Raises
    ------
    ValueError
        If the curves are empty, have mismatched lengths, are not strictly increasing,
        or their x ranges do not overlap.
    """
    x1, y1 = _validate_curve(x1, y1)
    x2, y2 = _validate_curve(x2, y2)
    lower = max(x1[0], x2[0])
    upper = min(x1[-1], x2[-1])
    if lower > upper:
        raise ValueError(
            f"The x ranges of the two curves do not overlap: [{x1[0]}, {x1[-1]}] "
            f"and [{x2[0]}, {x2[-1]}]."
        )
    grid = np.union1d(x1, x2)
    grid = grid[(grid >= lower) & (grid <= upper)]
    interp1 = np.interp(grid, x1, y1)
    interp2 = np.interp(grid, x2, y2)
    if not relative:
        return float(np.max(np.abs(interp1 - interp2)))
    nonzero = interp2 != 0
    if not np.any(nonzero):
        return np.nan
    deviation = np.abs(interp1[nonzero] - interp2[nonzero]) / np.abs(interp2[nonzero])
    return float(np.max(deviation))


def _validate_curve(x, y):
    """Return validated x and y arrays of a curve with strictly increasing x values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Curve x and y values must be one-dimensional and have equal length.")
    if x.size == 0:
        raise ValueError("Curves must contain at least one point.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Curve x values must be strictly increasing.")
    return x, y
