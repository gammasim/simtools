"""Statistical gates for science-test parity checks.

Pure functions: an equivalence (TOST-style) verdict with a power check, sample-size
planning, cluster-level standard errors, paired relative differences, Holm-Bonferroni
multiplicity control and a per-site summary of verdicts.
"""

import math

import numpy as np

# One-sided 95 % quantile: the two-sided 90 % interval used for equivalence.
Z90 = 1.6448536269514722

VERDICT_PASS = "PASS"
VERDICT_FAIL = "FAIL"
VERDICT_UNDERPOWERED = "UNDERPOWERED"
VERDICT_MISSING = "MISSING"
KNOWN_VERDICTS = (VERDICT_PASS, VERDICT_FAIL, VERDICT_UNDERPOWERED, VERDICT_MISSING)


def _finite(value, where):
    """Return ``value`` as float; raise ValueError if it is not finite."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where} must be finite, got {value!r}")
    return number


def equivalence(value, se, margin, power_factor=4.0):
    """Equivalence verdict of ``value`` (difference to the reference) within +/- margin.

    A missing or non-finite standard error (too few events) gives UNDERPOWERED.

    The 90 % interval ``value +/- Z90 * se`` must lie inside ``[-margin, margin]``.
    FAIL if the interval lies entirely outside the margin, UNDERPOWERED if the
    standard error exceeds ``margin / power_factor``, PASS if the interval is inside,
    otherwise (straddling the margin) FAIL.

    Parameters
    ----------
    value : float or None
        Difference to the reference.
    se : float or None
        Standard error of ``value``; None or non-finite means not decidable.
    margin : float
        Positive equivalence margin.
    power_factor : float
        Required ratio between the margin and the standard error.

    Returns
    -------
    dict
        Keys ``value``, ``se``, ``margin``, ``lower``, ``upper`` and ``verdict``.
        ``lower`` and ``upper`` are None for UNDERPOWERED results without a finite se.

    Raises
    ------
    ValueError
        If ``value``, ``se``, ``margin`` or ``power_factor`` is not finite, if ``se``
        is negative, or if ``margin`` or ``power_factor`` is not positive.
    """
    margin = _finite(margin, "margin")
    if se is None or value is None or not math.isfinite(float(se)):
        # Too few events for a standard error (or no value at all): not decidable.
        return {
            "value": None if value is None else float(value),
            "se": float("inf") if se is None else float(se),
            "margin": margin,
            "lower": None,
            "upper": None,
            "verdict": VERDICT_UNDERPOWERED,
        }
    value = _finite(value, "value")
    se = _finite(se, "se")
    power_factor = _finite(power_factor, "power_factor")
    if se < 0:
        raise ValueError(f"se must be non-negative, got {se!r}")
    if margin <= 0:
        raise ValueError(f"margin must be positive, got {margin!r}")
    if power_factor <= 0:
        raise ValueError(f"power_factor must be positive, got {power_factor!r}")
    lower = value - Z90 * se
    upper = value + Z90 * se
    if lower > margin or upper < -margin:
        verdict = VERDICT_FAIL
    elif se > margin / power_factor:
        verdict = VERDICT_UNDERPOWERED
    elif -margin <= lower and upper <= margin:
        verdict = VERDICT_PASS
    else:
        verdict = VERDICT_FAIL
    return {
        "value": value,
        "se": se,
        "margin": margin,
        "lower": lower,
        "upper": upper,
        "verdict": verdict,
    }


def required_events(sigma_event, margin, power_factor=4.0):
    """Return the number of events needed for a standard error of at most ``margin / power_factor``.

    Parameters
    ----------
    sigma_event : float
        Per-event standard deviation.
    margin : float
        Equivalence margin.
    power_factor : float
        Required ratio between the margin and the standard error.

    Returns
    -------
    int
        Ceiling of ``(power_factor * sigma_event / margin) ** 2``.
    """
    return math.ceil((power_factor * sigma_event / margin) ** 2)


def cluster_mean_se(per_event_values):
    """Return the mean over events and its standard error (ddof=1).

    Parameters
    ----------
    per_event_values : iterable of float
        One value per event.

    Returns
    -------
    tuple of float
        ``(mean, se)``. The mean is NaN and se is inf for no events; se is inf for
        fewer than two events.
    """
    values = np.asarray(list(per_event_values), dtype=float)
    n = values.size
    if n == 0:
        return float("nan"), float("inf")
    mean = float(np.mean(values))
    if n < 2:
        return mean, float("inf")
    se = float(np.std(values, ddof=1) / math.sqrt(n))
    return mean, se


def paired_relative_difference(candidate, reference):
    """Return the mean and standard error of the per-event relative difference ``c / r - 1``.

    Only events with a positive reference value contribute.

    Parameters
    ----------
    candidate : sequence of float
        Candidate values, one per event.
    reference : sequence of float
        Reference values, paired with ``candidate``.

    Returns
    -------
    tuple of float
        ``(mean, se)`` from :func:`cluster_mean_se`.

    Raises
    ------
    ValueError
        If the two sequences have different lengths.
    """
    if len(candidate) != len(reference):
        raise ValueError("candidate and reference must have the same length")
    pairs = [(c, r) for c, r in zip(candidate, reference) if r > 0]
    return cluster_mean_se(c / r - 1.0 for c, r in pairs)


def holm(pvalues, alpha=0.001):
    """Holm-Bonferroni step-down test.

    Parameters
    ----------
    pvalues : sequence of float
        P-values of the hypotheses.
    alpha : float
        Familywise error rate.

    Returns
    -------
    list of bool
        True marks a rejected hypothesis, in the original order.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    rejected = [False] * m
    for rank, index in enumerate(order):
        if pvalues[index] <= alpha / (m - rank):
            rejected[index] = True
        else:
            break
    return rejected


def summarize_verdicts(verdicts_by_site):
    """Summarize equivalence verdicts per site.

    Parameters
    ----------
    verdicts_by_site : dict
        Mapping site -> {test_name: verdict}. Verdicts are PASS, FAIL, UNDERPOWERED or
        MISSING.

    Returns
    -------
    dict
        ``{"sites": {site: {"verdicts": {...}, "non_pass_count": n}},
        "non_pass_count": total}``, where a non-pass count is the number of verdicts
        other than PASS.

    Raises
    ------
    ValueError
        If a verdict is not one of the known verdict strings.
    """
    sites = {}
    total = 0
    for site, verdicts in verdicts_by_site.items():
        unknown = sorted({v for v in verdicts.values() if v not in KNOWN_VERDICTS})
        if unknown:
            raise ValueError(
                f"Unknown verdict(s) {unknown} for site {site!r}; "
                f"expected one of {list(KNOWN_VERDICTS)}"
            )
        non_pass = sum(1 for v in verdicts.values() if v != VERDICT_PASS)
        sites[site] = {"verdicts": dict(verdicts), "non_pass_count": non_pass}
        total += non_pass
    return {"sites": sites, "non_pass_count": total}
