"""Evaluate differences and summarize equivalence verdicts."""

import math

import numpy as np
from scipy.stats import t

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


def _positive(value, where):
    """Validate a positive interval parameter."""
    number = _finite(value, where)
    if number <= 0:
        raise ValueError(f"{where} must be positive, got {number!r}")
    return number


def equivalence(value, se, margin, power_factor=4.0):
    """Equivalence verdict of ``value`` (difference to the reference) within +/- margin.

    The 90 % interval ``value +/- Z90 * se`` must lie inside ``[-margin, margin]``.
    FAIL if the interval lies entirely outside the margin, UNDERPOWERED if ``se`` exceeds
    ``margin / power_factor``, PASS if the interval is inside, otherwise FAIL.
    A missing or non-finite ``se`` (too few events) gives UNDERPOWERED.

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
    return _interval_verdict(value, se, margin, power_factor, Z90)


def _interval_verdict(value, se, margin, power_factor, critical_value):
    """Apply the common power and acceptance rules to a symmetric interval."""
    margin = _positive(margin, "margin")
    power_factor = _positive(power_factor, "power_factor")
    if se is None or value is None or not math.isfinite(float(se)):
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
    if se < 0:
        raise ValueError(f"se must be non-negative, got {se!r}")
    lower = value - critical_value * se
    upper = value + critical_value * se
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
    return mean, float(np.std(values, ddof=1) / math.sqrt(n))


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


def independent_equivalence(candidate, reference, margin, method, power_factor=4.0):
    """Evaluate independent means using a Welch interval and delta-method ratio error.

    Parameters
    ----------
    candidate, reference : sequence of float
        Independent run values.
    margin : float
        Positive equivalence margin.
    method : str
        "unpaired_ratio" for a ratio minus one or "unpaired_difference" for a difference.
    power_factor : float
        Required ratio between the margin and standard error.

    Returns
    -------
    dict or None
        Equivalence result, or None for a ratio with nonpositive reference mean.
    """
    if method not in ("unpaired_difference", "unpaired_ratio"):
        raise ValueError("Choose unpaired_difference or unpaired_ratio.")
    c_values, r_values = candidate, reference
    c_mean, c_se = cluster_mean_se(c_values)
    r_mean, r_se = cluster_mean_se(r_values)
    if not math.isfinite(c_mean) or not math.isfinite(r_mean):
        raise ValueError("Independent samples must be finite.")
    value = c_mean - r_mean
    if method == "unpaired_ratio":
        if r_mean <= 0:
            return None
        # Delta method for the ratio of two independent means.
        ratio = c_mean / r_mean
        value = ratio - 1
        c_se, r_se = c_se / r_mean, ratio * r_se / r_mean
    se = math.hypot(c_se, r_se)
    critical = Z90
    if math.isfinite(se) and se > 0:
        # Welch-Satterthwaite degrees of freedom from the two variance contributions.
        inverse_df = (c_se / se) ** 4 / (len(c_values) - 1) + (r_se / se) ** 4 / (len(r_values) - 1)
        critical = float(t.ppf(0.95, 1 / inverse_df))
    return _interval_verdict(value, se, margin, power_factor, critical)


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
    for site, verdicts in verdicts_by_site.items():
        unknown = sorted({v for v in verdicts.values() if v not in KNOWN_VERDICTS})
        if unknown:
            raise ValueError(
                f"Unknown verdict(s) {unknown} for site {site!r}; "
                f"expected one of {list(KNOWN_VERDICTS)}"
            )
        sites[site] = {
            "verdicts": dict(verdicts),
            "non_pass_count": sum(v != VERDICT_PASS for v in verdicts.values()),
        }
    return {
        "sites": sites,
        "non_pass_count": sum(item["non_pass_count"] for item in sites.values()),
    }
