"""Build the science-test parity report from candidate and reference samples.

For each site and test, the paired relative difference of candidate and reference values
is tested for equivalence with :func:`science_tests.parity.equivalence`. Tests without candidate
or reference samples are reported as MISSING.
"""

import math

from simtools.science_tests import parity

DEFAULT_POWER_FACTOR = 4.0
TESTS_KEY = "tests"
NON_PASS_COUNT_KEY = "non_pass_count"


def build_parity_report(config):
    """Return the parity report for a configuration of sites and tests.

    Parameters
    ----------
    config : dict
        ``{"sites": {site: {test_name: {"margin": float, "power_factor": float (optional),
        "candidate": [floats], "reference": [floats]}}}}``.

    Returns
    -------
    dict
        Output of :func:`science_tests.parity.summarize_verdicts` with the
        equivalence result of each test stored under ``sites[site]["tests"][test_name]``.
        Non-finite numbers are written as None.
    """
    verdicts_by_site = {}
    tests_by_site = {}
    for site, tests in config["sites"].items():
        verdicts_by_site[site] = {}
        tests_by_site[site] = {}
        for test_name, spec in tests.items():
            result = _test_result(spec)
            tests_by_site[site][test_name] = result
            verdicts_by_site[site][test_name] = result["verdict"]
    report = parity.summarize_verdicts(verdicts_by_site)
    for site, summary in report["sites"].items():
        summary[TESTS_KEY] = {
            name: _json_safe(result) for name, result in tests_by_site[site].items()
        }
    return report


def build_equivalence_comparison(reference, candidate, margins, power_factor=DEFAULT_POWER_FACTOR):
    """Return the equivalence result of each site and test from two sample mappings.

    Samples are paired by index within each test. A test without a margin, without samples on
    one side, or with different numbers of candidate and reference samples gets verdict MISSING
    and a diagnostic. Diagnostics do not change the verdicts of the other tests.

    Parameters
    ----------
    reference : dict
        ``{site: {test_name: [floats]}}`` reference samples.
    candidate : dict
        ``{site: {test_name: [floats]}}`` candidate samples.
    margins : dict
        Relative equivalence margin by test name.
    power_factor : float
        Power factor applied to every test.

    Returns
    -------
    dict
        ``comparisons`` maps site and test name to the equivalence dict (value, se, margin,
        lower, upper, verdict); ``diagnostics`` lists messages for MISSING tests; ``summary``
        holds ``non_pass_count`` in total and per site under ``sites``. Non-finite numbers are
        written as None.
    """
    comparisons = {}
    diagnostics = []
    verdicts_by_site = {}
    for site in sorted(set(reference) | set(candidate)):
        reference_tests = reference.get(site, {})
        candidate_tests = candidate.get(site, {})
        comparisons[site] = {}
        verdicts_by_site[site] = {}
        for test_name in sorted(set(reference_tests) | set(candidate_tests)):
            result, diagnostic = _equivalence_result(
                f"{site} {test_name}",
                candidate_tests.get(test_name) or [],
                reference_tests.get(test_name) or [],
                margins.get(test_name),
                power_factor,
            )
            comparisons[site][test_name] = result
            verdicts_by_site[site][test_name] = result["verdict"]
            if diagnostic:
                diagnostics.append(diagnostic)
    summary = parity.summarize_verdicts(verdicts_by_site)
    return {
        "comparisons": {site: results for site, results in comparisons.items() if results},
        "diagnostics": diagnostics,
        "summary": {
            NON_PASS_COUNT_KEY: summary[NON_PASS_COUNT_KEY],
            "sites": {
                site: {NON_PASS_COUNT_KEY: item[NON_PASS_COUNT_KEY]}
                for site, item in summary["sites"].items()
            },
        },
    }


def _equivalence_result(label, candidate, reference, margin, power_factor):
    """Return ``(result, diagnostic)`` for one test.

    The diagnostic is None when the test is compared.
    """
    if margin is None:
        return _missing_result(None), f"{label}: no equivalence margin given."
    if not candidate or not reference:
        return _missing_result(margin), f"{label}: candidate or reference samples are missing."
    if len(candidate) != len(reference):
        message = f"{label}: {len(candidate)} candidate and {len(reference)} reference samples."
        return _missing_result(margin), f"{message} Samples must pair by index."
    result = _test_result(
        {
            "margin": margin,
            "candidate": candidate,
            "reference": reference,
            "power_factor": power_factor,
        }
    )
    return _json_safe(result), None


def _test_result(spec):
    """Return the equivalence dict of one test, MISSING if either sample set is empty."""
    margin = spec["margin"]
    candidate = spec.get("candidate") or []
    reference = spec.get("reference") or []
    if not candidate or not reference:
        return _missing_result(margin)
    value, se = parity.paired_relative_difference(candidate, reference)
    return parity.equivalence(value, se, margin, spec.get("power_factor", DEFAULT_POWER_FACTOR))


def _missing_result(margin):
    """Return the equivalence dict of a test that cannot be compared."""
    return {
        "value": None,
        "se": None,
        "margin": None if margin is None else float(margin),
        "lower": None,
        "upper": None,
        "verdict": parity.VERDICT_MISSING,
    }


def _json_safe(result):
    """Return a copy of an equivalence dict with non-finite floats replaced by None."""
    return {
        key: (value if not isinstance(value, float) or math.isfinite(value) else None)
        for key, value in result.items()
    }
