"""Build the science-test equivalence report from candidate and reference samples.

For each site and test, the paired relative difference of candidate and reference values
is tested for equivalence with :func:`science_tests.equivalence.equivalence`. Tests without
candidate or reference samples are reported as MISSING.
"""

import math

from simtools.science_tests import equivalence

DEFAULT_POWER_FACTOR = 4.0
TESTS_KEY = "tests"
NON_PASS_COUNT_KEY = "non_pass_count"


def build_equivalence_report(config):
    """Return the equivalence report for a configuration of sites and tests.

    Parameters
    ----------
    config : dict
        ``{"sites": {site: {test_name: {"margin": float, "power_factor": float (optional),
        "candidate": [floats], "reference": [floats]}}}}``.

    Returns
    -------
    dict
        Output of :func:`science_tests.equivalence.summarize_verdicts` with the
        equivalence result of each test stored under ``sites[site]["tests"][test_name]``.
        Non-finite numbers are written as None.
    """
    tests_by_site = {
        site: {name: _json_safe(_test_result(spec)) for name, spec in tests.items()}
        for site, tests in config["sites"].items()
    }
    report = equivalence.summarize_verdicts(_verdicts_by_site(tests_by_site))
    for site, summary in report["sites"].items():
        summary[TESTS_KEY] = tests_by_site[site]
    return report


def build_equivalence_comparison(reference, candidate, margins, power_factor=DEFAULT_POWER_FACTOR):
    """Return the equivalence result of each site and test from two sample mappings.

    Every site in either sample mapping is compared for the union of the tests found in the
    samples and the configured margins. Samples are paired by index within each test. A test
    without a margin, without samples on one side, or with different numbers of candidate and
    reference samples gets verdict MISSING and a diagnostic. Diagnostics do not change the
    verdicts of the other tests. If no site exists in either mapping, configured margins are
    reported as a diagnostic and no comparisons are made.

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
    sites = sorted(set(reference) | set(candidate))
    diagnostics = []
    if not sites and margins:
        diagnostics.append(
            "No sites in either sample file; configured equivalence margins for "
            f"{', '.join(sorted(margins))} were not compared."
        )
    comparisons = {}
    for site in sites:
        comparisons[site], site_diagnostics = _compare_site(
            site,
            reference.get(site, {}),
            candidate.get(site, {}),
            margins,
            power_factor,
        )
        diagnostics.extend(site_diagnostics)
    summary = equivalence.summarize_verdicts(_verdicts_by_site(comparisons))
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


def _compare_site(site, reference_tests, candidate_tests, margins, power_factor):
    """Return ``(results, diagnostics)`` for all tests of one site."""
    results = {}
    diagnostics = []
    for test_name in sorted(set(reference_tests) | set(candidate_tests) | set(margins)):
        spec = {
            "margin": margins.get(test_name),
            "candidate": candidate_tests.get(test_name) or [],
            "reference": reference_tests.get(test_name) or [],
            "power_factor": power_factor,
        }
        results[test_name], diagnostic = _compare_test(f"{site} {test_name}", spec)
        if diagnostic:
            diagnostics.append(diagnostic)
    return results, diagnostics


def _compare_test(label, spec):
    """Return ``(result, diagnostic)`` for one test; the diagnostic is None if compared."""
    candidate, reference = spec["candidate"], spec["reference"]
    if spec["margin"] is None:
        diagnostic = f"{label}: no equivalence margin given."
    elif not candidate or not reference:
        diagnostic = f"{label}: candidate or reference samples are missing."
    elif len(candidate) != len(reference):
        diagnostic = (
            f"{label}: {len(candidate)} candidate and {len(reference)} reference samples. "
            "Samples must pair by index."
        )
    else:
        return _json_safe(_test_result(spec)), None
    return _missing_result(spec["margin"]), diagnostic


def _test_result(spec):
    """Return the equivalence dict of one test, MISSING if either sample set is empty."""
    margin = spec["margin"]
    candidate = spec.get("candidate") or []
    reference = spec.get("reference") or []
    if not candidate or not reference:
        return _missing_result(margin)
    value, se = equivalence.paired_relative_difference(candidate, reference)
    return equivalence.equivalence(
        value, se, margin, spec.get("power_factor", DEFAULT_POWER_FACTOR)
    )


def _verdicts_by_site(results_by_site):
    """Return the verdict of each test: ``{site: {test_name: verdict}}``."""
    return {
        site: {name: result["verdict"] for name, result in results.items()}
        for site, results in results_by_site.items()
    }


def _missing_result(margin):
    """Return the equivalence dict of a test that cannot be compared."""
    return {
        "value": None,
        "se": None,
        "margin": None if margin is None else float(margin),
        "lower": None,
        "upper": None,
        "verdict": equivalence.VERDICT_MISSING,
    }


def _json_safe(result):
    """Return a copy of an equivalence dict with non-finite floats replaced by None."""
    return {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in result.items()
    }
