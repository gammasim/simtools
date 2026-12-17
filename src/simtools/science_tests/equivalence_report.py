"""Build science-test equivalence reports from paired or independent samples."""

import math

from simtools.science_tests import equivalence

DEFAULT_POWER_FACTOR = 4.0
NON_PASS_COUNT_KEY = "non_pass_count"
FAILED_COUNT_KEY = "failed_count"
UNDERPOWERED_COUNT_KEY = "underpowered_count"


def build_equivalence_comparison(reference, candidate, margins, power_factor=DEFAULT_POWER_FACTOR):
    """Return the equivalence result of each site and test from two sample mappings.

    Every site in either sample mapping is compared for the union of the tests found in the
    samples and the configured margins. Lists are paired by index. For independent runs
    supply both samples as mappings with "values" lists and matching "method" keys.
    Use "unpaired_difference" for absolute differences of means and "unpaired_ratio"
    for the ratio of means minus one. Grouped test names of the form "test/group"
    inherit the margin of "test" unless given an explicit margin. A paired test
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
        Equivalence margin by test name.
    power_factor : float
        Power factor applied to every test.

    Returns
    -------
    dict
        ``comparisons`` maps site and test name to the equivalence dict (value, se, margin,
        lower, upper, verdict); ``diagnostics`` lists messages for MISSING tests; ``summary``
        holds ``non_pass_count`` in total and per site under ``sites``, and divides the total
        into ``underpowered_count`` and ``failed_count`` (FAIL or MISSING). Non-finite numbers
        are written as None.
    """
    for test_name, margin in margins.items():
        if not math.isfinite(margin) or margin <= 0:
            raise ValueError(f"Equivalence margin for {test_name} must be finite and positive.")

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
    verdicts = _verdicts_by_site(comparisons)
    summary = equivalence.summarize_verdicts(verdicts)
    underpowered = sum(
        verdict == equivalence.VERDICT_UNDERPOWERED
        for site_verdicts in verdicts.values()
        for verdict in site_verdicts.values()
    )
    return {
        "comparisons": {site: results for site, results in comparisons.items() if results},
        "diagnostics": diagnostics,
        "summary": {
            NON_PASS_COUNT_KEY: summary[NON_PASS_COUNT_KEY],
            FAILED_COUNT_KEY: summary[NON_PASS_COUNT_KEY] - underpowered,
            UNDERPOWERED_COUNT_KEY: underpowered,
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
    tests = set(reference_tests) | set(candidate_tests)
    groups = {name.partition("/")[0] for name in tests}
    for test_name in sorted(tests | (set(margins) - groups)):
        spec = {
            "margin": margins.get(test_name, margins.get(test_name.partition("/")[0])),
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
    elif isinstance(candidate, dict) or isinstance(reference, dict):
        return _compare_independent(label, spec)
    elif len(candidate) != len(reference):
        diagnostic = (
            f"{label}: {len(candidate)} candidate and {len(reference)} reference samples. "
            "Samples must pair by index."
        )
    else:
        return _json_safe(_test_result(spec)), None
    return _missing_result(spec["margin"]), diagnostic


def _compare_independent(label, spec):
    """Compare independent samples using the uncertainty of both means."""
    candidate, reference = spec["candidate"], spec["reference"]
    if not isinstance(candidate, dict) or not isinstance(reference, dict):
        raise ValueError(f"{label}: cannot mix paired and independent samples.")
    method = candidate.get("method")
    if reference.get("method") != method:
        raise ValueError(f"{label}: supply matching unpaired_difference or unpaired_ratio methods.")
    c_values, r_values = candidate.get("values"), reference.get("values")
    if not c_values or not r_values:
        return _missing_result(spec["margin"]), f"{label}: independent samples are missing."
    result = equivalence.independent_equivalence(
        c_values, r_values, spec["margin"], method, spec["power_factor"]
    )
    if result is None:
        return _missing_result(spec["margin"]), f"{label}: reference mean must be positive."
    result.update(method=method, candidate_count=len(c_values), reference_count=len(r_values))
    return _json_safe(result), None


def _test_result(spec):
    """Return the equivalence dict of one paired test."""
    margin = spec["margin"]
    candidate = spec["candidate"]
    reference = spec["reference"]
    value, se = equivalence.paired_relative_difference(candidate, reference)
    return equivalence.equivalence(value, se, margin, spec["power_factor"])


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
