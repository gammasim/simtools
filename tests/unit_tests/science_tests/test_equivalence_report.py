import math

import pytest

from simtools.science_tests import equivalence
from simtools.science_tests.equivalence_report import (
    build_equivalence_comparison,
)

NORTH = "North"
TEST_A = "triggered_count_ratio"
TEST_B = "trigger_probability"


def test_configured_margin_absent_from_both_samples_is_missing():
    reference = {NORTH: {TEST_A: [1.0, 1.0, 1.0, 1.0]}}
    candidate = {NORTH: {TEST_A: [1.001, 1.0, 0.999, 1.0]}}
    margins = {TEST_A: 0.05, TEST_B: 0.05}

    comparison = build_equivalence_comparison(reference, candidate, margins)

    assert comparison["comparisons"][NORTH][TEST_A]["verdict"] == equivalence.VERDICT_PASS
    absent = comparison["comparisons"][NORTH][TEST_B]
    assert absent["verdict"] == equivalence.VERDICT_MISSING
    assert absent["margin"] == pytest.approx(0.05)
    assert (
        f"{NORTH} {TEST_B}: candidate or reference samples are missing."
        in (comparison["diagnostics"])
    )
    assert comparison["summary"]["non_pass_count"] == 1
    assert comparison["summary"]["sites"] == {NORTH: {"non_pass_count": 1}}


def test_configured_margins_without_any_site_give_diagnostic_and_no_comparisons():
    comparison = build_equivalence_comparison({}, {}, {TEST_A: 0.05})

    assert comparison["comparisons"] == {}
    assert comparison["summary"] == {
        "non_pass_count": 0,
        "failed_count": 0,
        "underpowered_count": 0,
        "sites": {},
    }
    assert len(comparison["diagnostics"]) == 1
    assert TEST_A in comparison["diagnostics"][0]
    assert "No sites" in comparison["diagnostics"][0]


def _independent(values, method="unpaired_ratio"):
    return {NORTH: {"rate/group": {"method": method, "values": values}}}


@pytest.mark.parametrize(
    ("method", "value", "se"),
    [
        ("unpaired_difference", 1, (1 + 1 / 3) ** 0.5),
        ("unpaired_ratio", 0.5, (2.25 + 1 / 3) ** 0.5 / 2),
    ],
)
def test_independent_means(method, value, se):
    comparison = build_equivalence_comparison(
        _independent([1, 3], method), _independent([4, 2, 3], method), {"rate": 0.1}
    )
    assert comparison["summary"]["non_pass_count"] == 1
    result = comparison["comparisons"][NORTH]["rate/group"]
    assert result["method"] == method
    assert result["reference_count"] == 2
    assert result["candidate_count"] == 3
    assert math.isclose(result["value"], value)
    assert math.isclose(result["se"], se)
    assert result["verdict"] == equivalence.VERDICT_UNDERPOWERED


@pytest.mark.parametrize(
    ("baseline", "candidate", "verdict"),
    [
        ([1], [1, 1], "UNDERPOWERED"),
        ([1, 1], [1, 1], "PASS"),
        ([1, 1], [2, 2], "FAIL"),
        ([0, 0], [1, 1], "MISSING"),
        ([], [1, 1], "MISSING"),
    ],
)
def test_independent_verdicts(baseline, candidate, verdict):
    comparison = build_equivalence_comparison(
        _independent(baseline), _independent(candidate), {"rate": 0.1}
    )
    assert comparison["comparisons"][NORTH]["rate/group"]["verdict"] == verdict
    assert bool(comparison["diagnostics"]) == (verdict == "MISSING")


@pytest.mark.parametrize(
    ("baseline", "message"),
    [
        (_independent([1], "unpaired_difference"), "matching"),
        ({NORTH: {"rate/group": [1]}}, "cannot mix"),
        (_independent([float("nan")]), "finite"),
    ],
)
def test_invalid_independent_samples(baseline, message):
    with pytest.raises(ValueError, match=message):
        build_equivalence_comparison(baseline, _independent([1]), {"rate": 0.1})


def test_welch_interval_with_one_degree_of_freedom():
    comparison = build_equivalence_comparison(
        _independent([1, 1]), _independent([0, 2]), {"rate": 5}
    )
    result = comparison["comparisons"][NORTH]["rate/group"]
    assert math.isclose(result["upper"], 6.3137515, rel_tol=1e-6)
    assert math.isclose(result["lower"], -6.3137515, rel_tol=1e-6)
    assert result["verdict"] == equivalence.VERDICT_FAIL


def test_summary_separates_underpowered_from_failed_tests():
    reference = {"North": {"a": [1.0, 1.0, 1.0], "b": [1.0], "c": [1.0, 1.0]}}
    candidate = {"North": {"a": [2.0, 2.0, 2.0], "b": [1.0]}}

    summary = build_equivalence_comparison(reference, candidate, {"a": 0.1, "b": 0.1, "c": 0.1})[
        "summary"
    ]

    assert summary["non_pass_count"] == 3
    assert summary["failed_count"] == 2
    assert summary["underpowered_count"] == 1
