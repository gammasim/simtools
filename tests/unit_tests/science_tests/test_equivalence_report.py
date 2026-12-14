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
    assert comparison["summary"] == {"non_pass_count": 0, "sites": {}}
    assert len(comparison["diagnostics"]) == 1
    assert TEST_A in comparison["diagnostics"][0]
    assert "No sites" in comparison["diagnostics"][0]
