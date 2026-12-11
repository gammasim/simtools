import math

import pytest

from simtools.science_tests import equivalence
from simtools.science_tests.equivalence_report import (
    build_equivalence_comparison,
    build_equivalence_report,
)

NORTH = "North"
SOUTH = "South"
TEST_A = "triggered_count_ratio"
TEST_B = "trigger_probability"


def _pass_spec():
    # Relative differences +0.001, -0.001, 0, 0 -> mean 0, se about 4e-4, margin 0.05.
    return {
        "margin": 0.05,
        "candidate": [1.0, 1.001, 0.999, 1.0],
        "reference": [1.0, 1.0, 1.0, 1.0],
    }


def _fail_spec():
    # Constant relative difference +0.3 with zero se, margin 0.1: interval outside margin.
    return {"margin": 0.1, "candidate": [1.3] * 5, "reference": [1.0] * 5}


def _underpowered_spec():
    # Relative differences 0 and 0.2: mean 0.1, se 0.1 > margin / 4 = 0.05.
    return {"margin": 0.2, "candidate": [1.0, 1.2], "reference": [1.0, 1.0]}


def test_pass_case_with_tight_se():
    report = build_equivalence_report({"sites": {NORTH: {TEST_A: _pass_spec()}}})
    result = report["sites"][NORTH]["tests"][TEST_A]
    assert result["verdict"] == equivalence.VERDICT_PASS
    assert result["value"] == pytest.approx(0.0, abs=1e-12)
    # sample sd of [0, 1e-3, -1e-3, 0] is 1e-3 * sqrt(2 / 3); se = sd / sqrt(4)
    assert result["se"] == pytest.approx(1e-3 * math.sqrt(2 / 3) / 2, rel=1e-9)
    assert result["margin"] == pytest.approx(0.05)
    assert result["lower"] == pytest.approx(result["value"] - equivalence.Z90 * result["se"])
    assert result["upper"] == pytest.approx(result["value"] + equivalence.Z90 * result["se"])


def test_fail_case():
    report = build_equivalence_report({"sites": {NORTH: {TEST_A: _fail_spec()}}})
    result = report["sites"][NORTH]["tests"][TEST_A]
    assert result["verdict"] == equivalence.VERDICT_FAIL
    assert result["value"] == pytest.approx(0.3)
    assert result["se"] == pytest.approx(0.0)
    assert report["non_pass_count"] == 1


def test_underpowered_with_few_events():
    report = build_equivalence_report({"sites": {NORTH: {TEST_A: _underpowered_spec()}}})
    result = report["sites"][NORTH]["tests"][TEST_A]
    assert result["verdict"] == equivalence.VERDICT_UNDERPOWERED
    assert result["value"] == pytest.approx(0.1)
    assert result["se"] == pytest.approx(0.1)


def test_single_event_gives_underpowered_with_null_se():
    spec = {"margin": 0.2, "candidate": [1.1], "reference": [1.0]}
    report = build_equivalence_report({"sites": {NORTH: {TEST_A: spec}}})
    result = report["sites"][NORTH]["tests"][TEST_A]
    assert result["verdict"] == equivalence.VERDICT_UNDERPOWERED
    assert result["value"] == pytest.approx(0.1)
    assert result["se"] is None
    assert result["lower"] is None
    assert result["upper"] is None


def test_power_factor_default_and_override():
    spec = {"margin": 0.1, "candidate": [1.0, 1.01, 0.99, 1.0], "reference": [1.0] * 4}
    default = build_equivalence_report({"sites": {NORTH: {TEST_A: spec}}})
    strict = build_equivalence_report({"sites": {NORTH: {TEST_A: spec | {"power_factor": 100.0}}}})
    assert default["sites"][NORTH]["tests"][TEST_A]["verdict"] == equivalence.VERDICT_PASS
    assert strict["sites"][NORTH]["tests"][TEST_A]["verdict"] == equivalence.VERDICT_UNDERPOWERED


@pytest.mark.parametrize(
    "spec",
    [
        {"margin": 0.1, "candidate": [], "reference": []},
        {"margin": 0.1, "candidate": [1.0, 1.0], "reference": []},
        {"margin": 0.1, "reference": [1.0, 1.0]},
        {"margin": 0.1, "candidate": None, "reference": [1.0]},
    ],
)
def test_missing_samples_give_missing_verdict(spec):
    report = build_equivalence_report({"sites": {NORTH: {TEST_A: spec}}})
    result = report["sites"][NORTH]["tests"][TEST_A]
    assert result["verdict"] == equivalence.VERDICT_MISSING
    assert result["value"] is None
    assert result["se"] is None
    assert result["lower"] is None
    assert result["upper"] is None
    assert result["margin"] == pytest.approx(0.1)
    assert report["non_pass_count"] == 1


def test_key_layout_and_non_pass_totals():
    config = {
        "sites": {
            NORTH: {TEST_A: _pass_spec(), TEST_B: _fail_spec()},
            SOUTH: {
                TEST_A: {"margin": 0.1, "candidate": [], "reference": []},
                TEST_B: _underpowered_spec(),
                "extra": _pass_spec(),
            },
        }
    }
    report = build_equivalence_report(config)

    assert set(report) == {"sites", "non_pass_count"}
    assert set(report["sites"]) == {NORTH, SOUTH}
    north = report["sites"][NORTH]
    south = report["sites"][SOUTH]
    assert set(north) == {"verdicts", "non_pass_count", "tests"}
    assert north["verdicts"] == {TEST_A: equivalence.VERDICT_PASS, TEST_B: equivalence.VERDICT_FAIL}
    assert north["non_pass_count"] == 1
    assert south["verdicts"] == {
        TEST_A: equivalence.VERDICT_MISSING,
        TEST_B: equivalence.VERDICT_UNDERPOWERED,
        "extra": equivalence.VERDICT_PASS,
    }
    assert south["non_pass_count"] == 2
    assert set(south["tests"]) == {TEST_A, TEST_B, "extra"}
    assert report["non_pass_count"] == 3


def test_empty_config_has_zero_total():
    assert build_equivalence_report({"sites": {}}) == {"sites": {}, "non_pass_count": 0}


def test_missing_margin_raises():
    with pytest.raises(KeyError, match="margin"):
        build_equivalence_report(
            {"sites": {NORTH: {TEST_A: {"candidate": [1.0], "reference": [1.0]}}}}
        )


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


def test_test_in_only_one_file_is_missing_and_others_unchanged():
    reference = {NORTH: {TEST_A: [1.0, 1.0, 1.0, 1.0], TEST_B: [1.0, 1.0]}}
    candidate = {NORTH: {TEST_A: [1.0, 1.0, 1.0, 1.0]}}
    margins = {TEST_A: 0.05, TEST_B: 0.05}

    comparison = build_equivalence_comparison(reference, candidate, margins)

    assert comparison["comparisons"][NORTH][TEST_A]["verdict"] == equivalence.VERDICT_PASS
    assert comparison["comparisons"][NORTH][TEST_B]["verdict"] == equivalence.VERDICT_MISSING
    assert comparison["summary"]["non_pass_count"] == 1


def test_configured_margins_without_any_site_give_diagnostic_and_no_comparisons():
    comparison = build_equivalence_comparison({}, {}, {TEST_A: 0.05})

    assert comparison["comparisons"] == {}
    assert comparison["summary"] == {"non_pass_count": 0, "sites": {}}
    assert len(comparison["diagnostics"]) == 1
    assert TEST_A in comparison["diagnostics"][0]
    assert "No sites" in comparison["diagnostics"][0]


def test_no_sites_and_no_margins_gives_no_diagnostic():
    comparison = build_equivalence_comparison({}, {}, {})

    assert comparison["comparisons"] == {}
    assert comparison["diagnostics"] == []
