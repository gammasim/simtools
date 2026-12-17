import math

import pytest

from simtools.science_tests import equivalence


@pytest.mark.parametrize(
    ("value", "se", "expected"),
    [
        (0.0, 0.1, "PASS"),  # interval [-0.16, 0.16] inside [-1, 1]
        (2.0, 0.1, "FAIL"),  # interval entirely above the margin
        (-2.0, 0.1, "FAIL"),  # interval entirely below the margin
        (0.95, 0.1, "FAIL"),  # straddles the upper margin, well powered
        (0.0, 0.5, "UNDERPOWERED"),  # se above margin / 4, interval inside
    ],
)
def test_equivalence_verdict_table(value, se, expected):
    result = equivalence.equivalence(value, se, 1.0)
    assert result["verdict"] == expected
    assert result["lower"] == pytest.approx(value - equivalence.Z90 * se)
    assert result["upper"] == pytest.approx(value + equivalence.Z90 * se)


def test_equivalence_fail_takes_precedence_over_underpowered():
    # Interval entirely outside the margin is FAIL even though se is large.
    assert equivalence.equivalence(5.0, 1.0, 1.0)["verdict"] == "FAIL"


@pytest.mark.parametrize(
    ("value", "se", "margin", "power_factor", "match"),
    [
        (0.0, None, 0.0, 4.0, "margin must be positive"),
        (0.0, math.inf, 1.0, 0.0, "power_factor must be positive"),
        (math.nan, 0.1, 1.0, 4.0, "value must be finite"),
        (math.inf, 0.1, 1.0, 4.0, "value must be finite"),
        (0.0, -0.1, 1.0, 4.0, "se must be non-negative"),
        (0.0, 0.1, 0.0, 4.0, "margin must be positive"),
        (0.0, 0.1, -1.0, 4.0, "margin must be positive"),
        (0.0, 0.1, 1.0, 0.0, "power_factor must be positive"),
    ],
)
def test_equivalence_rejects_invalid_inputs(value, se, margin, power_factor, match):
    with pytest.raises(ValueError, match=match):
        equivalence.equivalence(value, se, margin, power_factor)


@pytest.mark.parametrize(
    ("value", "se"),
    [(0.0, math.inf), (0.0, math.nan), (None, math.inf), (0.1, None)],
)
def test_equivalence_without_finite_se_is_underpowered(value, se):
    # Fewer than two events (cluster_mean_se gives se = inf): not decidable, not an error.
    result = equivalence.equivalence(value, se, 1.0)
    assert result["verdict"] == "UNDERPOWERED"
    assert result["lower"] is None
    assert result["upper"] is None


def test_equivalence_none_se_reports_infinite_se():
    result = equivalence.equivalence(0.1, None, 1.0)
    assert result["se"] == math.inf
    assert result["value"] == pytest.approx(0.1)


def test_cluster_mean_se():
    mean, se = equivalence.cluster_mean_se([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert se == pytest.approx(1.0 / math.sqrt(3))
    assert equivalence.cluster_mean_se([1.0])[1] == math.inf


def test_cluster_mean_se_without_events():
    mean, se = equivalence.cluster_mean_se([])
    assert math.isnan(mean)
    assert se == math.inf


def test_paired_relative_difference_skips_non_positive_reference():
    mean, se = equivalence.paired_relative_difference([2.0, 3.0, 4.0], [1.0, 2.0, 0.0])
    # per-event relative differences: 1.0 and 0.5 (third event has r = 0)
    assert mean == pytest.approx(0.75)
    assert se == pytest.approx(0.25)  # std(ddof=1) = 0.3536, divided by sqrt(2)


def test_paired_relative_difference_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        equivalence.paired_relative_difference([1.0], [1.0, 2.0])


def test_summarize_verdicts_counts_non_pass():
    verdicts = {
        "North": {"bias": "PASS", "throughput": "FAIL", "rate": "UNDERPOWERED"},
        "South": {"bias": "PASS", "throughput": "PASS", "rate": "MISSING"},
    }
    summary = equivalence.summarize_verdicts(verdicts)
    assert summary["non_pass_count"] == 3
    assert summary["sites"]["North"]["non_pass_count"] == 2
    assert summary["sites"]["South"]["non_pass_count"] == 1
    assert summary["sites"]["South"]["verdicts"] == verdicts["South"]


def test_summarize_verdicts_all_pass():
    summary = equivalence.summarize_verdicts({"North": {"bias": "PASS"}})
    assert summary == {
        "sites": {"North": {"verdicts": {"bias": "PASS"}, "non_pass_count": 0}},
        "non_pass_count": 0,
    }


def test_summarize_verdicts_unknown_verdict_raises():
    with pytest.raises(ValueError, match="Unknown verdict"):
        equivalence.summarize_verdicts({"North": {"bias": "MAYBE"}})


@pytest.mark.parametrize(
    ("value", "se"),
    [(0.0, 0.1), (2.0, 0.1), (-2.0, 0.1), (0.95, 0.1), (0.0, 0.5), (0.0, None)],
)
def test_equivalence_matches_original_obdeect_validation(value, se):
    gates = pytest.importorskip("obdeect_validation.gates")
    assert equivalence.equivalence(value, se, 1.0) == gates.equivalence(value, se, 1.0)


@pytest.mark.parametrize(("margin", "power_factor"), [(0.0, 4.0), (0.1, 0.0), (0.1, float("nan"))])
def test_invalid_equivalence_configuration_rejected_without_standard_error(margin, power_factor):
    with pytest.raises(ValueError, match=r"margin|power_factor"):
        equivalence.equivalence(0.0, None, margin, power_factor)


def test_invalid_independent_method():
    with pytest.raises(ValueError, match="Choose unpaired_difference"):
        equivalence.independent_equivalence([1], [1], 1, "unknown")
