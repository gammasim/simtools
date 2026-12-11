import numpy as np
import pytest

from simtools.statistics import (
    chi2_two_sample,
    compare_histogram_counts,
    compare_samples_with_statistics,
    max_curve_deviation,
    ratio_with_binomial_error,
)


def test_compare_histogram_counts_uses_binned_ks_statistic():
    result = compare_histogram_counts([3, 1], [1, 3])

    assert result["metric"] == "ks"
    assert result["ks_statistic"] == pytest.approx(0.5)
    assert result["value"] == pytest.approx(0.5)
    assert result["valid"]


def test_compare_histogram_counts_uses_jensen_shannon_distance():
    result = compare_histogram_counts([1, 0], [0, 1], metric="jensen_shannon")

    assert result["jensen_shannon_distance"] == pytest.approx(1.0)
    assert result["value"] == pytest.approx(1.0)
    assert result["valid"]


def test_compare_histogram_counts_uses_wasserstein_distance():
    result = compare_histogram_counts([1, 0], [0, 1], metric="wasserstein", bin_edges=[1, 2, 3])

    assert result["wasserstein_distance"] == pytest.approx(1.0)
    assert result["value"] == pytest.approx(1.0)
    assert result["valid"]


def test_compare_histogram_counts_is_invariant_to_count_scale():
    baseline = compare_histogram_counts([1, 3], [2, 2], metric="jensen_shannon")
    scaled = compare_histogram_counts([10, 30], [20, 20], metric="jensen_shannon")

    assert scaled["jensen_shannon_distance"] == pytest.approx(baseline["jensen_shannon_distance"])
    assert scaled["value"] == pytest.approx(baseline["value"])


def test_compare_histogram_counts_returns_invalid_for_empty_data():
    result = compare_histogram_counts([0, 0], [1, 0], metric="jensen_shannon")

    assert result == {
        "metric": "jensen_shannon",
        "value": None,
        "valid": False,
        "reason": "insufficient_data",
    }


@pytest.mark.parametrize(
    ("counts1", "counts2"),
    [([-1, 1], [1, 1]), ([np.nan, 1], [1, 1]), ([1, 2], [1])],
)
def test_compare_histogram_counts_rejects_invalid_counts(counts1, counts2):
    with pytest.raises(ValueError, match="must"):
        compare_histogram_counts(counts1, counts2)


def test_compare_histogram_counts_rejects_invalid_wasserstein_edges():
    with pytest.raises(ValueError, match="strictly increasing"):
        compare_histogram_counts([1, 1], [1, 1], metric="wasserstein", bin_edges=[0, 2, 1])


def test_compare_histogram_counts_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unsupported"):
        compare_histogram_counts([1], [1], metric="unknown")


def test_compare_samples_with_statistics_returns_statistics():
    baseline = np.array([1.0, 2.0, 3.0, 4.0])
    candidate = np.array([1.0, 2.0, 2.5, 4.0])

    result = compare_samples_with_statistics(baseline, candidate)

    assert result["value"] == pytest.approx(0.25)
    assert result["pvalue"] == pytest.approx(1.0)
    assert result["ks_pvalue"] == pytest.approx(result["pvalue"])
    assert result["valid"]
    assert result["reason"] == "ok"


def test_compare_samples_with_statistics_empty_samples():
    result = compare_samples_with_statistics([], [], [0.0, 1.0])
    assert result["ks_statistic"] is None
    assert result["ks_pvalue"] is None


def test_compare_samples_with_statistics_uses_wasserstein_distance():
    result = compare_samples_with_statistics(
        baseline_samples=[1.1, 1.2],
        candidate_samples=[2.1, 2.2],
        bin_edges=[1.0, 2.0, 3.0],
        metric="wasserstein",
    )

    assert result["metric"] == "wasserstein"
    assert result["wasserstein_distance"] == pytest.approx(1.0)
    assert result["baseline_counts"] == [2, 0]
    assert result["candidate_counts"] == [0, 2]
    assert result["value"] == pytest.approx(1.0)


def test_chi2_two_sample_identical_histograms():
    result = chi2_two_sample([10, 20, 30], [10, 20, 30])

    assert result["chi2"] == pytest.approx(0.0)
    assert result["ndf"] == 2
    assert result["pvalue"] == pytest.approx(1.0)
    assert np.allclose(result["pulls"], 0.0)


def test_chi2_two_sample_exact_scaling_gives_zero_chi2():
    result = chi2_two_sample([10, 20, 30], [40, 80, 120])

    assert result["chi2"] == pytest.approx(0.0, abs=1e-12)
    assert result["pvalue"] == pytest.approx(1.0)
    assert np.allclose(result["pulls"], 0.0, atol=1e-12)


def test_chi2_two_sample_shifted_counts_known_pulls():
    # Equal totals N1 = N2 = 30: pull = (n1 - n2) / sqrt(n1 + n2)
    result = chi2_two_sample([10, 20], [12, 18])

    assert result["pulls"][0] == pytest.approx(-2.0 / np.sqrt(22.0))
    assert result["pulls"][1] == pytest.approx(2.0 / np.sqrt(38.0))
    assert result["chi2"] == pytest.approx(60.0 / 209.0)
    assert result["chi2"] > 0
    assert result["ndf"] == 1
    assert 0 < result["pvalue"] < 1


def test_chi2_two_sample_different_totals_known_pulls():
    # N1 = 30, N2 = 50: pull = (n1 * N2 - n2 * N1) / sqrt(N1 * N2 * (n1 + n2))
    result = chi2_two_sample([10, 20], [20, 30])

    assert result["pulls"][0] == pytest.approx(-np.sqrt(2.0) / 3.0)
    assert result["pulls"][1] == pytest.approx(2.0 / np.sqrt(30.0))
    assert result["chi2"] == pytest.approx(16.0 / 45.0)


def test_chi2_two_sample_skips_empty_bins():
    result = chi2_two_sample([10, 20, 0], [12, 18, 0])

    assert np.isnan(result["pulls"][2])
    assert np.isfinite(result["pulls"][:2]).all()
    assert result["ndf"] == 1
    assert result["chi2"] == pytest.approx(60.0 / 209.0)


def test_chi2_two_sample_single_used_bin_has_nan_pvalue():
    result = chi2_two_sample([10, 0], [12, 0])

    assert result["ndf"] == 0
    assert np.isnan(result["pvalue"])


@pytest.mark.parametrize(
    ("counts1", "counts2", "match"),
    [
        ([1, 2], [1], "equal length"),
        ([[1, 2]], [[1, 2]], "one-dimensional"),
        ([-1, 2], [1, 2], "negative"),
        ([0, 0], [1, 2], "non-zero total"),
        ([1, 2], [0, 0], "non-zero total"),
    ],
)
def test_chi2_two_sample_rejects_invalid_input(counts1, counts2, match):
    with pytest.raises(ValueError, match=match):
        chi2_two_sample(counts1, counts2)


def test_ratio_with_binomial_error_known_values():
    ratio, error = ratio_with_binomial_error(50, 100)

    assert ratio == pytest.approx(0.5)
    assert error == pytest.approx(0.05)


def test_ratio_with_binomial_error_full_and_empty_efficiency():
    assert ratio_with_binomial_error(10, 10) == (pytest.approx(1.0), pytest.approx(0.0))
    assert ratio_with_binomial_error(0, 10) == (pytest.approx(0.0), pytest.approx(0.0))


def test_ratio_with_binomial_error_zero_total_returns_nan():
    ratio, error = ratio_with_binomial_error(0, 0)

    assert np.isnan(ratio)
    assert np.isnan(error)


@pytest.mark.parametrize(
    ("passed", "total", "match"),
    [
        (11, 10, "must not exceed"),
        (-1, 10, "must not be negative"),
        (1, -10, "must not be negative"),
    ],
)
def test_ratio_with_binomial_error_rejects_invalid_counts(passed, total, match):
    with pytest.raises(ValueError, match=match):
        ratio_with_binomial_error(passed, total)


def test_max_curve_deviation_constant_offset():
    x = [0.0, 1.0, 2.0, 3.0]
    deviation = max_curve_deviation(x, x, x, np.array(x) + 0.1)

    assert deviation == pytest.approx(0.1)


def test_max_curve_deviation_interpolates_onto_union_grid():
    # Line y = x on [0, 2] sampled at its ends; reference has y = 1.5 at x = 1.
    deviation = max_curve_deviation([0.0, 2.0], [0.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.5, 2.0])

    assert deviation == pytest.approx(0.5)


def test_max_curve_deviation_uses_overlap_range_only():
    deviation = max_curve_deviation(
        [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [1.2, 2.2, 3.2]
    )

    assert deviation == pytest.approx(0.2)


def test_max_curve_deviation_relative():
    # |y1 - y2| / |y2| with y2 = x + 0.1 for x in [1, 3]: largest at x = 1.
    x = [1.0, 2.0, 3.0]
    deviation = max_curve_deviation(x, x, x, np.array(x) + 0.1, relative=True)

    assert deviation == pytest.approx(0.1 / 1.1)


def test_max_curve_deviation_relative_ignores_zero_reference():
    deviation = max_curve_deviation(
        [0.0, 1.0, 2.0], [0.5, 1.5, 2.5], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], relative=True
    )

    assert deviation == pytest.approx(0.5)


def test_max_curve_deviation_relative_all_zero_reference_returns_nan():
    deviation = max_curve_deviation([0.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0], relative=True)

    assert np.isnan(deviation)


def test_max_curve_deviation_rejects_non_overlapping_ranges():
    with pytest.raises(ValueError, match="do not overlap"):
        max_curve_deviation([0.0, 1.0], [0.0, 1.0], [2.0, 3.0], [2.0, 3.0])


@pytest.mark.parametrize(
    ("x1", "y1", "x2", "y2", "match"),
    [
        ([0.0, 2.0, 1.0], [0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 1.0], "strictly increasing"),
        ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0, 2.0], "equal length"),
        ([], [], [0.0, 1.0], [0.0, 1.0], "at least one point"),
    ],
)
def test_max_curve_deviation_rejects_invalid_curves(x1, y1, x2, y2, match):
    with pytest.raises(ValueError, match=match):
        max_curve_deviation(x1, y1, x2, y2)
