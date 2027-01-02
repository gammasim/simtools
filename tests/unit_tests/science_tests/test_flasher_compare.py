import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable, Table, vstack

from simtools.camera.waveform_metrics import TIMING_QUANTITIES
from simtools.science_tests.flasher_compare import (
    compare_flasher_response,
)

LEVELS = [1.0e4, 1.0e5, 1.0e6, 1.0e7]


def _summary(rows, noise=1.0):
    """Build a flasher response summary table from (level, gain, charge, std) rows.

    The pulse peak is a quarter of the charge with a 10 % dispersion (never clipped).
    """
    return Table(
        rows=[
            {
                "illumination": level,
                "gain": gain,
                "adc_sum": charge,
                "adc_sum_std": std,
                "peak_adc": charge / 4.0,
                "peak_adc_std": 0.1 * abs(charge / 4.0) + 1.0,
                "adc_sum_noise": noise,
                "event_count": 50,
            }
            for level, gain, charge, std in rows
        ]
    )


def _curve(levels, gain="HG", scale=1.0, saturation=None, cv=0.01):
    """Charge curve; with saturation, charge per photon falls as 1 / (1 + level / saturation)."""
    rows = []
    for level in levels:
        charge = level * 1.0e-2
        if saturation is not None:
            charge /= 1.0 + level / saturation
        charge *= scale
        rows.append((level, gain, charge, cv * charge))
    return _summary(rows)


def test_identical_tables_give_zero_differences():
    table = _curve(LEVELS)
    result = compare_flasher_response({"LSTN-01": table}, {"LSTN-01": table})
    telescope = result["telescopes"]["LSTN-01"]
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    assert telescope["charge_rms_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    # A linear response never falls below the saturation threshold.
    assert telescope["saturation_onset_relative_difference"] is None
    assert telescope["unpaired_intensities"] == []
    assert telescope["channels"]["HG"]["saturation_onset_candidate"] is None


def test_rms_difference_detects_dispersion_change():
    baseline = _curve(LEVELS, cv=0.010)
    candidate = _curve(LEVELS, cv=0.013)
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    assert result["telescopes"]["T"]["charge_rms_max_relative_difference"] == pytest.approx(0.3)


def test_saturation_onset_detected_and_compared():
    baseline = _curve(LEVELS, saturation=1.0e7)
    candidate = _curve(LEVELS, saturation=1.0e6)
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    channel = result["telescopes"]["T"]["channels"]["HG"]
    assert channel["saturation_onset_candidate"] == pytest.approx(1.0e5)
    assert channel["saturation_onset_baseline"] == pytest.approx(1.0e6)
    assert channel["saturation_onset_relative_difference"] == pytest.approx(0.9)
    assert result["telescopes"]["T"]["saturation_onset_relative_difference"] == pytest.approx(0.9)


def test_saturation_fraction_controls_onset():
    curve = _curve(LEVELS, saturation=1.0e6)
    # Charge per photon relative to 1e4 photons: 0.918 at 1e5, 0.505 at 1e6, 0.091 at 1e7.
    strict = compare_flasher_response({"T": curve}, {"T": curve}, saturation_fraction=0.8)
    loose = compare_flasher_response({"T": curve}, {"T": curve}, saturation_fraction=0.999)
    assert strict["telescopes"]["T"]["channels"]["HG"]["saturation_onset_candidate"] == (
        pytest.approx(1.0e6)
    )
    assert loose["telescopes"]["T"]["channels"]["HG"]["saturation_onset_candidate"] == (
        pytest.approx(1.0e5)
    )


def test_unpaired_intensities_are_reported_and_excluded():
    baseline = _curve(LEVELS)
    candidate = _curve([*LEVELS, 2.0e6])
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["unpaired_intensities"] == [
        {"gain": "HG", "illumination": 2.0e6, "present_in": "candidate"}
    ]
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("table_type", [Table, QTable])
def test_count_units(table_type):
    candidate = table_type(_curve(LEVELS, scale=1.02))
    for column in ("adc_sum", "adc_sum_std"):
        candidate[column] = candidate[column] * u.ct
    result = compare_flasher_response({"T": candidate}, {"T": _curve(LEVELS)})
    assert result["summary"]["max_mean_charge_relative_difference"] == pytest.approx(0.02)
    assert result["summary"]["max_charge_rms_relative_difference"] == pytest.approx(0, abs=1e-12)


def test_nonfinite_rows_are_unpaired_on_each_present_side():
    candidate = _pixel_summary({3: _curve(LEVELS)})
    baseline = _pixel_summary({3: _curve(LEVELS[1:])})
    candidate["adc_sum"][:2] = np.nan
    baseline["adc_sum_std"][:2] = np.inf
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    expected = [
        {"illumination": LEVELS[0], "pixel": 3, "present_in": "candidate"},
        *[
            {"illumination": level, "pixel": 3, "present_in": side}
            for level in LEVELS[1:3]
            for side in ("baseline", "candidate")
        ],
    ]
    assert telescope["unpaired_intensities"] == [{"gain": "HG", **row} for row in expected]
    channel = telescope["channels"]["HG"]
    assert channel["unpaired_intensities"] == expected
    assert channel["saturation_reference_baseline"] == pytest.approx(LEVELS[3])
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0, abs=1e-12)


def test_invalid_and_unrecorded_rows_are_ignored():
    baseline = _curve(LEVELS)
    candidate = _summary(
        [(LEVELS[0], "none", 0.0, 0.0)]
        + [(level, "HG", level * 1.0e-2, level * 1.0e-3) for level in LEVELS[1:]]
    )
    candidate["event_count"][1] = 0
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["unpaired_intensities"] == [
        {"gain": "HG", "illumination": level, "present_in": "baseline"} for level in LEVELS[:2]
    ]
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)


def test_gain_channels_are_compared_separately():
    baseline = _summary(
        [(level, "HG", level * 1.0e-2, 1.0) for level in LEVELS]
        + [(level, "LG", level * 1.0e-3, 1.0) for level in LEVELS]
    )
    candidate = _summary(
        [(level, "HG", level * 1.0e-2, 1.0) for level in LEVELS]
        + [(level, "LG", level * 1.0e-3 * 1.05, 1.0) for level in LEVELS]
    )
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["channels"]["HG"]["mean_charge_max_relative_difference"] == pytest.approx(0)
    assert telescope["channels"]["LG"]["mean_charge_max_relative_difference"] == pytest.approx(0.05)
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.05)


def test_no_overlapping_intensities_raises():
    candidate = _curve([1.0e4, 1.0e5])
    baseline = _curve([1.0e6, 1.0e7])
    with pytest.raises(ValueError, match="No paired flasher intensities for telescope T"):
        compare_flasher_response({"T": candidate}, {"T": baseline})


def test_unpaired_telescopes_are_reported_not_raised():
    table = _curve(LEVELS)
    result = compare_flasher_response({"A": table, "C": table}, {"A": table, "B": table})
    assert sorted(result["telescopes"]) == ["A"]
    assert result["unpaired_telescopes"] == [
        {"telescope": "B", "present_in": "baseline"},
        {"telescope": "C", "present_in": "candidate"},
    ]
    assert result["summary"]["n_telescopes"] == 1


def test_no_common_telescopes_raises():
    table = _curve(LEVELS)
    with pytest.raises(ValueError, match="No telescope is present in both"):
        compare_flasher_response({"A": table}, {"B": table})


def test_lowest_noisy_lg_intensity_is_not_used_as_reference():
    # Lowest LG intensity has a negative mean: it does not exceed 5 x the pedestal noise,
    # so the reference is the next intensity.
    rows = [(LEVELS[0], "LG", -5.0, 40.0)]
    rows += [(level, "LG", level * 1.0e-3, 1.0) for level in LEVELS[1:]]
    table = _summary(rows)
    result = compare_flasher_response({"T": table}, {"T": table})
    channel = result["telescopes"]["T"]["channels"]["LG"]
    assert channel["saturation_reference_candidate"] == pytest.approx(LEVELS[1])
    assert result["telescopes"]["T"]["skipped_channels"] == []
    reason = "mean charge below 5 x pedestal noise in candidate and baseline"
    assert channel["skipped_points"] == [
        {"gain": "LG", "illumination": LEVELS[0], "reason": reason}
    ]


def test_reference_is_not_the_lowest_intensity_when_lowest_is_noisy_and_saturating():
    saturation = 1.0e5
    # Lowest HG intensity: mean 50 ct is below 5 x the pedestal noise of 20 ct.
    rows = [(LEVELS[0], "HG", 1.0e-2 * LEVELS[0] * 0.5, 1000.0)]
    rows += [
        (level, "HG", level * 1.0e-2 / (1.0 + level / saturation), 1.0e-3 * level)
        for level in LEVELS[1:]
    ]
    table = _summary(rows, noise=20.0)
    result = compare_flasher_response({"T": table}, {"T": table})
    channel = result["telescopes"]["T"]["channels"]["HG"]
    assert channel["saturation_reference_candidate"] == pytest.approx(LEVELS[1])
    assert channel["saturation_onset_candidate"] == pytest.approx(LEVELS[2])


def test_channel_without_valid_reference_is_skipped_not_an_error():
    # LG: every intensity is noisier than its mean allows, so no reference exists.
    lg_rows = [(level, "LG", 1.0, 1000.0) for level in LEVELS]
    table = _summary([(level, "HG", level * 1.0e-2, 1.0) for level in LEVELS] + lg_rows)
    result = compare_flasher_response({"T": table}, {"T": table})
    telescope = result["telescopes"]["T"]
    channel = telescope["channels"]["LG"]
    assert channel["saturation_onset_candidate"] is None
    assert channel["saturation_onset_relative_difference"] is None
    reason = "no saturation reference (mean above 5 x pedestal noise) in candidate and baseline"
    assert telescope["skipped_channels"] == [{"gain": "LG", "reason": reason}]
    assert telescope["channels"]["HG"]["skip_reason"] is None
    assert result["summary"]["n_skipped_channels"] == 1
    assert result["summary"]["max_mean_charge_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    assert "max_saturation_onset_relative_difference" not in result["summary"]


def test_summary_is_maximum_over_telescopes():
    baseline = _curve(LEVELS, saturation=1.0e7)
    candidate = _curve(LEVELS, saturation=1.0e6)
    result = compare_flasher_response(
        {"A": candidate, "B": _curve(LEVELS, scale=1.03)},
        {"A": baseline, "B": _curve(LEVELS)},
    )
    telescopes = result["telescopes"]
    summary = result["summary"]
    assert summary["n_telescopes"] == 2
    assert summary["n_skipped_channels"] == 0
    # Telescope A is saturating, so its charge differs strongly; B differs by 3 %.
    assert telescopes["B"]["mean_charge_max_relative_difference"] == pytest.approx(0.03)
    assert summary["max_mean_charge_relative_difference"] == pytest.approx(
        telescopes["A"]["mean_charge_max_relative_difference"]
    )
    assert summary["max_mean_charge_relative_difference"] > 0.03
    assert summary["max_charge_rms_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    assert summary["max_saturation_onset_relative_difference"] == pytest.approx(0.9)


def test_missing_column_raises():
    table = _curve(LEVELS)
    table.remove_column("adc_sum_std")
    with pytest.raises(ValueError, match="lacks column\\(s\\): adc_sum_std"):
        compare_flasher_response({"T": table}, {"T": _curve(LEVELS)})


def test_zero_baseline_charge_is_skipped_not_an_error():
    baseline = _summary([(level, "HG", 0.0, 1.0) for level in LEVELS])
    result = compare_flasher_response({"T": _curve(LEVELS)}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["mean_charge_max_relative_difference"] is None
    assert telescope["charge_rms_max_relative_difference"] is None
    reason = "mean charge below 5 x pedestal noise in baseline"
    assert telescope["skipped_points"] == [
        {"gain": "HG", "illumination": level, "reason": reason} for level in LEVELS
    ]
    assert result["summary"]["n_skipped_points"] == len(LEVELS)
    assert "max_mean_charge_relative_difference" not in result["summary"]


def test_candidate_without_pedestal_noise_column_raises():
    candidate = _curve(LEVELS)
    candidate.remove_column("adc_sum_noise")
    with pytest.raises(ValueError, match="lacks column\\(s\\): adc_sum_noise"):
        compare_flasher_response({"T": candidate}, {"T": _curve(LEVELS)})


def test_baseline_without_pedestal_noise_column_is_compared():
    baseline = _curve(LEVELS)
    baseline.remove_column("adc_sum_noise")
    result = compare_flasher_response({"T": _curve(LEVELS, scale=1.02)}, {"T": baseline})
    assert result["summary"]["max_mean_charge_relative_difference"] == pytest.approx(0.02)


def test_unknown_pedestal_noise_skips_all_points():
    candidate = _curve(LEVELS)
    candidate["adc_sum_noise"] = np.nan
    result = compare_flasher_response({"T": candidate}, {"T": _curve(LEVELS)})
    telescope = result["telescopes"]["T"]
    assert {point["reason"] for point in telescope["skipped_points"]} == {
        "no pedestal noise in candidate"
    }
    assert telescope["channels"]["HG"]["skip_reason"] == (
        "no saturation reference (mean above 5 x pedestal noise) in candidate and baseline"
    )


def test_noise_cut_uses_candidate_noise_on_both_sides():
    # 1e4 photons: baseline 100 ct, candidate 200 ct; the cut at 5 x 30 ct = 150 ct
    # removes the baseline point only.
    candidate = _curve(LEVELS, scale=2.0)
    candidate["adc_sum_noise"][0] = 30.0
    baseline = _curve(LEVELS)
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["skipped_points"] == [
        {
            "gain": "HG",
            "illumination": LEVELS[0],
            "reason": "mean charge below 5 x pedestal noise in baseline",
        }
    ]
    assert telescope["channels"]["HG"]["saturation_reference_baseline"] == pytest.approx(LEVELS[1])


def test_missing_noise_skips_only_affected_intensity():
    candidate = _curve(LEVELS)
    candidate["adc_sum_noise"][0] = np.nan
    result = compare_flasher_response({"T": candidate}, {"T": _curve(LEVELS)})
    telescope = result["telescopes"]["T"]
    assert telescope["skipped_points"] == [
        {"gain": "HG", "illumination": LEVELS[0], "reason": "no pedestal noise in candidate"}
    ]
    channel = telescope["channels"]["HG"]
    assert channel["saturation_reference_candidate"] == pytest.approx(LEVELS[1])
    assert channel["saturation_reference_baseline"] == pytest.approx(LEVELS[1])


def test_single_event_drop_does_not_set_saturation_onset():
    candidate = _curve(LEVELS)
    candidate["event_count"][1] = 1
    candidate["adc_sum"][1] = 10.0
    candidate["adc_sum_std"][1] = 0.0
    result = compare_flasher_response({"T": candidate}, {"T": _curve(LEVELS)})
    assert result["telescopes"]["T"]["channels"]["HG"]["saturation_onset_candidate"] is None


def test_clipped_peak_is_skipped_and_marks_saturation_onset():
    baseline = _curve(LEVELS)
    candidate = _curve(LEVELS)
    # At the highest intensity all candidate events reach the same (clipped) peak.
    candidate["peak_adc_std"][-1] = 0.0
    candidate["adc_sum"][-1] *= 0.8
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["skipped_points"] == [
        {
            "gain": "HG",
            "illumination": LEVELS[-1],
            "reason": "clipped peak (saturated) in candidate",
        }
    ]
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    channel = telescope["channels"]["HG"]
    assert channel["saturation_onset_candidate"] == pytest.approx(LEVELS[-1])
    assert channel["saturation_onset_baseline"] is None


def test_clipped_lowest_intensity_is_not_the_reference():
    table = _curve(LEVELS)
    table["peak_adc_std"][0] = 0.0
    result = compare_flasher_response({"T": table}, {"T": table})
    channel = result["telescopes"]["T"]["channels"]["HG"]
    assert channel["saturation_reference_candidate"] == pytest.approx(LEVELS[1])


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("event_count", 1, "fewer than 2 events in candidate"),
        ("adc_sum_std", 0.0, "zero charge RMS in candidate"),
    ],
)
def test_points_without_dispersion_are_skipped(column, value, reason):
    candidate = _curve(LEVELS)
    candidate[column][1] = value
    result = compare_flasher_response({"T": candidate}, {"T": _curve(LEVELS)})
    telescope = result["telescopes"]["T"]
    assert telescope["skipped_points"] == [
        {"gain": "HG", "illumination": LEVELS[1], "reason": reason}
    ]
    assert telescope["charge_rms_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)


def test_statistically_insignificant_drop_is_not_a_saturation_onset():
    # Charge per photon 8 % below the reference with a 50 % dispersion (7 % standard error).
    curve = _curve(LEVELS, saturation=1.0e6, cv=0.5)
    result = compare_flasher_response({"T": curve}, {"T": curve}, saturation_fraction=0.999)
    channel = result["telescopes"]["T"]["channels"]["HG"]
    assert channel["saturation_onset_candidate"] == pytest.approx(1.0e6)


@pytest.mark.parametrize("fraction", [0.0, 1.0, np.nan, np.inf])
def test_invalid_saturation_fraction_raises(fraction):
    table = _curve(LEVELS)
    with pytest.raises(ValueError, match="saturation_fraction must be between 0 and 1"):
        compare_flasher_response({"T": table}, {"T": table}, saturation_fraction=fraction)


def _pixel_summary(per_pixel):
    """Stack per-pixel summary tables ({pixel: Table}) into one table with a pixel column."""
    tables = []
    for pixel, table in per_pixel.items():
        table = table.copy()
        table["pixel"] = np.full(len(table), pixel, dtype=int)
        tables.append(table)
    return vstack(tables)


def test_one_pixel_two_percent_difference_gives_max_two_percent():
    baseline = _pixel_summary({0: _curve(LEVELS), 1: _curve(LEVELS)})
    candidate = _pixel_summary({0: _curve(LEVELS), 1: _curve(LEVELS, scale=1.02)})
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.02)
    pixels = telescope["channels"]["HG"]["pixels"]
    assert pixels[0]["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    assert pixels[1]["mean_charge_max_relative_difference"] == pytest.approx(0.02)
    assert result["summary"]["max_mean_charge_relative_difference"] == pytest.approx(0.02)


def test_pixel_present_in_only_one_table_is_reported_unpaired():
    baseline = _pixel_summary({0: _curve(LEVELS)})
    candidate = _pixel_summary({0: _curve(LEVELS), 1: _curve(LEVELS, scale=1.5)})
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["unpaired_intensities"] == [
        {"gain": "HG", "illumination": level, "present_in": "candidate", "pixel": 1}
        for level in LEVELS
    ]
    # Pixel 1 is not paired, so it does not enter the charge comparison.
    assert telescope["skipped_points"] == []
    assert telescope["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)
    assert sorted(telescope["channels"]["HG"]["pixels"]) == [0]


def test_single_pixel_table_matches_table_without_pixel_column():
    baseline = _curve(LEVELS)
    candidate = _curve(LEVELS, scale=1.02)
    plain = compare_flasher_response({"T": candidate}, {"T": baseline})
    with_pixel = compare_flasher_response(
        {"T": _pixel_summary({0: candidate})}, {"T": _pixel_summary({0: baseline})}
    )
    assert "pixels" not in plain["telescopes"]["T"]["channels"]["HG"]
    for key in (
        "mean_charge_max_relative_difference",
        "charge_rms_max_relative_difference",
        "saturation_onset_relative_difference",
        "unpaired_intensities",
        "skipped_channels",
    ):
        assert with_pixel["telescopes"]["T"][key] == plain["telescopes"]["T"][key]
    assert with_pixel["summary"] == plain["summary"]


def test_saturating_pixel_sets_telescope_onset_difference():
    baseline = _pixel_summary({0: _curve(LEVELS), 1: _curve(LEVELS, saturation=1.0e7)})
    candidate = _pixel_summary({0: _curve(LEVELS), 1: _curve(LEVELS, saturation=1.0e6)})
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    telescope = result["telescopes"]["T"]
    assert telescope["saturation_onset_relative_difference"] == pytest.approx(0.9)
    channel = telescope["channels"]["HG"]
    assert channel["saturation_onset_candidate"] == pytest.approx(1.0e5)
    assert channel["saturation_onset_baseline"] == pytest.approx(1.0e6)
    assert channel["pixels"][0]["saturation_onset_relative_difference"] is None


def test_nonfinite_samples_are_reported_as_unpaired():
    baseline = _curve(LEVELS)
    candidate = _curve(LEVELS)
    candidate["adc_sum"][0] = np.nan
    candidate["adc_sum_std"][1] = np.nan
    baseline["adc_sum"][1] = np.nan
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    assert result["telescopes"]["T"]["unpaired_intensities"] == [
        {"gain": "HG", "illumination": level, "present_in": side}
        for level in LEVELS[:2]
        for side in ("baseline", "candidate")
    ]


@pytest.mark.parametrize("fraction", [0.0, 1.0, float("nan"), float("inf")])
def test_saturation_fraction_rejects_invalid_values(fraction):
    table = _curve(LEVELS)
    with pytest.raises(ValueError, match="saturation_fraction must be between"):
        compare_flasher_response({"T": table}, {"T": table}, saturation_fraction=fraction)


def test_skipped_points_carry_the_pixel():
    baseline = _pixel_summary({0: _curve(LEVELS), 2: _curve(LEVELS)})
    candidate = _pixel_summary({0: _curve(LEVELS), 2: _curve(LEVELS)})
    candidate["event_count"][len(LEVELS)] = 1
    result = compare_flasher_response({"T": candidate}, {"T": baseline})
    expected = [
        {
            "gain": "HG",
            "illumination": LEVELS[0],
            "reason": "fewer than 2 events in candidate",
            "pixel": 2,
        }
    ]
    assert result["telescopes"]["T"]["skipped_points"] == expected
    assert result["telescopes"]["T"]["channels"]["HG"]["skipped_points"] == expected


def _timed(levels, rise=3.0, fall=8.0, mean=30.0, fwhm=6.0, pixel=None):
    table = _curve(levels)
    for name, value in zip(TIMING_QUANTITIES, (rise, fall, mean, fwhm), strict=True):
        table[name] = np.full(len(table), value) * u.ns
    if pixel is not None:
        table["pixel"] = pixel
    return table


def test_timing_difference_limit_is_advisory():
    baseline = _timed(LEVELS, rise=3.0, fall=20.0)
    candidate = _timed(LEVELS, rise=3.4, fall=22.5, mean=30.0, fwhm=6.0)
    candidate["fwhm_ns"][1] = 6.7

    result = compare_flasher_response({"T": candidate}, {"T": baseline})

    timing = result["telescopes"]["T"]["channels"]["HG"]["timing"]
    # 0.5 ns floor for short times, 10 % of the baseline for long ones.
    assert timing["rise_time_ns"]["limit"] == pytest.approx(0.5)
    assert not timing["rise_time_ns"]["exceeds_limit"]
    assert timing["fall_time_ns"]["limit"] == pytest.approx(2.0)
    assert timing["fall_time_ns"]["exceeds_limit"]
    assert timing["fwhm_ns"]["difference"] == pytest.approx(0.7)
    assert timing["fwhm_ns"]["illumination"] == pytest.approx(LEVELS[1])
    assert timing["mean_time_ns"]["difference"] == pytest.approx(0.0, abs=1e-12)


def test_timing_reports_worst_pixel_and_ignores_skipped_and_undefined_points():
    baseline = vstack([_timed(LEVELS, pixel=0), _timed(LEVELS, pixel=1)])
    candidate = vstack([_timed(LEVELS, pixel=0), _timed(LEVELS, pixel=1, rise=2.0)])
    candidate["fall_time_ns"] = np.nan
    candidate["adc_sum"][0] = 0.0  # below the noise cut
    candidate["mean_time_ns"][0] = 100.0

    result = compare_flasher_response({"T": candidate}, {"T": baseline})

    timing = result["telescopes"]["T"]["channels"]["HG"]["timing"]
    assert timing["rise_time_ns"]["pixel"] == 1
    assert timing["rise_time_ns"]["difference"] == pytest.approx(-1.0)
    assert timing["fall_time_ns"] is None
    assert not timing["mean_time_ns"]["exceeds_limit"]


@pytest.mark.parametrize("side", ["candidate", "baseline"])
def test_timing_not_available_without_columns(side):
    tables = {"candidate": _timed(LEVELS), "baseline": _timed(LEVELS)}
    tables[side] = _curve(LEVELS)

    result = compare_flasher_response({"T": tables["candidate"]}, {"T": tables["baseline"]})

    channel = result["telescopes"]["T"]["channels"]["HG"]
    assert channel["timing"] is None
    assert channel["mean_charge_max_relative_difference"] == pytest.approx(0.0, abs=1e-12)
