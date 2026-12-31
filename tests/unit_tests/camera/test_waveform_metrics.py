"""Tests of gain-independent waveform measurements."""

import numpy as np
import pytest

from simtools.camera.waveform_metrics import (
    TIMING_QUANTITIES,
    measure_pulse_timing,
    measure_waveform,
)

TRUNCATED = "truncated"
ADC_SUM = "adc_sum"
INTEGRAL = "integral_adc_ns"
WIDTH = "width_ns"


def test_triangle_and_sampling():
    result = measure_waveform([0, 2, 4, 2, 0], 0.5, width_fraction=0.5)
    assert result["peak_adc"] == pytest.approx(4)
    assert result[ADC_SUM] == pytest.approx(8)
    assert result[INTEGRAL] == pytest.approx(4)
    assert result[WIDTH] == pytest.approx(1)
    assert not result[TRUNCATED]


def test_plateau_and_absolute_threshold():
    result = measure_waveform([0, 4, 4, 4, 0], 1, threshold_adc=2)
    assert result[WIDTH] == pytest.approx(3)
    assert result["peak_time_ns"] == pytest.approx(1)
    assert measure_waveform([4, 4, 0], 1)[TRUNCATED]


def test_no_crossing_and_negative_tail():
    result = measure_waveform([0, 2, 0, -1], 1, threshold_adc=3)
    assert result[WIDTH] == pytest.approx(0)
    assert result[ADC_SUM] == pytest.approx(1)
    assert np.isfinite(result[INTEGRAL])


@pytest.mark.parametrize(("wave", "dt"), [([], 1), ([0], 1), ([0, np.nan], 1), ([0, 1], 0)])
def test_invalid_waveform(wave, dt):
    with pytest.raises(ValueError, match=r"finite|samples|interval"):
        measure_waveform(wave, dt)


@pytest.mark.parametrize(
    ("fraction", "threshold"),
    [(-1, None), (0, None), (1, None), (2, None), (np.nan, None), (0.5, -1)],
)
def test_invalid_threshold(fraction, threshold):
    with pytest.raises(ValueError, match=r"threshold|fraction"):
        measure_waveform([0, 1, 0], 1, fraction, threshold)


def test_signed_sum_is_not_clamped():
    result = measure_waveform([0, 2, 0, -5], 1)
    assert result[ADC_SUM] == pytest.approx(-3)


def test_pulse_timing_of_asymmetric_triangle():
    # Rises 0 to 100 in 20 samples, falls to 0 in 40 samples.
    wave = np.concatenate((np.linspace(0, 100, 21), np.linspace(100, 0, 41)[1:], np.zeros(5)))
    wave = np.concatenate((np.zeros(5), wave))

    timing = measure_pulse_timing(wave, 0.5)

    assert timing["rise_time_ns"] == pytest.approx(0.8 * 20 * 0.5)
    assert timing["fall_time_ns"] == pytest.approx(0.8 * 40 * 0.5)
    assert timing["fwhm_ns"] == pytest.approx(30 * 0.5)
    # Triangle cut at 10 %: trapezoid on a base of 10 counts, peak at sample 25.
    x = np.linspace(7.0, 61.0, 540001)
    y = np.interp(x, [7.0, 25.0, 61.0], [10.0, 100.0, 10.0])
    assert timing["mean_time_ns"] == pytest.approx(0.5 * np.sum(x * y) / np.sum(y), rel=1e-4)


def test_pulse_timing_of_gaussian_ignores_separate_pulses():
    time = np.arange(0, 80, 0.1)
    sigma = 4.0
    wave = 50 * np.exp(-0.5 * ((time - 40) / sigma) ** 2)
    wave += 20 * np.exp(-0.5 * ((time - 70) / 1.0) ** 2)

    timing = measure_pulse_timing(wave, 0.1)

    edge = sigma * (np.sqrt(2 * np.log(10)) - np.sqrt(2 * np.log(1 / 0.9)))
    assert timing["rise_time_ns"] == pytest.approx(edge, rel=1e-3)
    assert timing["fall_time_ns"] == pytest.approx(edge, rel=1e-3)
    assert timing["fwhm_ns"] == pytest.approx(2 * sigma * np.sqrt(2 * np.log(2)), rel=1e-3)
    assert timing["mean_time_ns"] == pytest.approx(40.0, rel=1e-3)


def test_pulse_timing_of_truncated_pulse_keeps_the_complete_edge():
    timing = measure_pulse_timing([0.0, 50.0, 100.0, 95.0, 92.0], 1.0)

    assert timing["rise_time_ns"] == pytest.approx(1.6)
    for name in ("fall_time_ns", "mean_time_ns", "fwhm_ns"):
        assert np.isnan(timing[name])


@pytest.mark.parametrize(
    "samples", [[0.0, -1.0, 0.0], [0.0, 0.0], [1.0], [[1.0, 2.0]], [0.0, np.nan, 0.0]]
)
def test_pulse_timing_undefined(samples):
    timing = measure_pulse_timing(samples, 1.0)

    assert set(timing) == set(TIMING_QUANTITIES)
    assert all(np.isnan(value) for value in timing.values())
