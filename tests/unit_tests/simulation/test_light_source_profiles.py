#!/usr/bin/python3

import math

import numpy as np
import pytest

from simtools.simulation.light_source_profiles import (
    angular_profile,
    pulse_profile,
    spectrum_profile,
)


def test_angular_profile():
    angles, values = angular_profile("Isotropic", 0.0)
    assert angles.tolist() == [0.0, 180.0]
    assert values.tolist() == [1.0, 1.0]
    angles, values = angular_profile("Gauss", 2.0, samples=101, n_sigma=5.0)
    assert len(angles) == 101
    assert math.isclose(angles[-1], 10.0, rel_tol=1e-6, abs_tol=1e-12)
    assert values[20] == pytest.approx(math.exp(-0.5))  # At 2 deg, one standard deviation.
    angles, values = angular_profile("FilledCone", 11.0)
    assert math.isclose(angles[1], 11.0, rel_tol=1e-6, abs_tol=1e-12)
    assert values.tolist() == [1.0, 1.0, 0.0]
    angles, values = angular_profile("Lambertian", 60.0)
    assert math.isclose(angles[-1], 60.0, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(values[-1], 0.5, rel_tol=1e-6, abs_tol=1e-12)
    with pytest.raises(ValueError, match="positive width"):
        angular_profile("Gauss", 0.0)
    with pytest.raises(ValueError, match="no tabulated profile"):
        angular_profile("Rayleigh", 5.0)


def test_pulse_profile():
    times, rates = pulse_profile("TopHat", 2.5, 0.0)
    assert times.tolist() == [-1.25, 1.25]
    assert rates.tolist() == [1.0, 1.0]
    times, rates = pulse_profile("Gauss", 1.5, 0.0)
    assert math.isclose(np.average(times, weights=rates), 0.0, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(
        math.sqrt(np.average(times**2, weights=rates)), 1.5, rel_tol=1e-3, abs_tol=1e-12
    )
    assert pulse_profile("Gauss", 0.0, 0.0) is None
    times, rates = pulse_profile("Exponential", 0.0, 2.0)
    assert np.allclose((times[0], rates[0]), (0.0, 1.0), rtol=1e-6, atol=1e-12)
    # Mean of the density, linear between the nodes.
    mean = np.trapezoid(times * rates, times) / np.trapezoid(rates, times)
    assert math.isclose(mean, 2.0, rel_tol=1e-2, abs_tol=1e-12)
    assert pulse_profile("Exponential", 0.0, 0.0) is None
    times, rates = pulse_profile("Gauss-Exponential", 0.4, 1.59)
    assert math.isclose(times[np.argmax(rates)], 0.0, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(rates.max(), 1.0, rel_tol=1e-6, abs_tol=1e-12)
    assert np.all(rates >= 0.0)
    assert np.all(np.diff(times) > 0.0)
    above = times[rates >= 0.1]
    assert above[0] < 0.0 < above[-1]
    # Gaussian rms 0.4 ns convolved with a 1.59 ns exponential: 2.0 ns full width at half maximum.
    peak = int(np.argmax(rates))
    rising = np.interp(0.5, rates[: peak + 1], times[: peak + 1])
    falling = np.interp(0.5, rates[peak:][::-1], times[peak:][::-1])
    assert math.isclose(falling - rising, 2.0, rel_tol=0.05)
    with pytest.raises(ValueError, match="positive width and decay time"):
        pulse_profile("Gauss-Exponential", 1.0, 0.0)
    with pytest.raises(ValueError, match="no tabulated profile"):
        pulse_profile("Lorentz", 1.0, 0.0)


def test_spectrum_profile():
    wavelengths, intensity = spectrum_profile(400.0, 10.0)
    assert math.isclose(wavelengths[np.argmax(intensity)], 400.0, rel_tol=1e-9)
    assert math.isclose(intensity.max(), 1.0, rel_tol=1e-9)
    assert np.all(np.diff(wavelengths) > 0.0)
    # The intensity is one half at half the full width from the centre.
    half = np.interp(405.0, wavelengths, intensity)
    assert math.isclose(half, 0.5, rel_tol=1e-3)
    assert spectrum_profile(400.0, 0.0) is None


def test_spectrum_profile_rejects_non_positive_wavelengths():
    with pytest.raises(ValueError, match="at or below zero"):
        spectrum_profile(10.0, 20.0)
