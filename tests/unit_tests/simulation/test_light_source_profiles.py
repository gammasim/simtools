#!/usr/bin/python3

import math

import numpy as np
import pytest
from astropy.table import Table

from simtools.simulation.light_source_profiles import (
    angular_profile,
    beam_axis,
    normalised_angular_table,
    pulse_profile,
    tabulated_profile,
    varied_photons_per_pulse,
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
    times, rates = pulse_profile("Gauss-Exponential", 1.59, 0.4)
    assert math.isclose(times[np.argmax(rates)], 0.0, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(rates.max(), 1.0, rel_tol=1e-6, abs_tol=1e-12)
    assert np.all(rates >= 0.0)
    assert np.all(np.diff(times) > 0.0)
    above = times[rates >= 0.1]
    assert above[0] < 0.0 < above[-1]
    with pytest.raises(ValueError, match="rise and fall"):
        pulse_profile("Gauss-Exponential", 1.0, 0.0)
    with pytest.raises(ValueError, match="no tabulated profile"):
        pulse_profile("Lorentz", 1.0, 0.0)


def _ecsv_table(directory, columns):
    """Write table columns to an ECSV file in the test directory and read them back."""
    path = directory / "angular_table.ecsv"
    Table(columns).write(path, format="ascii.ecsv", overwrite=True)
    return Table.read(path)


def test_normalised_angular_table_one_dimensional(tmp_test_directory):
    table = _ecsv_table(
        tmp_test_directory,
        {"angle": [0.0, 90.0, 180.0], "relative_intensity": [2.0, 4.0, 1.0]},
    )
    result = normalised_angular_table(table)
    assert result["angle_deg"] == [0.0, 90.0, 180.0]
    assert result["relative_intensity"] == pytest.approx([0.5, 1.0, 0.25])


def test_normalised_angular_table_two_dimensional(tmp_test_directory):
    # Rows in any order; value[j][i] at (theta_x[i], theta_y[j]).
    table = _ecsv_table(
        tmp_test_directory,
        {
            "theta_x": [0.0, 1.0, 0.0, 1.0],
            "theta_y": [0.0, 0.0, 1.0, 1.0],
            "relative_intensity": [1.0, 2.0, 3.0, 4.0],
        },
    )
    result = normalised_angular_table(table)
    assert result["theta_x_deg"] == pytest.approx([0.0, 1.0])
    assert result["theta_y_deg"] == pytest.approx([0.0, 1.0])
    assert np.allclose(result["value"], [[0.25, 0.5], [0.75, 1.0]])


def test_normalised_angular_table_two_dimensional_unordered_rows():
    result = normalised_angular_table(
        {
            "theta_x": [1.0, 0.0, 1.0, 0.0],
            "theta_y": [1.0, 1.0, 0.0, 0.0],
            "relative_intensity": [4.0, 1.0, 2.0, 3.0],
        }
    )
    assert np.allclose(result["value"], [[0.75, 0.5], [0.25, 1.0]])


def test_normalised_angular_table_boundaries():
    one_d = normalised_angular_table({"angle": [0.0, 180.0], "relative_intensity": [0.0, 3.0]})
    assert one_d["relative_intensity"] == pytest.approx([0.0, 1.0])
    two_d = normalised_angular_table(
        {
            "theta_x": [-79.9, 79.9, -79.9, 79.9],
            "theta_y": [-79.9, -79.9, 79.9, 79.9],
            "relative_intensity": [1.0, 1.0, 1.0, 1.0],
        }
    )
    assert two_d["theta_x_deg"] == pytest.approx([-79.9, 79.9])
    assert np.allclose(two_d["value"], [[1.0, 1.0], [1.0, 1.0]])


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"angle": [0.0, 10.0]}, "needs the column relative_intensity"),
        (
            {"angle": [0.0, 10.0], "theta_x": [0.0, 1.0], "relative_intensity": [1.0, 1.0]},
            "either the column angle or the columns theta_x and theta_y",
        ),
        ({"relative_intensity": [1.0, 1.0]}, "needs the column angle"),
        ({"theta_x": [0.0, 1.0], "relative_intensity": [1.0, 1.0]}, "needs the column angle"),
        ({"angle": [0.0, 10.0, 10.0], "relative_intensity": [1.0] * 3}, "strictly increasing"),
        ({"angle": [-1.0, 10.0], "relative_intensity": [1.0, 1.0]}, r"within \[0, 180\] deg"),
        ({"angle": [0.0, 180.5], "relative_intensity": [1.0, 1.0]}, r"within \[0, 180\] deg"),
        ({"angle": [0.0], "relative_intensity": [1.0]}, "at least two nodes"),
        ({"angle": [0.0, 10.0], "relative_intensity": [1.0, -1.0]}, "is negative"),
        ({"angle": [0.0, 10.0], "relative_intensity": [0.0, 0.0]}, "is all zero"),
        ({"angle": [0.0, np.nan], "relative_intensity": [1.0, 1.0]}, "finite numbers"),
        ({"angle": [0.0, 10.0], "relative_intensity": [1.0, 1.0, 1.0]}, "finite numbers|one row"),
        (
            {"angle": [0.0, 10.0], "relative_intensity": [1.0, np.inf]},
            "must be a list of finite numbers",
        ),
    ],
)
def test_normalised_angular_table_one_dimensional_errors(columns, message):
    with pytest.raises(ValueError, match=message):
        normalised_angular_table(columns)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        (
            {
                "theta_x": [0.0, 1.0, 0.0],
                "theta_y": [0.0, 0.0, 1.0],
                "relative_intensity": [1.0] * 2,
            },
            "one row per node",
        ),
        (
            {"theta_x": [0.0, 0.0], "theta_y": [0.0, 1.0], "relative_intensity": [1.0, 1.0]},
            "at least two theta_x nodes",
        ),
        (
            {
                "theta_x": [0.0, 80.0, 0.0, 80.0],
                "theta_y": [0.0, 0.0, 1.0, 1.0],
                "relative_intensity": [1.0] * 4,
            },
            r"within \(-80, 80\) deg",
        ),
        (
            {
                "theta_x": [0.0, 1.0, 0.0],
                "theta_y": [0.0, 0.0, 1.0],
                "relative_intensity": [1.0] * 3,
            },
            "complete regular grid",
        ),
        (
            {
                "theta_x": [0.0, 1.0, 0.0, 0.0],
                "theta_y": [0.0, 0.0, 1.0, 1.0],
                "relative_intensity": [1.0] * 4,
            },
            "exactly once",
        ),
        (
            {
                "theta_x": [0.0, 1.0, 0.0, 1.0],
                "theta_y": [0.0, 0.0, 1.0, 1.0],
                "relative_intensity": [1.0, -1.0, 1.0, 1.0],
            },
            "is negative",
        ),
    ],
)
def test_normalised_angular_table_two_dimensional_errors(columns, message):
    with pytest.raises(ValueError, match=message):
        normalised_angular_table(columns)


def test_tabulated_profile():
    angles, intensities = tabulated_profile(
        {"angle_deg": [0.0, 5.0], "relative_intensity": [1.0, 0.5]}
    )
    assert isinstance(angles, np.ndarray)
    assert angles == pytest.approx([0.0, 5.0])
    assert intensities == pytest.approx([1.0, 0.5])


def test_beam_axis():
    assert beam_axis((0.0, 0.0)) == (0.0, 0.0, 1.0)
    axis = beam_axis((10.0, -5.0))
    assert np.linalg.norm(axis) == pytest.approx(1.0)
    assert math.degrees(math.atan2(axis[0], axis[2])) == pytest.approx(10.0)
    assert math.degrees(math.atan2(axis[1], axis[2])) == pytest.approx(-5.0)


@pytest.mark.parametrize("offset", [(90.0, 0.0), (0.0, -90.0), (120.0, 1.0)])
def test_beam_axis_errors(offset):
    with pytest.raises(ValueError, match=r"must lie within \(-90, 90\) deg"):
        beam_axis(offset)


def test_varied_photons_per_pulse_without_variance():
    assert varied_photons_per_pulse((1000, 2000), 0.0, 3) == (1000, 2000)


def test_varied_photons_per_pulse_negative_variance():
    with pytest.raises(ValueError, match="must not be negative"):
        varied_photons_per_pulse((1000,), -0.1, 3)


def test_varied_photons_per_pulse_reproducible_and_ordered():
    first = varied_photons_per_pulse((1000,) * 3, 0.1, 7)
    assert first == varied_photons_per_pulse((1000,) * 3, 0.1, 7)
    assert first != varied_photons_per_pulse((1000,) * 3, 0.1, 8)
    assert first[0] == pytest.approx(varied_photons_per_pulse((1000,), 0.1, 7)[0])
    assert len(set(first)) == 3


def test_varied_photons_per_pulse_statistics():
    photons = varied_photons_per_pulse((1000,) * 20_000, 0.1, 11)
    assert np.mean(photons) == pytest.approx(1000.0, rel=0.01)
    assert np.std(photons) == pytest.approx(100.0, rel=0.03)


def test_varied_photons_per_pulse_stays_positive_for_large_variance():
    photons = varied_photons_per_pulse((1000,) * 2000, 2.0, 5)
    assert all(value > 0.0 for value in photons)
    assert len(photons) == 2000
