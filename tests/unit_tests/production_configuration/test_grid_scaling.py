from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from astropy.tests.helper import assert_quantity_allclose

from simtools.production_configuration.grid_scaling import (
    calculate_log_energy_midpoint,
    calculate_scaled_showers_per_run,
    calculate_zenith_scaled_showers_per_run,
    scale_energy_max_for_zenith_angle,
)

COSINE_ZENITH_SCALING = "cosine_zenith"


def test_calculate_log_energy_midpoint_returns_geometric_mean():
    midpoint = calculate_log_energy_midpoint((10 * u.GeV, 1 * u.TeV))

    assert_quantity_allclose(midpoint, 100 * u.GeV)


def test_calculate_scaled_showers_per_run_returns_baseline_without_power_law():
    assert calculate_scaled_showers_per_run((30 * u.GeV, 100 * u.GeV), 5) == 5


def test_calculate_scaled_showers_per_run_raises_for_invalid_power_law_tuple():
    with pytest.raises(ValueError, match="exactly two values"):
        calculate_scaled_showers_per_run(
            (30 * u.GeV, 100 * u.GeV), 5, showers_per_run_power_law=(1.0,)
        )


def test_calculate_scaled_showers_per_run_scales_from_midpoint_energy():
    scaled_showers_per_run = calculate_scaled_showers_per_run(
        (10 * u.GeV, 1 * u.TeV),
        5,
        showers_per_run_power_law=(1.0, 10 * u.GeV),
    )

    assert scaled_showers_per_run == 50


@patch("simtools.production_configuration.grid_scaling.np.ceil", return_value=0)
def test_calculate_scaled_showers_per_run_raises_when_scaled_value_is_below_one(mock_ceil):
    with pytest.raises(ValueError, match="at least 1"):
        calculate_scaled_showers_per_run(
            (10 * u.GeV, 1 * u.TeV),
            5,
            showers_per_run_power_law=(1.0, 10 * u.GeV),
        )
    mock_ceil.assert_called_once()


def test_calculate_zenith_scaled_showers_per_run_returns_baseline_for_fixed_mode():
    assert calculate_zenith_scaled_showers_per_run(20 * u.deg, 1000, "fixed") == 1000


def test_calculate_zenith_scaled_showers_per_run_scales_with_cosine():
    expected = int(np.ceil(1000 * np.round(np.cos(np.radians(60)), decimals=12)))
    assert (
        calculate_zenith_scaled_showers_per_run(60 * u.deg, 1000, COSINE_ZENITH_SCALING) == expected
    )


def test_calculate_zenith_scaled_showers_per_run_raises_at_zenith_90():
    with pytest.raises(ValueError, match="at least 1"):
        calculate_zenith_scaled_showers_per_run(90 * u.deg, 1000, COSINE_ZENITH_SCALING)


def test_calculate_zenith_scaled_showers_per_run_raises_for_invalid_mode():
    with pytest.raises(ValueError, match="Unknown showers_per_run_scaling mode"):
        calculate_zenith_scaled_showers_per_run(20 * u.deg, 1000, "invalid_mode")


def test_scale_energy_max_for_zenith_angle_returns_original_without_scaling_index():
    energy_range = (30 * u.GeV, 100 * u.GeV)

    assert scale_energy_max_for_zenith_angle(60 * u.deg, energy_range, None) == energy_range


def test_scale_energy_max_for_zenith_angle_scales_max_energy():
    scaled = scale_energy_max_for_zenith_angle(
        60 * u.deg,
        (30 * u.GeV, 100 * u.GeV),
        (-2.0, 100 * u.GeV),
    )

    assert_quantity_allclose(scaled[0], 30 * u.GeV)
    assert_quantity_allclose(scaled[1], 400 * u.GeV)


def test_scale_energy_max_for_zenith_angle_returns_none_if_scaled_max_below_min():
    assert (
        scale_energy_max_for_zenith_angle(
            60 * u.deg,
            (30 * u.GeV, 100 * u.GeV),
            (2.0, 100 * u.GeV),
        )
        is None
    )


def test_scale_energy_max_for_zenith_angle_raises_for_negative_index_at_zenith_90():
    with pytest.raises(ValueError, match="energy_max_scaling"):
        scale_energy_max_for_zenith_angle(90 * u.deg, (30 * u.GeV, 100 * u.GeV), (-2.0, None))
