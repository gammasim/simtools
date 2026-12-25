import pytest
from astropy import units as u

from simtools.production_configuration.shower_targets import (
    resolve_target_parameters,
    scale_total_showers,
)

GAUSSIANS = (
    2890281.73785,
    6.11448267087,
    40.1879931154,
    592601.933577,
    35.7787468492,
    6.00623936806,
)
SIGMOID = (876615.792699, 1980127.36439, 47.9023544852, 6.01514025262)


@pytest.mark.parametrize(
    ("mode", "parameters", "zenith", "expected"),
    [
        ("double_gaussian", GAUSSIANS, 0, 2857022),
        ("double_gaussian", GAUSSIANS, 30, 2795372),
        ("double_gaussian", GAUSSIANS, 70, 816960),
        ("sigmoid", SIGMOID, 0, 2856055),
        ("sigmoid", SIGMOID, 30, 2760684),
        ("sigmoid", SIGMOID, 47.9023544852, 1866680),
        ("sigmoid", SIGMOID, 70, 925634),
    ],
)
def test_fitted_target_matches_reference_counts(mode, parameters, zenith, expected):
    angle = (zenith * u.deg).to(u.rad)
    assert scale_total_showers(None, angle, mode, parameters=parameters) == expected


def test_fixed_and_exponential_targets_remain_available():
    assert scale_total_showers(1000, 60 * u.deg, "fixed") == 1000
    assert scale_total_showers(1000, 60 * u.deg, "zenith_scaled", cos_scaling_factor=2) == 368


def test_sigmoid_handles_large_arguments_and_negative_amplitude():
    parameters = resolve_target_parameters(
        {"total_showers_sigmoid": [100, -80, 0, 0.01]}, "sigmoid"
    )
    assert scale_total_showers(None, -90 * u.deg, "sigmoid", parameters=parameters) == 20
    assert scale_total_showers(None, 90 * u.deg, "sigmoid", parameters=parameters) == 100


@pytest.mark.parametrize(("zenith", "expected"), [(20, 1), (60, 50), (100, 100)])
def test_sigmoid_negative_amplitude_with_zero_upper_asymptote(zenith, expected):
    parameters = resolve_target_parameters(
        {"total_showers_sigmoid": [100, -100, 60, 1]}, "sigmoid"
    )
    assert scale_total_showers(None, zenith * u.deg, "sigmoid", parameters=parameters) == expected


@pytest.mark.parametrize(
    ("mode", "parameters", "expected"),
    [
        ("double_gaussian", (100, 0, 1, 50, 1e300, 1e-300), 100),
        ("sigmoid", (100, 50, 1e300, 1e-300), 150),
    ],
)
def test_fitted_target_handles_extreme_finite_parameters(mode, parameters, expected):
    assert scale_total_showers(None, 0 * u.deg, mode, parameters=parameters) == expected


def test_rejects_overflowed_gaussian_target():
    with pytest.raises(ValueError, match="finite and positive"):
        scale_total_showers(
            None, 0 * u.deg, "double_gaussian", parameters=(1e308, 0, 1, 1e308, 0, 1)
        )


@pytest.mark.parametrize(
    ("mode", "options", "message"),
    [
        ("double_gaussian", {}, "requires 6"),
        ("double_gaussian", {"total_showers_gaussians": [1, 2, 3]}, "requires 6"),
        ("double_gaussian", {"total_showers_gaussians": [1, 2, 3, 4, float("nan"), 6]}, "finite"),
        ("double_gaussian", {"total_showers_gaussians": [-1, 2, 3, 4, 5, 6]}, "amplitudes"),
        ("double_gaussian", {"total_showers_gaussians": [0, 2, 3, 0, 5, 6]}, "amplitudes"),
        ("double_gaussian", {"total_showers_gaussians": [1, 2, 0, 4, 5, 6]}, "widths"),
        ("sigmoid", {}, "requires 4"),
        ("sigmoid", {"total_showers_sigmoid": [1, 2, 3]}, "requires 4"),
        ("sigmoid", {"total_showers_sigmoid": [1, 2, float("nan"), 4]}, "finite"),
        ("sigmoid", {"total_showers_sigmoid": [1e308, 1e308, 0, 1]}, "asymptotes"),
        ("sigmoid", {"total_showers_sigmoid": [-1, 2, 3, 4]}, "asymptotes"),
        ("sigmoid", {"total_showers_sigmoid": [1, -2, 3, 4]}, "asymptotes"),
        ("sigmoid", {"total_showers_sigmoid": [0, 0, 3, 4]}, "asymptotes"),
        ("sigmoid", {"total_showers_sigmoid": [1, 2, 3, 0]}, "width"),
        ("fixed", {"total_showers_sigmoid": SIGMOID}, "requires sigmoid"),
        ("sigmoid", {"total_showers_gaussians": GAUSSIANS}, "requires double_gaussian"),
    ],
)
def test_rejects_invalid_fitted_parameters(mode, options, message):
    with pytest.raises(ValueError, match=message):
        resolve_target_parameters(options, mode)


@pytest.mark.parametrize("mode", ["fixed", "zenith_scaled"])
def test_non_fitted_modes_have_no_parameters(mode):
    assert resolve_target_parameters({}, mode) is None


@pytest.mark.parametrize(
    ("mode", "parameters"),
    [("double_gaussian", (1, 0, 0.1, 0, 0, 0.1)), ("sigmoid", (0, 1, 0, 0.01))],
)
def test_rejects_underflowed_target(mode, parameters):
    with pytest.raises(ValueError, match="finite and positive"):
        scale_total_showers(None, 90 * u.deg, mode, parameters=parameters)


def test_rejects_missing_parameters_and_unknown_mode():
    with pytest.raises(ValueError, match="requires fitted parameters"):
        scale_total_showers(None, 20 * u.deg, "sigmoid")
    with pytest.raises(ValueError, match="Unknown total_showers_scaling"):
        scale_total_showers(None, 20 * u.deg, "invalid")
