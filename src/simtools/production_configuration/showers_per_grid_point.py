"""Resolve and evaluate the zenith-dependent number of showers per grid point."""

import numpy as np
from astropy import units as u

from simtools import constants

_SHOWERS_PER_GRID_POINT_FUNCTIONS = {
    "double_gaussian": ("showers_per_grid_point_gaussians", 6),
    "sigmoid": ("showers_per_grid_point_sigmoid", 4),
}


def _validate_gaussians(parameters):
    amplitude1, _, width1, amplitude2, _, width2 = parameters
    if amplitude1 < 0 or amplitude2 < 0 or (amplitude1 == 0 and amplitude2 == 0):
        raise ValueError("Gaussian amplitudes must be non-negative and not both zero.")
    if width1 <= 0 or width2 <= 0:
        raise ValueError("Gaussian widths must be positive.")


def _validate_sigmoid(parameters):
    lower, amplitude, _, width = parameters
    upper = lower + amplitude
    if not np.isfinite(upper) or lower < 0 or upper < 0 or (lower == 0 and upper == 0):
        raise ValueError("Sigmoid asymptotes must be finite, non-negative, and not both zero.")
    if width <= 0:
        raise ValueError("Sigmoid width must be positive.")


def resolve_showers_per_grid_point_parameters(args_dict, scaling):
    """
    Resolve and validate parameters of a fitted showers-per-grid-point function.

    Parameters
    ----------
    args_dict : dict
        Grid-generation arguments.
    scaling : str
        Selected showers-per-grid-point scaling mode.

    Returns
    -------
    tuple or None
        Fitted parameters, or None for a non-fitted scaling mode.
    """
    for mode, (key, _) in _SHOWERS_PER_GRID_POINT_FUNCTIONS.items():
        if scaling != mode and args_dict.get(key) is not None:
            raise ValueError(f"{key} requires {mode} scaling.")
    if scaling not in _SHOWERS_PER_GRID_POINT_FUNCTIONS:
        return None
    key, size = _SHOWERS_PER_GRID_POINT_FUNCTIONS[scaling]
    parameters = args_dict.get(key)
    if parameters is None or len(parameters) != size:
        raise ValueError(f"{scaling} scaling requires {size} {key} values.")
    parameters = tuple(float(value) for value in parameters)
    if not all(np.isfinite(value) for value in parameters):
        raise ValueError(f"{key} values must be finite.")
    if scaling == "double_gaussian":
        _validate_gaussians(parameters)
    else:
        _validate_sigmoid(parameters)
    return parameters


def _evaluate_gaussians(zenith, parameters):
    amplitude1, center1, width1, amplitude2, center2, width2 = parameters
    return amplitude1 * np.exp(-0.5 * ((zenith - center1) / width1) ** 2) + amplitude2 * np.exp(
        -0.5 * ((zenith - center2) / width2) ** 2
    )


def _evaluate_sigmoid(zenith, parameters):
    lower, amplitude, midpoint, width = parameters
    if amplitude < 0:
        return (
            lower + amplitude - amplitude * np.exp(-np.logaddexp(0.0, (midpoint - zenith) / width))
        )
    # Stable evaluation of expit((midpoint - zenith) / width).
    return lower + amplitude * np.exp(-np.logaddexp(0.0, (zenith - midpoint) / width))


def scale_showers_per_grid_point(
    showers_per_grid_point,
    zenith_angle,
    scaling,
    cos_scaling_factor=constants.ZENITH_ANGLE_SCALING_FACTOR_DEFAULT,
    parameters=None,
):
    """
    Evaluate the number of showers per grid point at a local zenith angle.

    Parameters
    ----------
    showers_per_grid_point : int or None
        Baseline number of showers per grid point for fixed and zenith-scaled modes.
    zenith_angle : astropy.units.Quantity
        Local zenith angle.
    scaling : str
        Showers-per-grid-point scaling mode.
    cos_scaling_factor : float
        Exponential factor for zenith-scaled mode.
    parameters : tuple or None
        Validated fitted-function parameters for double-Gaussian or sigmoid mode.

    Returns
    -------
    int
        Number of showers per grid point, rounded up to an integer.
    """
    if scaling == "fixed":
        return int(showers_per_grid_point)
    if scaling == "zenith_scaled":
        cos_zenith = np.cos(zenith_angle.to_value(u.rad))
        return int(np.ceil(showers_per_grid_point * np.exp(cos_scaling_factor * (cos_zenith - 1))))
    if scaling not in _SHOWERS_PER_GRID_POINT_FUNCTIONS:
        raise ValueError(f"Unknown showers_per_grid_point_scaling mode: {scaling}")
    if parameters is None:
        raise ValueError(f"{scaling} scaling requires fitted parameters.")
    zenith = zenith_angle.to_value(u.deg)
    with np.errstate(over="ignore", under="ignore"):
        if scaling == "double_gaussian":
            fitted_showers = _evaluate_gaussians(zenith, parameters)
        else:
            fitted_showers = _evaluate_sigmoid(zenith, parameters)
    if not np.isfinite(fitted_showers) or fitted_showers <= 0:
        raise ValueError(f"{scaling} showers per grid point must be finite and positive.")
    return int(np.ceil(fitted_showers))
