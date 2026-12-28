"""Focal-plane and flasher geometry derived from model parameters."""

import astropy.units as u
import numpy as np

from simtools.model.mirrors import is_dual_mirror
from simtools.utils import value_conversion


def _vertical_focus_offset_m(telescope_model):
    """Return the vertical focus offset of the telescope [m]."""
    values = telescope_model.get_parameter_value_with_unit("focus_offset")
    if values is None:
        return 0.0
    values = value_conversion.ensure_list(values)
    if not values:
        raise ValueError("Focus offset must contain a vertical offset.")
    offset = values[0].to_value(u.m)
    if len(values) < 4 or not (values[2].value and values[3].value):
        return offset
    reference = values[1].to_value(u.rad)
    return offset + (
        values[2].value * (1.0 - np.cos(reference)) - values[3].value * np.sin(reference)
    ) * values[0].unit.to(u.m)


def focal_plane_height_m(telescope_model):
    """Return focal-plane height [m], including the telescope's vertical focus offset.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model containing focal length or focal-surface parameters and focus offset.

    Returns
    -------
    float
        Focal-plane height in metres in the primary-mirror frame.

    Raises
    ------
    ValueError
        If the focal-surface vertex or vertical focus offset is missing.
    """
    return _focal_plane_height_m(telescope_model, is_dual_mirror(telescope_model))


def _focal_plane_height_m(telescope_model, dual_mirror):
    """Return the height for the known mirror class, including the focus offset."""
    if dual_mirror:
        coefficients = u.Quantity(
            telescope_model.get_parameter_value_with_unit("focal_surface_parameters")
        ).ravel()
        if coefficients.size == 0:
            raise ValueError("Focal-surface parameters must contain a vertex height.")
        base_m = coefficients[0].to_value(u.m)
    else:
        base_m = telescope_model.get_parameter_value_with_unit("focal_length").to_value(u.m)
    return base_m + _vertical_focus_offset_m(telescope_model)


def flasher_z_m(calibration_model):
    """Return the vertical position of the flasher [m] in the primary-mirror frame.

    Parameters
    ----------
    calibration_model : CalibrationModel
        Calibration model containing a three-coordinate flasher position.

    Returns
    -------
    float
        Flasher height in metres.

    Raises
    ------
    ValueError
        If the flasher position contains fewer than three coordinates.
    """
    position = calibration_model.get_parameter_value_with_unit("flasher_position")
    if position is None or len(position) < 3:
        raise ValueError("Flasher position must contain x, y, and z coordinates.")
    return position[2].to_value(u.m)


def flasher_distance_m(calibration_model, telescope_model):
    """Return the flasher's focal-plane separation [m].

    Parameters
    ----------
    calibration_model : CalibrationModel
        Calibration model containing the flasher position.
    telescope_model : TelescopeModel
        Telescope model containing the focal-plane geometry.

    Returns
    -------
    float
        Signed distance for a single-mirror telescope, or absolute distance for a dual-mirror
        telescope.
    """
    _, distance_m = focal_plane_and_distance_m(telescope_model, flasher_z_m(calibration_model))
    return distance_m


def focal_plane_and_distance_m(telescope_model, z_m):
    """Return the focal-plane height and its separation from the flasher.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model containing the focal-plane geometry.
    z_m : float
        Flasher height in the primary-mirror frame [m].

    Returns
    -------
    tuple of float
        Focal-plane height and separation [m]. Only dual-mirror telescopes allow the
        flasher on either side of the focal plane.
    """
    dual_mirror = is_dual_mirror(telescope_model)
    height_m = _focal_plane_height_m(telescope_model, dual_mirror)
    distance_m = height_m - z_m
    if dual_mirror:
        distance_m = abs(distance_m)
    return height_m, distance_m
