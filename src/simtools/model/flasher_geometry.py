"""Focal-plane and flasher geometry derived from model parameters."""

import astropy.units as u
import numpy as np

from simtools.model.mirrors import is_dual_mirror
from simtools.model.model_parameter import InvalidModelParameterError
from simtools.model.telescope_geometry import (
    CAMERA_FOCAL_SURFACE_PATH,
    FOCAL_LENGTH_PATH,
    FOCUS_OFFSET_PATH,
    asphere_coefficients,
)

FLASHER_POSITION_PATH = "light_source.position"


def _vertical_focus_offset_m(telescope_model):
    """Return the vertical focus offset of the telescope [m]."""
    if not telescope_model.has(FOCUS_OFFSET_PATH):
        return 0.0
    axial = telescope_model.quantity(FOCUS_OFFSET_PATH, "axial_offset").to_value(u.m)
    cosine_scale = telescope_model.quantity(FOCUS_OFFSET_PATH, "cosine_scale")
    sine_scale = telescope_model.quantity(FOCUS_OFFSET_PATH, "sine_scale")
    reference = telescope_model.quantity(FOCUS_OFFSET_PATH, "reference_zenith_angle").to_value(
        u.rad
    )
    return axial + (
        cosine_scale.to_value(u.m) * (1.0 - np.cos(reference))
        - sine_scale.to_value(u.m) * np.sin(reference)
    )


def focal_plane_height_m(telescope_model):
    """Return focal-plane height [m], including the telescope's vertical focus offset.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model containing the focal length or the camera focal surface (dual-mirror
        telescopes) and the focus offset.

    Returns
    -------
    float
        Focal-plane height in metres in the primary-mirror frame.
    """
    if is_dual_mirror(telescope_model):
        surface = telescope_model.value(CAMERA_FOCAL_SURFACE_PATH)["shape"]
        base_m = asphere_coefficients(surface)[0][0]
    else:
        base_m = telescope_model.quantity(FOCAL_LENGTH_PATH).to_value(u.m)
    return base_m + _vertical_focus_offset_m(telescope_model)


def flasher_z_m(calibration_model):
    """Return the vertical position of the flasher [m] in the primary-mirror frame.

    Parameters
    ----------
    calibration_model : CalibrationModel
        Calibration model with a position in the primary-mirror frame.

    Returns
    -------
    float
        Flasher height in metres.

    Raises
    ------
    ValueError
        If the flasher position has no vertical coordinate in the primary-mirror frame.
    """
    try:
        return calibration_model.quantity(FLASHER_POSITION_PATH, "z").to_value(u.m)
    except (InvalidModelParameterError, KeyError) as exc:
        raise ValueError(
            "Flasher position must contain a z coordinate in the primary-mirror frame."
        ) from exc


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
    distance_m = focal_plane_height_m(telescope_model) - flasher_z_m(calibration_model)
    return abs(distance_m) if is_dual_mirror(telescope_model) else distance_m
