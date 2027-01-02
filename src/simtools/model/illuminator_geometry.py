"""Geometry of an illuminator and the telescope it lights, in the ground frame."""

import astropy.units as u
import numpy as np

#: Illuminator pointing of the artificial setup with the telescope at the origin.
POINTING_DOWN = (0.0, 0.0, -1.0)


def meters(value):
    """Return a length (quantity, or a number in m) as float [m]."""
    return float(value.to_value(u.m)) if hasattr(value, "to_value") else float(value)


def position_m(position):
    """Return a position (quantities, or numbers in m) as float array [m]."""
    return np.array([meters(c) for c in position], dtype=float)


def uses_telescope_position(pointing_vector):
    """Return False for the downward beam used with an artificial telescope at the origin."""
    try:
        vector = np.asarray(pointing_vector, dtype=float)
    except TypeError, ValueError:
        return True
    if vector.size < 3 or not np.all(np.isfinite(vector[:3])):
        return True
    return not np.allclose(vector[:3], POINTING_DOWN, atol=1e-6)


def illuminator_position_m(calibration_model, config):
    """Return the illuminator emission position in the ground frame [m] (array)."""
    explicit = config.get("light_source_position")
    if explicit is not None:
        return position_m(explicit)
    x_m, y_m, z_m = (
        meters(c)
        for c in calibration_model.get_parameter_value_with_unit("array_element_position_ground")
    )
    tower_m = meters(calibration_model.get_parameter_value_with_unit("illuminator_tower_height"))
    return np.array([x_m, y_m, z_m + tower_m], dtype=float)


def _axes_offset_position(telescope_m, offsets_m, illuminator_m):
    """Return the telescope position corrected for the azimuth and altitude axes offsets."""
    delta = position_m(illuminator_m) - telescope_m
    phi = np.arctan2(delta[0], delta[1])  # From North (y-axis) towards East (x-axis).
    elevation = np.arctan2(delta[2], np.hypot(delta[0], delta[1]))
    pointing = np.array(
        [
            np.cos(elevation) * np.sin(phi),
            np.cos(elevation) * np.cos(phi),
            np.sin(elevation),
        ]
    )
    horizontal = np.array([np.sin(phi), np.cos(phi), 0.0])
    altitude_axis = np.array([np.cos(phi), -np.sin(phi), 0.0])
    perpendicular = np.cross(altitude_axis, pointing)
    perpendicular /= np.linalg.norm(perpendicular)
    return telescope_m + offsets_m[0] * horizontal + offsets_m[1] * perpendicular


def telescope_position_m(telescope_model, illuminator_m, config):
    """
    Return the telescope position in the ground frame [m], corrected for the axes offsets.

    The telescope is at the origin for an illuminator at a configured position with the
    downward beam (artificial setup). The illuminator position is given as quantities or as
    numbers in m.
    """
    if config.get("light_source_position") is not None and not uses_telescope_position(
        config.get("light_source_pointing")
    ):
        return np.zeros(3)
    telescope = np.array(
        [
            meters(c)
            for c in telescope_model.get_parameter_value_with_unit("array_element_position_ground")
        ],
        dtype=float,
    )
    offsets = telescope_model.get_parameter_value_with_unit("axes_offsets")
    offsets_m = [meters(offset) for offset in offsets[:2]]
    offsets_m = [*offsets_m, 0.0, 0.0][:2]
    if np.allclose(offsets_m, 0.0):
        return telescope
    return _axes_offset_position(telescope, offsets_m, illuminator_m)


def pointing_towards_telescope(illuminator_m, telescope_m):
    """
    Return the illuminator pointing to the telescope and the telescope pointing angles.

    Both positions are given as quantities or as numbers in m.

    Returns
    -------
    tuple
        Unit vector from the illuminator to the telescope (rounded to 1e-6), and the
        telescope zenith and azimuth angle [deg] when pointing to the illuminator.
    """
    direction = position_m(telescope_m) - position_m(illuminator_m)
    norm = np.linalg.norm(direction)
    if np.isclose(norm, 0.0):
        raise ValueError("The illuminator is at the telescope position.")
    zenith = 180.0 - np.round(np.rad2deg(np.arccos(direction[2] / norm)), 6)
    azimuth = 180.0 - np.round(np.rad2deg(np.arctan2(direction[1], direction[0])), 6)
    return np.round(direction / norm, 6), (float(zenith), float(azimuth))


def illuminator_geometry(calibration_model, telescope_model, config):
    """Return position, pointing, telescope position and telescope pointing (ground frame)."""
    position = illuminator_position_m(calibration_model, config)
    telescope = telescope_position_m(telescope_model, position, config)
    pointing, angles = pointing_towards_telescope(position, telescope)
    configured = config.get("light_source_pointing")
    if configured is not None:
        pointing = np.asarray(configured, dtype=float)
    if config.get("light_source_position") is not None:
        angles = (0.0, 0.0)  # Fixed (vertical) telescope pointing.
    return position, pointing, telescope, angles
