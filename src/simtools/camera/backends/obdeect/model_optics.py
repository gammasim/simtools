"""Telescope optics for obdeect camera configurations."""

import astropy.units as u

# Range of the effective focal length relative to the focal length (sim_config.c:4926).
EFFECTIVE_FOCAL_LENGTH_RANGE = (0.9, 1.25)


def optics_section(source):
    """Return the optics section (focal_length, effective_focal_length; m) of a model.

    Parameters
    ----------
    source : _Source
        Parameter reader of ``backends.obdeect.model`` (records the provenance of each value).

    Raises
    ------
    ValueError
        When the focal length is not positive.
    """
    focal_length = source.scalar("focal_length", u.m)
    if not focal_length > 0.0:
        raise ValueError(f"focal_length must be positive, not {focal_length} m")
    effective = source.scalar("effective_focal_length", u.m, index=0)
    low, high = EFFECTIVE_FOCAL_LENGTH_RANGE
    if not low * focal_length <= effective <= high * focal_length:
        effective = 0.0
    return {"focal_length": focal_length, "effective_focal_length": effective}


def camera_transmission(source):
    """Return the constant camera transmission, which must be in (0, 1]."""
    value = source.scalar("camera_transmission", u.dimensionless_unscaled)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"camera_transmission must be in (0, 1], not {value}")
    return value
