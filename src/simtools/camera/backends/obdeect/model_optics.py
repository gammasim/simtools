"""Telescope optics for obdeect camera configurations."""

import astropy.units as u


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
    if focal_length <= 0.0:
        raise ValueError(f"focal_length must be positive, not {focal_length} m")
    effective = source.scalar("effective_focal_length", u.m, index=0)
    return {"focal_length": focal_length, "effective_focal_length": effective}


def camera_transmission(source):
    """Return the constant camera transmission, which must be in (0, 1]."""
    value = source.scalar("camera_transmission", u.dimensionless_unscaled)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"camera_transmission must be in (0, 1], not {value}")
    return value
