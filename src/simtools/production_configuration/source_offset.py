"""Off-axis point sources in production job grids.

A job-grid point can displace a point source from the telescope pointing direction (the grid
direction) by an offset angle at a position angle. The position angle is measured around the
pointing direction from the direction of increasing altitude (0 deg) towards increasing azimuth
(90 deg). Offset and position angle are fixed per run.
"""

import astropy.units as u

OFFSET_AXIS = "offset"
POSITION_ANGLE_AXIS = "position_angle"
OFFSET_ROW_KEY = "source_offset"
POSITION_ANGLE_ROW_KEY = "source_position_angle"
DEFAULT_POSITION_ANGLE_AXIS = {"range": [0.0, 0.0], "binning": 1, "units": "deg"}


def _is_zero_offset(point):
    """Return True if a grid point has an offset axis value of zero."""
    return OFFSET_AXIS in point and not point[OFFSET_AXIS].value


def merge_zero_offset_points(points):
    """Drop grid points that differ only in the (meaningless) position angle at zero offset.

    Parameters
    ----------
    points : iterable of dict
        Grid points with ``offset`` and ``position_angle`` entries (Quantities).

    Returns
    -------
    list of dict
        Grid points; at zero offset one point with position angle 0 deg per remaining axes.
    """
    merged, seen = [], set()
    for point in points:
        if _is_zero_offset(point) and POSITION_ANGLE_AXIS in point:
            point = {**point, POSITION_ANGLE_AXIS: 0.0 * u.deg}
            key = tuple((name, float(value.value)) for name, value in point.items())
            if key in seen:
                continue
            seen.add(key)
        merged.append(point)
    return merged


def validate_source_offset(offset, view_cone_max=0.0 * u.deg):
    """Raise if a source offset is negative or combined with a diffuse run.

    Parameters
    ----------
    offset : astropy.units.Quantity
        Source offset.
    view_cone_max : astropy.units.Quantity
        Maximum view-cone radius of the run.

    Raises
    ------
    ValueError
        If the offset is negative, or non-zero with a non-zero view cone (diffuse run).
    """
    if offset < 0.0 * u.deg:
        raise ValueError(f"The source offset must not be negative; got {offset}.")
    if offset > 0.0 * u.deg and view_cone_max > 0.0 * u.deg:
        raise ValueError(
            f"A non-zero source offset ({offset}) requires a point-source run, but the "
            f"maximum view cone is {view_cone_max}. Use a view cone of 0 deg."
        )


def source_offset_fields(point, view_cone_max):
    """Return the job-row fields for the source offset of a grid point.

    Parameters
    ----------
    point : dict
        Grid point.
    view_cone_max : astropy.units.Quantity
        Maximum view-cone radius of the run.

    Returns
    -------
    dict
        ``source_offset`` and ``source_position_angle``; empty for points without offset axis.

    Raises
    ------
    ValueError
        If the offset is negative or a non-zero offset is combined with a non-zero view cone
        (diffuse run).
    """
    if OFFSET_AXIS not in point:
        return {}
    offset = point[OFFSET_AXIS]
    validate_source_offset(offset, view_cone_max)
    return {
        OFFSET_ROW_KEY: offset,
        POSITION_ANGLE_ROW_KEY: point.get(POSITION_ANGLE_AXIS, 0.0 * u.deg),
    }


def offset_identity_keys(point_identity):
    """Return the job-row keys that add the source offset to a grid-point identity.

    A zero offset does not change the identity, so on-axis points keep their identifier.
    """
    offset = point_identity.get(OFFSET_ROW_KEY)
    if offset is None or not offset.value:
        return ()
    return (OFFSET_ROW_KEY, POSITION_ANGLE_ROW_KEY)
