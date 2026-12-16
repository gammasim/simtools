"""Camera field geometry for the camera-window study."""

import math

import astropy.units as u
import numpy as np


def _pixel_vertices(shape, diameter, orientation_deg=0.0):
    """Vertices for a simtools pixel footprint, centred at the origin."""
    if shape == 2:
        # camera_plot_utils renders square pixels as axis-aligned rectangles;
        # their orientation field is not applied.
        angles = np.deg2rad(np.arange(4) * 90.0 + 45.0)
        radius = diameter / math.sqrt(2.0)
    elif shape in (1, 3):
        # RegularPolygon's first vertex is at orientation + 90 degrees.
        angles = np.deg2rad(np.arange(6) * 60.0 + orientation_deg + 90.0)
        # For hexagons, camera.pixel_diameter is the flat-to-flat dimension.
        radius = diameter / math.sqrt(3.0)
    else:
        raise ValueError(f"unsupported camera pixel shape: {shape}")
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))


def _ray_pixel_exit(center, vertices, direction):
    """Return the furthest non-negative ray intersection with a convex pixel."""
    intersections = []
    for index, start in enumerate(vertices):
        edge = vertices[(index + 1) % len(vertices)] - start
        denominator = direction[0] * edge[1] - direction[1] * edge[0]
        if abs(denominator) < 1e-14:
            continue
        relative = start + center
        distance = (relative[0] * edge[1] - relative[1] * edge[0]) / denominator
        fraction = (relative[0] * direction[1] - relative[1] * direction[0]) / denominator
        if distance >= 0.0 and 0.0 <= fraction <= 1.0:
            intersections.append(distance)
    return max(intersections, default=None)


def _camera_pixel_layout(camera):
    """Return validated coordinates and enabled flags for camera pixels."""
    x = np.asarray(camera.pixels["x"], dtype=float)
    y = np.asarray(camera.pixels["y"], dtype=float)
    if x.size == 0 or y.size != x.size:
        raise ValueError("camera must have matching, non-empty pixel coordinates")
    enabled = np.asarray(camera.pixels.get("pix_on", np.ones(x.size, dtype=bool)), dtype=bool)
    if enabled.size != x.size:
        raise ValueError("camera enabled-pixel flags must match the pixel coordinates")
    if not enabled.any():
        raise ValueError("camera has no enabled pixels")
    return x, y, enabled


def _pixel_orientations(camera, shape, pixel_count):
    """Return one plot-convention orientation per pixel."""
    if shape not in (1, 3):
        # Square plots are axis aligned regardless of their orientation field.
        return np.zeros(pixel_count)
    orientation = np.asarray(camera.pixels.get("orientation", 0.0), dtype=float)
    if orientation.ndim == 0:
        orientation = np.full(pixel_count, orientation.item())
    if orientation.size != pixel_count or not np.isfinite(orientation).all():
        raise ValueError("camera pixel orientations must be finite and match pixel coordinates")
    return orientation


def _outermost_ray_exit(x, y, enabled, orientations, shape, diameter, direction):
    """Find the largest radial exit distance across enabled pixels."""
    exits = (
        _ray_pixel_exit(
            np.array([px, py]), _pixel_vertices(shape, diameter, pixel_orientation), direction
        )
        for px, py, active, pixel_orientation in zip(x, y, enabled, orientations, strict=True)
        if active
    )
    hits = [distance for distance in exits if distance is not None]
    if not hits:
        raise ValueError("radial direction does not intersect an enabled camera pixel")
    return max(hits)


def camera_edge_angle(camera, azimuth_deg):
    """Return the outermost instrumented-pixel intersection on a radial ray, in degrees.

    Pixel centres are read from the camera's already-rotated focal-plane layout. The ray is
    intersected with each enabled pixel's square or hexagonal footprint, then converted through
    the pinhole relation ``atan(radius / focal_length)``.

    Parameters
    ----------
    camera : simtools.model.camera.Camera
        Camera with pixel positions and focal length in cm.
    azimuth_deg : float
        Radial direction in the camera plane, counter-clockwise from +x.

    Returns
    -------
    float
        Angular distance from the optical axis to the outermost pixel-footprint intersection.
    """
    if not math.isfinite(azimuth_deg):
        raise ValueError("azimuth_deg must be finite")
    x, y, enabled = _camera_pixel_layout(camera)
    diameter = float(camera.get_pixel_diameter())
    focal_length = float(camera.focal_length)
    if not math.isfinite(diameter) or diameter <= 0.0:
        raise ValueError("camera pixel diameter must be positive and finite")
    if not math.isfinite(focal_length) or focal_length <= 0.0:
        raise ValueError("camera focal length must be positive and finite")
    shape = camera.get_pixel_shape()
    orientation = _pixel_orientations(camera, shape, x.size)
    angle = math.radians(azimuth_deg)
    direction = np.array([math.cos(angle), math.sin(angle)])
    exit_radius = _outermost_ray_exit(x, y, enabled, orientation, shape, diameter, direction)
    return math.degrees(math.atan2(exit_radius, focal_length))


def panel_ray_angle_range(mirror_table, focal_length_m, parabolic=False):
    """Return the range of ray angles to the optical axis that the mirror panels deliver.

    A ray leaves a panel at radius ``r`` (height ``r**2 / 4f`` for a parabolic dish, else 0)
    towards the on-axis focal point. Panel centres are widened by the panel circumradius.

    Parameters
    ----------
    mirror_table : astropy.table.Table
        Panel table with ``mirror_x``, ``mirror_y`` and ``mirror_diameter`` columns.
    focal_length_m : float
        Effective focal length in metres.
    parabolic : bool
        Use the paraboloid height of the panels.

    Returns
    -------
    tuple of float
        Smallest and largest on-axis ray angle in degrees.
    """
    if focal_length_m <= 0.0:
        raise ValueError("focal length must be positive")
    unit = u.m
    x = u.Quantity(mirror_table["mirror_x"]).to_value(unit)
    y = u.Quantity(mirror_table["mirror_y"]).to_value(unit)
    half = np.max(u.Quantity(mirror_table["mirror_diameter"]).to_value(unit)) / math.sqrt(3.0)
    if x.size == 0 or y.size != x.size:
        raise ValueError("mirror table must have matching, non-empty panel positions")
    centre = np.hypot(x, y)
    radii = np.array([max(centre.min() - half, 0.0), centre.max() + half])
    height = radii**2 / (4.0 * focal_length_m) if parabolic else np.zeros(2)
    angles = np.degrees(np.arctan2(radii, focal_length_m - height))
    return float(angles[0]), float(angles[1])
