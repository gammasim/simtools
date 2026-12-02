"""Pixel and focal-surface geometry of the obdeect camera configuration.

Used by ``simtools.camera.backends.obdeect.model``. Pixel normals are rotated with
``simtools.utils.geometry.rotate``. A curved focal surface is a polynomial in the radius
(even powers, cm); pixels on it are tilted per module as sim_telarray does
(sim_imaging.c camera_setup_inclined_pixels).
"""

import math

import astropy.units as u
import numpy as np

from simtools.utils import geometry

_SHAPE_CODES = {1: ("hexagon", 30.0), 2: ("square", 0.0), 3: ("hexagon", 0.0)}


def pixel_shape(layout_type_ids, pixel_types):
    """Return (shape name, size in m, base rotation in deg) for the single camera shape."""
    used = sorted(set(layout_type_ids))
    for type_id in used:
        if type_id not in pixel_types:
            raise ValueError(f"Pixel type {type_id} used by the layout is not defined")
    descriptors = {
        (int(pixel_types[t]["funnel_shape"]), float(pixel_types[t]["funnel_diameter_cm"]))
        for t in used
    }
    if len(descriptors) != 1:
        raise ValueError(f"All pixel types must share one shape and size, found {descriptors}")
    code, diameter_cm = descriptors.pop()
    if code not in _SHAPE_CODES:
        raise ValueError(
            f"Unsupported pixel shape code {code} (funnel_shape); "
            f"supported codes are {sorted(_SHAPE_CODES)}"
        )
    shape, base_deg = _SHAPE_CODES[code]
    return shape, diameter_cm / 100.0, base_deg


def rotated(x, y, angle_rad):
    """Return x and y rotated by angle_rad with simtools geometry (as Camera does)."""
    rotated_x, rotated_y = geometry.rotate(np.asarray(x), np.asarray(y), angle_rad * u.rad)
    return np.asarray(rotated_x, dtype=float), np.asarray(rotated_y, dtype=float)


def normal_z(nx, ny):
    """Return nz = sqrt(1 - nx^2 - ny^2) so that normals point towards the camera (nz > 0)."""
    radicand = 1.0 - np.asarray(nx, dtype=float) ** 2 - np.asarray(ny, dtype=float) ** 2
    if np.any(radicand < 0):
        raise ValueError("Pixel normal components exceed unit length in camera_pixel_layout")
    return np.sqrt(radicand)


def focal_surface_coefficients(source):
    """Return the focal surface polynomial in cm (even powers of the radius), or None when flat.

    sim_telarray divides coefficient i by the reference radius to the power 2 i - 1
    (sim_config.c:4560-4562).
    """
    if "focal_surface_parameters" not in source.parameters:
        return None
    coefficients = np.asarray(source.value("focal_surface_parameters"), dtype=float)
    if coefficients.size <= 1:
        return None
    # The reference radius and the coefficients are in the same unit (cm), so the raw
    # values are used.
    reference = float(np.asarray(source.value("focal_surface_ref_radius")).ravel()[0])
    powers = 2 * np.arange(coefficients.size) - 1
    return coefficients / reference**powers


def poly_even(radius, coefficients, derivative=False):
    """Evaluate sum_i c_i r^(2i) (or its derivative with respect to r)."""
    terms = np.arange(coefficients.size)
    if not derivative:
        return sum(
            c * np.asarray(radius, dtype=float) ** (2 * i) for i, c in zip(terms, coefficients)
        )
    return sum(
        2 * i * c * np.asarray(radius, dtype=float) ** (2 * i - 1)
        for i, c in zip(terms, coefficients)
        if i > 0
    )


def module_tilt_applies(source):
    """Return True when the pixels are tilted per module on a curved focal surface."""
    coefficients = focal_surface_coefficients(source)
    if coefficients is None:
        return False
    pixels_parallel = int(np.asarray(source.value("pixels_parallel")).ravel()[0])
    if pixels_parallel != 2:
        raise ValueError(
            f"curved focal surface with pixels_parallel={pixels_parallel}: only module-tilted "
            "pixels (pixels_parallel 2) are exported"
        )
    return True


def module_tilt(source, x_cm, y_cm, modules):
    """Return the module normal slopes and the pixel heights (m) of a curved focal surface.

    As sim_telarray (sim_imaging.c camera_setup_inclined_pixels, module_parallel): the pixels of a
    module share the normal at the module centre (-s x/r, -s y/r with s the surface slope), and
    their height is the mean surface height of the module, relative to the centre of the surface.
    """
    coefficients = focal_surface_coefficients(source)
    x = np.asarray(x_cm, dtype=float)
    y = np.asarray(y_cm, dtype=float)
    modules = np.asarray(modules)
    nx = np.zeros(len(x))
    ny = np.zeros(len(x))
    z = np.zeros(len(x))
    for module in np.unique(modules):
        members = modules == module
        xm, ym = x[members].mean(), y[members].mean()
        r = math.hypot(xm, ym)
        if r > 0:
            slope = poly_even(r, coefficients, derivative=True)
            nx[members] = -slope * xm / r
            ny[members] = -slope * ym / r
        heights = poly_even(np.hypot(x[members], y[members]), coefficients)
        z[members] = heights.mean() - poly_even(0.0, coefficients)
    return nx, ny, z / 100.0


def mirror_class(source):
    """Return the telescope mirror class (1 single, 2 dual); required, no default.

    The model parameter follows sim_telarray: 0 is a single (segmented) mirror, written as 1 as in
    the camera map of the stream (streams.write_camera_map).
    """
    if "mirror_class" not in source.parameters:
        raise ValueError("mirror_class is required to export the camera frame (0, 1 or 2)")
    value = int(source.scalar("mirror_class", u.dimensionless_unscaled))
    if value not in (0, 1, 2):
        raise ValueError(f"mirror_class must be 0 or 1 (single) or 2 (dual), got {value}")
    return 1 if value == 0 else value
