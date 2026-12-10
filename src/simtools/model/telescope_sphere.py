"""Derive a CORSIKA enclosure from the main optical telescope elements."""

import astropy.units as u
import numpy as np

from simtools.model.mirrors import is_dual_mirror
from simtools.model.model_parameter import InvalidModelParameterError
from simtools.model.telescope_geometry import (
    DISH_PATH,
    FOCAL_SURFACE_PATH,
    PRIMARY_DIAMETER_PATH,
    PRIMARY_SURFACE_PATH,
    SECONDARY_DIAMETER_PATH,
    SECONDARY_SURFACE_PATH,
    asphere_coefficients,
    overall_offset,
)
from simtools.utils.geometry import fiducial_radius_from_shape, telescope_fiducial_sphere_radius

FACETS_PATH = "telescope.optics.primary.segmented.facets"
FACET_FOCAL_LENGTH_PATH = "telescope.optics.primary.segmented.facet_focal_length"
AXES_OFFSETS_PATH = "telescope.positioner.axes_offsets"
_SECONDARY = "secondary"
_PRIMARY = "primary"
_REQUIRED_FACET_COLUMNS = ("mirror_x", "mirror_y", "mirror_diameter", "mirror_z", "shape_code")


def _length(model, path, field=None):
    """Read a model length in metres with a useful error for absent values."""
    try:
        return float(model.quantity(path, field).to_value(u.m))
    except (AttributeError, InvalidModelParameterError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"A length-valued {path} is required to derive the sphere.") from exc


def _polynomial_bounds(surface_node, radius, surface):
    """Bound a rotational mirror polynomial at its stationary points and rim."""
    coefficients, reference = asphere_coefficients(surface_node)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError(f"{surface} mirror reference radius must be positive and finite.")
    coefficients = np.asarray(coefficients)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError(f"{surface} mirror coefficients must be finite.")
    # The secondary local optical axis points toward the primary.
    sign = -1 if surface == _SECONDARY else 1
    polynomial = np.polynomial.Polynomial(coefficients)
    critical = polynomial.deriv().roots()
    upper = (radius / reference) ** 2
    points = [0.0, upper]
    points.extend(
        float(root.real) for root in critical if abs(root.imag) < 1e-10 and 0 < root.real < upper
    )
    values = sign * polynomial(points)
    return float(np.min(values)), float(np.max(values))


def _panel_heights(model, radius, listed_z):
    """Calculate nominal panel-centre heights as sim_telarray does."""
    if np.all(listed_z != 0):
        return listed_z
    focal_length = _length(model, FOCAL_SURFACE_PATH, "focal_length")
    dish_length = _length(model, DISH_PATH, "shape_length") or focal_length
    if not np.isfinite(dish_length) or dish_length <= 0:
        raise ValueError("Dish shape length must be positive and finite.")
    if model.value(DISH_PATH)["shape"] == "parabolic":
        height = radius**2 / (4 * dish_length)
    else:
        if dish_length <= np.max(radius):
            raise ValueError("Davies-Cotton dish length must exceed panel-centre radii.")
        height = dish_length - np.sqrt(dish_length**2 - radius**2)
    return np.where(listed_z != 0, listed_z, height)


def _panel_extent(model, centre_radius, panel_radius, height, focal_length):
    """Bound axial tilt and spherical sag of each panel."""
    nominal_focus = _length(model, FOCAL_SURFACE_PATH, "focal_length")
    if np.any(focal_length <= 0):
        default_focal_length = (
            _length(model, FACET_FOCAL_LENGTH_PATH) if model.has(FACET_FOCAL_LENGTH_PATH) else 0.0
        )
        default_focal_length = default_focal_length or nominal_focus
        focal_length = np.where(focal_length > 0, focal_length, default_focal_length)
    if np.any(focal_length <= 0) or np.any(2 * focal_length <= panel_radius):
        raise ValueError("Mirror panel focal lengths must exceed half the panel radius.")
    distance = np.hypot(nominal_focus - height, centre_radius)
    if np.any(distance <= 0):
        raise ValueError("Mirror panel distance to focus must be positive.")
    inclination = np.arcsin(centre_radius / distance) / 2
    sag = 2 * focal_length - np.sqrt((2 * focal_length) ** 2 - panel_radius**2)
    return panel_radius * np.sin(inclination) + sag


def _single_mirror_bounds(model):
    """Bound mirror panels using their dish height, corners, tilt, and sag."""
    if not model.has(FACETS_PATH):
        raise ValueError("A facet table is required to derive the sphere.")
    table = model.mirrors.mirror_table
    needed = (*_REQUIRED_FACET_COLUMNS, "focal_length")
    if any(column not in table.colnames for column in needed):
        raise ValueError("The facet table needs positions, diameters, shapes, and focal lengths.")
    x = np.asarray(u.Quantity(table["mirror_x"]).to_value(u.m))
    y = np.asarray(u.Quantity(table["mirror_y"]).to_value(u.m))
    diameter = np.asarray(u.Quantity(table["mirror_diameter"]).to_value(u.m))
    z = np.asarray(u.Quantity(table["mirror_z"]).to_value(u.m))
    coordinates = (x, y, diameter, z)
    if not all(np.all(np.isfinite(column)) for column in coordinates) or np.any(diameter <= 0):
        raise ValueError("Facet positions and positive panel diameters must be finite.")
    panel_radius = np.array(
        [
            fiducial_radius_from_shape(width, int(kind))
            for width, kind in zip(diameter, table["shape_code"], strict=True)
        ]
    )
    centre_radius = np.hypot(x, y)
    height = _panel_heights(model, centre_radius, z)
    focal_length = u.Quantity(table["focal_length"]).to_value(u.m)
    if not np.all(np.isfinite(focal_length)):
        raise ValueError("Mirror panel focal lengths must be finite.")
    clearance = _panel_extent(model, centre_radius, panel_radius, height, focal_length)
    radius = float(np.max(centre_radius + panel_radius))
    return radius, (float(np.min(height - clearance)), float(np.max(height + clearance)))


def derive_telescope_sphere_radius(model, zenith_range=(0, 90) * u.deg, margin=0 * u.m):
    """Return a conservative CORSIKA entrance sphere radius for the model's mirrors.

    Parameters
    ----------
    model : TelescopeModel
        Simulation model with primary and optional secondary reflector geometry.
    zenith_range : astropy.units.Quantity, optional
        Minimum and maximum telescope zenith angles.
    margin : astropy.units.Quantity, optional
        Extra radial clearance.

    Returns
    -------
    astropy.units.Quantity
        Fiducial sphere radius in metres.

    Raises
    ------
    ValueError
        If required model geometry is missing or invalid.
    """
    if not is_dual_mirror(model):
        elements = [_single_mirror_bounds(model)]
    else:
        elements = []
        for surface, surface_path, diameter_path in (
            (_PRIMARY, PRIMARY_SURFACE_PATH, PRIMARY_DIAMETER_PATH),
            (_SECONDARY, SECONDARY_SURFACE_PATH, SECONDARY_DIAMETER_PATH),
        ):
            diameter = _length(model, diameter_path)
            if not np.isfinite(diameter) or diameter <= 0:
                raise ValueError(f"{surface} mirror diameter must be positive and finite.")
            radius = diameter / 2
            elements.append(
                (radius, _polynomial_bounds(model.value(surface_path), radius, surface))
            )

    radii = np.array([radius for radius, _ in elements]) * u.m
    bounds = np.array([axial for _, axial in elements]) * u.m
    try:
        axes_offsets = u.Quantity(
            [
                model.quantity(AXES_OFFSETS_PATH, "azimuth_to_elevation"),
                model.quantity(AXES_OFFSETS_PATH, "elevation_to_optical"),
            ]
        ).to(u.m)
    except (AttributeError, InvalidModelParameterError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Axes offsets are required to derive the sphere.") from exc
    return telescope_fiducial_sphere_radius(
        radii,
        bounds,
        axes_offsets,
        mirror_offset=overall_offset(model) * u.m,
        zenith_range=zenith_range,
        margin=margin,
    )
