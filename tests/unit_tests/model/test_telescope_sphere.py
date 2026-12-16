#!/usr/bin/python3

"""Unit tests for the CORSIKA entrance sphere derived from telescope optics."""

import math

import astropy.units as u
import numpy as np
import pytest

from simtools.model import telescope_sphere
from simtools.model.mirrors import DUAL_MIRROR_SELECTION, OPTICS_DESIGN_PATH
from simtools.model.telescope_geometry import (
    DISH_PATH,
    FOCAL_LENGTH_PATH,
    PRIMARY_APERTURE_PATH,
    PRIMARY_SURFACE_PATH,
    SECONDARY_APERTURE_PATH,
    SECONDARY_SURFACE_PATH,
)
from simtools.model.telescope_model import TelescopeModel

TELESCOPE = "LSTN-01"


def _surface(linear=0.0, quadratic=0.0, reference_radius=1.0):
    """Return a normalised even polynomial surface node (metres)."""
    coefficients = {f"p{index}": {"value": 0.0} for index in range(20)}
    coefficients["p1"] = {"value": linear}
    coefficients["p2"] = {"value": quadratic}
    return {
        "coefficients": coefficients,
        "reference_radius": {"value": reference_radius, "unit": "m"},
    }


def _telescope(model_version, run_context, model_repository):
    """Return the LSTN-01 telescope model built from the records set so far."""
    return TelescopeModel(
        site="North",
        telescope_name=TELESCOPE,
        model_version=model_version,
        context=run_context,
        model_reader=model_repository,
    )


def _set_dual_mirror(model_repository, diameters=True):
    model_repository.set_record(TELESCOPE, OPTICS_DESIGN_PATH, {"selected": DUAL_MIRROR_SELECTION})
    model_repository.set_record(TELESCOPE, PRIMARY_SURFACE_PATH, _surface(linear=0.5))
    model_repository.set_record(TELESCOPE, SECONDARY_SURFACE_PATH, _surface(linear=0.5))
    if diameters:
        model_repository.set_record(
            TELESCOPE,
            PRIMARY_APERTURE_PATH,
            {
                "outer_diameter": {"value": 4.0, "unit": "m"},
                "hole_diameter": {"value": 0.0, "unit": "m"},
            },
        )
        model_repository.set_record(
            TELESCOPE,
            SECONDARY_APERTURE_PATH,
            {
                "outer_diameter": {"value": 1.0, "unit": "m"},
                "hole_diameter": {"value": 0.0, "unit": "m"},
            },
        )


def test_polynomial_bounds_of_primary_surface():
    bounds = telescope_sphere._polynomial_bounds(_surface(linear=0.5), 1.0, "primary")

    assert bounds == pytest.approx((0.0, 0.5))


def test_polynomial_bounds_of_secondary_surface_point_toward_primary():
    bounds = telescope_sphere._polynomial_bounds(_surface(linear=0.5), 1.0, "secondary")

    assert bounds == pytest.approx((-0.5, 0.0))


def test_polynomial_bounds_include_interior_stationary_point():
    # z(x) = x - x^2 / 2 with x = (r / reference)^2 on [0, 2]: maximum 0.5 at x = 1.
    radius = math.sqrt(2.0)
    bounds = telescope_sphere._polynomial_bounds(
        _surface(linear=1.0, quadratic=-0.5), radius, "primary"
    )

    assert bounds == pytest.approx((0.0, 0.5))


def test_polynomial_bounds_reject_non_positive_reference_radius():
    with pytest.raises(ValueError, match="primary mirror reference radius must be positive"):
        telescope_sphere._polynomial_bounds(_surface(reference_radius=0.0), 1.0, "primary")


def test_polynomial_bounds_reject_non_finite_coefficients():
    with pytest.raises(ValueError, match="primary mirror coefficients must be finite"):
        telescope_sphere._polynomial_bounds(_surface(linear=math.nan), 1.0, "primary")


def test_panel_heights_keep_listed_nonzero_heights():
    listed = np.array([0.5, 0.6])

    heights = telescope_sphere._panel_heights(None, np.array([1.0, 2.0]), listed)

    assert np.array_equal(heights, listed)


def test_single_mirror_sphere_requires_facet_table(model_version, run_context, model_repository):
    model_repository.set_record(TELESCOPE, OPTICS_DESIGN_PATH, {"selected": "single_mirror"})
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match=r"A facet table is required to derive the sphere\."):
        telescope_sphere.derive_telescope_sphere_radius(telescope)


def test_dual_mirror_sphere_requires_diameters(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository, diameters=False)
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match=r"A length-valued telescope\.optics\.primary\.aspheric"):
        telescope_sphere.derive_telescope_sphere_radius(telescope)


def test_dual_mirror_sphere_rejects_non_positive_diameter(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    model_repository.set_record(
        TELESCOPE,
        PRIMARY_APERTURE_PATH,
        {
            "outer_diameter": {"value": 0.0, "unit": "m"},
            "hole_diameter": {"value": 0.0, "unit": "m"},
        },
    )
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match="primary mirror diameter must be positive and finite"):
        telescope_sphere.derive_telescope_sphere_radius(telescope)


def test_dual_mirror_sphere_requires_axes_offsets(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository)
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match=r"Axes offsets are required to derive the sphere\."):
        telescope_sphere.derive_telescope_sphere_radius(telescope)


def _set_single_mirror(
    model_repository,
    make_ecsv,
    *,
    x=1.0,
    z=0.0,
    panel_focal_length=5.0,
    diameter=1.0,
    shape="parabolic",
    dish_length=5.0,
    facet_focal_length=None,
):
    """Set a single-mirror telescope with one facet and the optional dish records."""
    columns = {
        "mirror_panel_id": (None, [0]),
        "x": ("m", [x]),
        "y": ("m", [0.0]),
        "diameter": ("m", [diameter]),
        "z": ("m", [z]),
        "focal_length": ("m", [panel_focal_length]),
        "shape_type": (None, [1]),
    }
    model_repository.set_record(TELESCOPE, OPTICS_DESIGN_PATH, {"selected": "single_mirror"})
    model_repository.set_record(
        TELESCOPE,
        telescope_sphere.FACETS_PATH,
        {"table": "facets.ecsv"},
        assets={"facets.ecsv": make_ecsv(columns)},
    )
    model_repository.set_record(TELESCOPE, FOCAL_LENGTH_PATH, {"value": 5.0, "unit": "m"})
    model_repository.set_record(
        TELESCOPE,
        DISH_PATH,
        {
            "shape": shape,
            "shape_length": {"value": dish_length, "unit": "m"},
        },
    )
    if facet_focal_length is not None:
        model_repository.set_record(
            TELESCOPE,
            telescope_sphere.FACET_FOCAL_LENGTH_PATH,
            {"value": facet_focal_length, "unit": "m"},
        )
    model_repository.set_record(
        TELESCOPE,
        telescope_sphere.AXES_OFFSETS_PATH,
        {
            "azimuth_to_elevation": {"value": 0.0, "unit": "m"},
            "elevation_to_optical": {"value": 0.0, "unit": "m"},
        },
    )


def _radius(model_version, run_context, model_repository, **kwargs):
    telescope = _telescope(model_version, run_context, model_repository)
    return telescope_sphere.derive_telescope_sphere_radius(telescope, **kwargs)


def test_panel_heights_parabolic_dish(model_version, run_context, model_repository, make_ecsv):
    _set_single_mirror(model_repository, make_ecsv)
    telescope = _telescope(model_version, run_context, model_repository)

    heights = telescope_sphere._panel_heights(telescope, np.array([2.0]), np.array([0.0]))

    assert heights[0] == pytest.approx(2.0**2 / (4 * 5.0))


def test_panel_heights_spherical_dish_keeps_listed_height(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, shape="spherical", dish_length=5.0)
    telescope = _telescope(model_version, run_context, model_repository)

    heights = telescope_sphere._panel_heights(telescope, np.array([3.0, 4.0]), np.array([0.0, 0.7]))

    assert heights == pytest.approx([5.0 - math.sqrt(25.0 - 9.0), 0.7])


def test_panel_heights_reject_short_dish(model_version, run_context, model_repository, make_ecsv):
    _set_single_mirror(model_repository, make_ecsv, shape="spherical", dish_length=0.5)
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match="Davies-Cotton dish length must exceed"):
        telescope_sphere._panel_heights(telescope, np.array([1.0]), np.array([0.0]))


def test_panel_heights_reject_negative_dish_length(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, dish_length=-1.0)
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match="Dish shape length must be positive and finite"):
        telescope_sphere._panel_heights(telescope, np.array([1.0]), np.array([0.0]))


def test_single_mirror_sphere_encloses_facet(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, x=1.0, diameter=1.0)

    radius = _radius(model_version, run_context, model_repository)

    # Facet centre at 1 m plus the fiducial panel radius; the sphere must enclose both.
    assert radius.to_value("m") > 1.0
    assert radius.to_value("m") < 3.0


def test_single_mirror_sphere_grows_with_margin(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    plain = _radius(model_version, run_context, model_repository)
    margin = _radius(model_version, run_context, model_repository, margin=1 * u.m)

    assert margin.to_value("m") == pytest.approx(plain.to_value("m") + 1.0)


def test_single_mirror_sphere_uses_facet_focal_length_default(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, panel_focal_length=0.0, facet_focal_length=5.0)
    with_default = _radius(model_version, run_context, model_repository)
    _set_single_mirror(model_repository, make_ecsv, panel_focal_length=5.0)

    assert with_default.to_value("m") == pytest.approx(
        _radius(model_version, run_context, model_repository).to_value("m")
    )


def test_single_mirror_sphere_falls_back_to_nominal_focal_length(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, panel_focal_length=0.0)
    with_fallback = _radius(model_version, run_context, model_repository)
    _set_single_mirror(model_repository, make_ecsv, panel_focal_length=5.0)

    assert with_fallback.to_value("m") == pytest.approx(
        _radius(model_version, run_context, model_repository).to_value("m")
    )


def test_single_mirror_sphere_rejects_short_panel_focal_length(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, panel_focal_length=0.1)

    with pytest.raises(ValueError, match="panel focal lengths must exceed half the panel radius"):
        _radius(model_version, run_context, model_repository)


def test_single_mirror_sphere_rejects_panel_at_focus(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, x=0.0, z=5.0)

    with pytest.raises(ValueError, match="distance to focus must be positive"):
        _radius(model_version, run_context, model_repository)


def test_single_mirror_sphere_rejects_non_finite_positions(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, x=math.nan)

    with pytest.raises(ValueError, match="Facet positions and positive panel diameters"):
        _radius(model_version, run_context, model_repository)


def test_single_mirror_sphere_rejects_non_finite_focal_lengths(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv, panel_focal_length=math.nan)

    with pytest.raises(ValueError, match="Mirror panel focal lengths must be finite"):
        _radius(model_version, run_context, model_repository)


def test_single_mirror_sphere_requires_complete_facet_table(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    model_repository.set_record(
        TELESCOPE,
        telescope_sphere.FACETS_PATH,
        {"table": "short.ecsv"},
        assets={
            "short.ecsv": make_ecsv(
                {
                    "mirror_panel_id": (None, [0]),
                    "x": ("m", [1.0]),
                    "y": ("m", [0.0]),
                    "diameter": ("m", [1.0]),
                    "focal_length": ("m", [5.0]),
                    "shape_type": (None, [1]),
                }
            )
        },
    )

    with pytest.raises(ValueError, match="The facet table needs positions"):
        _radius(model_version, run_context, model_repository)


def test_dual_mirror_sphere_encloses_both_mirrors(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository)
    model_repository.set_record(
        TELESCOPE,
        telescope_sphere.AXES_OFFSETS_PATH,
        {
            "azimuth_to_elevation": {"value": 0.0, "unit": "m"},
            "elevation_to_optical": {"value": 0.0, "unit": "m"},
        },
    )

    radius = _radius(model_version, run_context, model_repository)

    # Primary rim radius 2 m dominates the secondary (0.5 m); sag is below 1 m.
    assert 2.0 <= radius.to_value("m") < 3.0
