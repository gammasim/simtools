#!/usr/bin/python3

"""Unit tests for the CORSIKA entrance sphere derived from telescope optics."""

import math

import numpy as np
import pytest

from simtools.model import telescope_sphere
from simtools.model.mirrors import DUAL_MIRROR_SELECTION, OPTICS_TYPE_PATH
from simtools.model.telescope_geometry import (
    PRIMARY_DIAMETER_PATH,
    PRIMARY_SURFACE_PATH,
    SECONDARY_DIAMETER_PATH,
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
    model_repository.set_record(TELESCOPE, OPTICS_TYPE_PATH, {"selected": DUAL_MIRROR_SELECTION})
    model_repository.set_record(TELESCOPE, PRIMARY_SURFACE_PATH, _surface(linear=0.5))
    model_repository.set_record(TELESCOPE, SECONDARY_SURFACE_PATH, _surface(linear=0.5))
    if diameters:
        model_repository.set_record(TELESCOPE, PRIMARY_DIAMETER_PATH, {"value": 4.0, "unit": "m"})
        model_repository.set_record(TELESCOPE, SECONDARY_DIAMETER_PATH, {"value": 1.0, "unit": "m"})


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
    model_repository.set_record(TELESCOPE, OPTICS_TYPE_PATH, {"selected": "single_mirror"})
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
    model_repository.set_record(TELESCOPE, PRIMARY_DIAMETER_PATH, {"value": 0.0, "unit": "m"})
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match="primary mirror diameter must be positive and finite"):
        telescope_sphere.derive_telescope_sphere_radius(telescope)


def test_dual_mirror_sphere_requires_axes_offsets(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository)
    telescope = _telescope(model_version, run_context, model_repository)

    with pytest.raises(ValueError, match=r"Axes offsets are required to derive the sphere\."):
        telescope_sphere.derive_telescope_sphere_radius(telescope)
