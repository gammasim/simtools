#!/usr/bin/python3

import io
import math

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable

from simtools.model import telescope_geometry
from simtools.model.mirrors import DUAL_MIRROR_SELECTION, OPTICS_DESIGN_PATH
from simtools.model.telescope_geometry import (
    CAMERA_BODY_PATH,
    CAMERA_FOCAL_SURFACE_PATH,
    DISH_PATH,
    FOCAL_LENGTH_PATH,
    MOUNT_OFFSET_PATH,
    PRIMARY_APERTURE_PATH,
    PRIMARY_SURFACE_PATH,
    SECONDARY_APERTURE_PATH,
    SECONDARY_BAFFLE_PATH,
    SECONDARY_SHADOW_PATH,
    SECONDARY_SURFACE_PATH,
    STRUCTURE_FRAME,
    STRUCTURE_PATH,
    Element,
    asphere_coefficients,
)
from simtools.model.telescope_model import TelescopeModel


def test_asphere_coefficients_scale_by_reference_radius():
    surface = {
        "reference_radius": {"value": 0.5, "unit": "m"},
        "coefficients": {f"p{i}": {"value": 0.0} for i in range(20)},
    }
    surface["coefficients"]["p1"]["value"] = 2.0
    coefficients, scale = asphere_coefficients(surface)
    assert scale == pytest.approx(0.5)
    assert len(coefficients) == 20
    assert coefficients[1] == pytest.approx(1.0)
    assert coefficients[0] == pytest.approx(0.0)


TELESCOPE = "LSTN-01"


def _quantity(value, unit="m"):
    return {"value": value, "unit": unit}


def _surface(linear=0.0, offset=0.0):
    coefficients = {f"p{index}": {"value": 0.0} for index in range(20)}
    coefficients["p0"] = {"value": offset}
    coefficients["p1"] = {"value": linear}
    return {"coefficients": coefficients, "reference_radius": _quantity(1.0)}


def _telescope(model_version, run_context, model_repository):
    return TelescopeModel(
        site="North",
        telescope_name=TELESCOPE,
        model_version=model_version,
        context=run_context,
        model_reader=model_repository,
    )


def _facets(make_ecsv, shape_codes):
    count = len(shape_codes)
    return make_ecsv(
        {
            "mirror_panel_id": (None, list(range(count))),
            "x": ("m", [1.0 + i for i in range(count)]),
            "y": ("m", [0.5 * i for i in range(count)]),
            "diameter": ("m", [1.0] * count),
            "z": ("m", [0.0] * count),
            "focal_length": ("m", [5.0] * count),
            "shape_type": (None, list(shape_codes)),
        }
    )


def _set_single_mirror(model_repository, make_ecsv, shape="parabolic", shape_codes=(0, 1, 2, 3)):
    model_repository.set_record(TELESCOPE, OPTICS_DESIGN_PATH, {"selected": "single_mirror"})
    model_repository.set_record(
        TELESCOPE,
        "telescope.optics.primary.segmented.mirror_panel",
        {"table": "facets.ecsv"},
        assets={"facets.ecsv": _facets(make_ecsv, shape_codes)},
    )
    model_repository.set_record(TELESCOPE, FOCAL_LENGTH_PATH, _quantity(5.0))
    model_repository.set_record(
        TELESCOPE,
        DISH_PATH,
        {"shape": shape, "shape_length": _quantity(5.0)},
    )
    model_repository.set_record(TELESCOPE, MOUNT_OFFSET_PATH, _quantity(0.1))


def _set_dual_mirror(model_repository, hole=0.4):
    model_repository.set_record(TELESCOPE, OPTICS_DESIGN_PATH, {"selected": DUAL_MIRROR_SELECTION})
    model_repository.set_record(TELESCOPE, PRIMARY_SURFACE_PATH, _surface(linear=0.5))
    model_repository.set_record(TELESCOPE, SECONDARY_SURFACE_PATH, _surface(linear=0.5))
    model_repository.set_record(
        TELESCOPE,
        PRIMARY_APERTURE_PATH,
        {"outer_diameter": _quantity(4.0), "hole_diameter": _quantity(hole)},
    )
    model_repository.set_record(
        TELESCOPE,
        SECONDARY_APERTURE_PATH,
        {"outer_diameter": _quantity(1.0), "hole_diameter": _quantity(0.2)},
    )
    model_repository.set_record(
        TELESCOPE, CAMERA_FOCAL_SURFACE_PATH, {"shape": _surface(offset=1.5)}
    )


def _set_camera_body(model_repository, shape=None, depth=0.5):
    body_shape = shape or {"type": "circle"}
    model_repository.set_record(
        TELESCOPE,
        CAMERA_BODY_PATH,
        {"shape": body_shape, "diameter": _quantity(2.0), "depth": _quantity(depth)},
    )


def _names(elements):
    return [element.name for element in elements]


def test_element_is_cylinder_needs_diameter_and_two_points():
    axis = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert Element("a", "g", axis, diameter=0.1).is_cylinder
    assert not Element("a", "g", axis).is_cylinder
    assert not Element("a", "g", np.zeros((3, 3)), diameter=0.1).is_cylinder


def test_in_metres_converts_scalars_and_lists():
    assert telescope_geometry._in_metres(100.0, "cm") == pytest.approx(1.0)
    values = telescope_geometry._in_metres([100.0, 2.0], ["cm", "m"])
    assert values == pytest.approx([1.0, 2.0])


@pytest.mark.parametrize(
    ("shape", "corners"),
    [("circle", 48), ("square", 4), ("hexagon_flat_x", 6), ("hexagon_flat_y", 6)],
)
def test_aperture_corners_count(shape, corners):
    points = telescope_geometry._aperture_corners(shape, 0.5)
    assert points.shape == (corners, 2)


def test_aperture_corners_hexagon_flats_at_half_width():
    flat_x = telescope_geometry._aperture_corners("hexagon_flat_x", 0.5)
    flat_y = telescope_geometry._aperture_corners("hexagon_flat_y", 0.5)
    assert np.max(flat_x[:, 0]) == pytest.approx(0.5)
    assert np.max(flat_y[:, 1]) == pytest.approx(0.5)


def test_aperture_corners_rejects_unknown_shape():
    with pytest.raises(ValueError, match="unsupported aperture shape triangle"):
        telescope_geometry._aperture_corners("triangle", 0.5)


def test_plane_corners_lie_in_plane_at_centre():
    points = telescope_geometry._plane_corners([1.0, 2.0, 3.0], [0, 0, 2], [1, 0, 0], "square", 0.5)
    assert points[:, 2] == pytest.approx(3.0)
    assert np.mean(points, axis=0) == pytest.approx([1.0, 2.0, 3.0])


def test_nominal_placement_parabolic_listed_height_and_spherical():
    options = (0.0, 0.0, 0.0)
    z, inclination = telescope_geometry._nominal_placement(3.0, 4.0, 0.0, 10.0, 10.0, True, options)
    assert z == pytest.approx(10.0 - math.sqrt((math.hypot(10.0 - 25 / 40, 5.0)) ** 2 - 25.0))
    assert inclination > 0.0
    z_listed, _ = telescope_geometry._nominal_placement(3.0, 4.0, 0.2, 10.0, 10.0, False, options)
    assert z_listed == pytest.approx(0.2)


def test_nominal_placement_rejects_mirror_outside_dish():
    with pytest.raises(ValueError, match="a mirror lies outside the dish sphere"):
        telescope_geometry._nominal_placement(6.0, 0.0, 0.0, 5.0, 5.0, False, (0.0, 0.0, 0.0))


def test_overall_offset_from_dish_primary_or_default(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    telescope = _telescope(model_version, run_context, model_repository)
    assert telescope_geometry.overall_offset(telescope) == pytest.approx(0.1)


def test_overall_offset_of_dual_mirror_and_length_default(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    telescope = _telescope(model_version, run_context, model_repository)
    assert telescope_geometry.overall_offset(telescope) == pytest.approx(0.0)

    model_repository.set_record(TELESCOPE, MOUNT_OFFSET_PATH, _quantity(0.3))
    telescope = _telescope(model_version, run_context, model_repository)
    assert telescope_geometry.overall_offset(telescope) == pytest.approx(0.3)
    assert telescope_geometry.length(
        telescope, "telescope.not.there", default=7.0
    ) == pytest.approx(7.0)


def test_secondary_coefficients_flip_vertex_below_primary():
    flipped, _ = telescope_geometry._secondary_coefficients(
        _surface(linear=0.5, offset=1.0), _surface(linear=0.5, offset=0.5)
    )
    kept, _ = telescope_geometry._secondary_coefficients(
        _surface(linear=0.5, offset=0.0), _surface(linear=0.5, offset=0.5)
    )
    assert flipped[0] == pytest.approx(-0.5)
    assert kept[0] == pytest.approx(0.5)
    assert flipped[1] == pytest.approx(-0.5)


@pytest.mark.parametrize("shape", ["parabolic", "spherical"])
def test_single_mirror_geometry_has_facet_per_row(
    model_version, run_context, model_repository, make_ecsv, shape
):
    _set_single_mirror(model_repository, make_ecsv, shape=shape)
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )

    assert geometry.name == TELESCOPE
    assert _names(geometry.mirrors) == [f"mirror-{i:03d}" for i in range(4)]
    assert geometry.camera == []
    assert geometry.structure == []


def test_single_mirror_camera_housing_extends_away_from_mirrors(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    _set_camera_body(model_repository)
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )

    (housing,) = geometry.camera
    # Front plate at the focal length minus the offset, back plate one depth further.
    assert sorted(set(np.round(housing.points[:, 2], 6))) == pytest.approx([4.9, 5.4])


def test_camera_housing_hexagon_rotation_and_missing_diameter(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    _set_camera_body(
        model_repository, {"type": "hexagon", "rotation": {"value": 30.0, "unit": "deg"}}, 0.0
    )
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    assert len(geometry.camera[0].points) == 6

    model_repository.set_record(
        TELESCOPE,
        CAMERA_BODY_PATH,
        {"shape": {"type": "circle"}, "diameter": _quantity(0.0), "depth": _quantity(0.0)},
    )
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    assert geometry.camera == []


def test_dual_mirror_geometry_apertures_profiles_and_holes(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    _set_camera_body(model_repository)
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )

    assert _names(geometry.mirrors) == [
        "primary",
        "primary-profile",
        "primary-hole",
        "secondary",
        "secondary-profile",
        "secondary-hole",
    ]
    profile = geometry.mirrors[1]
    assert profile.kind == "wire"
    assert profile.side_only
    rim = geometry.mirrors[0].points
    # Primary sag 0.5 * (2 m / 1 m)^2 = 2 m at the 2 m rim.
    assert rim[:, 2] == pytest.approx(2.0)
    # The camera body extends towards the mirrors for a dual-mirror telescope.
    assert np.min(geometry.camera[0].points[:, 2]) == pytest.approx(1.0)


def test_dual_mirror_without_hole_has_no_hole_element(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository, hole=0.0)
    model_repository.set_record(
        TELESCOPE,
        SECONDARY_APERTURE_PATH,
        {"outer_diameter": _quantity(1.0), "hole_diameter": _quantity(0.0)},
    )
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    assert _names(geometry.mirrors) == [
        "primary",
        "primary-profile",
        "secondary",
        "secondary-profile",
    ]


def _baffle(enabled=True, start=1.0, end=2.0, start_radius=0.4, end_radius=0.0):
    return {
        "enabled": enabled,
        "start": _quantity(start),
        "end": _quantity(end),
        "start_radius": _quantity(start_radius),
        "wall_thickness": _quantity(0.01),
        "end_radius": _quantity(end_radius),
    }


def test_secondary_baffle_rings_and_panels(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository)
    model_repository.set_record(TELESCOPE, SECONDARY_BAFFLE_PATH, _baffle())
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )

    wire, *panels = geometry.structure
    assert wire.kind == "wire"
    assert wire.top_only
    assert len(panels) == 2
    assert all(panel.side_only for panel in panels)


def test_secondary_baffle_reversed_ends_are_ordered(model_version, run_context, model_repository):
    _set_dual_mirror(model_repository)
    model_repository.set_record(
        TELESCOPE, SECONDARY_BAFFLE_PATH, _baffle(start=2.0, end=1.0, end_radius=0.3)
    )
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    panel = geometry.structure[1]
    assert panel.points[0, 2] == pytest.approx(1.0)
    assert abs(panel.points[0, 0]) == pytest.approx(0.3)


def test_secondary_baffle_disabled_or_degenerate_is_skipped(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    model_repository.set_record(TELESCOPE, SECONDARY_BAFFLE_PATH, _baffle(enabled=False))
    assert (
        telescope_geometry.telescope_geometry(
            _telescope(model_version, run_context, model_repository)
        ).structure
        == []
    )
    model_repository.set_record(TELESCOPE, SECONDARY_BAFFLE_PATH, _baffle(start_radius=0.0))
    assert (
        telescope_geometry.telescope_geometry(
            _telescope(model_version, run_context, model_repository)
        ).structure
        == []
    )


def _shadow(diameter, offset):
    return {"diameter": _quantity(diameter), "offset": _quantity(offset)}


def test_secondary_shadow_positive_offset_uses_overall_offset(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    model_repository.set_record(TELESCOPE, SECONDARY_SHADOW_PATH, _shadow(0.8, 1.2))
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    (shadow,) = geometry.structure
    assert shadow.points[:, 2] == pytest.approx(1.2)
    assert np.max(shadow.points[:, 0]) == pytest.approx(0.4)


def test_secondary_shadow_negative_diameter_uses_secondary_rim_sag(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    model_repository.set_record(TELESCOPE, SECONDARY_SHADOW_PATH, _shadow(-1.0, 0.0))
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    (shadow,) = geometry.structure
    assert np.max(shadow.points[:, 0]) == pytest.approx(0.5)
    # The secondary polynomial terms change sign: concave, so the plate sits at the rim sag.
    assert shadow.points[:, 2] == pytest.approx(-0.125)


def test_secondary_shadow_convex_secondary_uses_vertex(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    model_repository.set_record(TELESCOPE, SECONDARY_SURFACE_PATH, _surface(linear=-0.5))
    model_repository.set_record(TELESCOPE, SECONDARY_SHADOW_PATH, _shadow(1.0, 0.0))
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    (shadow,) = geometry.structure
    # The sign change makes the secondary convex: the plate sits at its vertex.
    assert shadow.points[:, 2] == pytest.approx(0.0, abs=1e-9)


def test_secondary_shadow_non_positive_diameter_is_skipped(
    model_version, run_context, model_repository
):
    _set_dual_mirror(model_repository)
    model_repository.set_record(TELESCOPE, SECONDARY_SHADOW_PATH, _shadow(0.0, 1.0))
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    assert geometry.structure == []


def _structure_table(frame=STRUCTURE_FRAME, with_optional=True):
    columns = {
        "id": (None, ["strut-1", "tube-1"]),
        "x1": ("m", [0.0, 0.0]),
        "y1": ("m", [0.0, 0.0]),
        "z1": ("m", [1.0, 1.0]),
        "x2": ("m", [1.0, float("nan")]),
        "y2": ("m", [0.0, float("nan")]),
        "z2": ("m", [1.0, float("nan")]),
    }
    if with_optional:
        columns["group"] = (None, ["dish", "mast"])
        columns["diameter"] = ("m", [0.1, float("nan")])
    table = QTable()
    for name, (unit, values) in columns.items():
        table[name] = u.Quantity(values, unit) if unit else list(values)
    table.meta["coordinate_frame"] = frame
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue()


def test_structure_elements_from_table(model_version, run_context, model_repository, make_ecsv):
    _set_single_mirror(model_repository, make_ecsv)
    model_repository.set_record(
        TELESCOPE,
        STRUCTURE_PATH,
        {"table": "structure.ecsv"},
        assets={"structure.ecsv": _structure_table()},
    )
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )

    strut, tube = geometry.structure
    assert (strut.name, strut.group, strut.diameter) == ("strut-1", "dish", pytest.approx(0.1))
    assert strut.is_cylinder
    assert tube.diameter == pytest.approx(0.0)
    assert len(tube.points) == 1
    # Heights are relative to the overall offset of 0.1 m.
    assert strut.points[0, 2] == pytest.approx(0.9)


def test_structure_elements_default_group_without_optional_columns(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    model_repository.set_record(
        TELESCOPE,
        STRUCTURE_PATH,
        {"table": "structure.ecsv"},
        assets={"structure.ecsv": _structure_table(with_optional=False)},
    )
    geometry = telescope_geometry.telescope_geometry(
        _telescope(model_version, run_context, model_repository)
    )
    assert {element.group for element in geometry.structure} == {"structure"}
    assert all(element.diameter == pytest.approx(0.0) for element in geometry.structure)


def test_structure_elements_reject_other_frame(
    model_version, run_context, model_repository, make_ecsv
):
    _set_single_mirror(model_repository, make_ecsv)
    model_repository.set_record(
        TELESCOPE,
        STRUCTURE_PATH,
        {"table": "structure.ecsv"},
        assets={"structure.ecsv": _structure_table(frame="other_frame")},
    )
    telescope = _telescope(model_version, run_context, model_repository)
    with pytest.raises(ValueError, match="coordinate_frame other_frame, not primary_mirror_frame"):
        telescope_geometry.telescope_geometry(telescope)
