"""Tests of the pixel and focal-surface geometry of the obdeect camera configuration."""

from types import SimpleNamespace

import numpy as np
import pytest

from simtools.camera.backends.obdeect import model_geometry as obdeect_model_geometry
from tests.unit_tests.builders.obdeect_camera import (
    camera_parameters,
    camera_pixel_types,
    camera_tables,
    export_camera_model,
    scalar_entry,
)


def test_camera_rotation_applied_to_positions_and_shape():
    model = export_camera_model()
    # Pixel id 0 (row 1) sits at (5, 0) cm in the file frame; centres use R(+camera_rotate).
    rotation = np.deg2rad(30.0)
    assert model["pixels"]["id"][1] == 0
    assert model["pixels"]["x"][1] == pytest.approx(0.05 * np.cos(rotation), abs=1e-12)
    assert model["pixels"]["y"][1] == pytest.approx(0.05 * np.sin(rotation), abs=1e-12)
    # Hexagon of funnel_shape 3 has a 0 deg base (vertices on x); camera rotation adds to it.
    assert model["pixel_rotation"] == pytest.approx(np.deg2rad(30.0))


def test_pixel_centre_rotated_counter_clockwise_by_camera_rotate():
    tables = camera_tables()
    layout = tables["camera_pixel_layout.ecsv"]
    layout["x_cm"][1] = 1.0
    layout["y_cm"][1] = 0.0
    parameters = camera_parameters()
    parameters["camera_rotate"] = scalar_entry(10.0, unit="deg")
    model = export_camera_model(parameters=parameters, tables=tables)
    assert model["pixels"]["x"][1] == pytest.approx(np.cos(np.deg2rad(10.0)) * 0.01, abs=1e-12)
    assert model["pixels"]["y"][1] == pytest.approx(np.sin(np.deg2rad(10.0)) * 0.01, abs=1e-12)


def test_pixel_normals_from_layout_tilt():
    tables = camera_tables()
    layout = tables["camera_pixel_layout.ecsv"]
    layout["normal_x"][1] = 0.6
    layout["normal_y"][1] = 0.0
    model = export_camera_model(tables=tables)
    assert model["pixels"]["nz"][1] == pytest.approx(0.8)
    assert model["pixels"]["nx"][1] ** 2 + model["pixels"]["ny"][1] ** 2 == pytest.approx(0.36)


def test_normal_longer_than_unit_raises():
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["normal_x"][1] = 1.2
    with pytest.raises(ValueError, match="exceed unit length"):
        export_camera_model(tables=tables)


@pytest.mark.parametrize(
    ("funnel_shape", "expected_shape", "base_deg"),
    [(1, "hexagon", 30.0), (2, "square", 0.0), (3, "hexagon", 0.0)],
)
def test_pixel_shape_mapping(funnel_shape, expected_shape, base_deg):
    parameters = camera_parameters()
    parameters["camera_pixel_types"]["value"] = camera_pixel_types(funnel_shape=funnel_shape)
    model = export_camera_model(parameters=parameters)
    assert model["pixel_shape"] == expected_shape
    assert model["pixel_rotation"] == pytest.approx(np.deg2rad(base_deg + 30.0))


def test_unsupported_pixel_shape_code_raises():
    parameters = camera_parameters()
    parameters["camera_pixel_types"]["value"] = camera_pixel_types(funnel_shape=0)
    with pytest.raises(ValueError, match="Unsupported pixel shape code 0"):
        export_camera_model(parameters=parameters)


def test_pixel_types_with_different_sizes_raise():
    parameters = camera_parameters()
    types = camera_pixel_types()
    types.append(dict(types[0], type_id=2, funnel_diameter_cm=4.0))
    parameters["camera_pixel_types"]["value"] = types
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["type_id"][1] = 2
    with pytest.raises(ValueError, match="must share one shape and size"):
        export_camera_model(parameters=parameters, tables=tables)


def _surface_source(**values):
    """Return a parameter reader with the given raw values (as backends.obdeect.model reads them)."""
    return SimpleNamespace(parameters=values, value=lambda name: values[name])


def test_module_tilt_matches_sim_telarray_module_normal():
    # Two modules of two pixels on the surface h(r) = 100 - 0.01 r^2 (cm); module centres (10, 0)
    # and (0, 20). The module normal is (-s x/r, -s y/r) with slope s = h'(r) (sim_imaging.c).
    coefficients = np.array([100.0, -0.01])
    x = np.array([9.0, 11.0, 0.0, 0.0])
    y = np.array([0.0, 0.0, 19.0, 21.0])
    modules = np.array([0, 0, 1, 1])

    source = _surface_source(
        focal_surface_parameters=coefficients.tolist(),
        focal_surface_ref_radius=1.0,
        pixels_parallel=2,
    )
    nx, ny, z = obdeect_model_geometry.module_tilt(source, x, y, modules)
    # module 0: centre (10, 0), slope -0.2, normal (0.2, 0)
    assert nx[:2] == pytest.approx([0.2, 0.2])
    assert ny[:2] == pytest.approx([0.0, 0.0])
    # module 1: centre (0, 20), slope -0.4: normal (0, 0.4)
    assert nx[2:] == pytest.approx([0.0, 0.0])
    assert ny[2:] == pytest.approx([0.4, 0.4])
    # heights relative to the surface centre h(0) = 100 cm, module means, in m
    assert z[0] == pytest.approx(z[1])
    assert z[0] == pytest.approx(-0.0101)  # mean(99.19, 98.79) - 100 = -1.01 cm
    assert z[2] == pytest.approx(z[3])
    assert z[2] == pytest.approx(-0.0401)  # mean(96.39, 95.59) - 100 = -4.01 cm


@pytest.mark.parametrize(
    ("funnel_shape", "expected_shape", "base_deg"),
    [(1, "hexagon", 30.0), (2, "square", 0.0), (3, "hexagon", 0.0)],
)
def test_pixel_shape_returns_shape_size_and_base_rotation(funnel_shape, expected_shape, base_deg):
    pixel_types = {1: {"funnel_shape": funnel_shape, "funnel_diameter_cm": 4.0}}
    shape, size_m, rotation_deg = obdeect_model_geometry.pixel_shape([1, 1, 1], pixel_types)
    assert shape == expected_shape
    assert size_m == pytest.approx(0.04)
    assert rotation_deg == pytest.approx(base_deg)


def test_pixel_shape_undefined_type_raises():
    with pytest.raises(ValueError, match="Pixel type 2 used by the layout is not defined"):
        obdeect_model_geometry.pixel_shape(
            [1, 2], {1: {"funnel_shape": 3, "funnel_diameter_cm": 4.0}}
        )


def test_pixel_shape_mixed_sizes_raise():
    pixel_types = {
        1: {"funnel_shape": 3, "funnel_diameter_cm": 4.0},
        2: {"funnel_shape": 3, "funnel_diameter_cm": 5.0},
    }
    with pytest.raises(ValueError, match="must share one shape and size"):
        obdeect_model_geometry.pixel_shape([1, 2], pixel_types)


def test_rotated_turns_positions_counter_clockwise():
    rotated_x, rotated_y = obdeect_model_geometry.rotated([1.0, 0.0], [0.0, 1.0], np.pi / 2)
    assert rotated_x == pytest.approx([0.0, -1.0], abs=1e-12)
    assert rotated_y == pytest.approx([1.0, 0.0], abs=1e-12)


def test_normal_z_points_towards_camera():
    assert obdeect_model_geometry.normal_z([0.0, 0.6], [0.0, 0.0]) == pytest.approx([1.0, 0.8])


def test_normal_z_rejects_components_longer_than_unit():
    with pytest.raises(ValueError, match="exceed unit length"):
        obdeect_model_geometry.normal_z([0.8], [0.7])


def test_focal_surface_coefficients_none_for_flat_or_single_coefficient():
    assert obdeect_model_geometry.focal_surface_coefficients(_surface_source()) is None
    single = _surface_source(focal_surface_parameters=[100.0], focal_surface_ref_radius=10.0)
    assert obdeect_model_geometry.focal_surface_coefficients(single) is None


def test_focal_surface_coefficients_scaled_by_reference_radius():
    # Coefficient i is divided by the reference radius to the power 2 i - 1 (sim_config.c).
    source = _surface_source(focal_surface_parameters=[100.0, -0.01], focal_surface_ref_radius=10.0)
    coefficients = obdeect_model_geometry.focal_surface_coefficients(source)
    assert coefficients == pytest.approx([1000.0, -0.001])


def test_poly_even_value_and_derivative():
    coefficients = np.array([2.0, 3.0, -1.0])  # 2 + 3 r^2 - r^4
    assert obdeect_model_geometry.poly_even(2.0, coefficients) == pytest.approx(-2.0)
    assert obdeect_model_geometry.poly_even(np.array([0.0, 2.0]), coefficients) == pytest.approx(
        [2.0, -2.0]
    )
    # derivative 6 r - 4 r^3 at r = 2
    assert obdeect_model_geometry.poly_even(2.0, coefficients, derivative=True) == pytest.approx(
        -20.0
    )


def test_module_tilt_applies_only_to_curved_module_tilted_surfaces():
    assert obdeect_model_geometry.module_tilt_applies(_surface_source()) is False
    curved = _surface_source(
        focal_surface_parameters=[100.0, -0.01],
        focal_surface_ref_radius=1.0,
        pixels_parallel=2,
    )
    assert obdeect_model_geometry.module_tilt_applies(curved) is True


def test_module_tilt_applies_rejects_other_pixel_orientations():
    source = _surface_source(
        focal_surface_parameters=[100.0, -0.01],
        focal_surface_ref_radius=1.0,
        pixels_parallel=1,
    )
    with pytest.raises(ValueError, match="only module-tilted pixels"):
        obdeect_model_geometry.module_tilt_applies(source)


def test_module_tilt_at_surface_centre_has_no_normal_tilt():
    source = _surface_source(focal_surface_parameters=[100.0, -0.01], focal_surface_ref_radius=1.0)
    nx, ny, z = obdeect_model_geometry.module_tilt(
        source, np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0, 0])
    )
    assert nx == pytest.approx([0.0, 0.0], abs=1e-12)
    assert ny == pytest.approx([0.0, 0.0], abs=1e-12)
    assert z == pytest.approx([0.0, 0.0], abs=1e-12)


class _MirrorSource:
    def __init__(self, value):
        self.parameters = {} if value is None else {"mirror_class": value}

    def scalar(self, name, unit):
        return self.parameters[name]


def test_mirror_class():
    assert obdeect_model_geometry.mirror_class(_MirrorSource(0)) == 1
    assert obdeect_model_geometry.mirror_class(_MirrorSource(1)) == 1
    assert obdeect_model_geometry.mirror_class(_MirrorSource(2)) == 2
    with pytest.raises(ValueError, match="mirror_class is required"):
        obdeect_model_geometry.mirror_class(_MirrorSource(None))
    with pytest.raises(ValueError, match="mirror_class must be 0 or 1"):
        obdeect_model_geometry.mirror_class(_MirrorSource(3))
