#!/usr/bin/python3

import logging
from pathlib import Path

import numpy as np
import pytest

from simtools.model.camera import Camera

logger = logging.getLogger()


@pytest.fixture
def camera_config_file():
    return "dummy.dat"


@pytest.fixture
def simple_camera_dict():
    """Simple camera config dictionary for testing."""
    return {
        "pixel_size": np.array([0.5, 0.5, 0.5, 0.5]),
        "common_pixel_shape": 1,
        "pixel_x": np.array([0, 1, 0, 1]),
        "pixel_y": np.array([0, 0, 1, 1]),
    }


@pytest.fixture
def simple_pixels_dict():
    """Simple pixels dictionary for testing."""
    return {
        "pixel_diameter": 0.5,
        "pixel_shape": 1,
        "pixel_spacing": 0.6,
        "lightguide_efficiency_angle_file": "test_angle.dat",
        "lightguide_efficiency_wavelength_file": "test_wavelength.dat",
        "rotate_angle": 0,
        "x": [0.0, 1.0, 0.0, 1.0],
        "y": [0.0, 0.0, 1.0, 1.0],
        "pix_id": [0, 1, 2, 3],
        "pix_on": [1, 1, 1, 1],
    }


def test_focal_length():
    with pytest.raises(ValueError, match="The focal length must be larger than zero"):
        Camera(telescope_name="test_camera", camera_config_file="test_config", focal_length=-1)


def _configuration(light_guide_shape, layout, enabled=None):
    """Camera configuration with the pixel-type, layout and on/off nodes of the model."""
    return {
        "rotate": 0.0,
        "pixel_types": [
            {
                "light_guide_shape": light_guide_shape,
                "light_guide_diameter": {"value": 0.005, "unit": "m"},
            }
        ],
        "pixels": layout,
        "enabled": {1: False} if enabled is None else enabled,
    }


LAYOUT = [
    {"pixel_id": 0, "x": 0.0, "y": 0.0},
    {"pixel_id": 1, "x": 1.0, "y": 0.0},
]


def test_from_configuration_reads_resolved_components():
    camera = Camera.from_configuration(
        "test_camera",
        _configuration({"type": "square"}, LAYOUT),
        10.0,
    )

    assert camera.get_pixel_shape() == 2
    assert camera.get_pixel_diameter() == pytest.approx(0.5)
    assert camera.get_number_of_pixels() == 2
    assert camera.pixels["pix_on"] == [True, False]


def test_from_configuration_hexagon_rotation_sets_shape_code():
    light_guide = {"type": "hexagon", "rotation": {"value": 30.0, "unit": "deg"}}
    camera = Camera.from_configuration("test_camera", _configuration(light_guide, LAYOUT), 10.0)
    assert camera.get_pixel_shape() == 1


def test_from_configuration_rejects_empty_layout():
    with pytest.raises(ValueError, match=r"Camera configuration contains no pixel layout"):
        Camera.from_configuration("test_camera", _configuration({"type": "square"}, []), 10.0)


def _hexagon_dict(shape=1):
    """Central pixel and its six neighbours at a spacing of 1."""
    angles = np.deg2rad(np.arange(0, 360, 60))
    return {
        "pixel_size": np.full(7, 1.0),
        "common_pixel_shape": shape,
        "pixel_x": np.concatenate([[0.0], np.cos(angles)]),
        "pixel_y": np.concatenate([[0.0], np.sin(angles)]),
    }


def _square_grid_dict(size=3):
    x, y = np.meshgrid(np.arange(size, dtype=float), np.arange(size, dtype=float))
    return {
        "pixel_size": np.full(size * size, 1.0),
        "common_pixel_shape": 2,
        "pixel_x": x.ravel(),
        "pixel_y": y.ravel(),
    }


def test_from_configuration_rejects_non_positive_focal_length():
    with pytest.raises(ValueError, match="The focal length must be larger than zero"):
        Camera.from_configuration("test_camera", _configuration({"type": "square"}, LAYOUT), 0.0)


def test_from_configuration_converts_diameter_and_rotation():
    configuration = _configuration({"type": "hexagon"}, LAYOUT)
    configuration["rotate"] = 90.0
    configuration["pixel_types"][0]["light_guide_diameter"] = {"value": 50.0, "unit": "mm"}
    camera = Camera.from_configuration("test_camera", configuration, 10.0)

    assert camera.get_pixel_shape() == 3
    assert camera.get_pixel_diameter() == pytest.approx(5.0)
    assert camera.pixels["rotate_angle"] == pytest.approx(np.pi / 2)


def test_initial_state_and_pixel_dict_defaults():
    pixels = Camera.initialize_pixel_dict()
    assert pixels["pixel_diameter"] == 9999
    assert pixels["lightguide_efficiency_angle_file"] == "none"
    assert pixels["x"] == []


def test_read_pixel_list_from_dict_sets_pixels(simple_camera_dict):
    pixels = Camera.read_pixel_list_from_dict(simple_camera_dict)
    assert pixels["pixel_diameter"] == pytest.approx(0.5)
    assert pixels["pix_id"] == [0, 1, 2, 3]
    assert pixels["pix_on"] == [1, 1, 1, 1]


def test_read_pixel_list_without_diameter_fails(tmp_test_directory):
    camera_file = Path(tmp_test_directory) / "camera_no_pixtype.dat"
    camera_file.write_text("Rotate 0.0\n")
    with pytest.raises(ValueError, match="Could not read the pixel diameter"):
        Camera.read_pixel_list(camera_file)


def test_read_pixel_list_with_invalid_shape_fails(tmp_test_directory):
    camera_file = Path(tmp_test_directory) / "camera_bad_shape.dat"
    camera_file.write_text('PixType 0 0 1 1 7 0.5 5 "angle.dat"\n')
    with pytest.raises(ValueError, match="unrecognized"):
        Camera.read_pixel_list(camera_file)


def test_process_line_pixtype_with_and_without_wavelength_file():
    pixels = Camera.initialize_pixel_dict()
    Camera.process_line('PixType 0 0 1 1 3 0.5 5 "angle.dat"', pixels)
    assert pixels["lightguide_efficiency_angle_file"] == "angle.dat"
    assert pixels["lightguide_efficiency_wavelength_file"] == "none"
    Camera.process_line('PixType 0 0 1 1 3 0.5 5 "angle.dat" "wavelength.dat"', pixels)
    assert pixels["lightguide_efficiency_wavelength_file"] == "wavelength.dat"


def test_process_line_pixel_on_off_status_and_rotation():
    pixels = Camera.initialize_pixel_dict()
    Camera.process_line("Rotate 90.0", pixels)
    Camera.process_line("Pixel 3 1 2.0 4.0 0.5 0 0 0 0", pixels)
    Camera.process_line("Pixel 4 1 2.5 4.5", pixels)
    Camera.process_line("Unknown line", pixels)
    assert pixels["rotate_angle"] == pytest.approx(np.pi / 2)
    assert pixels["pix_id"] == [3, 4]
    assert pixels["pix_on"] == [False, True]
    assert pixels["x"] == pytest.approx([2.0, 2.5])


def test_rotation_adds_quarter_turn_for_observer_view():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_square_grid_dict(2))
    # The layout is rotated by 90 deg: pixel (1, 0) ends up at (0, 1).
    assert camera.pixels["x"][1].value == pytest.approx(0.0, abs=1e-9)
    assert camera.pixels["y"][1].value == pytest.approx(1.0)
    assert camera.pixels["orientation"] == 0


@pytest.mark.parametrize(("shape", "orientation"), [(1, -90.0), (3, -60.0)])
def test_rotation_orientation_of_hexagonal_pixels(shape, orientation):
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_hexagon_dict(shape))
    assert camera.pixels["orientation"] == pytest.approx(orientation)


def test_pixel_active_solid_angle_square():
    camera = Camera("TestTel", None, 2.0, camera_config_dict=_square_grid_dict(2))
    assert camera.get_pixel_active_solid_angle() == pytest.approx(1.0 / 4.0)


def test_camera_fill_factor_uses_pixel_spacing_of_layout():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_hexagon_dict())
    assert camera.get_camera_fill_factor() == pytest.approx(1.0)
    assert camera.pixels["pixel_spacing"] == pytest.approx(1.0)


def test_camera_fill_factor_keeps_given_spacing(simple_camera_dict):
    camera = Camera("TestTel", None, 5.6, camera_config_dict=simple_camera_dict)
    camera.pixels["pixel_spacing"] = 1.0
    assert camera.get_camera_fill_factor() == pytest.approx(0.25)


def test_neighbors_of_hexagonal_camera_are_cached():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_hexagon_dict())
    neighbors = camera.get_neighbor_pixels()
    assert set(neighbors[0]) == {1, 2, 3, 4, 5, 6}
    assert len(neighbors[1]) == 3
    assert camera.get_neighbor_pixels() is neighbors


def test_neighbors_accept_explicit_pixels():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_hexagon_dict())
    neighbors = camera.get_neighbor_pixels(pixels=camera.pixels)
    assert len(neighbors) == 7


def test_neighbors_of_square_camera_have_no_diagonals():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_square_grid_dict())
    neighbors = camera.get_neighbor_pixels()
    assert set(neighbors[4]) == {1, 3, 5, 7}
    assert len(neighbors[0]) == 2


def test_additional_neighbors_in_row_or_column_beyond_radius():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_square_grid_dict(2))
    x_pos = np.array([0.0, 1.5, 0.0])
    y_pos = np.array([0.0, 0.1, 1.5])
    neighbors = [[], [], []]
    camera._add_additional_neighbors(0, neighbors[0], x_pos, y_pos, 1.4, 0.2)
    # Pixel 1 differs by 0.1 in y (same row) and lies within 1.2 * radius; pixel 2 shares x.
    assert neighbors[0] == [1, 2]


def test_additional_neighbors_ignore_diagonals_and_known_neighbors():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_square_grid_dict(2))
    x_pos = np.array([0.0, 1.0, 1.4])
    y_pos = np.array([0.0, 1.0, 1.4])
    known = [2]
    camera._add_additional_neighbors(0, known, x_pos, y_pos, 1.4, 0.2)
    assert known == [2]


def test_edge_pixels_of_hexagonal_camera_are_outer_ring_and_cached():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_hexagon_dict())
    assert camera.get_edge_pixels() == [1, 2, 3, 4, 5, 6]
    camera._edge_pixel_indices = [0]
    assert camera.get_edge_pixels() == [0]


def test_edge_pixels_skip_switched_off_pixels():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_hexagon_dict())
    camera.pixels["pix_on"][1] = 0
    assert 1 not in camera.get_edge_pixels()


def test_edge_pixels_of_square_camera_exclude_centre():
    camera = Camera("TestTel", None, 5.6, camera_config_dict=_square_grid_dict())
    assert camera.get_edge_pixels() == [0, 1, 2, 3, 5, 6, 7, 8]


def test_calc_fov_uses_edge_pixels_and_focal_length():
    camera = Camera("TestTel", None, 1.0, camera_config_dict=_hexagon_dict())
    fov, average_edge_distance = camera.calc_fov()
    assert float(average_edge_distance) == pytest.approx(1.0)
    assert fov.to_value("deg") == pytest.approx(2 * np.rad2deg(np.arctan(1.0)))


def test_camera_reads_pixel_list_from_file(tmp_test_directory):
    camera_file = Path(tmp_test_directory) / "camera_test.dat"
    camera_file.write_text(
        'PixType 0 0 1 1 3 0.5 5 "angle.dat" "wavelength.dat"\n'
        "Rotate 30.0\n"
        "Pixel 0 1 0.0 0.0 0.5 0 0 0 1\n"
        "Pixel 1 1 1.0 0.0 0.5 0 0 0 0\n"
    )
    camera = Camera("TestTel", str(camera_file), 5.6)

    assert camera.get_number_of_pixels() == 2
    assert camera.get_pixel_diameter() == pytest.approx(0.5)
    assert camera.get_pixel_shape() == 3
    assert camera.pixels["pix_on"] == [True, False]
    assert camera.pixels["lightguide_efficiency_wavelength_file"] == "wavelength.dat"


def test_read_pixel_list_from_dict_rejects_non_unique_diameter(simple_camera_dict):
    simple_camera_dict["pixel_size"] = np.array([0.5, 0.6, 0.5, 0.5])
    with pytest.raises(ValueError, match="Pixel diameter is not unique"):
        Camera.read_pixel_list_from_dict(simple_camera_dict)


def test_pixel_active_solid_angle_hexagonal(simple_camera_dict):
    camera = Camera("TestTel", None, 5.6, camera_config_dict=simple_camera_dict)
    expected = (0.5**2 * np.sqrt(3) / 2) / (5.6**2)
    assert camera.get_pixel_active_solid_angle() == pytest.approx(expected)
