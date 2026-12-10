#!/usr/bin/python3

import logging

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


def _configuration(funnel_shape, layout):
    """Camera configuration with the pixel-type and layout nodes of the model."""
    return {
        "rotate": 0.0,
        "pixel_types": [
            {
                "funnel_shape": funnel_shape,
                "funnel_diameter": {"value": 0.005, "unit": "m"},
            }
        ],
        "pixels": layout,
    }


LAYOUT = [
    {"pixel_id": 0, "x_cm": 0.0, "y_cm": 0.0, "enabled": 1},
    {"pixel_id": 1, "x_cm": 1.0, "y_cm": 0.0, "enabled": 0},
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
    funnel = {"type": "hexagon", "rotation": {"value": 30.0, "unit": "deg"}}
    camera = Camera.from_configuration("test_camera", _configuration(funnel, LAYOUT), 10.0)
    assert camera.get_pixel_shape() == 1


def test_from_configuration_rejects_empty_layout():
    with pytest.raises(ValueError, match=r"Camera configuration contains no pixel layout"):
        Camera.from_configuration("test_camera", _configuration({"type": "square"}, []), 10.0)
