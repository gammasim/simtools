#!/usr/bin/python3

from unittest import mock

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table
from matplotlib.figure import Figure

from simtools.visualization import plot_pixels


def _camera(telescope_name="LSTN-01", pixel_shape=1):
    camera = mock.MagicMock()
    camera.telescope_name = telescope_name
    camera.pixels = {
        "x": [0.0, 1.0],
        "y": [0.0, 1.0],
        "pix_id": [0, 1],
        "pix_on": [True, True],
        "pixel_shape": pixel_shape,
        "pixel_diameter": 1.0,
        "rotate_angle": 0.0,
        "orientation": 0,
    }
    return camera


def _raw_pixels(pixel_shape=1):
    return {
        "x": np.array([1.0, 0.0]),
        "y": np.array([0.0, 1.0]),
        "rotate_angle": np.deg2rad(10.0),
        "pixel_shape": pixel_shape,
    }


def test_resolve_camera_components_reads_layout_and_enabled_pixels():
    records = {
        "telescope.camera.rotation": {"value": 90.0, "unit": "deg"},
        "telescope.camera.pixel.geometry": {"value": [{"type_id": 0}]},
    }
    tables = {
        "telescope.camera.pixel.layout": Table(
            {"pixel_id": [0, 1], "type_id": [0, 0], "x": [1.0, 3.0], "y": [2.0, 4.0]}
        ),
        "telescope.camera.pixel.enabled": Table({"pixel_id": [1], "enabled": [False]}),
        "telescope.camera.trigger.group.definition": Table({"group_id": [1]}),
        "telescope.camera.trigger.group.members": Table({"group_id": [1], "pixel_id": [0]}),
    }
    model = mock.Mock()
    model.value.side_effect = lambda path: records[path]
    model.table.side_effect = lambda path: tables[path]
    model.has.side_effect = lambda path: path in tables

    components = plot_pixels.resolve_camera_components(model)

    assert components["rotate"] == pytest.approx(90.0)
    assert components["enabled"] == {1: False}
    assert [row["x"] for row in components["pixels"]] == [1.0, 3.0]
    assert plot_pixels.raw_pixels_from_configuration(components)["x"].tolist() == [1.0, 3.0]


def test_raw_pixels_from_configuration():
    configuration = {
        "rotate": 90.0,
        "pixels": [
            {"pixel_id": 0, "x": 1.0, "y": 2.0},
            {"pixel_id": 1, "x": 3.0, "y": 4.0},
        ],
    }

    raw = plot_pixels.raw_pixels_from_configuration(configuration)

    assert raw["x"].tolist() == [1.0, 3.0]
    assert raw["y"].tolist() == [2.0, 4.0]
    assert raw["rotate_angle"] == pytest.approx(np.pi / 2)


def test_plot_pixel_layout_smoke():
    camera = _camera()
    fig = plot_pixels.plot_pixel_layout(camera, _raw_pixels(), pixels_id_to_print=1)

    assert isinstance(fig, Figure)
    assert "plot_rotate_angle" in camera.pixels


@pytest.mark.parametrize(
    (
        "telescope_name",
        "pixel_shape",
        "rotate_angle_arg",
        "expected_rot_deg",
        "expect_y_flip",
        "expected_orientation",
    ),
    [
        ("LSTN-01", 3, None, -100.0, True, -70),
        ("LSTN-01", 3, 10.893, -100.893, True, -70.893),
        ("SSTS-01", 1, 10.0, 80.0, False, 80),
    ],
)
def test_apply_telescope_specific_pixel_transform(
    telescope_name,
    pixel_shape,
    rotate_angle_arg,
    expected_rot_deg,
    expect_y_flip,
    expected_orientation,
):
    camera = _camera(telescope_name=telescope_name, pixel_shape=pixel_shape)
    raw_pixels = _raw_pixels(pixel_shape=pixel_shape)

    plot_pixels._apply_telescope_specific_pixel_transform(camera, raw_pixels, rotate_angle_arg)

    rot = (expected_rot_deg * u.deg).to(u.rad).value
    x_pos = np.array([1.0, 0.0])
    y_pos = np.array([0.0, 1.0])
    if expect_y_flip:
        y_pos = -y_pos

    expected_x = x_pos * np.cos(rot) - y_pos * np.sin(rot)
    expected_y = y_pos * np.cos(rot) + x_pos * np.sin(rot)

    assert np.allclose(camera.pixels["x"], expected_x)
    assert np.allclose(camera.pixels["y"], expected_y)
    assert np.isclose(camera.pixels["plot_rotate_angle"], rot)
    assert camera.pixels["orientation"] == pytest.approx(expected_orientation)


def test_display_pixel_positions_single_mirror_flips_and_rotates():
    # Single-mirror: y is flipped, then rotated by -90 deg, so (x, y) -> (-y, -x).
    x_disp, y_disp = plot_pixels.display_pixel_positions([1.0, 0.0], [0.0, 2.0], "MSTS-04")
    assert x_disp == pytest.approx([0.0, -2.0], abs=1e-12)
    assert y_disp == pytest.approx([-1.0, 0.0], abs=1e-12)


def test_display_pixel_positions_two_mirror_rotates_only():
    # Two-mirror: no flip, rotation by +90 deg, so (x, y) -> (-y, x).
    x_disp, y_disp = plot_pixels.display_pixel_positions([1.0, 0.0], [0.0, 2.0], "SCTS-01")
    assert x_disp == pytest.approx([0.0, -2.0], abs=1e-12)
    assert y_disp == pytest.approx([1.0, 0.0], abs=1e-12)


def test_display_pixel_positions_applies_extra_rotation():
    # An extra 90 deg camera rotation undoes the single-mirror -90 deg turn: (x, y) -> (x, -y).
    x_disp, y_disp = plot_pixels.display_pixel_positions(
        [1.0], [2.0], "MSTS-04", rotate_angle=-90 * u.deg
    )
    assert x_disp == pytest.approx([1.0], abs=1e-12)
    assert y_disp == pytest.approx([-2.0], abs=1e-12)
