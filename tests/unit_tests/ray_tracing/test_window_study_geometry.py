"""Tests for camera-window study field geometry."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.patches import Rectangle, RegularPolygon

from simtools.ray_tracing.window_study_geometry import _pixel_vertices, camera_edge_angle


def _camera(x, y, *, enabled=None, diameter=2.0, focal_length=10.0, shape=2, orientation=0.0):
    return SimpleNamespace(
        pixels={
            "x": x,
            "y": y,
            "pix_on": enabled or [True] * len(x),
            "orientation": orientation,
        },
        focal_length=focal_length,
        get_pixel_diameter=lambda: diameter,
        get_pixel_shape=lambda: shape,
    )


def test_camera_edge_angle_uses_actual_radial_pixel_intersection():
    camera = _camera([0.0, 3.0], [0.0, 1.5])
    expected_radius = 1.0
    assert camera_edge_angle(camera, 0.0) == pytest.approx(
        math.degrees(math.atan2(expected_radius, 10.0))
    )


def test_camera_edge_angle_respects_direction_and_enabled_pixels():
    camera = _camera([0.0, 0.0], [4.0, 100.0], enabled=[True, False])
    assert camera_edge_angle(camera, 90.0) == pytest.approx(math.degrees(math.atan2(5.0, 10.0)))


@pytest.mark.parametrize(
    ("camera", "azimuth", "message"),
    [
        (_camera([], []), 0.0, "non-empty"),
        (_camera([1.0], [1.0], enabled=[False]), 0.0, "no enabled"),
        (_camera([1.0], [1.0], diameter=0), 0.0, "diameter"),
        (_camera([1.0], [1.0], focal_length=0), 0.0, "focal length"),
        (_camera([1.0], [1.0]), math.inf, "azimuth"),
    ],
)
def test_camera_edge_angle_rejects_invalid_geometry(camera, azimuth, message):
    with pytest.raises(ValueError, match=message):
        camera_edge_angle(camera, azimuth)


def test_camera_edge_angle_rejects_ray_missing_pixels():
    camera = _camera([10.0], [3.0], diameter=2.0)
    with pytest.raises(ValueError, match="does not intersect"):
        camera_edge_angle(camera, 0.0)


@pytest.mark.parametrize("shape", [1, 2, 3])
def test_camera_edge_angle_supports_pixel_shapes(shape):
    camera = _camera([0.0], [0.0], shape=shape)
    assert camera_edge_angle(camera, 0.0) > 0.0


@pytest.mark.parametrize("orientation", [-70.0, 0.0, 37.5])
def test_hex_pixel_vertices_match_plot_geometry(orientation):
    diameter = 2.0
    radius = diameter / np.sqrt(3.0)
    patch = RegularPolygon((0.0, 0.0), 6, radius=radius, orientation=np.deg2rad(orientation))
    plotted_vertices = patch.get_verts()[:-1]
    ray_vertices = _pixel_vertices(1, diameter, orientation)

    # Compare as an unordered set because the plotting path starts at a different vertex.
    assert np.allclose(np.sort(plotted_vertices, axis=0), np.sort(ray_vertices, axis=0), atol=1e-12)


def test_hex_rotation_changes_radial_edge_like_plot():
    diameter = 2.0
    camera = _camera([0.0], [0.0], shape=1, orientation=30.0)
    edge = camera_edge_angle(camera, 0.0)
    plotted_pixel = RegularPolygon(
        (0.0, 0.0), 6, radius=diameter / np.sqrt(3.0), orientation=np.deg2rad(30.0)
    )
    # The plotted hexagon's rightmost vertex lies on +x at this orientation.
    assert plotted_pixel.get_verts()[:-1, 0].max() == pytest.approx(diameter / np.sqrt(3.0))
    assert edge == pytest.approx(math.degrees(math.atan2(diameter / np.sqrt(3.0), 10.0)))


def test_square_pixel_plot_convention_is_axis_aligned():
    diameter = 2.0
    plotted_pixel = Rectangle((-diameter / 2, -diameter / 2), diameter, diameter)
    vertices = _pixel_vertices(2, diameter, 43.0)
    assert np.allclose(np.sort(plotted_pixel.get_verts()[:-1], axis=0), np.sort(vertices, axis=0))


def test_panel_ray_angle_range():
    import astropy.units as u
    import numpy as np
    from astropy.table import Table

    from simtools.ray_tracing.window_study_geometry import panel_ray_angle_range

    table = Table(
        {
            "mirror_x": [100.0, 400.0] * u.cm,
            "mirror_y": [0.0, 300.0] * u.cm,
            "mirror_diameter": [150.0, 150.0] * u.cm,
        }
    )
    low, high = panel_ray_angle_range(table, 10.0)
    half = 1.5 / np.sqrt(3.0)
    assert low == pytest.approx(np.degrees(np.arctan((1.0 - half) / 10.0)))
    assert high == pytest.approx(np.degrees(np.arctan((5.0 + half) / 10.0)))
    # A paraboloid brings the outer panels closer to the focal plane: larger angle.
    assert panel_ray_angle_range(table, 10.0, parabolic=True)[1] > high
    with pytest.raises(ValueError, match="focal length"):
        panel_ray_angle_range(table, 0.0)
