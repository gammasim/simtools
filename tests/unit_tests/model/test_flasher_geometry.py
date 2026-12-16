"""Tests for focal-plane and flasher geometry."""

import math

import astropy.units as u
import pytest

from simtools.model import flasher_geometry


class _Model:
    """Model parameter accessor for geometry tests."""

    def __init__(self, **parameters):
        self.parameters = parameters

    def get_parameter_value(self, name):
        value = self.parameters.get(name)
        return value.value if hasattr(value, "unit") else value

    def get_parameter_value_with_unit(self, name):
        return self.parameters.get(name)


def test_focal_plane_height_single_mirror_includes_vertical_focus_offset():
    telescope = _Model(
        mirror_class=1,
        focal_length=16 * u.m,
        focus_offset=[0.1 * u.m, 0 * u.deg, 0 * u.one, 0 * u.one],
    )
    assert flasher_geometry.focal_plane_height_m(telescope) == pytest.approx(16.1)


def test_focal_plane_height_dual_mirror_uses_vertex_and_zenith_focus_offset():
    telescope = _Model(
        mirror_class=2,
        focal_surface_parameters=[2.5, 0.1] * u.m,
        focus_offset=[0.1 * u.m, 30 * u.deg, 0.2 * u.one, 0.1 * u.one],
    )
    expected_offset = 0.1 + (
        0.2 * (1 - math.cos(math.radians(30))) - 0.1 * math.sin(math.radians(30))
    )
    assert flasher_geometry.focal_plane_height_m(telescope) == pytest.approx(2.5 + expected_offset)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        (
            {"mirror_class": 2, "focal_surface_parameters": [] * u.m},
            "Focal-surface parameters must contain a vertex height",
        ),
        (
            {"mirror_class": 1, "focal_length": 16 * u.m, "focus_offset": []},
            "Focus offset must contain a vertical offset",
        ),
    ],
)
def test_focal_plane_height_rejects_empty_geometry_parameters(parameters, message):
    with pytest.raises(ValueError, match=message):
        flasher_geometry.focal_plane_height_m(_Model(**parameters))


@pytest.mark.parametrize("position", [None, [0 * u.cm, 0 * u.cm]])
def test_flasher_z_requires_three_position_coordinates(position):
    with pytest.raises(ValueError, match="Flasher position must contain x, y, and z coordinates"):
        flasher_geometry.flasher_z_m(_Model(flasher_position=position))


def test_flasher_distance_is_signed_for_single_mirror_and_absolute_for_dual():
    flasher = _Model(flasher_position=[0 * u.cm, 0 * u.cm, 3 * u.m])
    single = _Model(mirror_class=1, focal_length=2 * u.m)
    dual = _Model(mirror_class=2, focal_surface_parameters=[2, 0] * u.m)
    assert flasher_geometry.flasher_distance_m(flasher, single) == pytest.approx(-1.0)
    assert flasher_geometry.flasher_distance_m(flasher, dual) == pytest.approx(1.0)
