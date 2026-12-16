"""Tests for focal-plane and flasher geometry (in-memory models, no model files)."""

import math

import pytest

from simtools.model.flasher_geometry import (
    _vertical_focus_offset_m,
    flasher_distance_m,
    flasher_z_m,
    focal_plane_height_m,
)
from simtools.model.mirrors import DUAL_MIRROR_SELECTION, OPTICS_DESIGN_PATH
from simtools.model.model_parameter import InvalidModelParameterError, ModelParameter
from simtools.model.telescope_geometry import (
    CAMERA_FOCAL_SURFACE_PATH,
    FOCAL_LENGTH_PATH,
    FOCUS_OFFSET_PATH,
)

FLASHER_POSITION = "light_source.position"


class _Model:
    """Model with inline records; ``quantity`` is the one of ``ModelParameter``."""

    quantity = ModelParameter.quantity

    def __init__(self, **records):
        self.records = records

    def has(self, path):
        return path in self.records

    def value(self, path):
        return self.records[path]


def _q(value, unit):
    return {"value": value, "unit": unit}


def _focus_offset(axial=0.0, cosine=0.0, sine=0.0, reference=0.0):
    return {
        "axial_offset": _q(axial, "m"),
        "cosine_scale": _q(cosine, "m"),
        "sine_scale": _q(sine, "m"),
        "reference_zenith_angle": _q(reference, "deg"),
    }


def _single_mirror(focal_length=28.0, **focus_offset):
    records = {
        OPTICS_DESIGN_PATH: {"selected": "single_mirror"},
        FOCAL_LENGTH_PATH: _q(focal_length, "m"),
        FOCUS_OFFSET_PATH: _focus_offset(**focus_offset),
    }
    return _Model(**records)


def _dual_mirror(p0=2.5, reference_radius_m=0.01):
    coefficients = {f"p{index}": _q(0.0, None) for index in range(20)}
    coefficients["p0"] = _q(p0 / reference_radius_m, None)
    return _Model(
        **{
            OPTICS_DESIGN_PATH: {"selected": DUAL_MIRROR_SELECTION},
            CAMERA_FOCAL_SURFACE_PATH: {
                "shape": {
                    "coefficients": coefficients,
                    "reference_radius": _q(reference_radius_m, "m"),
                },
            },
            FOCUS_OFFSET_PATH: _focus_offset(),
        }
    )


def _flasher(z=None):
    position = {"x": _q(0.0, "m")} if z is None else {"z": _q(z, "m")}
    return _Model(**{FLASHER_POSITION: position})


def test_focal_plane_height_single_mirror_includes_axial_focus_offset():
    assert focal_plane_height_m(_single_mirror(28.0, axial=0.0655)) == pytest.approx(28.0655)


def test_focal_plane_height_single_mirror_without_focus_offset():
    model = _single_mirror(16.0)
    assert focal_plane_height_m(model) == pytest.approx(16.0)


def test_focal_plane_height_focus_offset_zenith_terms():
    model = _single_mirror(16.0, axial=0.1, cosine=0.2, sine=0.1, reference=30.0)
    angle = math.radians(30.0)
    expected = 16.0 + 0.1 + 0.2 * (1.0 - math.cos(angle)) - 0.1 * math.sin(angle)
    assert focal_plane_height_m(model) == pytest.approx(expected)


def test_focal_plane_height_dual_mirror_uses_vertex():
    assert focal_plane_height_m(_dual_mirror(p0=2.5888)) == pytest.approx(2.5888)


def test_flasher_z():
    assert flasher_z_m(_flasher(z=3.0)) == pytest.approx(3.0)


def test_flasher_z_requires_z_coordinate():
    with pytest.raises(ValueError, match=r"Flasher position must contain a z coordinate"):
        flasher_z_m(_flasher())


def test_flasher_z_requires_position_record():
    model = _Model(**{FLASHER_POSITION: {}})
    with pytest.raises((ValueError, InvalidModelParameterError), match="z coordinate"):
        flasher_z_m(model)


def test_flasher_distance_is_signed_for_single_mirror():
    assert flasher_distance_m(_flasher(z=3.0), _single_mirror(2.0)) == pytest.approx(-1.0)


def test_flasher_distance_is_absolute_for_dual_mirror():
    assert flasher_distance_m(_flasher(z=3.0), _dual_mirror(p0=2.0)) == pytest.approx(1.0)


def test_vertical_focus_offset_is_zero_without_focus_offset():
    assert _vertical_focus_offset_m(_Model()) == pytest.approx(0.0)
