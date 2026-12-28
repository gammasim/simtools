"""Tests for off-axis point sources in production job grids."""

import astropy.units as u
import pytest

from simtools.production_configuration import source_offset


def _point(offset, position_angle, zenith=20):
    return {
        "zenith_angle": zenith * u.deg,
        "offset": offset * u.deg,
        "position_angle": position_angle * u.deg,
    }


def test_merge_zero_offset_points_keeps_one_position_angle_at_zero_offset():
    points = [
        _point(0, 0),
        _point(0, 90),
        _point(0, 180, zenith=40),
        _point(2, 0),
        _point(2, 90),
    ]

    merged = source_offset.merge_zero_offset_points(iter(points))

    assert [
        (p["zenith_angle"].value, p["offset"].value, p["position_angle"].value) for p in merged
    ] == [(20, 0, 0), (40, 0, 0), (20, 2, 0), (20, 2, 90)]


def test_merge_zero_offset_points_keeps_points_without_position_angle():
    points = [{"offset": 0 * u.deg}, {"offset": 0 * u.deg}, {"zenith_angle": 20 * u.deg}]

    assert source_offset.merge_zero_offset_points(points) == points


@pytest.mark.parametrize("offset", [0 * u.deg, 1.5 * u.deg, 3600 * u.arcsec])
def test_validate_source_offset_accepts_non_negative(offset):
    source_offset.validate_source_offset(offset)


def test_validate_source_offset_rejects_negative():
    with pytest.raises(ValueError, match="must not be negative"):
        source_offset.validate_source_offset(-0.5 * u.deg)


def test_validate_source_offset_rejects_off_axis_diffuse_runs():
    source_offset.validate_source_offset(0 * u.deg, 5 * u.deg)
    source_offset.validate_source_offset(2 * u.deg, 0 * u.deg)
    with pytest.raises(ValueError, match="requires a point-source run"):
        source_offset.validate_source_offset(2 * u.deg, 5 * u.deg)


def test_source_offset_fields():
    assert source_offset.source_offset_fields({"zenith_angle": 20 * u.deg}, 5 * u.deg) == {}
    assert source_offset.source_offset_fields(_point(2, 90), 0 * u.deg) == {
        "source_offset": 2 * u.deg,
        "source_position_angle": 90 * u.deg,
    }
    assert source_offset.source_offset_fields({"offset": 1 * u.deg}, 0 * u.deg) == {
        "source_offset": 1 * u.deg,
        "source_position_angle": 0 * u.deg,
    }
    # zero offset is on-axis and allowed for diffuse runs
    assert source_offset.source_offset_fields(_point(0, 0), 5 * u.deg)["source_offset"] == (
        0 * u.deg
    )


def test_source_offset_fields_rejects_diffuse_off_axis_runs():
    with pytest.raises(ValueError, match="requires a point-source run"):
        source_offset.source_offset_fields(_point(2, 0), 5 * u.deg)


def test_source_offset_fields_rejects_negative_offset():
    with pytest.raises(ValueError, match="must not be negative"):
        source_offset.source_offset_fields(_point(-2, 0), 0 * u.deg)


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        ({}, ()),
        ({"source_offset": 0 * u.deg}, ()),
        ({"source_offset": 1 * u.deg}, ("source_offset", "source_position_angle")),
    ],
)
def test_offset_identity_keys(identity, expected):
    assert source_offset.offset_identity_keys(identity) == expected
