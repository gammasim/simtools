import math

import astropy.units as u
import numpy as np
import pytest
from astropy.units import UnitsError

import simtools.utils.geometry as transf

_RADIAL_EXTENT = "radial_extent"
_AXIAL_EXTENT = "axial_extent"
_AXES_OFFSETS = "axes_offsets"
_ZENITH_RANGE = "zenith_range"
_MIRROR_OFFSET = "mirror_offset"


def test_telescope_pointing():
    assert transf.telescope_pointing(20.0, 1.0, 0.0) == (19.0, 0.0)
    assert transf.telescope_pointing(90.0, 2.0, 3.0, 10.0) == pytest.approx((88.0, 13.0))
    assert transf.telescope_pointing(0.0, 0.0, 1.0, 10.0) == (0.0, 10.0)


def test_rotate_telescope_position(caplog) -> None:
    x = np.array([-10, -10, 10, 10]).astype(float)
    y = np.array([-10.0, 10.0, -10.0, 10.0]).astype(float)
    angle_deg = 30 * u.deg
    x_rot_manual = np.array([-3.7, -13.7, 13.7, 3.7])
    y_rot_manual = np.array([-13.7, 3.7, -3.7, 13.7])

    def check_results(x_to_test, y_to_test, x_right, y_right, angle, theta=0 * u.deg):
        x_rot, y_rot = transf.rotate(x_to_test, y_to_test, angle, theta)
        x_rot, y_rot = np.around(x_rot, 1), np.around(y_rot, 1)
        if not isinstance(x_right, list | np.ndarray):
            x_right = [x_right]
        if not isinstance(y_right, list | np.ndarray):
            y_right = [y_right]
        for element, _ in enumerate(x_right):
            assert x_right[element] == x_rot[element]
            assert y_right[element] == y_rot[element]

    # Testing without units
    check_results(x, y, x_rot_manual, y_rot_manual, angle_deg)

    # Testing with scalars
    check_results(-10.0, -10.0, -3.7, -13.7, 30 * u.deg)

    x_new_array, y_new_array = x * u.m, y * u.m
    x_rot_new_array, y_rot_new_array = x_rot_manual * u.m, y_rot_manual * u.m

    # Testing with units
    check_results(x_new_array, y_new_array, x_rot_new_array, y_rot_new_array, angle_deg)

    # Testing with radians
    check_results(x_new_array, y_new_array, x_rot_new_array, y_rot_new_array, angle_deg.to(u.rad))

    # Testing rotation in theta, around Y (3D)
    x_rot_theta_manual = np.array([-2.6, -9.7, 9.7, 2.6])
    y_rot_theta_manual = np.array([-13.7, 3.7, -3.7, 13.7])
    check_results(x, y, x_rot_theta_manual, y_rot_theta_manual, angle_deg, 45 * u.deg)

    with pytest.raises(TypeError):
        transf.rotate(x, y[0], angle_deg)
    with pytest.raises(
        TypeError, match=r"x and y types are not valid! Cannot perform transformation."
    ):
        transf.rotate("1", "2", angle_deg, 0 * u.deg)
    with pytest.raises(TypeError):
        transf.rotate(str(x[0]), y[0], angle_deg, 0 * u.deg)
    with pytest.raises(TypeError):
        transf.rotate(u.Quantity(10), 10, angle_deg, 0 * u.deg)
    with pytest.raises(TypeError):
        transf.rotate(x[0], str(y[0]), angle_deg, 0 * u.deg)
    with pytest.raises(RuntimeError):
        transf.rotate(x[:-1], y, angle_deg)
    with pytest.raises(UnitsError):
        transf.rotate(x_new_array.to(u.cm), y_new_array, angle_deg)
    with pytest.raises(u.core.UnitsError):
        transf.rotate(x_new_array, y_new_array, 30 * u.m)


def test_fiducial_radius_from_shape():
    # Test for circle (shape = 0)
    width_circle = 10.0
    shape_circle = 0
    expected_radius_circle = 5.0
    assert transf.fiducial_radius_from_shape(width_circle, shape_circle) == pytest.approx(
        expected_radius_circle
    )

    # Test for square (shape = 2)
    width_square = 10.0
    shape_square = 2
    expected_radius_square = 10.0 / np.sqrt(2.0)
    assert transf.fiducial_radius_from_shape(width_square, shape_square) == pytest.approx(
        expected_radius_square
    )

    # Test for hexagon (shape = 1)
    width_hexagon_1 = 10.0
    shape_hexagon_1 = 1
    expected_radius_hexagon_1 = 10.0 / np.sqrt(3.0)
    assert transf.fiducial_radius_from_shape(width_hexagon_1, shape_hexagon_1) == pytest.approx(
        expected_radius_hexagon_1
    )

    # Test for hexagon (shape = 3)
    width_hexagon_3 = 10.0
    shape_hexagon_3 = 3
    expected_radius_hexagon_3 = 10.0 / np.sqrt(3.0)
    assert transf.fiducial_radius_from_shape(width_hexagon_3, shape_hexagon_3) == pytest.approx(
        expected_radius_hexagon_3
    )

    # Test for invalid shape
    with pytest.raises(ValueError, match=r"Unknown shape value 4\. Valid values are:"):
        transf.fiducial_radius_from_shape(10.0, 4)


@pytest.mark.parametrize(
    ("geographic_az", "expected_corsika_az"),
    [
        (0.0, 180.0),
        (90.0, 90.0),
        (180.0, 0.0),
        (270.0, 270.0),
        (360.0, 180.0),
        (450.0, 90.0),
        (-180.0, 0.0),
        (45.7, 134.3),
        (135.3, 44.7),
        (225.5, 314.5),
        (315.8, 224.2),
    ],
)
def test_geographic_to_corsika_azimuth(geographic_az, expected_corsika_az):
    """geographic_to_corsika_azimuth converts geographic azimuth to CORSIKA azimuth."""
    assert transf.geographic_to_corsika_azimuth(geographic_az) == pytest.approx(expected_corsika_az)


@pytest.mark.parametrize(
    ("phi", "rotation", "expected_azimuth"),
    [
        (60.0, -4.0, 116.0),
        (60.0, 0.0, 120.0),
        (180.0, 0.0, 0.0),
        (178.0, -4.0, 358.0),
        (175.0, 6.0, 11.0),
    ],
)
def test_corsika_phi_to_geographic_azimuth(phi, rotation, expected_azimuth):
    azimuth = transf.corsika_phi_to_geographic_azimuth(phi, rotation)
    assert azimuth == pytest.approx(expected_azimuth)


@pytest.mark.parametrize("rotation", [-4.533, -4.26, -3.0, 0.0, 5.1])
def test_corsika_phi_to_geographic_azimuth_north_in_single_precision(rotation):
    """North is 0 deg, not 360 deg, with the single-precision values of CORSIKA headers."""
    phi = np.float32((180.0 + rotation) % 360.0)
    header_rotation = np.degrees(np.float32(np.deg2rad(rotation)))

    azimuth = transf.corsika_phi_to_geographic_azimuth(phi, header_rotation)

    assert math.isclose(azimuth, 0.0, abs_tol=1e-9)


def test_geographic_to_corsika_azimuth_is_self_inverse():
    """Applying the conversion twice must return the original value (modulo 360)."""
    for az in [0.0, 45.0, 90.0, 135.0, 180.0, 270.0, 315.0]:
        assert transf.geographic_to_corsika_azimuth(
            transf.geographic_to_corsika_azimuth(az)
        ) % 360 == pytest.approx(az % 360)


@pytest.mark.parametrize(
    ("radius", "height", "offsets", "mirror_offset", "expected"),
    [
        (6.90, 1.28, [1.60, 0.0], -1.775, 1.60 + np.hypot(6.90, 3.055)),
        (4.83, 0.37, [1.60, 0.0], -2.03, 1.60 + np.hypot(4.83, 2.40)),
        (2.12, 0.0, [0.70, 0.70], 0.0, np.hypot(2.82, 0.70)),
        (2.12, 0.0, [0.305, 0.705], 0.0, np.hypot(2.825, 0.305)),
    ],
)
def test_telescope_fiducial_sphere_reference_enclosures(
    radius, height, offsets, mirror_offset, expected
):
    result = transf.telescope_fiducial_sphere_radius(
        [radius] * u.m, [[0, height]] * u.m, offsets * u.m, mirror_offset * u.m
    )
    assert result.to_value(u.m) == pytest.approx(expected)


def test_telescope_fiducial_sphere_multiple_elements_and_units():
    result = transf.telescope_fiducial_sphere_radius(
        [300, 100] * u.cm,
        [[0, 400], [0, 1000]] * u.cm,
        [0, 0] * u.cm,
        margin=5 * u.cm,
    )
    assert result.to_value(u.m) == pytest.approx(np.hypot(1, 10) + 0.05)


def test_telescope_fiducial_sphere_contains_transformed_cylinder():
    # Independently transform a full cylinder boundary over its pointing range.
    radius, low, high = 2.0, -1.0, 3.0
    offset_1, offset_2 = -0.8, 0.4
    result = transf.telescope_fiducial_sphere_radius(
        [radius] * u.m,
        [[low, high]] * u.m,
        [offset_1, offset_2] * u.m,
        zenith_range=[10, 170] * u.deg,
    ).to_value(u.m)
    azimuths = np.linspace(0, 2 * np.pi, 101)
    zeniths = np.deg2rad(np.linspace(10, 170, 161))[:, None]
    x = radius * np.cos(azimuths) - offset_2
    y = radius * np.sin(azimuths)
    maximum_distance = 0.0
    for z in (low, high):
        ground_x = x * np.cos(zeniths) + z * np.sin(zeniths) + offset_1
        ground_z = -x * np.sin(zeniths) + z * np.cos(zeniths)
        distances = np.sqrt(ground_x**2 + y**2 + ground_z**2)
        assert np.max(distances) <= result + 1e-12
        maximum_distance = max(maximum_distance, np.max(distances))
    assert result - maximum_distance < 0.001


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        (_RADIAL_EXTENT, [] * u.m, "one radial extent"),
        (_RADIAL_EXTENT, [[1]] * u.m, "one radial extent"),
        (_RADIAL_EXTENT, [-1] * u.m, "nonnegative"),
        (_AXIAL_EXTENT, [[2, 1]] * u.m, "ordered"),
        (_AXIAL_EXTENT, [[0, np.nan]] * u.m, "finite"),
        (_AXES_OFFSETS, [0] * u.m, "two axes offsets"),
        (_ZENITH_RANGE, [90, 0] * u.deg, "Zenith-angle bounds"),
        (_ZENITH_RANGE, [-1, 90] * u.deg, "Zenith-angle bounds"),
        (_ZENITH_RANGE, [0, 181] * u.deg, "Zenith-angle bounds"),
        ("margin", -1 * u.m, "nonnegative margin"),
        (_MIRROR_OFFSET, np.inf * u.m, "must be finite"),
    ],
)
def test_telescope_fiducial_sphere_invalid_bounds(keyword, value, message):
    kwargs = {
        _RADIAL_EXTENT: [1] * u.m,
        _AXIAL_EXTENT: [[0, 1]] * u.m,
        _AXES_OFFSETS: [0, 0] * u.m,
        keyword: value,
    }
    with pytest.raises(ValueError, match=message):
        transf.telescope_fiducial_sphere_radius(**kwargs)


@pytest.mark.parametrize(("zenith", "expected"), [(0, 2.12), (90, np.hypot(2.82, 0.70))])
def test_telescope_fiducial_sphere_fixed_pointing(zenith, expected):
    result = transf.telescope_fiducial_sphere_radius(
        [2.12] * u.m,
        [[0, 0]] * u.m,
        [0.70, 0.70] * u.m,
        zenith_range=[zenith, zenith] * u.deg,
    )
    assert result.to_value(u.m) == pytest.approx(expected)


def test_ground_direction_to_telescope_frame():
    zenith = np.radians(20.0)
    towards_star = np.array([np.sin(zenith), 0.0, np.cos(zenith)])
    # A telescope pointing at the star sees it along its optical axis.
    direction = transf.ground_direction_to_telescope_frame(towards_star, 20.0, 0.0)
    assert direction == pytest.approx([0.0, 0.0, 1.0], abs=1e-15)
    turned = transf.ground_direction_to_telescope_frame([1.0, 0.0, 0.0], 0.0, 90.0)
    assert np.linalg.norm(turned) == pytest.approx(1.0)
    assert turned[2] == pytest.approx(0.0)


def test_offset_source_direction_zero_offset():
    zenith, azimuth = transf.offset_source_direction(30.0, 120.0, 0.0, 45.0)
    assert zenith == pytest.approx(30.0)
    assert azimuth == pytest.approx(120.0)


@pytest.mark.parametrize(
    ("zenith", "azimuth", "offset", "position_angle", "expected_zenith", "expected_azimuth"),
    [
        # position angle 0: towards increasing altitude (decreasing zenith)
        (30.0, 120.0, 2.0, 0.0, 28.0, 120.0),
        # position angle 180: towards decreasing altitude
        (30.0, 120.0, 2.0, 180.0, 32.0, 120.0),
        # pointing at the zenith: any position angle moves the source by the offset
        (0.0, 0.0, 3.0, 0.0, 3.0, 180.0),
        (0.0, 0.0, 3.0, 90.0, 3.0, 90.0),
    ],
)
def test_offset_source_direction_known_cases(
    zenith, azimuth, offset, position_angle, expected_zenith, expected_azimuth
):
    result = transf.offset_source_direction(zenith, azimuth, offset, position_angle)
    assert result[0] == pytest.approx(expected_zenith)
    if expected_zenith > 0.0 and zenith > 0.0:
        assert result[1] == pytest.approx(expected_azimuth)


def test_offset_source_direction_east():
    """Position angle 90 deg moves the source towards increasing azimuth (east of north)."""
    zenith, azimuth = transf.offset_source_direction(60.0, 0.0, 1.0, 90.0)
    assert azimuth == pytest.approx(1.0 / np.sin(np.radians(60.0)), rel=1.0e-3)
    assert azimuth < 180.0
    assert zenith == pytest.approx(60.0, abs=0.01)


def test_offset_source_direction_separation():
    zenith, azimuth = transf.offset_source_direction(40.0, 200.0, 5.0, 37.0)
    cos_sep = np.cos(np.radians(40.0)) * np.cos(np.radians(zenith)) + np.sin(
        np.radians(40.0)
    ) * np.sin(np.radians(zenith)) * np.cos(np.radians(azimuth - 200.0))
    assert np.degrees(np.arccos(cos_sep)) == pytest.approx(5.0)


def test_pointing_from_corsika_header():
    header = {
        "theta_min": np.float32(20.0),
        "theta_max": np.float32(40.0),
        "phi_min": np.float32(176.123),
        "phi_max": np.float32(176.123),
        "angle_array_x_magnetic_north": np.float32(np.deg2rad(-4.0)),
        "zenith": 0.1,
        "azimuth": 0.2,
    }
    zenith, azimuth = transf.pointing_from_corsika_header(header)
    assert zenith == pytest.approx(30.0)
    assert azimuth == pytest.approx(359.88)
    _, azimuth = transf.pointing_from_corsika_header(header, decimals=4)
    assert azimuth == pytest.approx(359.877)


@pytest.mark.parametrize(
    ("zenith", "threshold", "expected"),
    [
        (64.9, 65 * u.deg, False),
        (65.0, 65 * u.deg, True),
        (70.0, np.deg2rad(65) * u.rad, True),
        (89.0, None, False),
    ],
)
def test_uses_curved_atmosphere(zenith, threshold, expected):
    assert transf.uses_curved_atmosphere(zenith, threshold) is expected


def test_source_zenith_angle():
    assert transf.source_zenith_angle({}) == pytest.approx(20.0)
    assert transf.source_zenith_angle({"zenith_angle": 64 * u.deg}) == pytest.approx(64.0)
    args = {
        "zenith_angle": 64 * u.deg,
        "azimuth_angle": 30 * u.deg,
        "source_offset": 2 * u.deg,
        "source_position_angle": 180 * u.deg,
    }
    assert transf.source_zenith_angle(args) == pytest.approx(66.0)
    with pytest.raises(AttributeError):
        transf.source_zenith_angle({}, default_zenith=None)
