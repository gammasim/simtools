import math

import numpy as np
import pytest

from simtools.simtel import transmission

TABLE = """Test table
# H2= 2.000, H1= 3.000 5.000 10.000
# comment
300 0.2 0.5 0.9
301 0.4 1.0 1.8
302 0.1 0.2
303 99999 99999 99999
"""


@pytest.fixture
def table(tmp_test_directory):
    path = tmp_test_directory / "atm_trans.dat"
    path.write_text(TABLE.replace("302 0.1 0.2\n", "302 0.6 1.5 2.7\n"), encoding="utf-8")
    return transmission.read_transmission_table(path)


def test_read_transmission_table(table):
    np.testing.assert_array_equal(table.wavelength, [300, 301, 302, 303])
    np.testing.assert_allclose(table.altitude, [2000.0, 3000.0, 5000.0, 10000.0])
    np.testing.assert_allclose(table.depth[0], [0.0, 0.2, 0.5, 0.9])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("300 0.1\n", "header"),
        ("# H2= 2.000, H1= 3.000 5.000\n300 0.1\n", "No transmission rows"),
        ("# H2= 2.000, H1= 3.000\n300 0.1\n302 0.1\n", "1 nm intervals"),
    ],
)
def test_read_transmission_table_errors(tmp_test_directory, text, message):
    path = tmp_test_directory / "bad.dat"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        transmission.read_transmission_table(path)


def test_optical_depth_is_linear_in_log_altitude(table):
    middle = math.sqrt(3000.0 * 5000.0)
    np.testing.assert_allclose(
        table.optical_depth(300, [1000.0, 2000.0, middle, 10000.0, 30000.0]),
        [0.0, 0.0, 0.35, 0.9, 0.9],
    )
    # integer wavelength and clipping to the table
    np.testing.assert_allclose(table.optical_depth([200, 300.9, 900], 3000.0), [0.2, 0.2, 99999])


def test_atmospheric_transmission(table):
    result = transmission.atmospheric_transmission(
        table, 300, np.array([10000.0, 1000.0, 2500.0]), 0.5, 3000.0, 2000.0
    )
    focus = 0.3
    below = 0.2 - table.optical_depth(300, 2500.0)
    np.testing.assert_allclose(
        result, [math.exp(-0.7 / 0.5 - focus), 0.0, math.exp(-below / 0.5 - focus)]
    )
    assert transmission.atmospheric_transmission(table, 303, 10000.0, 1.0, 2000.0, 0.0) == 0


def test_curved_transmission_equals_plane_for_vertical_photons(table):
    wavelength = np.array([300, 301])
    curved = transmission.curved_atmospheric_transmission(
        table, wavelength, 8000.0, 1.0, 2100.0, 30.0
    )
    plane = transmission.atmospheric_transmission(table, wavelength, 8000.0, 1.0, 2100.0, 30.0)
    np.testing.assert_allclose(curved, plane, rtol=1e-9)


def test_curved_transmission_exceeds_plane_at_large_zenith(table):
    cosine = math.cos(math.radians(70.0))
    curved = transmission.curved_atmospheric_transmission(table, 300, 10000.0, cosine, 2000.0, 0.0)
    plane = transmission.atmospheric_transmission(table, 300, 10000.0, cosine, 2000.0, 0.0)
    assert curved > plane
    assert curved == pytest.approx(float(plane), rel=0.02)


@pytest.mark.parametrize(("emission", "cosine"), [(1000.0, 0.5), (8000.0, 0.0), (8000.0, 1.1)])
def test_curved_transmission_errors(table, emission, cosine):
    with pytest.raises(ValueError, match="Curved transmission"):
        transmission.curved_atmospheric_transmission(table, 300, emission, cosine, 2000.0, 0.0)


@pytest.mark.parametrize(
    "parameters", [[0.9, 0, 0.1, 4.0, 2.0, 0], [0.9, 1, 0.0, 0, 0, 0], 0.9, [0.9]]
)
def test_telescope_transmission_constant(parameters):
    np.testing.assert_allclose(transmission.telescope_transmission(parameters, [0.0, 3.0]), 0.9)


def test_telescope_transmission_angular():
    scale = math.radians(4.0)
    ratio = math.sin(math.radians(3.0)) / scale
    result = transmission.telescope_transmission([0.9, 1, 0.1, 4.0, 1.5, 2.0], [0.0, 3.0])
    np.testing.assert_allclose(result, [0.9, 0.9 / (1 + 0.1 * ratio**1.5) ** 2])
    # zero scale, power and outer power: camera half angle, squared, 1
    result = transmission.telescope_transmission([0.9, 1, 0.1], 3.0, camera_half_angle=scale)
    assert result == pytest.approx(0.9 / (1 + 0.1 * ratio**2))


def test_telescope_transmission_without_scale():
    with pytest.raises(ValueError, match="angular scale"):
        transmission.telescope_transmission([0.9, 1, 0.1], 3.0)
