#!/usr/bin/python3

import astropy.units as u
import numpy as np
import pytest

from simtools.model import illuminator_geometry


class _Model:
    """Model with the parameter access of the simtools models (values of the tests)."""

    def __init__(self, **parameters):
        self.parameters = parameters

    def get_parameter_value_with_unit(self, name):
        return self.parameters.get(name)


@pytest.fixture
def telescope_model():
    return _Model(
        array_element_position_ground=[10.0 * u.m, 0.0 * u.m, 5.0 * u.m],
        axes_offsets=[0.0 * u.cm, 0.0 * u.cm],
    )


def test_telescope_position_axes_offsets_as_array(telescope_model):
    # the axes offsets of a model are one array (as the light-emission run reads them)
    position = np.array([300.0, 200.0, 50.0])
    telescope_model.parameters["array_element_position_ground"] = [0.0 * u.m, 0.0 * u.m, 0.0 * u.m]
    telescope_model.parameters["axes_offsets"] = [0.0 * u.cm, 0.0 * u.cm]
    origin = illuminator_geometry.telescope_position_m(telescope_model, position, {})
    assert np.allclose(origin, 0.0)
    telescope_model.parameters["axes_offsets"] = u.Quantity([30.0, 20.0], u.cm)
    shifted_array = illuminator_geometry.telescope_position_m(telescope_model, position, {})
    telescope_model.parameters["axes_offsets"] = [30.0 * u.cm, 20.0 * u.cm]
    shifted_list = illuminator_geometry.telescope_position_m(telescope_model, position, {})
    assert np.allclose(shifted_array, shifted_list)
    assert not np.allclose(shifted_array, 0.0)


def test_telescope_position_axes_offsets(telescope_model):
    telescope_model.parameters["array_element_position_ground"] = [0.0 * u.m] * 3
    telescope_model.parameters["axes_offsets"] = [50.0 * u.cm, 25.0 * u.cm]
    position = illuminator_geometry.telescope_position_m(telescope_model, [0.0, 100.0, 0.0], {})
    # Illuminator to the north: azimuth offset along the azimuth, altitude offset upwards.
    assert position == pytest.approx((0.0, 0.5, 0.25))
    telescope_model.parameters["axes_offsets"] = [50.0 * u.cm]
    position = illuminator_geometry.telescope_position_m(telescope_model, [0.0, 100.0, 0.0], {})
    assert position == pytest.approx((0.0, 0.5, 0.0))


@pytest.mark.parametrize(
    "illuminator",
    [
        [300.0 * u.m, 200.0 * u.m, 50.0 * u.m],
        [30000.0 * u.cm, 20000.0 * u.cm, 5000.0 * u.cm],
        u.Quantity([30000.0, 20000.0, 5000.0], u.cm),
        [300.0, 200.0, 50.0],
    ],
)
def test_geometry_converts_illuminator_position_to_meters(telescope_model, illuminator):
    # telescope away from the origin with axes offsets: the units of the position matter
    telescope_model.parameters["axes_offsets"] = [30.0 * u.cm, 20.0 * u.cm]
    telescope = illuminator_geometry.telescope_position_m(telescope_model, illuminator, {})
    pointing, angles = illuminator_geometry.pointing_towards_telescope(illuminator, telescope)

    reference = [300.0, 200.0, 50.0]
    expected_telescope = illuminator_geometry.telescope_position_m(telescope_model, reference, {})
    expected_pointing, expected_angles = illuminator_geometry.pointing_towards_telescope(
        reference, expected_telescope
    )
    assert telescope == pytest.approx(expected_telescope)
    assert pointing == pytest.approx(expected_pointing)
    assert angles == pytest.approx(expected_angles)


def test_pointing_towards_telescope_zero_distance():
    with pytest.raises(ValueError, match="at the telescope position"):
        illuminator_geometry.pointing_towards_telescope([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("pointing", "expected"),
    [
        ([0.0, 0.0, -1.0], False),
        ([0.0, 0.0, 1.0], True),
        ([0.0, 0.0], True),
        (None, True),
        ("down", True),
        ([0.0, float("nan"), -1.0], True),
    ],
)
def test_uses_telescope_position(pointing, expected):
    assert illuminator_geometry.uses_telescope_position(pointing) is expected
