#!/usr/bin/python3

import astropy.units as u
import pytest
from astropy.table import Table
from astropy.tests.helper import assert_quantity_allclose

from simtools.model.telescope_model import TelescopeModel, trigger_threshold_parameter


def test_trigger_threshold_parameter():
    assert trigger_threshold_parameter("analogsum") == "asum_threshold"
    assert trigger_threshold_parameter("unknown_trigger") is None


def test_get_on_axis_eff_optical_area():
    table = Table({"off_axis_angle": [0.0, 1.0], "eff_area": [365.0, 360.0]})
    table["eff_area"].unit = u.m**2
    model = object.__new__(TelescopeModel)
    model.table = lambda _path: table

    area = TelescopeModel.get_on_axis_eff_optical_area(model)
    assert_quantity_allclose(area, 365.0 * u.m**2)

    table["off_axis_angle"][0] = 0.5
    with pytest.raises(ValueError, match="No value for the on-axis"):
        TelescopeModel.get_on_axis_eff_optical_area(model)
