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


class _Reader:
    def __init__(self, tables):
        self.tables = tables

    def production_table_names(self, _model_version):
        return self.tables


@pytest.mark.parametrize(
    ("device_type", "tables", "expected"),
    [
        ("flat_fielding", ["MSFx-FlashCam", "MSFx-FlashCam-DC"], "MSFx-FlashCam"),
        ("flat_fielding_dc", ["MSFx-FlashCam", "MSFx-FlashCam-DC"], "MSFx-FlashCam-DC"),
        ("flat_fielding_dc", ["MSFx-FlashCam"], None),
        ("illuminator", ["MSFx-FlashCam"], None),
    ],
)
def test_get_calibration_device_name(device_type, tables, expected):
    model = object.__new__(TelescopeModel)
    model.design_model = "MSTx-FlashCam"
    model.model_version = "8.0.0"
    model.model_reader = _Reader(tables)
    assert model.get_calibration_device_name(device_type) == expected


def test_get_calibration_device_name_without_device_type():
    model = object.__new__(TelescopeModel)
    model.design_model = "SCTS-design"
    model.model_version = "8.0.0"
    model.model_reader = _Reader(["SCTS-design"])
    assert model.get_calibration_device_name("flat_fielding_dc") is None
