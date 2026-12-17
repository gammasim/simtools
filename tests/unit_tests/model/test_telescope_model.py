#!/usr/bin/python3

import astropy.units as u
import pytest
from astropy.table import Table
from astropy.tests.helper import assert_quantity_allclose

from simtools.model.model_parameter import InvalidModelParameterError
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


def _set_optics(model_repository, make_ecsv, effective_focal_length=2800.0):
    model_repository.set_record(
        "LSTN-01",
        "telescope.derived.effective_focal_length",
        {"mean": {"value": effective_focal_length, "unit": "cm"}},
    )
    model_repository.set_record(
        "LSTN-01", "telescope.optics.focal_length", {"value": 28.0, "unit": "m"}
    )
    facets = make_ecsv(
        {
            "x": ("cm", [0.0, 100.0]),
            "y": ("cm", [0.0, 0.0]),
            "diameter": ("cm", [120.0, 120.0]),
            "focal_length": ("cm", [2800.0, 2800.0]),
            "shape_type": (None, [1, 1]),
            "z": ("cm", [0.0, 0.0]),
            "mirror_panel_id": (None, [1, 2]),
        }
    )
    model_repository.set_record(
        "LSTN-01",
        "telescope.optics.primary.segmented.mirror_panel",
        {"table": "facets.ecsv"},
        assets={"facets.ecsv": facets},
    )


@pytest.fixture
def lst_model(model_version, run_context, model_repository, make_ecsv):
    _set_optics(model_repository, make_ecsv)
    return TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=model_version,
        model_reader=model_repository,
        context=run_context,
    )


def test_mirrors_are_loaded_once_from_facet_table(lst_model):
    mirrors = lst_model.mirrors
    assert mirrors.number_of_mirrors == 2
    assert lst_model.mirrors is mirrors


def test_effective_focal_length_in_requested_unit(lst_model):
    assert lst_model.get_telescope_effective_focal_length("m") == pytest.approx(28.0)
    assert lst_model.get_telescope_effective_focal_length("cm") == pytest.approx(2800.0)


def test_effective_focal_length_falls_back_to_focal_length(
    model_version, run_context, model_repository, make_ecsv, caplog
):
    _set_optics(model_repository, make_ecsv, effective_focal_length=0.0)
    model = TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=model_version,
        model_reader=model_repository,
        context=run_context,
    )
    assert model.get_telescope_effective_focal_length("m") == pytest.approx(0.0)
    with caplog.at_level("WARNING"):
        assert model.get_telescope_effective_focal_length("m", True) == pytest.approx(28.0)
    assert "Using focal_length" in caplog.text


@pytest.mark.parametrize(
    ("with_enabled_table", "expected_on"), [(True, [True, False]), (False, [True, True])]
)
def test_camera_is_built_from_model_parameters(
    lst_model, model_repository, make_ecsv, with_enabled_table, expected_on
):
    model_repository.set_record(
        "LSTN-01", "telescope.camera.rotation", {"value": 90.0, "unit": "deg"}
    )
    model_repository.set_record(
        "LSTN-01",
        "telescope.camera.pixel.geometry",
        {
            "value": [
                {
                    "light_guide_shape": {"type": "hexagon"},
                    "light_guide_diameter": {"value": 5.0, "unit": "cm"},
                }
            ]
        },
    )
    layout = make_ecsv(
        {
            "pixel_id": (None, [0, 1]),
            "x": ("cm", [0.0, 5.0]),
            "y": ("cm", [0.0, 0.0]),
        }
    )
    model_repository.set_record(
        "LSTN-01",
        "telescope.camera.pixel.layout",
        {"table": "layout.ecsv"},
        assets={"layout.ecsv": layout},
    )
    if with_enabled_table:
        enabled = make_ecsv({"pixel_id": (None, [0, 1]), "enabled": (None, [True, False])})
        model_repository.set_record(
            "LSTN-01",
            "telescope.camera.pixel.enabled",
            {"table": "enabled.ecsv"},
            assets={"enabled.ecsv": enabled},
        )
    model = TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=lst_model.model_version,
        model_reader=model_repository,
        context=lst_model.context,
    )
    camera = model.camera
    assert camera.pixels["pix_id"] == [0, 1]
    assert camera.pixels["pix_on"] == expected_on
    assert camera.focal_length == pytest.approx(2800.0)
    assert model.camera is camera


@pytest.mark.parametrize("system", ["ground", "utm", "unknown"])
def test_position_coordinate_systems(lst_model, model_repository, system):
    model_repository.set_record(
        "LSTN-01",
        "telescope.position",
        {
            "frame": "ground",
            "ground": {key: {"unit": "m", "value": 1.0} for key in "xyz"},
        },
    )
    model = TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=lst_model.model_version,
        model_reader=model_repository,
        context=lst_model.context,
    )
    if system == "ground":
        assert [v.to_value(u.m) for v in model.position()] == pytest.approx([1.0, 1.0, 1.0])
    else:
        with pytest.raises(InvalidModelParameterError, match=system):
            model.position(system)
