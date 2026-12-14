#!/usr/bin/python3

import json
import logging
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable
from astropy.tests.helper import assert_quantity_allclose

from simtools.data_model import data_reader
from simtools.layout.array_layout import ArrayLayout, InvalidTelescopeListFileError

logger = logging.getLogger()


def _write_ground_position_table(
    tmp_test_directory, file_name, telescope_names, position_x, position_y
):
    table = QTable()
    table["telescope_name"] = telescope_names
    table["position_x"] = position_x * u.m
    table["position_y"] = position_y * u.m
    table["position_z"] = np.zeros(len(telescope_names)) * u.m
    table["geo_code"] = [f"geo-{index}" for index in range(len(telescope_names))]
    file_path = tmp_test_directory / file_name
    table.write(file_path, format="ascii.ecsv", overwrite=True)
    return file_path


def _write_utm_position_table(tmp_test_directory, file_name, telescope_names):
    table = QTable()
    table["asset_code"] = [name.split("-")[0] for name in telescope_names]
    table["sequence_number"] = [name.split("-")[1] for name in telescope_names]
    table["utm_east"] = np.arange(len(telescope_names)) * u.m
    table["utm_north"] = np.arange(len(telescope_names)) * u.m
    table["altitude"] = np.full(len(telescope_names), 2200.0) * u.m
    table["geo_code"] = [f"geo-{index}" for index in range(len(telescope_names))]
    file_path = tmp_test_directory / file_name
    table.write(file_path, format="ascii.ecsv", overwrite=True)
    return file_path


def _write_position_json(tmp_test_directory, file_name, authoritative, instrument):
    """Write a telescope.position record with ground and UTM positions (1, 2, 3 m)."""
    node = {"site": "South", "x": {"value": 1.0, "unit": "m"}, "y": {"value": 2.0, "unit": "m"}}
    node["z"] = {"value": 3.0, "unit": "m"}
    value = {
        "authoritative": authoritative,
        "ground": {"frame": "ground", **node},
        "utm": {"frame": "utm", "reference_point": "ground_level", **node},
    }
    file_path = tmp_test_directory / file_name
    Path(file_path).write_text(
        json.dumps(
            {
                "parameter": "telescope.position",
                "instrument": instrument,
                "parameter_version": "1.0.0",
                "schema_version": "1.0.0",
                "value": value,
            }
        ),
        encoding="utf-8",
    )
    return file_path


_SITE_REFERENCE = {
    "North": {"easting": 217611.227, "northing": 3185066.278, "epsg": 32628, "altitude": 2177.0},
    "South": {"easting": 366822.017, "northing": 7269466.999, "epsg": 32719, "altitude": 2162.35},
}


def _quantity_node(value, unit="m"):
    return {"value": value, "unit": unit}


class _InlineBundle:
    """Minimal model bundle with inline parameter values."""

    def __init__(self, parameters):
        self.design = None
        self.parameters = parameters

    def has(self, path):
        return path in self.parameters

    def value(self, path):
        return self.parameters[path]["value"]

    def parameter_version(self, path):
        return self.parameters[path]["parameter_version"]


class _InlineModelReader:
    """Model reader with inline site and telescope parameters (no model data files)."""

    def production_table_names(self, model_version):
        return ["LSTN-01", "OBS-North", "global"]

    def site_of(self, model_version, element):
        return "OBS-South" if element[3] == "S" else "OBS-North"

    def bundle(self, model_version, element):
        if element == "global":
            return _InlineBundle({})
        if element.startswith("OBS-"):
            return self._site_bundle(element.removeprefix("OBS-"))
        return _InlineBundle(
            {
                "telescope.positioner.elevation_axis_height": {
                    "value": _quantity_node(12.0),
                    "parameter_version": "1.0.0",
                },
                "telescope.optics.bounding_sphere": {
                    "value": _quantity_node(5.0),
                    "parameter_version": "1.0.0",
                },
            }
        )

    @staticmethod
    def _site_bundle(site):
        reference = _SITE_REFERENCE[site]
        location = {
            "observation_level": _quantity_node(reference["altitude"]),
            "reference_point": {
                "altitude": _quantity_node(reference["altitude"]),
                "utm_east": _quantity_node(reference["easting"]),
                "utm_north": _quantity_node(reference["northing"]),
            },
            "coordinate_system": {"value": reference["epsg"]},
        }
        return _InlineBundle({"array.location": {"value": location, "parameter_version": "1.0.0"}})


@pytest.fixture
def model_repository():
    """Inline model reader that overrides the shared mock for this module."""
    return _InlineModelReader()


@pytest.fixture
def array_layout_north_instance(model_version, run_context):
    return ArrayLayout(
        context=run_context, site="North", model_version=model_version, name="test_layout"
    )


@pytest.fixture
def array_layout_south_instance(model_version, run_context):
    return ArrayLayout(
        context=run_context, site="South", model_version=model_version, name="test_layout"
    )


@pytest.fixture
def north_layout_center_data_dict():
    return {
        "center_lon": -17.8920302 * u.deg,
        "center_lat": 28.7621661 * u.deg,
        "center_easting": 217611.227 * u.m,
        "center_northing": 3185066.278 * u.m,
        "EPSG": 32628,
        "center_alt": 2177 * u.m,
    }


@pytest.fixture
def south_layout_center_data_dict():
    return {
        "center_lon": -70.316345 * u.deg,
        "center_lat": -24.683429 * u.deg,
        "center_easting": 366822.017 * u.m,
        "center_northing": 7269466.999 * u.m,
        "EPSG": 32719,
        "center_alt": 2162.35 * u.m,
    }


@pytest.fixture
def array_layout_north_four_lst_instance(model_version, run_context):
    return ArrayLayout(
        context=run_context,
        site="North",
        label="test_layout",
        name="LST4",
        model_version=model_version,
    )


@pytest.fixture
def array_layout_south_four_lst_instance(model_version, run_context):
    return ArrayLayout(
        context=run_context,
        site="South",
        label="test_layout",
        name="LST4",
        model_version=model_version,
    )


def test_initialize_coordinate_systems(
    north_layout_center_data_dict,
    array_layout_north_instance,
    south_layout_center_data_dict,
    array_layout_south_instance,
    run_context,
):
    def test_one_site(center_data_dict, instance, easting, northing):
        # set center data from model repository
        instance._initialize_coordinate_systems()
        _x, _y, _z = instance._array_center.get_coordinates("ground")
        assert _x.value == pytest.approx(0.0)
        assert _y.value == pytest.approx(0.0)
        assert _z.value == pytest.approx(
            instance._reference_position_dict["center_altitude"].value, 1.0e-2
        )
        _lat, _lon, _z = instance._array_center.get_coordinates("mercator")
        assert _z.value == pytest.approx(
            instance._reference_position_dict["center_altitude"].value, 1.0e-2
        )
        assert _lat.value == pytest.approx(center_data_dict["center_lat"].value, 1.0e-2)
        assert _lon.value == pytest.approx(center_data_dict["center_lon"].value, 1.0e-2)

        _e, _n, _z = instance._array_center.get_coordinates("utm")
        assert _z.value == pytest.approx(
            instance._reference_position_dict["center_altitude"].value, 1.0e-2
        )
        assert _e.value == pytest.approx(
            instance._reference_position_dict["center_easting"].value, 1.0
        )
        assert _n.value == pytest.approx(
            instance._reference_position_dict["center_northing"].value, 1.0
        )

        assert instance.name == "test_layout"

    test_one_site(
        north_layout_center_data_dict, array_layout_north_instance, 217611.227, 3185066.278
    )
    test_one_site(
        south_layout_center_data_dict, array_layout_south_instance, 366822.017, 7269466.999
    )


def test_initialize_site_parameters_reads_site_location(
    model_version,
    model_repository,
    run_context,
):
    """Array layouts take the observation level and reference point from the site location."""
    layout = ArrayLayout(
        context=run_context,
        site="North",
        model_version=model_version,
        model_reader=model_repository,
    )

    assert layout._corsika_observation_level.unit == u.m
    assert layout._reference_position_dict["center_altitude"].unit == u.m


def test_select_assets(model_version, tmp_test_directory, run_context):
    telescope_list_file = _write_ground_position_table(
        tmp_test_directory,
        "south-calibration.ecsv",
        ["MSTS-01", "SSTS-01"],
        np.arange(2),
        np.arange(2),
    )
    layout = ArrayLayout(
        context=run_context,
        site="South",
        name="test_layout",
        telescope_list_file=telescope_list_file,
        model_version=model_version,
    )

    layout.select_assets(None)
    assert len(layout._telescope_list) == 2

    layout.select_assets([])
    assert len(layout._telescope_list) == 2

    layout.select_assets(["MSTS"])
    assert len(layout._telescope_list) == 1

    layout.select_assets(["NOT_AN_ASSET", "ALSO_NOT_AN_ASSET"])
    assert len(layout._telescope_list) == 0


def check_table_columns(_table, add_geocode, asset_code, sequence_number):
    """Helper function for test_build_layout to check table columns."""
    if add_geocode:
        assert "geo_code" in _table.colnames
    elif asset_code and not sequence_number:
        assert "asset_code" not in _table.colnames
    elif not asset_code and sequence_number:
        assert "sequence_number" not in _table.colnames
    elif asset_code and sequence_number:
        assert "asset_code" in _table.colnames
        assert "sequence_number" in _table.colnames


def test_calibration_device_uses_zero_axis_height_for_corsika_coordinates(
    model_version,
    tmp_test_directory,
    run_context,
):
    utm_file = _write_utm_position_table(tmp_test_directory, "illuminator.ecsv", ["ILLN-01"])

    layout = ArrayLayout(
        context=run_context,
        site="North",
        model_version=model_version,
        telescope_list_file=utm_file,
    )

    assert_quantity_allclose(layout[0].get_axis_height(), 0.0 * u.m)
    converted = layout.export_telescope_list_table(crs_name="ground")
    expected_position_z = layout[0].get_coordinates("utm")[2] - layout._corsika_observation_level
    assert converted["position_z"][0].value == pytest.approx(expected_position_z.value)


def test_try_set_coordinate(
    array_layout_north_instance,
    array_layout_south_instance,
    tmp_test_directory,
    run_context,
):
    manual_xx_north = [-70.99, -35.38, 75.22, 30.78, -211.61, -153.34]
    manual_yy_north = [-52.08, 66.14, 50.45, -64.51, 5.67, 169.04]

    manual_xx_south = [-20.63, 80.04, -19.39, -105.06, 0.00, 1.45]
    manual_yy_south = [-64.84, -0.77, 65.22, 1.15, 0.00, 151.07]

    def test_one_site(instance, test_file, manual_xx, manual_yy):
        table = data_reader.read_table_from_file(test_file, validate=False)
        for step, row in enumerate(table[:6]):
            tel = instance._load_telescope_names(row)
            instance._try_set_coordinate(row, tel, table, "ground", "position_x", "position_y")
            assert pytest.approx(tel.crs["ground"]["xx"]["value"], 0.1) == manual_xx[step]
            assert pytest.approx(tel.crs["ground"]["yy"]["value"], 0.1) == manual_yy[step]

        del table["telescope_name"]
        for step, row in enumerate(table[:6]):
            with pytest.raises(
                InvalidTelescopeListFileError,
                match="Missing required row with telescope_name or asset_code/sequence_number",
            ):
                instance._load_telescope_names(row)

    north_file = _write_ground_position_table(
        tmp_test_directory,
        "north.ecsv",
        [f"LSTN-{index:02d}" for index in range(1, 7)],
        np.array(manual_xx_north),
        np.array(manual_yy_north),
    )
    south_file = _write_ground_position_table(
        tmp_test_directory,
        "south.ecsv",
        [f"LSTS-{index:02d}" for index in range(1, 7)],
        np.array(manual_xx_south),
        np.array(manual_yy_south),
    )
    test_one_site(array_layout_north_instance, north_file, manual_xx_north, manual_yy_north)
    test_one_site(array_layout_south_instance, south_file, manual_xx_south, manual_yy_south)


def test_getitem(model_version, tmp_test_directory, run_context):
    telescope_list_file = _write_ground_position_table(
        tmp_test_directory,
        "north.ecsv",
        ["LSTN-01"],
        np.array([0.0]),
        np.array([0.0]),
    )
    layout = ArrayLayout(
        context=run_context,
        telescope_list_file=telescope_list_file,
        model_version=model_version,
        site="North",
    )

    assert layout[0].name == "LSTN-01"


def test_export_telescope_list_table(
    model_version,
    tmp_test_directory,
    run_context,
):
    ground_file = _write_ground_position_table(
        tmp_test_directory,
        "south-ground.ecsv",
        ["MSTS-01", "SSTS-01"],
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
    )
    utm_file = _write_utm_position_table(
        tmp_test_directory,
        "south-utm.ecsv",
        ["MSTS-01"],
    )
    layout = ArrayLayout(
        context=run_context,
        site="South",
        model_version=model_version,
        telescope_list_file=ground_file,
    )
    table = layout.export_telescope_list_table(crs_name="ground")
    assert isinstance(table, QTable)

    assert "telescope_name" in table.colnames
    assert "geo_code" in table.colnames
    assert "position_z" in table.colnames
    assert "sequence_number" not in table.colnames

    layout_utm = ArrayLayout(
        context=run_context,
        site="South",
        model_version=model_version,
        telescope_list_file=utm_file,
    )
    table_utm = layout_utm.export_telescope_list_table(crs_name="utm")
    assert "asset_code" in table_utm.colnames
    assert "sequence_number" in table_utm.colnames
    assert "geo_code" in table_utm.colnames
    assert "telescope_name" not in table_utm.colnames

    layout_utm._telescope_list = []
    try:
        layout_utm.export_telescope_list_table(crs_name="utm")
    except IndexError:
        pytest.fail("IndexError raised")


def test_export_one_telescope_as_json(model_version, tmp_test_directory, run_context):
    ground_file = _write_ground_position_table(
        tmp_test_directory, "south-one.ecsv", ["MSTS-01"], np.array([5.0]), np.array([6.0])
    )
    layout = ArrayLayout(
        context=run_context,
        site="South",
        model_version=model_version,
        telescope_list_file=ground_file,
    )

    ground_record = layout.export_one_telescope_as_json(
        crs_name="ground", parameter_version="2.0.0"
    )
    assert ground_record["parameter"] == "telescope.position"
    assert ground_record["instrument"] == "MSTS-01"
    assert ground_record["parameter_version"] == "2.0.0"
    assert ground_record["value"]["authoritative"] == "ground"
    assert ground_record["value"]["ground"]["x"] == {"value": pytest.approx(5.0), "unit": "m"}
    assert ground_record["value"]["utm"]["reference_point"] == "ground_level"

    utm_record = layout.export_one_telescope_as_json(crs_name="utm")
    assert utm_record["value"]["authoritative"] == "utm"

    with pytest.raises(ValueError, match=r"Unsupported coordinate system: mercator"):
        layout.export_one_telescope_as_json(crs_name="mercator")

    two_telescopes = _write_ground_position_table(
        tmp_test_directory,
        "south-two.ecsv",
        ["MSTS-01", "SSTS-01"],
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
    )
    layout_two = ArrayLayout(
        context=run_context,
        site="South",
        model_version=model_version,
        telescope_list_file=two_telescopes,
    )
    with pytest.raises(ValueError, match=r"Only one telescope can be exported to json"):
        layout_two.export_one_telescope_as_json(crs_name="ground")


def test_export_one_telescope_as_json_keeps_authoritative_system_of_json_input(
    model_version, tmp_test_directory, run_context
):
    utm_file = _write_position_json(tmp_test_directory, "utm-input.json", "utm", "MSTS-01")
    layout = ArrayLayout(
        context=run_context,
        site="South",
        model_version=model_version,
        telescope_list_file=utm_file,
    )
    record = layout.export_one_telescope_as_json(crs_name="ground", parameter_version="2.0.0")
    assert record["value"]["authoritative"] == "utm"


def test_read_table_from_json_file(model_version, tmp_test_directory, run_context):
    ground_table_file = _write_position_json(tmp_test_directory, "ground.json", "ground", "MSTS-01")
    layout = ArrayLayout(
        context=run_context,
        site="South",
        model_version=model_version,
        telescope_list_file=ground_table_file,
    )
    ground_table = layout._read_table_from_json_file(ground_table_file)
    assert isinstance(ground_table, QTable)
    assert "position_x" in ground_table.colnames
    assert ground_table["position_y"][0].value == pytest.approx(2.0)

    utm_table_file = _write_position_json(tmp_test_directory, "utm.json", "utm", "MSTS-01")
    utm_table = layout._read_table_from_json_file(utm_table_file)
    assert isinstance(utm_table, QTable)
    assert "utm_north" in utm_table.colnames
    assert utm_table["altitude"][0].value == pytest.approx(3.0)
