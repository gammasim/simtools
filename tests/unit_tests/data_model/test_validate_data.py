#!/usr/bin/python3

import logging
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from astropy import units as u
from astropy.table import Column, Table
from astropy.utils.diff import report_diff_values

from simtools.constants import SCHEMA_PATH
from simtools.data_model import validate_data
from simtools.io import ascii_handler

logger = logging.getLogger()

mirror_2f_schema_file = SCHEMA_PATH / "input/MST_mirror_2f_measurements.schema.yml"


@pytest.mark.parametrize(
    ("entry", "value", "valid"),
    [
        ({"type": "string", "allowed_values": ["Gauss"]}, "gAuSs", True),
        (
            {"type": "string", "allowed_values": ["Gauss"], "case_sensitive": False},
            "GAUSS",
            True,
        ),
        ({"allowed_values": ["Gauss"], "case_sensitive": True}, "Gauss", True),
        ({"allowed_values": ["Gauss"], "case_sensitive": True}, "gauss", False),
        ({"allowed_values": ["Gauss"]}, "other", False),
        ({"allowed_values": [1, "Gauss"]}, 1, True),
        ({"type": "string", "allowed_values": [1, "Gauss"]}, "GAUSS", True),
        ({"allowed_values": [1, "Gauss"]}, 2, False),
        ({"type": "file", "allowed_values": ["Model.DAT"]}, "model.dat", False),
        ({"type": "file", "allowed_values": ["Model.DAT"]}, "Model.DAT", True),
        ({"type": "string"}, "anything", True),
    ],
)
def test_allowed_values_case_sensitivity(entry, value, valid):
    """Compare string choices according to the schema without changing other types."""
    validator = validate_data.DataValidator()
    validator._data_description = [entry]

    if valid:
        validator._check_allowed_values(value, 0)
    else:
        with pytest.raises(ValueError, match="is not in allowed values"):
            validator._check_allowed_values(value, 0)


def test_validate_data_file_without_file_name_raises():
    """A validator without a data file name fails with an actionable error."""
    validator = validate_data.DataValidator()

    with pytest.raises(ValueError, match="No data file name to validate"):
        validator.validate_data_file()


def _write_mirror_file(tmp_test_directory):
    mirror_table = Table(
        {
            "mirror_panel_id": ["1"],
            "mirror_curvature_radius": [100.0] * u.cm,
            "psf": [1.0] * u.cm,
            "psf_opt": [0.8] * u.cm,
        }
    )
    mirror_file_path = Path(tmp_test_directory) / "mirror_measurement.ecsv"
    mirror_table.write(mirror_file_path, format="ascii.ecsv", overwrite=True)
    return mirror_file_path


@pytest.fixture
def reference_columns():
    """Return a test reference data column definition."""
    return [
        {
            "name": "wavelength",
            "description": "wavelength",
            "required": True,
            "unit": "nm",
            "type": "double",
            "required_range": {"unit": "nm", "min": 300, "max": 700},
            "input_processing": ["remove_duplicates", "sort"],
        },
        {
            "name": "qe",
            "description": "average quantum or photon detection efficiency",
            "required": True,
            "unit": "dimensionless",
            "type": "double",
            "allowed_range": {"unit": "unitless", "min": 0.0, "max": 1.0},
        },
        {
            "name": "position_x",
            "description": "x position",
            "required": False,
            "unit": "m",
            "type": "double",
            "allowed_range": {"unit": "m", "min": 0.0, "max": 1.0},
            "input_processing": ["allow_nan"],
        },
        {
            "name": "position_y",
            "description": "y position",
            "required": False,
            "unit": "m",
            "type": "double",
            "allowed_range": {"unit": "m", "min": 0.0, "max": 1.0},
            "input_processing": ["allow_nan"],
        },
        {
            "name": "abc",
            "description": "not required",
            "required": False,
            "unit": "kg",
            "type": "double",
            "allowed_range": {"unit": "kg", "min": 0.0, "max": 100.0},
        },
        {
            "name": "no_units",
            "description": "not required",
            "required": False,
            "type": "double",
        },
    ]


@pytest.fixture
def reference_columns_name():
    """Test reference data column definition with columns named col0, col1, col3."""
    return [
        {
            "name": "col0",
        },
        {
            "name": "col1",
        },
        {
            "name": "col2",
        },
    ]


def test_validate_and_transform(caplog, mocker, tmp_test_directory):
    data_validator = validate_data.DataValidator()
    # no input file defined
    with caplog.at_level(logging.ERROR):
        with pytest.raises(TypeError):
            data_validator.validate_and_transform()
    assert "No data or data table to validate" in caplog.text

    data_validator.data_file_name = _write_mirror_file(tmp_test_directory)
    data_validator.schema_file_name = mirror_2f_schema_file
    with caplog.at_level(logging.INFO):
        _table = data_validator.validate_and_transform()
        assert isinstance(_table, Table)
    assert "Validating tabled data from:" in caplog.text


def test_sort_data(reference_columns, caplog):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    table_1 = Table()
    table_1["wavelength"] = Column([300.0, 350.0, 315.0], unit="nm", dtype="float32")
    table_1["qe"] = Column([0.1, 0.5, 0.2], dtype="float32")

    table_sorted = Table()
    table_sorted["wavelength"] = Column([300.0, 315.0, 350.0], unit="nm", dtype="float32")
    table_sorted["qe"] = Column([0.1, 0.2, 0.5], dtype="float32")

    table_reverse_sorted = Table()
    table_reverse_sorted["wavelength"] = Column([350.0, 315.0, 300.0], unit="nm", dtype="float32")
    table_reverse_sorted["qe"] = Column([0.5, 0.2, 0.1], dtype="float32")

    data_validator.data_table = table_1
    data_validator._sort_data()

    identical_sorted = report_diff_values(
        data_validator.data_table, table_sorted, fileobj=sys.stdout
    )

    data_validator.data_table = None
    with caplog.at_level(logging.ERROR):
        with pytest.raises(AttributeError):
            data_validator._sort_data()
    assert "No data table defined for sorting" in caplog.text

    reverse_sorted_data_columns = reference_columns
    reverse_sorted_data_columns[0]["input_processing"] = ["remove_duplicates", "reversesort"]
    data_validator_reverse = validate_data.DataValidator()
    data_validator_reverse._data_description = reverse_sorted_data_columns

    data_validator_reverse.data_table = table_1
    data_validator_reverse._sort_data()

    identical_reverse_sorted = report_diff_values(
        data_validator_reverse.data_table, table_reverse_sorted, fileobj=sys.stdout
    )

    assert identical_sorted
    assert identical_reverse_sorted

    data_validator_reverse.data_table = None
    with caplog.at_level(logging.ERROR):
        with pytest.raises(AttributeError):
            data_validator_reverse._sort_data()
    assert "No data table defined for sorting" in caplog.text


def test_check_data_for_duplicates(reference_columns):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    table_unique = Table()
    table_unique["wavelength"] = Column([300.0, 350.0], unit="nm", dtype="float32")
    table_unique["qe"] = Column([0.1, 0.5], dtype="float32")

    table_1 = Table()
    table_1["wavelength"] = Column([300.0, 350.0, 350.0], unit="nm", dtype="float32")
    table_1["qe"] = Column([0.1, 0.5, 0.5], dtype="float32")

    data_validator.data_table = table_1
    data_validator._check_data_for_duplicates()

    identical_1 = report_diff_values(data_validator.data_table, table_unique, fileobj=sys.stdout)

    assert identical_1

    table_2 = Table()
    table_2["wavelength"] = Column([300.0, 315.0, 350.0], unit="nm", dtype="float32")
    table_2["qe"] = Column([0.1, 0.5, 0.5], dtype="float32")

    data_validator.data_table = table_2
    data_validator._check_data_for_duplicates()

    not_identical = report_diff_values(data_validator.data_table, table_2, fileobj=sys.stdout)

    assert not_identical

    table_3 = Table()
    table_3["wavelength"] = Column([300.0, 350.0, 350.0], unit="nm", dtype="float32")
    table_3["qe"] = Column([0.1, 0.5, 0.8], dtype="float32")

    data_validator.data_table = table_3
    with pytest.raises(ValueError, match=r"^Failed removal of duplication for column"):
        data_validator._check_data_for_duplicates()


def test_check_range(reference_columns, caplog):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    col_1 = Column(name="qe", data=[0.1, 0.5], dtype="float32")
    data_validator._check_range(col_1.name, col_1.min(), col_1.max(), "allowed_range")
    col_w = Column(name="wavelength", data=[250.0, 750.0], dtype="float32")
    data_validator._check_range(col_w.name, col_w.min(), col_w.max(), "required_range")

    col_2 = Column(name="key_error", data=[0.1, 0.5], dtype="float32")
    with pytest.raises(IndexError):
        data_validator._check_range(col_2.name, col_2.min(), col_2.max(), "allowed_range")

    col_3 = Column(name="qe", data=[0.1, 5.00], dtype="float32")
    with pytest.raises(ValueError, match=r"Value for column 'qe' out of range"):
        data_validator._check_range(col_3.name, col_3.min(), col_3.max(), "allowed_range")
    col_3 = Column(name="qe", data=[-0.1, 0.5], dtype="float32")
    with pytest.raises(ValueError, match=r"^Value for column 'qe' out of range"):
        data_validator._check_range(col_3.name, col_3.min(), col_3.max(), "allowed_range")

    # a range that is not defined in the schema is not checked
    data_validator._check_range(col_3.name, col_3.min(), col_3.max(), "failed_range")


def test_check_and_convert_units_with_errors(reference_columns):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    table_2 = Table()
    table_2["wavelength"] = Column([300.0, 350.0], unit="nm", dtype="float32")
    table_2["wrong_column"] = Column([0.1, 0.5], dtype="float32")

    with pytest.raises(IndexError):
        data_validator._check_and_convert_units(
            table_2["wrong_column"], unit=None, col_name="wrong_column"
        )

    table_3 = Table()
    table_3["wavelength"] = Column([300.0, 350.0], unit="kg", dtype="float32")

    for col_name in table_3.colnames:
        with pytest.raises(u.core.UnitConversionError):
            data_validator._check_and_convert_units(table_3[col_name], unit=None, col_name=col_name)


def test_check_and_convert_units_integer_arrays(reference_columns):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    data_validator._data_description[0]["type"] = ["int", "int"]
    assert data_validator._check_and_convert_units(
        [300, 350], unit=["nm", "nm"], col_name="wavelength"
    ) == ([300, 350], "nm")
    data_validator._data_description[0]["type"] = ["int", "int"]
    assert data_validator._check_and_convert_units(
        [300, 350], unit=["nm", None], col_name="wavelength"
    ) == ([300, 350], "nm")


def test_get_data_description(reference_columns, reference_columns_name):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    assert isinstance(data_validator._get_data_description("wavelength"), dict)

    _entry = data_validator._get_data_description("wavelength")
    assert _entry["name"] == "wavelength"

    with pytest.raises(IndexError):
        data_validator._get_data_description("wrong_column")

    assert data_validator._get_data_description("wavelength", status_test=True)
    assert not data_validator._get_data_description("wrong_column", status_test=True)

    data_validator._data_description = reference_columns_name

    assert isinstance(data_validator._get_data_description("col1"), dict)

    with pytest.raises(IndexError):
        data_validator._get_data_description("col3")

    assert data_validator._get_data_description("col1", status_test=True)

    assert data_validator._get_data_description("col1") == {"name": "col1"}

    with pytest.raises(IndexError):
        data_validator._get_data_description(100)


def test_check_data_type(reference_columns, caplog):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    with caplog.at_level(logging.DEBUG):
        assert data_validator._check_data_type(np.dtype("double"), "wavelength") is None

    with caplog.at_level(logging.ERROR):
        with pytest.raises(TypeError):
            data_validator._check_data_type(np.dtype("float32"), "wavelength")
        assert (
            "Invalid data type in column 'wavelength'. Expected type 'double', found 'float32'"
            in caplog.text
        )

    # sub types only
    data_validator.check_exact_data_type = False

    # floats
    assert data_validator._check_data_type(np.dtype("float32"), "wavelength") is None
    assert data_validator._check_data_type(np.dtype("int64"), "wavelength") is None

    # ints
    data_validator._data_description[0]["type"] = "int"
    assert data_validator._check_data_type(np.dtype("int64"), "wavelength") is None

    # string types
    data_validator._data_description[0]["type"] = "string"
    assert data_validator._check_data_type(np.dtype("U10"), "wavelength") is None
    data_validator._data_description[0]["type"] = "str"
    assert data_validator._check_data_type(np.dtype("U10"), "wavelength") is None
    data_validator._data_description[0]["type"] = "file"
    assert data_validator._check_data_type(np.dtype("U10"), "wavelength") is None
    assert data_validator._check_data_type(np.array(None).dtype, "wavelength") is None

    # bool types
    data_validator._data_description[0]["type"] = "bool"
    assert data_validator._check_data_type(np.dtype("bool"), "wavelength") is None
    data_validator._data_description[0]["type"] = "boolean"
    assert data_validator._check_data_type(np.dtype("bool"), "wavelength") is None


def test_check_for_not_a_number(reference_columns):
    data_validator = validate_data.DataValidator()
    data_validator._data_description = reference_columns

    assert not (
        data_validator._check_for_not_a_number(
            Column([300.0, 350.0, 315.0], dtype="float32", name="wavelength"), "wavelength"
        )
    )

    assert data_validator._check_for_not_a_number("string", "wavelength")

    error_message = "NaN or Inf values found in data"
    # wavelength does not allow for nan
    with pytest.raises(ValueError, match=rf"{error_message}"):
        data_validator._check_for_not_a_number([np.nan, 350.0, 315.0], "wavelength")
    with pytest.raises(ValueError, match=rf"{error_message}"):
        data_validator._check_for_not_a_number([np.nan, 350.0, np.inf], "wavelength")
    with pytest.raises(ValueError, match=rf"{error_message}"):
        data_validator._check_for_not_a_number([300.0, 350.0, np.inf], "wavelength")

    # position_x allows for nan
    assert not (data_validator._check_for_not_a_number([300.0, 350.0, 315.0], "position_x"))
    assert data_validator._check_for_not_a_number([np.nan, 350.0, 315.0], "position_x")
    assert data_validator._check_for_not_a_number([333.0, np.inf, 315.0], "position_x")

    assert not data_validator._check_for_not_a_number(333.0, "wavelength")
    with pytest.raises(ValueError, match=rf"{error_message}"):
        data_validator._check_for_not_a_number(np.inf, "wavelength")
    with pytest.raises(ValueError, match=rf"{error_message}"):
        data_validator._check_for_not_a_number(np.nan, "wavelength")


# incomplete test
def test_validate_data_files_directory(tmp_test_directory, caplog):
    test_file_1 = tmp_test_directory / "telescope.camera.signal_chain.gain_channels-1.0.0.json"
    test_data_1 = {
        "parameter": "telescope.camera.signal_chain.gain_channels",
        "instrument": "MSTx-NectarCam",
        "parameter_version": "1.0.0",
        "schema_version": "1.0.0",
        "value": ["high_gain", "low_gain"],
    }
    ascii_handler.write_data_to_file(test_data_1, test_file_1)

    with caplog.at_level(logging.INFO):
        validate_data.DataValidator.validate_data_files(file_directory=tmp_test_directory)

    assert "Validated data file" in caplog.text
    assert "gain_channels-1.0.0.json" in caplog.text


def test_validate_data_files_file_name_mismatch(tmp_test_directory):
    test_file = tmp_test_directory / "telescope.position-1.0.0.json"
    ascii_handler.write_data_to_file(
        {
            "parameter": "telescope.camera.signal_chain.gain_channels",
            "parameter_version": "1.0.0",
            "value": ["high_gain", "low_gain"],
        },
        test_file,
    )
    with pytest.raises(ValueError, match="Mismatch: parameter"):
        validate_data.DataValidator.validate_data_files(file_name=test_file)


def test_validate_data_files_invalid_value(tmp_test_directory):
    test_file = tmp_test_directory / "telescope.camera.signal_chain.gain_channels-1.0.0.json"
    ascii_handler.write_data_to_file(
        {
            "parameter": "telescope.camera.signal_chain.gain_channels",
            "parameter_version": "1.0.0",
            "value": 5,
        },
        test_file,
    )
    with pytest.raises(ValueError, match="gain_channels"):
        validate_data.DataValidator.validate_data_files(file_name=test_file)


def test__check_site_and_array_element_consistency():
    data_validator = validate_data.DataValidator()

    data_validator._check_site_and_array_element_consistency("LSTN-01", "North")
    data_validator._check_site_and_array_element_consistency("MSTN-01", "North")
    data_validator._check_site_and_array_element_consistency("SSTS-01", "South")

    with pytest.raises(ValueError, match=r"Site .* and instrument site .* are inconsistent"):
        data_validator._check_site_and_array_element_consistency("LSTN-01", "South")

    with pytest.raises(ValueError, match=r"Site .* and instrument site .* are inconsistent"):
        data_validator._check_site_and_array_element_consistency("SSTS-01", "North")

    data_validator._check_site_and_array_element_consistency(None, "North")
    data_validator._check_site_and_array_element_consistency("LSTN-01", None)
    data_validator._check_site_and_array_element_consistency("OBS-South", "South")

    data_validator._check_site_and_array_element_consistency(["LSTN-01", "LSTN-02"], "North")

    with pytest.raises(ValueError, match=r"Site .* and instrument site .* are inconsistent"):
        data_validator._check_site_and_array_element_consistency(["LSTN-01", "MSTN-01"], "South")


@pytest.mark.parametrize("required_range", [False, True])
def test_empty_table_columns_validate_units_without_value_ranges(required_range):
    validator = validate_data.DataValidator()
    column_description = {
        "name": "distance",
        "required": True,
        "type": "double",
        "unit": "m",
        "allowed_range": {"min": 0, "max": 10},
    }
    if required_range:
        column_description["required_range"] = {"min": 0, "max": 10}
    validator._data_description = [column_description]
    validator.data_table = Table({"distance": Column([], dtype="float64", unit="cm")})
    if required_range:
        with pytest.raises(
            ValueError, match="Empty column 'distance' cannot cover its required range"
        ):
            validator._validate_data_columns()
    else:
        validator._validate_data_columns()
        assert validator.data_table["distance"].unit == u.m
        assert len(validator.data_table) == 0


def test_validate_model_parameter_checks_canonical_descriptor():
    """Model parameter records are validated against the descriptor of their path."""
    record = {
        "parameter": "physics.first_interaction_height",
        "value": {"unit": "m", "value": 0.0},
    }
    assert validate_data.DataValidator.validate_model_parameter(record) is record

    record["value"]["value"] = "not a number"
    with pytest.raises(ValueError, match=r"physics\.first_interaction_height"):
        validate_data.DataValidator.validate_model_parameter(record)


def _write_schema(tmp_test_directory, entries, name="data.schema.yml"):
    """Write a data schema with the given column / value definitions."""
    path = Path(tmp_test_directory) / name
    ascii_handler.write_data_to_file({"schema_version": "0.1.0", "data": entries}, path)
    return path


def _dict_validator(tmp_test_directory, entries, data, **kwargs):
    return validate_data.DataValidator(
        schema_file=_write_schema(tmp_test_directory, entries), data_dict=data, **kwargs
    )


def test_validate_dict_converts_units(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "length", "type": "float64", "unit": "m"}],
        {"value": 150.0, "unit": "m"},
    )
    validator.data_dict["value"] = u.Quantity(150.0, "cm").to_string()
    result = validator.validate_and_transform()
    assert result["value"] == pytest.approx(1.5)
    assert result["unit"] == "m"


def test_validate_dict_wrong_type_raises(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "n", "type": "int64", "unit": "dimensionless"}],
        {"value": 1.5, "unit": "dimensionless"},
    )
    with pytest.raises(TypeError, match="Error validating dictionary"):
        validator.validate_and_transform()


def test_validate_dict_out_of_range_raises(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "x", "type": "float64", "unit": "m", "allowed_range": {"min": 0.0, "max": 1.0}}],
        {"value": 5.0, "unit": "m"},
    )
    with pytest.raises(ValueError, match="out of range"):
        validator.validate_and_transform()


def test_validate_dict_invalid_version_raises(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "x", "type": "float64", "unit": "m"}],
        {"value": 1.0, "unit": "m", "version": "not-a-version"},
    )
    with pytest.raises(ValueError, match="Invalid version string"):
        validator.validate_and_transform()


def test_validate_dict_list_as_strings(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "x", "type": "float64", "unit": "m"}],
        {"value": [1.0, 2.0], "unit": ["m", "m"]},
    )
    result = validator.validate_and_transform(lists_as_strings=True)
    assert result["value"] == "1.0 2.0"
    assert result["unit"] == "m m"


def test_validate_dict_site_and_instrument(tmp_test_directory):
    entries = [{"name": "x", "type": "float64", "unit": "m"}]
    ok = {"value": 1.0, "unit": "m", "instrument": "LSTN-01", "site": "North"}
    assert _dict_validator(tmp_test_directory, entries, dict(ok)).validate_and_transform()
    site_parameter = {"value": 1.0, "unit": "m", "instrument": "North", "site": "North"}
    assert _dict_validator(tmp_test_directory, entries, site_parameter).validate_and_transform()
    wrong = {"value": 1.0, "unit": "m", "instrument": "LSTN-01", "site": "South"}
    with pytest.raises(ValueError, match="inconsistent"):
        _dict_validator(tmp_test_directory, entries, wrong).validate_and_transform()


def test_validate_model_parameter_list_from_strings(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "x", "type": "float64", "unit": "m"}],
        {"value": "1.0 2.0 3.0", "unit": "m"},
    )
    result = validator.validate_and_transform(is_model_parameter=True)
    assert result["value"] == [1.0, 2.0, 3.0]


def test_validate_model_parameter_heterogeneous_list(tmp_test_directory):
    entries = [
        {"name": "a", "type": "float64", "unit": "m"},
        {"name": "b", "type": "int64", "unit": "dimensionless"},
    ]
    good = _dict_validator(
        tmp_test_directory, entries, {"value": [1.5, 2], "unit": ["m", "dimensionless"]}
    )
    assert good.validate_and_transform(is_model_parameter=True)["value"] == [1.5, 2]

    wrong_type = _dict_validator(
        tmp_test_directory, entries, {"value": [1.5, 2.5], "unit": ["m", "dimensionless"]}
    )
    with pytest.raises(TypeError, match="heterogeneous list"):
        wrong_type.validate_and_transform(is_model_parameter=True)

    wrong_length = _dict_validator(
        tmp_test_directory, entries, {"value": [1.5, 2, 3], "unit": ["m", "dimensionless", None]}
    )
    with pytest.raises(TypeError, match="heterogeneous list"):
        wrong_length.validate_and_transform(is_model_parameter=True)


def test_validate_model_parameter_homogeneous_list_type_mismatch(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "n", "type": "int64", "unit": "dimensionless"}],
        {"value": [1, 2.5], "unit": ["dimensionless", "dimensionless"]},
    )
    with pytest.raises(TypeError, match="Error validating"):
        validator.validate_and_transform(is_model_parameter=True)


def test_validate_model_parameter_type_list_in_data(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "a", "type": "float64", "unit": "m"}, {"name": "b", "type": "float64"}],
        {"value": [1.0, 2.0], "unit": ["m", None], "type": ["float64", "float64"]},
    )
    assert validator._uses_per_element_type_validation(True) is False
    validator._data_description = validator._read_validation_schema(validator.schema_file_name)
    assert validator._uses_per_element_type_validation(True) is True
    assert validator._uses_per_element_type_validation(False) is False


def test_validate_dict_value_with_json_schema(tmp_test_directory):
    entries = [
        {
            "name": "settings",
            "type": "dict",
            "json_schema": {"type": "object", "required": ["a"]},
        }
    ]
    valid = {"value": {"a": 1}, "unit": None}
    assert _dict_validator(tmp_test_directory, entries, valid).validate_and_transform(
        is_model_parameter=True
    )["value"] == {"a": 1}
    with pytest.raises(jsonschema.ValidationError, match="required"):
        _dict_validator(
            tmp_test_directory, entries, {"value": {"b": 1}, "unit": None}
        ).validate_and_transform(is_model_parameter=True)


def test_validate_dict_json_array_stays_list(tmp_test_directory):
    entries = [{"name": "rows", "type": "dict", "json_schema": {"type": "array"}}]
    validator = _dict_validator(
        tmp_test_directory, entries, {"value": [{"a": 1}, {"a": 2}], "unit": None}
    )
    validator._data_description = validator._read_validation_schema(validator.schema_file_name)
    validator._assign_validated_values([{"a": 1}, {"a": 2}], [None, None])
    assert validator.data_dict["value"] == [{"a": 1}, {"a": 2}]


def test_get_value_and_units_unconvertible_value(tmp_test_directory):
    validator = _dict_validator(
        tmp_test_directory,
        [{"name": "x", "type": "float64", "unit": "m"}],
        {"value": None, "unit": "m"},
    )
    assert validator._get_value_and_units_as_lists() == ([None], ["m"])


def test_read_validation_schema_errors(tmp_test_directory):
    validator = validate_data.DataValidator()
    with pytest.raises(TypeError, match="No validation schema file"):
        validator._read_validation_schema(None)
    schema_file = _write_schema(tmp_test_directory, [{"name": "x", "type": "float64"}])
    with pytest.raises(ValueError, match=r"Schema version 9\.9\.9 not found"):
        validator._read_validation_schema(schema_file, "9.9.9")
    no_data = Path(tmp_test_directory) / "no_data.schema.yml"
    ascii_handler.write_data_to_file({"schema_version": "0.1.0", "other": 1}, no_data)
    with pytest.raises(KeyError, match="Error reading validation schema"):
        validator._read_validation_schema(no_data)


def test_validate_table_from_schema_columns(tmp_test_directory):
    schema_file = _write_schema(
        tmp_test_directory,
        [
            {
                "table_columns": [
                    {"name": "x", "required": True, "unit": "m", "type": "float64"},
                    {"name": "y", "unit": "m", "type": "float64"},
                ]
            }
        ],
    )
    table = Table({"x": [3.0, 1.0] * u.cm, "y": [1.0, 2.0] * u.m, "extra": ["a", "b"]})
    result = validate_data.DataValidator(
        schema_file=schema_file, data_table=table, check_exact_data_type=False
    ).validate_and_transform()
    assert result["x"].unit == u.m
    assert result["x"][0] == pytest.approx(0.03)

    with pytest.raises(KeyError, match="Missing required column x"):
        validate_data.DataValidator(
            schema_file=schema_file, data_table=Table({"y": [1.0]}), check_exact_data_type=False
        ).validate_and_transform()


def test_validate_table_without_table_columns_is_unchanged(tmp_test_directory):
    schema_file = _write_schema(tmp_test_directory, [{"name": "x"}])
    table = Table({"x": [1.0]})
    result = validate_data.DataValidator(schema_file=schema_file, data_table=table)
    assert result.validate_and_transform() is table


def test_validate_table_with_empty_schema_raises(tmp_test_directory, caplog):
    schema_file = _write_schema(tmp_test_directory, [])
    validator = validate_data.DataValidator(schema_file=schema_file, data_table=Table({"x": [1]}))
    with caplog.at_level(logging.ERROR), pytest.raises(IndexError):
        validator.validate_and_transform()
    assert "Error reading validation schema" in caplog.text


def test_validate_data_files_without_input_does_nothing():
    assert validate_data.DataValidator.validate_data_files() is None


def test_validate_data_files_with_schema_file(tmp_test_directory, caplog):
    schema_file = _write_schema(tmp_test_directory, [{"name": "x", "type": "float64", "unit": "m"}])
    data_file = Path(tmp_test_directory) / "values.json"
    ascii_handler.write_data_to_file({"value": 1.0, "unit": "m"}, data_file)
    with caplog.at_level(logging.INFO):
        validate_data.DataValidator.validate_data_files(
            file_name=data_file,
            is_model_parameter=False,
            schema_file=schema_file,
            check_exact_data_type=False,
        )
    assert f"Validated data file {data_file}" in caplog.text


def test_validate_data_files_canonical_model_parameter(tmp_test_directory, caplog):
    data_file = Path(tmp_test_directory) / "physics.first_interaction_height-1.0.0.json"
    ascii_handler.write_data_to_file(
        {
            "parameter": "physics.first_interaction_height",
            "parameter_version": "1.0.0",
            "value": {"value": 0.0, "unit": "m"},
        },
        data_file,
    )
    with caplog.at_level(logging.INFO):
        validate_data.DataValidator.validate_data_files(
            file_name=data_file, is_model_parameter=True
        )
    assert "for parameter physics.first_interaction_height" in caplog.text


def test_validate_parameter_and_file_name_warns_without_version(tmp_test_directory, caplog):
    data_file = Path(tmp_test_directory) / "physics.first_interaction_height.json"
    ascii_handler.write_data_to_file({"parameter": "physics.first_interaction_height"}, data_file)
    validator = validate_data.DataValidator(data_file=data_file)
    with caplog.at_level(logging.WARNING):
        validator.validate_data_file(is_model_parameter=True)
    assert "has no parameter version" in caplog.text

    ascii_handler.write_data_to_file(
        {"parameter": "physics.first_interaction_height", "parameter_version": "2.0.0"}, data_file
    )
    with pytest.raises(ValueError, match="Mismatch: version"):
        validate_data.DataValidator(data_file=data_file).validate_data_file(is_model_parameter=True)


def test_sort_data_without_table_raises(caplog):
    validator = validate_data.DataValidator()
    validator._data_description = [{"name": "x", "input_processing": ["reversesort"]}]
    with caplog.at_level(logging.ERROR), pytest.raises(AttributeError):
        validator._sort_data()
    assert "No data table defined for sorting" in caplog.text


def test_get_data_description_column_name_missing(caplog):
    validator = validate_data.DataValidator()
    validator._data_description = [{"name": "a"}, {"name": "b"}]
    assert validator._get_data_description("col1") == {"name": "b"}
    assert validator._get_data_description(5, status_test=True) is False
    with caplog.at_level(logging.ERROR), pytest.raises(IndexError, match="not found"):
        validator._get_data_description("missing")
    assert "not found in reference column definition" in caplog.text


def test_check_site_and_instrument_consistency_with_lists():
    validator = validate_data.DataValidator()
    validator._check_site_and_array_element_consistency(None, "North")
    validator._check_site_and_array_element_consistency("OBS-North", "South")
    validator._check_site_and_array_element_consistency(["LSTN-01", "MSTN-01"], ["North"])
    with pytest.raises(ValueError, match="inconsistent"):
        validator._check_site_and_array_element_consistency(["LSTN-01"], ["South"])


def test_check_data_type_mismatch_logs_error(caplog):
    validator = validate_data.DataValidator()
    validator._data_description = [{"name": "x", "type": "int64"}]
    with caplog.at_level(logging.ERROR), pytest.raises(TypeError):
        validator._check_data_type(np.dtype("float64"), "x")
    assert "Invalid data type in column 'x'" in caplog.text


def test_schema_type_list_without_description():
    validator = validate_data.DataValidator(data_dict={"type": ["float64"]})
    validator._data_description = []
    assert validator._get_schema_type_list() == []
    assert validator._uses_per_element_type_validation(True) is True
