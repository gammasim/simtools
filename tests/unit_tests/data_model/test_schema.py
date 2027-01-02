#!/usr/bin/python3

import logging
import urllib.error
from pathlib import Path

import jsonschema
import pytest
import yaml
from astropy.table import Table
from packaging.specifiers import InvalidSpecifier

from simtools.constants import (
    MODEL_PARAMETER_SCHEMA_PATH,
    SCHEMA_PATH,
    SCHEMA_URL_BASE,
    SCHEMA_URL_PATH,
)
from simtools.data_model import schema
from simtools.io import ascii_handler

_INTEGRATION_CONFIG_FILES = sorted(
    (Path(__file__).parents[2] / "integration_tests" / "config").glob("*.yml")
)


def test_common_instrument_name_pattern_accepts_flashcam_dc():
    """The DC calibration device is a valid model instrument name."""
    definitions = yaml.safe_load((SCHEMA_PATH / "common_definitions.schema.yml").read_text())
    name_schema = definitions["$defs"]["telescope_name_pattern"]
    jsonschema.Draft6Validator(name_schema).validate("MSFx-FlashCam-DC")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft6Validator(name_schema).validate("MSFx-FlashCam-unknown")


@pytest.mark.parametrize("version", ["0.1.0", "0.2.0", "0.3.0"])
@pytest.mark.parametrize("case_sensitive", [True, False])
def test_model_parameter_metaschema_accepts_case_sensitive(version, case_sensitive):
    """Metaschema versions accept a boolean case-comparison option."""
    metaschema = schema.load_schema(
        SCHEMA_PATH / "model_parameter_and_data_schema.metaschema.yml", version
    )
    parameter_schema = schema.get_model_parameter_schema("flasher_angular_distribution", "0.1.0")
    parameter_schema["data"][0]["case_sensitive"] = case_sensitive

    jsonschema.Draft6Validator(metaschema).validate(parameter_schema)

    parameter_schema["data"][0]["case_sensitive"] = "yes"
    with pytest.raises(jsonschema.ValidationError, match="not valid under any"):
        jsonschema.Draft6Validator(metaschema).validate(parameter_schema)


def test_metaschema_validates_incompatible_tags():
    """Simulator tag exclusions are strings in the current metaschema."""
    metaschema = schema.load_schema(
        SCHEMA_PATH / "model_parameter_and_data_schema.metaschema.yml", "0.3.0"
    )
    parameter_schema = schema.get_model_parameter_schema("fadc_pulse_shape", "0.4.0")
    parameter_schema.pop("plot_configuration")
    jsonschema.Draft6Validator(metaschema).validate(parameter_schema)
    parameter_schema["simulation_software"][0]["incompatible_tags"] = [42]
    with pytest.raises(jsonschema.ValidationError, match="not of type 'string'"):
        jsonschema.Draft6Validator(metaschema).validate(parameter_schema)


def test_get_parameter_type_and_unit_from_schema():
    assert (
        schema.get_parameter_attribute_from_schema("mirror_focal_length", "0.1.0", "type")
        == "float64"
    )
    assert (
        schema.get_parameter_attribute_from_schema("mirror_focal_length", "0.1.0", "unit") == "cm"
    )

    assert (
        schema.get_parameter_attribute_from_schema("illuminator_tower_height", "0.1.0", "type")
        == "float64"
    )
    assert (
        schema.get_parameter_attribute_from_schema("illuminator_tower_height", "0.1.0", "unit")
        == "m"
    )

    assert schema.get_parameter_attribute_from_schema("flasher_pulse_shape", "0.2.0", "type") == [
        "string",
        "float64",
        "float64",
    ]
    assert schema.get_parameter_attribute_from_schema("flasher_pulse_shape", "0.2.0", "unit") == [
        None,
        "ns",
        "ns",
    ]


def testget_parameter_attribute_from_schema_with_dict_data(mocker):
    """Test helper handles schema entries where data is represented as a dict."""
    mocker.patch(
        "simtools.data_model.schema.get_model_parameter_schema",
        return_value={"data": {"type": "float64", "unit": "dimensionless"}},
    )

    assert schema.get_parameter_attribute_from_schema("dummy", "0.1.0", "type") == "float64"
    assert schema.get_parameter_attribute_from_schema("dummy", "0.1.0", "unit") is None


def testget_parameter_attribute_from_schema_with_invalid_data_type(mocker):
    """Test helper returns None for unsupported data structures."""
    mocker.patch(
        "simtools.data_model.schema.get_model_parameter_schema",
        return_value={"data": "invalid"},
    )

    assert schema.get_parameter_attribute_from_schema("dummy", "0.1.0", "type") is None


def test_validate_dict_using_schema(tmp_test_directory, caplog):
    with caplog.at_level(logging.WARNING):
        schema.validate_dict_using_schema(None, None)
    assert "No schema provided for validation of" in caplog.text

    sample_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
        "meta_schema_url": "string",
        "required": ["name", "age"],
    }

    schema_file = Path(tmp_test_directory) / "schema.yml"
    with open(schema_file, "w", encoding="utf-8") as f:
        yaml.dump(sample_schema, f)

    # sample data dictionary to be validated
    data = {"name": "John", "age": 30}

    schema.validate_dict_using_schema(data, schema_file, offline=True)

    invalid_data = {"name": "Alice", "age": "Thirty"}
    with pytest.raises(jsonschema.exceptions.ValidationError):
        schema.validate_dict_using_schema(invalid_data, schema_file)


@pytest.mark.parametrize(
    "window_parameters",
    [
        {
            "shape": "sphere",
            "radius_of_curvature": {"value": 350.0, "unit": "cm"},
            "thickness": {"value": 0.5, "unit": "cm"},
            "aperture_diameter": {"value": 235.15, "unit": "cm"},
            "outer_diameter": {"value": 250.34, "unit": "cm"},
            "flange_offset": {"value": 2.0, "unit": "cm"},
        },
        {
            "shape": "sphere",
            "radius_of_curvature": {"value": 350.0, "unit": "cm"},
            "thickness": {"value": 0.5, "unit": "cm"},
            "aperture_diameter": {"value": 235.15, "unit": "cm"},
            "outer_diameter": {"value": 250.34, "unit": "cm"},
            "flange_offset": {"value": 2.0, "unit": "cm"},
            "flat_rim": True,
        },
        {
            "shape": "flat",
            "thickness": {"value": 0.5, "unit": "cm"},
            "aperture_diameter": {"value": 235.15, "unit": "cm"},
            "outer_diameter": {"value": 250.34, "unit": "cm"},
            "flange_offset": {"value": 0.0, "unit": "cm"},
        },
        {
            "shape": "sphere",
            "radius_of_curvature": {"value": 3.5, "unit": "m"},
            "thickness": {"value": 5.0, "unit": "mm"},
            "aperture_diameter": {"value": 2351.5, "unit": "mm"},
            "outer_diameter": {"value": 2.5034, "unit": "m"},
            "flange_offset": {"value": 20.0, "unit": "mm"},
        },
    ],
)
def test_camera_window_parameters_schema_accepts_valid_shapes(window_parameters):
    parameter_schema = schema.get_model_parameter_schema("camera_window_parameters", "0.1.0")
    schema.validate_dict_using_schema(
        window_parameters,
        json_schema=parameter_schema["data"][0]["json_schema"],
        offline=True,
    )


@pytest.mark.parametrize(
    ("window_parameters", "error"),
    [
        (
            {
                "shape": "dome",
                "thickness": {"value": 0.5, "unit": "cm"},
                "aperture_diameter": {"value": 235.15, "unit": "cm"},
                "outer_diameter": {"value": 250.34, "unit": "cm"},
                "flange_offset": {"value": 2.0, "unit": "cm"},
            },
            "not valid under any|not one of",
        ),
        (
            {
                "shape": "sphere",
                "thickness": {"value": 0.5, "unit": "cm"},
                "aperture_diameter": {"value": 235.15, "unit": "cm"},
                "outer_diameter": {"value": 250.34, "unit": "cm"},
                "flange_offset": {"value": 2.0, "unit": "cm"},
            },
            "radius_of_curvature",
        ),
        (
            {
                "shape": "flat",
                "radius_of_curvature": {"value": 350.0, "unit": "cm"},
                "thickness": {"value": 0.5, "unit": "cm"},
                "aperture_diameter": {"value": 235.15, "unit": "cm"},
                "outer_diameter": {"value": 250.34, "unit": "cm"},
                "flange_offset": {"value": 2.0, "unit": "cm"},
            },
            "not valid under any",
        ),
        (
            {
                "shape": "flat",
                "thickness": {"value": 0.5, "unit": "cm"},
                "aperture_diameter": {"value": 235.15, "unit": "cm"},
                "outer_diameter": {"value": 250.34, "unit": "cm"},
                "flange_offset": {"value": 2.0, "unit": "cm"},
                "flat_rim": True,
            },
            "not valid under any",
        ),
        (
            {
                "shape": "sphere",
                "radius_of_curvature": {"value": 350.0, "unit": "cm"},
                "thickness": {"value": 0.5, "unit": "cm"},
                "aperture_diameter": {"value": 235.15, "unit": "cm"},
                "outer_diameter": {"value": 250.34, "unit": "cm"},
                "flange_offset": {"value": 2.0, "unit": "cm"},
                "flat_rim": True,
                "opaque_rim": True,
            },
            "should not be valid under",
        ),
    ],
)
def test_camera_window_parameters_schema_rejects_invalid_shapes(window_parameters, error):
    parameter_schema = schema.get_model_parameter_schema("camera_window_parameters", "0.1.0")
    with pytest.raises(jsonschema.ValidationError, match=error):
        schema.validate_dict_using_schema(
            window_parameters,
            json_schema=parameter_schema["data"][0]["json_schema"],
            offline=True,
        )


@pytest.mark.parametrize(
    ("thickness", "flange_offset", "error"),
    [
        (0.5, {"value": 2.0, "unit": "cm"}, "is not of type 'object'"),
        ({"value": 0.5}, {"value": 2.0, "unit": "cm"}, "'unit' is a required property"),
        ({"value": 0.5, "unit": "deg"}, {"value": 2.0, "unit": "cm"}, "'deg' is not one of"),
        ({"value": 0.0, "unit": "cm"}, {"value": 2.0, "unit": "cm"}, "less than or equal to"),
        ({"value": 0.5, "unit": "cm"}, {"value": -1.0, "unit": "cm"}, "less than the minimum"),
    ],
)
def test_camera_window_parameters_schema_requires_length_quantities(
    thickness, flange_offset, error
):
    parameter_schema = schema.get_model_parameter_schema("camera_window_parameters", "0.1.0")
    window_parameters = {
        "shape": "flat",
        "thickness": thickness,
        "aperture_diameter": {"value": 235.15, "unit": "cm"},
        "outer_diameter": {"value": 250.34, "unit": "cm"},
        "flange_offset": flange_offset,
    }
    with pytest.raises(jsonschema.ValidationError, match=error):
        schema.validate_dict_using_schema(
            window_parameters,
            json_schema=parameter_schema["data"][0]["json_schema"],
            offline=True,
        )


def _output_validation_workflow(*validations):
    """Build a minimal workflow containing composable output validators."""
    return {
        "schema_version": "0.5.0",
        "schema_name": "application_workflow.metaschema",
        "applications": [
            {
                "application": "simtools-test",
                "configuration": {"output_path": "output"},
                "integration_tests": [
                    {
                        "test_outputs": [
                            {
                                "path_descriptor": "output_path",
                                "file": "output.ecsv",
                                "validations": list(validations),
                            }
                        ]
                    }
                ],
            }
        ],
    }


def _valid_output_validation_rule():
    """Build a representative table validator for metaschema tests."""
    return {
        "type": "table",
        "minimum_rows": 1,
        "unique_columns": ["id"],
        "columns": {
            "energy": {
                "range": {"minimum": 1.0, "unit": "GeV"},
            },
        },
    }


@pytest.mark.parametrize("config_file", _INTEGRATION_CONFIG_FILES, ids=lambda path: path.stem)
def test_integration_configs_match_application_workflow_schema(config_file):
    """Validate every maintained integration configuration against its workflow schema."""
    schema.validate_dict_using_schema(
        ascii_handler.collect_data_from_file(config_file),
        schema_file=SCHEMA_PATH / "application_workflow.metaschema.yml",
    )


def _mock_software_version(monkeypatch):
    monkeypatch.setattr(
        "simtools.runtime.software_versions.get_software_version", lambda _: "1.0.0"
    )


@pytest.mark.parametrize(
    "data",
    ["not_a_dict", None, [1, 2, 3], {}, {"deprecated": False}],
    ids=["non-mapping", "none", "list", "empty", "not-deprecated"],
)
def test_validate_deprecation_and_version_accepts_noop_inputs(data, caplog, monkeypatch):
    _mock_software_version(monkeypatch)
    with caplog.at_level(logging.WARNING):
        assert schema.validate_deprecation_and_version(data) is None
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"name": "test_parameter", "deprecated": True}, "Data for test_parameter is deprecated"),
        (
            {"deprecated": True, "deprecation_note": "Use new version instead"},
            "Use new version instead",
        ),
    ],
    ids=["default-note", "custom-note"],
)
def test_validate_deprecation_and_version_warns_for_deprecated_data(
    data, message, caplog, monkeypatch
):
    _mock_software_version(monkeypatch)
    with caplog.at_level(logging.WARNING):
        assert schema.validate_deprecation_and_version(data) is None
    assert message in caplog.text


def test_validate_deprecation_and_version_reports_invalid_constraints(caplog, monkeypatch):
    _mock_software_version(monkeypatch)
    mismatch = {
        "name": "invalid_parameter",
        "simulation_software": [{"name": "simtools", "version": ">=2.0.0"}],
    }
    with pytest.raises(ValueError, match=r"invalid_parameter: version 1\.0\.0"):
        schema.validate_deprecation_and_version(mismatch)

    with pytest.raises(InvalidSpecifier, match=r"Invalid specifier: '>=1.0.0-abc'"):
        schema.validate_deprecation_and_version(
            {"simulation_software": [{"name": "simtools", "version": ">=1.0.0-abc"}]}
        )

    with caplog.at_level(logging.WARNING):
        assert (
            schema.validate_deprecation_and_version(mismatch, ignore_software_version=True) is None
        )
    assert "does not match" in caplog.text


def test_get_schema_file_from_file_metadata(tmp_test_directory):
    test_file = Path(tmp_test_directory) / "test_with_schema.yml"
    metadata = {"ctao": {"product": {"data": {"model": {"url": "https://schema.example.com"}}}}}
    with open(test_file, "w", encoding="utf-8") as f:
        yaml.dump(metadata, f)

    result = schema.get_schema_file_from_file_metadata(test_file)
    assert result == "https://schema.example.com"

    # products written before metaschema 3.0.0 use the "cta" block key
    ecsv_file = Path(tmp_test_directory) / "test_with_schema.ecsv"
    Table(
        rows=[[1]],
        names=["value"],
        meta={"cta": {"product": {"data": {"model": {"url": "https://ecsv-schema.example.com"}}}}},
    ).write(ecsv_file, format="ascii.ecsv")

    result = schema.get_schema_file_from_file_metadata(ecsv_file)
    assert result == "https://ecsv-schema.example.com"

    # Test with non-existent file
    result = schema.get_schema_file_from_file_metadata("non_existent_file.yml")
    assert result is None


def test_validate_schema_from_files(tmp_test_directory, caplog):
    # Create a simple valid data file
    test_file = Path(tmp_test_directory) / "valid_data.yml"
    valid_data = {
        "name": "test_parameter",
        "schema_version": "0.1.0",
        "data": [{"value": 1.0}],
    }
    with open(test_file, "w", encoding="utf-8") as f:
        yaml.dump(valid_data, f)

    # Create a simple schema file
    schema_file = Path(tmp_test_directory) / "simple_schema.yml"
    simple_schema = {
        "schema_version": "0.1.0",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "schema_version": {"type": "string"},
            "data": {"type": "array"},
        },
        "required": ["name", "data"],
    }
    with open(schema_file, "w", encoding="utf-8") as f:
        yaml.dump(simple_schema, f)

    # Test successful validation
    with caplog.at_level(logging.INFO):
        schema.validate_schema_from_files(
            file_directory=tmp_test_directory,
            file_name="valid_data.yml",
            schema_file=schema_file,
            ignore_software_version=True,
        )
    assert "Successful validation of file" in caplog.text

    # Test validation failure
    invalid_file = Path(tmp_test_directory) / "invalid_data.yml"
    invalid_data = {"name": "test_parameter"}
    with open(invalid_file, "w", encoding="utf-8") as f:
        yaml.dump(invalid_data, f)

    with pytest.raises(ValueError, match=r"Validation of file .* failed"):
        schema.validate_schema_from_files(
            file_directory=tmp_test_directory,
            file_name="invalid_data.yml",
            schema_file=schema_file,
            ignore_software_version=True,
        )

    # Test with missing file
    with pytest.raises(FileNotFoundError, match=r"Error reading schema file"):
        schema.validate_schema_from_files(
            file_directory=None,
            file_name="non_existent_file.yml",
            schema_file=schema_file,
        )


def test_get_model_parameter_schema_file():
    schema_file = str(schema.get_model_parameter_schema_file("num_gains"))

    assert str(MODEL_PARAMETER_SCHEMA_PATH / "num_gains.schema.yml") in schema_file

    with pytest.raises(FileNotFoundError, match=r"^Schema file not found:"):
        schema.get_model_parameter_schema_file("not_a_parameter")


def test_get_model_parameter_schema_version():
    most_recent = schema.get_model_parameter_schema_version()
    assert most_recent == "0.4.0"

    assert schema.get_model_parameter_schema_version("0.2.0") == "0.2.0"
    assert schema.get_model_parameter_schema_version("0.1.0") == "0.1.0"

    with pytest.raises(ValueError, match=r"^Schema version 0.0.1 not found in"):
        schema.get_model_parameter_schema_version("0.0.1")


def test_add_array_elements():
    test_dict_1 = {"data": {"InstrumentTypeElement": {"enum": ["LSTN", "MSTN"]}}}
    test_dict_added = schema._add_array_elements("InstrumentTypeElement", test_dict_1)
    assert len(test_dict_added["data"]["InstrumentTypeElement"]["enum"]) > 2
    test_dict_2 = {"data": {"InstrumentTypeElement": {"not_the_right_enum": ["LSTN", "MSTN"]}}}
    test_dict_added_2 = schema._add_array_elements("InstrumentTypeElement", test_dict_2)
    assert len(test_dict_added_2["data"]["InstrumentTypeElement"]["enum"]) > 2


@pytest.mark.parametrize(
    ("data", "software_name"),
    [
        ({"simulation_software": [{"name": "simtools"}]}, "simtools"),
        ({"simulation_software": [{"name": "simtools", "version": None}]}, "simtools"),
        ({"simulation_software": [{"name": "custom_tool", "version": ">=1.0.0"}]}, "custom_tool"),
        ({"simulation_software": [{"name": "other_software", "version": ">=0.2.0"}]}, "simtools"),
    ],
    ids=["missing-version", "none-version", "custom-name", "no-match"],
)
def test_validate_deprecation_and_version_accepts_optional_or_unrelated_constraints(
    data, software_name, monkeypatch
):
    _mock_software_version(monkeypatch)
    assert schema.validate_deprecation_and_version(data, software_name=software_name) is None


def test_extract_schema_url_from_metadata_dict():
    metadata = {"ctao": {"product": {"data": {"model": {"url": "https://schema.example.com"}}}}}
    result = schema._extract_schema_url_from_metadata_dict(metadata)
    assert result == "https://schema.example.com"

    # Older products use the "cta" block key
    metadata = {"cta": {"product": {"data": {"model": {"url": "https://legacy.example.com"}}}}}
    result = schema._extract_schema_url_from_metadata_dict(metadata)
    assert result == "https://legacy.example.com"

    # Test with CTA uppercase and explicit observatory parameter
    metadata = {"CTA": {"product": {"data": {"model": {"url": "https://schema2.example.com"}}}}}
    result = schema._extract_schema_url_from_metadata_dict(metadata, observatory="CTA")
    assert result == "https://schema2.example.com"

    # Test with custom observatory
    metadata = {
        "veritas": {"product": {"data": {"model": {"url": "https://veritas-schema.example.com"}}}}
    }
    result = schema._extract_schema_url_from_metadata_dict(metadata, observatory="veritas")
    assert result == "https://veritas-schema.example.com"

    # Test with no URL
    metadata = {"ctao": {"product": {}}}
    result = schema._extract_schema_url_from_metadata_dict(metadata)
    assert result is None

    # Test with empty metadata
    result = schema._extract_schema_url_from_metadata_dict({})
    assert result is None


def test_get_schema_file_name(tmp_test_directory):
    # Test with schema_file provided
    result = schema._get_schema_file_name(schema_file="my_schema.yml")
    assert result == "my_schema.yml"

    # Test with meta_schema_url in data_dict
    data_dict = {"meta_schema_url": "https://schema.example.com"}
    result = schema._get_schema_file_name(data_dict=data_dict)
    assert result == "https://schema.example.com"

    # Test with schema_url in data_dict (e.g. info.yml files)
    data_dict = {"schema_url": "https://info-schema.example.com"}
    result = schema._get_schema_file_name(data_dict=data_dict)
    assert result == "https://info-schema.example.com"

    # Test that meta_schema_url takes precedence over schema_url
    data_dict = {
        "meta_schema_url": "https://meta-schema.example.com",
        "schema_url": "https://schema.example.com",
    }
    result = schema._get_schema_file_name(data_dict=data_dict)
    assert result == "https://meta-schema.example.com"

    test_file = Path(tmp_test_directory) / "test_file.yml"
    metadata = {
        "ctao": {"product": {"data": {"model": {"url": "https://file-schema.example.com"}}}}
    }
    with open(test_file, "w", encoding="utf-8") as f:
        yaml.dump(metadata, f)

    result = schema._get_schema_file_name(file_name=test_file)
    assert result == "https://file-schema.example.com"

    # Test with no inputs
    result = schema._get_schema_file_name()
    assert result is None


def test_validate_meta_schema_url_offline():
    # Test with non-dict data
    schema._validate_meta_schema_url("not a dict")
    schema._validate_meta_schema_url([1, 2, 3])

    # Test with dict without meta_schema_url
    schema._validate_meta_schema_url({"name": "test"})

    # Test with empty meta_schema_url
    with pytest.raises(ValueError, match=r"unknown url type: ''"):
        schema._validate_meta_schema_url({"meta_schema_url": ""})


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"ctao": {"reference": {"version": "3.0.0"}}}, "3.0.0"),
        ({"CTAO": {"REFERENCE": {"VERSION": "3.0.0"}}}, "3.0.0"),
        ({"cta": {"reference": {"version": "2.1.0"}}}, "2.1.0"),
        ({"CTA": {"REFERENCE": {"VERSION": "1.0.0"}}}, "1.0.0"),
        ({"schema_version": "0.2.0", "ctao": {"reference": {"version": "3.0.0"}}}, "0.2.0"),
        ({"ctao": {}}, "latest"),
        ({}, "latest"),
    ],
)
def test_get_schema_version_from_data_reads_ctao_and_legacy_cta(data, expected):
    assert schema.get_schema_version_from_data(data) == expected


def test_get_schema_version_from_data_custom_observatory():
    data = {"veritas": {"reference": {"version": "1.2.3"}}}
    assert schema.get_schema_version_from_data(data, observatory="veritas") == "1.2.3"


@pytest.mark.parametrize("ref", ["main", "v0.39.0", "local/meta-schema-url-robust"])
def test_validate_meta_schema_url_resolves_simtools_schemas_locally(mocker, ref):
    urlopen = mocker.patch("simtools.data_model.schema.urllib.request.urlopen")
    url = (
        f"https://raw.githubusercontent.com/gammasim/simtools/{ref}/src/simtools/schemas/"
        "model_parameter_and_data_schema.metaschema.yml"
    )

    schema._validate_meta_schema_url({"meta_schema_url": url})

    urlopen.assert_not_called()


def test_validate_meta_schema_url_missing_simtools_schema(mocker):
    urlopen = mocker.patch("simtools.data_model.schema.urllib.request.urlopen")
    url = (
        "https://raw.githubusercontent.com/gammasim/simtools/main/src/simtools/schemas/"
        "does_not_exist.metaschema.yml"
    )

    with pytest.raises(FileNotFoundError, match=r"no file does_not_exist\.metaschema\.yml"):
        schema._validate_meta_schema_url({"meta_schema_url": url})
    urlopen.assert_not_called()


@pytest.mark.parametrize(
    "relative_path",
    ["../constants.py", "/etc/hosts", "model_parameters/../../constants.py"],
)
def test_validate_meta_schema_url_rejects_paths_outside_schema_directory(mocker, relative_path):
    urlopen = mocker.patch("simtools.data_model.schema.urllib.request.urlopen")
    url = f"{SCHEMA_URL_BASE}/main/{SCHEMA_URL_PATH}/{relative_path}"

    with pytest.raises(FileNotFoundError, match=r"Meta schema URL does not exist"):
        schema._validate_meta_schema_url({"meta_schema_url": url})
    urlopen.assert_not_called()


def test_validate_meta_schema_url_remote_exists(mocker):
    urlopen = mocker.patch("simtools.data_model.schema.urllib.request.urlopen")

    schema._validate_meta_schema_url({"meta_schema_url": "https://schema.example.com/a.yml"})

    urlopen.assert_called_once_with(
        "https://schema.example.com/a.yml", timeout=schema.META_SCHEMA_URL_TIMEOUT_SECONDS
    )


@pytest.mark.parametrize("code", [404, 410])
def test_validate_meta_schema_url_remote_not_found(mocker, code):
    url = "https://schema.example.com/missing.yml"
    urlopen = mocker.patch(
        "simtools.data_model.schema.urllib.request.urlopen",
        side_effect=urllib.error.HTTPError(url, code, "Not Found", None, None),
    )
    sleep = mocker.patch("simtools.data_model.schema.time.sleep")

    with pytest.raises(FileNotFoundError, match=rf"does not exist: .*missing\.yml \(HTTP {code}\)"):
        schema._validate_meta_schema_url({"meta_schema_url": url})
    urlopen.assert_called_once()
    sleep.assert_not_called()


def test_validate_meta_schema_url_remote_retries_transient_errors(mocker, caplog):
    url = "https://schema.example.com/a.yml"
    urlopen = mocker.patch(
        "simtools.data_model.schema.urllib.request.urlopen",
        side_effect=[
            urllib.error.HTTPError(url, 429, "Too Many Requests", None, None),
            TimeoutError("read timed out"),
            mocker.MagicMock(),
        ],
    )
    sleep = mocker.patch("simtools.data_model.schema.time.sleep")

    with caplog.at_level(logging.WARNING):
        schema._validate_meta_schema_url({"meta_schema_url": url})

    assert urlopen.call_count == 3
    assert sleep.call_count == 2
    assert "Attempt 1 of 3" in caplog.text
    assert "read timed out" in caplog.text


def test_validate_meta_schema_url_remote_unreachable(mocker):
    url = "https://schema.example.com/a.yml"
    urlopen = mocker.patch(
        "simtools.data_model.schema.urllib.request.urlopen",
        side_effect=urllib.error.URLError("Temporary failure in name resolution"),
    )
    sleep = mocker.patch("simtools.data_model.schema.time.sleep")

    with pytest.raises(ConnectionError, match=r"after 3 attempts.*name resolution") as exc_info:
        schema._validate_meta_schema_url({"meta_schema_url": url})

    assert urlopen.call_count == schema.META_SCHEMA_URL_ATTEMPTS
    assert sleep.call_count == schema.META_SCHEMA_URL_ATTEMPTS - 1
    assert isinstance(exc_info.value.__cause__, urllib.error.URLError)
