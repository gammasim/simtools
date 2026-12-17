"""Tests for simulation-model descriptor validation."""

import json
import math
import shutil
from pathlib import Path

import jsonschema
import pytest
import yaml
from astropy import units as u
from astropy.table import Table
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from simtools.constants import MODEL_PARAMETER_SCHEMA_PATH, MODEL_SCHEMA_PATH
from simtools.data_model.model_schema import (
    _load_descriptors,
    _validate_parameter_value,
    _validate_resolved_model,
    all_descriptors,
    validate_envelope,
    validate_table,
    validate_table_columns,
    validate_value,
)
from simtools.utils import names


def _load(root):
    """Load descriptors written below ``root`` (``model_parameters`` plus shared documents)."""
    return _load_descriptors(Path(root) / "model_parameters", Path(root))


def _write_descriptor(root, path, descriptor):
    root = Path(root)
    _write_common_schemas(root)
    schema_file = root / "model_parameters" / f"{path.replace('.', '/')}.schema.yml"
    schema_file.parent.mkdir(parents=True, exist_ok=True)
    schema_file.write_text(json.dumps(descriptor), encoding="utf-8")
    return schema_file


def _write_common_schemas(root):
    root = Path(root)
    schema_dir = root
    definitions = schema_dir / "definitions.schema.yml"
    if not definitions.exists():
        definitions.write_text(
            json.dumps(
                {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$id": "urn:simtools:model:definitions:1.0.0",
                    "$defs": {
                        "unit": {"enum": ["ns", "m"]},
                        "quantity": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["value", "unit"],
                            "properties": {
                                "value": {"type": "number"},
                                "unit": {
                                    "$ref": "urn:simtools:model:definitions:1.0.0#/$defs/unit"
                                },
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
    metaschema = schema_dir / "parameter.metaschema.yml"
    if not metaschema.exists():
        metaschema.write_text(
            json.dumps(
                {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$id": "urn:simtools:model:parameter:1.0.0",
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["schema_version", "parameter", "description", "value_schema"],
                    "properties": {
                        "schema_version": {"type": "string"},
                        "parameter": {"type": "string"},
                        "description": {"type": "string"},
                        "value_schema": {"$ref": "https://json-schema.org/draft/2020-12/schema"},
                        "optional": {"type": "boolean"},
                        "selector": {
                            "type": "object",
                            "required": ["values"],
                            "properties": {
                                "values": {"type": "array", "items": {"type": "string"}}
                            },
                        },
                        "applies_to": {
                            "type": "object",
                            "additionalProperties": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                }
            ),
            encoding="utf-8",
        )


def _descriptor(path, value_schema, **metadata):
    return {
        "schema_version": "1.0.0",
        "parameter": path,
        "description": f"{path} descriptor",
        "value_schema": value_schema,
        **metadata,
    }


def _basic_descriptors(root):
    descriptors = {
        "telescope.camera.photodetector.type": _descriptor(
            "telescope.camera.photodetector.type",
            {
                "oneOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["selected"],
                        "properties": {"selected": {"enum": ["pmt", "sipm"]}},
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["available", "selection_required"],
                        "properties": {
                            "available": {
                                "type": "array",
                                "items": {"enum": ["pmt", "sipm"]},
                                "minItems": 1,
                                "uniqueItems": True,
                            },
                            "selection_required": {"const": True},
                        },
                    },
                ]
            },
            selector={"values": ["pmt", "sipm"]},
        ),
        "telescope.camera.photodetector.pmt.transit_time": _descriptor(
            "telescope.camera.photodetector.pmt.transit_time",
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["at_nominal_voltage", "variations"],
                "properties": {
                    "at_nominal_voltage": {
                        "allOf": [
                            {"$ref": "urn:simtools:model:definitions:1.0.0#/$defs/quantity"},
                            {"properties": {"unit": {"const": "ns"}}},
                        ]
                    },
                    "variations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["distribution"],
                            "properties": {
                                "distribution": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["sigma"],
                                    "properties": {"sigma": {"type": "number", "minimum": 0}},
                                }
                            },
                        },
                    },
                },
            },
            applies_to={"telescope.camera.photodetector.type": ["pmt"]},
        ),
        "telescope.camera.signal_chain.gain_channels": _descriptor(
            "telescope.camera.signal_chain.gain_channels",
            {
                "type": "array",
                "items": {"enum": ["high_gain", "low_gain"]},
                "minItems": 1,
                "uniqueItems": True,
            },
        ),
        "telescope.camera.signal_chain.sensitivity": _descriptor(
            "telescope.camera.signal_chain.sensitivity",
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["channels"],
                "properties": {
                    "channels": {"type": "object", "additionalProperties": {"type": "number"}}
                },
            },
        ),
        "telescope.camera.signal_chain.saturation": _descriptor(
            "telescope.camera.signal_chain.saturation",
            {
                "type": "object",
                "required": ["channels"],
                "properties": {"channels": {"type": "object"}},
            },
        ),
    }
    for path, descriptor in descriptors.items():
        _write_descriptor(root, path, descriptor)
    return _load(root)


def test_load_descriptors_rejects_parameter_path_mismatch(tmp_test_directory):
    path = "telescope.camera.photodetector.type"
    descriptor = _descriptor("telescope.camera.photodetector.wrong_type", {"type": "object"})
    _write_descriptor(tmp_test_directory, path, descriptor)

    with pytest.raises(ValueError, match="parameter path"):
        _load(tmp_test_directory)


def test_load_descriptors_rejects_unknown_descriptor_fields(tmp_test_directory):
    path = "telescope.camera.photodetector.type"
    _write_descriptor(
        tmp_test_directory, path, _descriptor(path, {"type": "object"}, layer="camera")
    )

    with pytest.raises(ValueError, match="properties"):
        _load(tmp_test_directory)


def test_load_descriptors_rejects_non_object_common_schema(tmp_test_directory):
    _write_common_schemas(tmp_test_directory)
    (Path(tmp_test_directory) / "definitions.schema.yml").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="must be an object"):
        _load(tmp_test_directory)


def test_load_descriptors_requires_definitions_identifier(tmp_test_directory):
    _write_common_schemas(tmp_test_directory)
    definitions = Path(tmp_test_directory) / "definitions.schema.yml"
    definitions.write_text(json.dumps({"$defs": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match=r"must declare a non-empty \$id"):
        _load(tmp_test_directory)


def test_load_descriptors_requires_parameter_schemas(tmp_test_directory):
    _write_common_schemas(tmp_test_directory)

    with pytest.raises(FileNotFoundError, match="No parameter descriptors found"):
        _load(tmp_test_directory)


_LOGIC_PATH = "telescope.camera.trigger.logic"
_MAJORITY_PART = "logic/majority.part.yml"


def _write_logic_descriptor(root, part=None):
    """Write a descriptor referencing the majority part, and the part itself if given."""
    _write_descriptor(
        root,
        _LOGIC_PATH,
        _descriptor(_LOGIC_PATH, {"type": "object", "allOf": [{"$ref": _MAJORITY_PART}]}),
    )
    shutil.copy(MODEL_SCHEMA_PATH / "part.metaschema.yml", Path(root) / "part.metaschema.yml")
    if part is not None:
        part_file = (
            Path(root) / "model_parameters" / _LOGIC_PATH.replace(".", "/") / "majority.part.yml"
        )
        part_file.parent.mkdir(parents=True, exist_ok=True)
        part_file.write_text(json.dumps(part), encoding="utf-8")


def test_load_descriptors_accepts_valid_part(tmp_test_directory):
    _write_logic_descriptor(
        tmp_test_directory,
        part={"type": "object", "properties": {"threshold": {"type": "number"}}},
    )

    assert _LOGIC_PATH in _load(tmp_test_directory)


@pytest.mark.parametrize(
    "part",
    [
        {"type": "objekt", "properties": {}},
        {"type": "object", "properties": {}, "parameter": _LOGIC_PATH},
    ],
)
def test_load_descriptors_rejects_invalid_part(tmp_test_directory, part):
    _write_logic_descriptor(tmp_test_directory, part=part)

    with pytest.raises(ValueError, match="Invalid descriptor part"):
        _load(tmp_test_directory)


def test_load_descriptors_rejects_missing_part(tmp_test_directory):
    _write_logic_descriptor(tmp_test_directory)

    with pytest.raises(ValueError, match="missing descriptor part"):
        _load(tmp_test_directory)


@pytest.mark.parametrize("applicable_values", [["unknown"]])
def test_load_descriptors_rejects_unknown_applicability_values(
    tmp_test_directory, applicable_values
):
    selector_path = "telescope.camera.trigger.algorithm"
    dependent_path = "telescope.camera.trigger.threshold"
    _write_descriptor(
        tmp_test_directory,
        selector_path,
        _descriptor(selector_path, {"type": "object"}, selector={"values": ["analog_sum"]}),
    )
    _write_descriptor(
        tmp_test_directory,
        dependent_path,
        _descriptor(
            dependent_path, {"type": "object"}, applies_to={selector_path: applicable_values}
        ),
    )

    with pytest.raises(ValueError, match="unknown values"):
        _load(tmp_test_directory)


def test_load_descriptors_rejects_missing_applicability_selector(tmp_test_directory):
    parameter_path = "telescope.camera.photodetector.pmt.transit_time"
    selector_path = "telescope.camera.photodetector.type"
    _write_descriptor(
        tmp_test_directory,
        parameter_path,
        _descriptor(parameter_path, {"type": "object"}, applies_to={selector_path: ["pmt"]}),
    )

    with pytest.raises(ValueError, match="unknown selector"):
        _load(tmp_test_directory)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (
            {
                "at_nominal_voltage": {"value": 4, "unit": "ns"},
                "variations": [],
                "unrecognized": True,
            },
            "properties",
        ),
        ({"at_nominal_voltage": {"value": 4, "unit": "us"}, "variations": []}, "unit"),
        (
            {
                "at_nominal_voltage": {"value": 4, "unit": "ns"},
                "variations": [{"distribution": {"sigma": -0.1}}],
            },
            "minimum",
        ),
    ],
)
def test_parameter_value_rejects_unknown_fields_units_and_negative_sigma(
    tmp_test_directory, value, match
):
    descriptors = _basic_descriptors(tmp_test_directory)

    with pytest.raises(ValueError, match=match):
        _validate_parameter_value(
            "telescope.camera.photodetector.pmt.transit_time",
            value,
            descriptors["telescope.camera.photodetector.pmt.transit_time"],
        )


def test_optional_parameter_value_allows_explicit_null(tmp_test_directory):
    path = "telescope.camera.window.filter.transmission"
    descriptor = _descriptor(path, {"type": ["object", "null"]}, optional=True)
    _write_descriptor(tmp_test_directory, path, descriptor)
    descriptors = _load(tmp_test_directory)

    _validate_parameter_value(path, None, descriptors[path])


def test_required_parameter_value_rejects_null(tmp_test_directory):
    path = "telescope.camera.signal_chain.gain"
    descriptor = _descriptor(path, {"type": "object", "required": ["value"]})
    _write_descriptor(tmp_test_directory, path, descriptor)
    descriptors = _load(tmp_test_directory)

    with pytest.raises(ValueError, match="null is not permitted"):
        _validate_parameter_value(path, None, descriptors[path])


def test_parameter_value_without_loaded_registry_uses_standard_json_schema(tmp_test_directory):
    del tmp_test_directory
    _validate_parameter_value("quantity", 2.0, {"value_schema": {"type": "number"}})


def test_selector_selections_must_target_declared_selector(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)

    with pytest.raises(ValueError, match="non-selector parameter"):
        _validate_resolved_model(
            {}, descriptors, selections={"telescope.camera.signal_chain.sensitivity": "high_gain"}
        )


def test_explicit_selector_must_agree_with_record_value(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    selector = "telescope.camera.photodetector.type"

    with pytest.raises(ValueError, match="selection disagrees"):
        _validate_resolved_model(
            {selector: {"selected": "pmt"}}, descriptors, selections={selector: "sipm"}
        )


def test_selector_field_names_the_record_field_holding_the_selection(tmp_test_directory):
    selector_path = "telescope.camera.trigger.logic"
    dependent_path = "telescope.camera.trigger.threshold"
    _write_descriptor(
        tmp_test_directory,
        selector_path,
        _descriptor(
            selector_path,
            {
                "type": "object",
                "required": ["type"],
                "properties": {"type": {"enum": ["analog_sum", "majority"]}},
            },
            selector={"field": "type", "values": ["analog_sum", "majority"]},
        ),
    )
    _write_descriptor(
        tmp_test_directory,
        dependent_path,
        _descriptor(dependent_path, {"type": "object"}, applies_to={selector_path: ["analog_sum"]}),
    )
    descriptors = _load(tmp_test_directory)

    _validate_resolved_model(
        {selector_path: {"type": "analog_sum"}, dependent_path: {"value": 1}}, descriptors
    )
    with pytest.raises(ValueError, match="does not apply"):
        _validate_resolved_model(
            {selector_path: {"type": "majority"}, dependent_path: {"value": 1}}, descriptors
        )
    with pytest.raises(ValueError, match="'type' is a required property"):
        _validate_resolved_model({selector_path: {"selected": "analog_sum"}}, descriptors)


def test_pmt_fields_apply_for_pmt(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    model = {
        "telescope.camera.photodetector.type": {"selected": "pmt"},
        "telescope.camera.photodetector.pmt.transit_time": {
            "at_nominal_voltage": {"value": 4.0, "unit": "ns"},
            "variations": [],
        },
    }

    _validate_resolved_model(model, descriptors)


def test_sipm_descriptor_does_not_hide_known_pmt_only_field(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    model = {
        "telescope.camera.photodetector.type": {"selected": "sipm"},
        "telescope.camera.photodetector.pmt.transit_time": {
            "at_nominal_voltage": {"value": 4.0, "unit": "ns"},
            "variations": [],
        },
    }

    with pytest.raises(ValueError, match="does not apply"):
        _validate_resolved_model(model, descriptors, require_selection=True)


def test_representation_selection_is_deferred_or_required_by_validation_mode(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    selector = "telescope.camera.photodetector.type"
    model = {selector: {"available": ["pmt", "sipm"], "selection_required": True}}

    _validate_resolved_model(model, descriptors, require_selection=False)
    with pytest.raises(ValueError, match="selection is required"):
        _validate_resolved_model(model, descriptors, require_selection=True)
    _validate_resolved_model(
        model, descriptors, selections={selector: "pmt"}, require_selection=True
    )
    with pytest.raises(ValueError, match="not available"):
        _validate_resolved_model(model, descriptors, selections={selector: "cmos"})


def test_gain_values_must_cover_every_declared_gain_channel(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    model = {
        "telescope.camera.signal_chain.gain_channels": ["high_gain", "low_gain"],
        "telescope.camera.signal_chain.sensitivity": {"channels": {"high_gain": 5.0}},
    }

    with pytest.raises(ValueError, match=r"gain channels.*low_gain"):
        _validate_resolved_model(model, descriptors)


def test_gain_values_must_not_include_undeclared_channels(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    model = {
        "telescope.camera.signal_chain.gain_channels": ["high_gain"],
        "telescope.camera.signal_chain.sensitivity": {
            "channels": {"high_gain": 5.0, "low_gain": 2.0}
        },
    }

    with pytest.raises(ValueError, match=r"extra \['low_gain'\]"):
        _validate_resolved_model(model, descriptors)


def test_gain_sensitivity_requires_a_gain_declaration(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    model = {
        "telescope.camera.signal_chain.sensitivity": {"channels": {"high_gain": 5.0}},
    }

    with pytest.raises(ValueError, match="gain_channels declaration is required"):
        _validate_resolved_model(model, descriptors)


def test_inapplicable_parameter_requires_selector_when_requested(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    path = "telescope.camera.photodetector.pmt.transit_time"
    model = {path: {"at_nominal_voltage": {"value": 4.0, "unit": "ns"}, "variations": []}}

    with pytest.raises(ValueError, match="selector value is required"):
        _validate_resolved_model(model, descriptors, require_selection=True)


def test_inapplicable_parameter_rejects_missing_ordinary_selector_by_default(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    path = "telescope.camera.photodetector.pmt.transit_time"
    model = {path: {"at_nominal_voltage": {"value": 4.0, "unit": "ns"}, "variations": []}}

    with pytest.raises(ValueError, match="selector value is required"):
        _validate_resolved_model(model, descriptors)


def test_deferred_representation_allows_unresolved_applicability_by_default(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    selector = "telescope.camera.photodetector.type"
    path = "telescope.camera.photodetector.pmt.transit_time"
    model = {
        selector: {"available": ["pmt", "sipm"], "selection_required": True},
        path: {"at_nominal_voltage": {"value": 4.0, "unit": "ns"}, "variations": []},
    }

    _validate_resolved_model(model, descriptors)


def test_readout_channel_maps_match_declared_gain_channels(tmp_test_directory):
    descriptors = _basic_descriptors(tmp_test_directory)
    model = {
        "telescope.camera.signal_chain.gain_channels": ["high_gain", "low_gain"],
        "telescope.camera.signal_chain.saturation": {"channels": {"high_gain": 3.0}},
    }

    with pytest.raises(ValueError, match=r"signal_chain.saturation.*low_gain"):
        _validate_resolved_model(model, descriptors)


@pytest.fixture(scope="module")
def packaged_descriptors():
    return _load_descriptors()


def _model_schema(name):
    return yaml.safe_load((Path(MODEL_SCHEMA_PATH) / name).read_text(encoding="utf-8"))


def _trigger_part(trigger_type):
    """Return the schema of the settings of one trigger logic type."""
    part = Path(MODEL_PARAMETER_SCHEMA_PATH) / "telescope/camera/trigger/logic"
    return yaml.safe_load((part / f"{trigger_type}.part.yml").read_text(encoding="utf-8"))


def test_packaged_descriptors_use_model_paths(packaged_descriptors):
    roots = {path.split(".")[0] for path in packaged_descriptors}
    assert roots == {
        "array",
        "telescope",
        "light_source",
        "software",
        "physics",
        "environment",
    }
    assert "telescope.camera.signal_chain.ac_coupled" in packaged_descriptors
    assert "physics.starting_grammage" in packaged_descriptors
    assert "telescope.camera.coupling" not in packaged_descriptors
    assert not [
        path for path in packaged_descriptors if path.startswith(("observatory", "configuration"))
    ]
    with pytest.raises(ValueError, match="Unknown model parameter path"):
        _validate_resolved_model(
            {"telescope.camera.coupling": {"value": True}}, packaged_descriptors
        )


def test_packaged_parameter_units_and_optionality(packaged_descriptors):
    path = "telescope.camera.trigger.logic"

    def analog_sum(threshold_unit):
        return {
            "type": "analog_sum",
            "threshold": {"value": 200.0, "unit": threshold_unit},
            "clipping": {"value": 9999.0, "unit": "mV"},
            "shaping_offset": {"value": 0.0, "unit": "ns"},
            "delay_compensation": {"value": 0.0, "unit": "ns"},
            "minimum_signal_sum": {"value": 7.8, "unit": "mV ns"},
            "minimum_time": {"value": 0.5, "unit": "ns"},
        }

    _validate_parameter_value(path, analog_sum("mV"), packaged_descriptors[path])
    with pytest.raises(ValueError, match="invalid value"):
        _validate_parameter_value(path, analog_sum("ns"), packaged_descriptors[path])
    path = "array.trigger.configuration"
    _validate_parameter_value(path, None, packaged_descriptors[path])
    _validate_resolved_model({path: None}, packaged_descriptors)
    with pytest.raises(ValueError, match="null is not permitted"):
        _validate_parameter_value(
            "telescope.camera.window.filter.transmission",
            None,
            packaged_descriptors["telescope.camera.window.filter.transmission"],
        )


def test_packaged_common_schemas_are_draft_2020_12():
    for name in (
        "definitions.schema.yml",
        "record.schema.yml",
        "parameter.metaschema.yml",
        "resolved_bundle.schema.yml",
    ):
        schema = _model_schema(name)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        jsonschema.Draft202012Validator.check_schema(schema)


def test_packaged_envelopes_reject_unknown_fields_and_invalid_versions():
    record = {
        "parameter": "telescope.camera.trigger.logic",
        "instrument": "TEST-design",
        "parameter_version": "1.0.0",
        "schema_version": "1.0.0",
        "value": {"threshold": {"value": 200.0, "unit": "mV"}},
    }
    record_schema = _model_schema("record.schema.yml")
    jsonschema.validate(record, record_schema)
    jsonschema.validate(
        {**record, "unique_id": "01a1eee5-e265-728a-a104-230ea02349c4"}, record_schema
    )
    record["unexpected"] = True
    with pytest.raises(jsonschema.ValidationError, match="Additional properties"):
        jsonschema.validate(record, record_schema)
    record_path = {**record, "parameter": "observatory.array.location"}
    del record_path["unexpected"]
    with pytest.raises(jsonschema.ValidationError, match="does not match"):
        jsonschema.validate(record_path, record_schema)


@pytest.mark.parametrize(
    "table_file",
    [
        "/tmp/response.ecsv",
        "../response.ecsv",
        "data/../response.ecsv",
        "https://example.org/response.ecsv",
    ],
)
def test_packaged_table_files_require_local_relative_references(table_file):
    definitions = _model_schema("definitions.schema.yml")
    with pytest.raises(jsonschema.ValidationError, match="does not match"):
        jsonschema.validate(table_file, definitions["$defs"]["table_file"])


def _definition_validator(name):
    definitions = _model_schema("definitions.schema.yml")
    registry = Registry().with_resource(
        definitions["$id"], Resource.from_contents(definitions, DRAFT202012)
    )
    return Draft202012Validator({"$ref": f"{definitions['$id']}#/$defs/{name}"}, registry=registry)


@pytest.mark.parametrize(
    ("name", "value", "valid"),
    [
        ("length_quantity", {"value": None, "unit": "m"}, False),
        ("length_quantity", {"value": 5.0}, False),
        ("quantity", {"value": None, "unit": "m"}, False),
        ("time_quantity", {"value": 5.0, "unit": "us"}, True),
        ("time_quantity", {"value": 5.0, "unit": "m"}, False),
        ("time_quantity", {"value": 5.0}, False),
        ("frequency_quantity", {"value": 1.0, "unit": "GHz"}, True),
        ("frequency_quantity", {"value": 1.0, "unit": "ns"}, False),
        ("voltage_quantity", {"value": 1.0, "unit": "mV"}, True),
        ("voltage_quantity", {"value": 1.0, "unit": "uA"}, False),
    ],
)
def test_packaged_typed_quantities(name, value, valid):
    validator = _definition_validator(name)
    assert validator.is_valid(value) is valid


def test_packaged_variations_reject_negative_widths_and_unknown_fields():
    definitions = _model_schema("definitions.schema.yml")
    schema = {"$ref": "#/$defs/variation", "$defs": definitions["$defs"]}
    variation = {
        "scope": "channel",
        "relative": False,
        "distribution": {"type": "gaussian", "sigma": 0.4, "unit": "count"},
    }
    jsonschema.validate(variation, schema)
    variation["distribution"]["sigma"] = -0.4
    with pytest.raises(jsonschema.ValidationError, match="less than the minimum"):
        jsonschema.validate(variation, schema)
    variation["distribution"]["sigma"] = 0.4
    variation["silent_default"] = True
    with pytest.raises(jsonschema.ValidationError, match="Additional properties"):
        jsonschema.validate(variation, schema)


def test_resolved_bundle_schema_requires_sorted_fields_and_known_format():
    schema = _model_schema("resolved_bundle.schema.yml")
    bundle = {
        "format": "simulation-model.resolved",
        "format_version": "1.0.0",
        "model_version": "8.0.0",
        "instrument": "LSTN-01",
        "design": "LSTN-design",
        "parameters": {
            "telescope.camera.signal_chain.sampling_rate": {
                "value": {"value": 1.024, "unit": "GHz"},
                "parameter_version": "1.0.0",
                "owner": "LSTN-design",
                "schema_version": "1.0.0",
            }
        },
        "absent": ["telescope.camera.window.filter.transmission"],
    }
    jsonschema.validate(bundle, schema)
    global_bundle = {**bundle, "design": None}
    jsonschema.validate(global_bundle, schema)
    bundle["format"] = "other"
    with pytest.raises(jsonschema.ValidationError, match="was expected"):
        jsonschema.validate(bundle, schema)
    bundle["format"] = "simulation-model.resolved"
    bundle["parameters"]["telescope.camera.signal_chain.sampling_rate"]["unit"] = "GHz"
    with pytest.raises(jsonschema.ValidationError, match="Additional properties"):
        jsonschema.validate(bundle, schema)


def _write_table(path, columns):
    Table(columns).write(path, format="ascii.ecsv", overwrite=True)
    return path


def test_table_columns_are_checked_against_descriptor(tmp_test_directory):
    table_file = _write_table(
        Path(tmp_test_directory) / "response.ecsv",
        {"wavelength": [300.0, 400.0] * u.nm, "efficiency": [0.1, 0.2]},
    )
    descriptor = {
        "table": {
            "columns": [
                {"name": "wavelength", "unit": "nm", "datatype": "float64"},
                {"name": "efficiency", "unit": None, "datatype": "float64"},
            ]
        }
    }
    validate_table_columns("test.path", table_file, descriptor)

    descriptor["table"]["columns"][0]["unit"] = "m"
    with pytest.raises(ValueError, match="unit"):
        validate_table_columns("test.path", table_file, descriptor)

    descriptor["table"]["columns"][0]["unit"] = "nm"
    descriptor["table"]["columns"][1]["datatype"] = "int64"
    with pytest.raises(ValueError, match="datatype"):
        validate_table_columns("test.path", table_file, descriptor)

    descriptor["table"]["columns"][1] = {
        "name": "transmission",
        "unit": None,
        "datatype": "float64",
    }
    with pytest.raises(ValueError, match="missing column 'transmission'"):
        validate_table_columns("test.path", table_file, descriptor)


def test_table_array_element_kind_is_checked(tmp_test_directory):
    descriptor = {
        "table": {
            "columns": [
                {
                    "name": "illuminator_id",
                    "unit": None,
                    "datatype": "string",
                    "array_element_kind": "illuminator",
                },
                {
                    "name": "telescope_id",
                    "unit": None,
                    "datatype": "string",
                    "array_element_kind": "telescope",
                },
            ]
        }
    }
    table_file = _write_table(
        Path(tmp_test_directory) / "visibility.ecsv",
        {"illuminator_id": ["ILLN-01", "ILLN-02"], "telescope_id": ["LSTN-01", "MSTN-02"]},
    )
    validate_table_columns("test.path", table_file, descriptor)

    table_file = _write_table(
        Path(tmp_test_directory) / "swapped.ecsv",
        {"illuminator_id": ["LSTN-01"], "telescope_id": ["ILLN-01"]},
    )
    with pytest.raises(ValueError, match="'LSTN-01' is not an array element of kind 'illuminator'"):
        validate_table_columns("test.path", table_file, descriptor)

    for invalid in ("ILLN-1", "ILLX-01", "OBS-North"):
        table_file = _write_table(
            Path(tmp_test_directory) / "invalid.ecsv",
            {"illuminator_id": [invalid], "telescope_id": ["LSTN-01"]},
        )
        with pytest.raises(
            ValueError, match=f"'{invalid}' is not an array element of kind 'illuminator'"
        ):
            validate_table_columns("test.path", table_file, descriptor)


def test_layout_elements_must_be_telescopes(packaged_descriptors):
    path = "array.layout"
    layout = {"value": [{"name": "test", "elements": ["LSTN-01", "MSTN-02", "SSTS-05"]}]}
    _validate_parameter_value(path, layout, packaged_descriptors[path])
    for invalid in ("ILLN-01", "LSTN-1", "not_an_element"):
        layout = {"value": [{"name": "test", "elements": ["LSTN-01", invalid]}]}
        with pytest.raises(ValueError, match=f"'{invalid}' is not an array element of kind"):
            _validate_parameter_value(path, layout, packaged_descriptors[path])


def test_declared_array_element_kinds_are_known():
    known = {entry["kind"] for entry in names.array_elements().values()}
    declared = {
        column["array_element_kind"]
        for descriptor in all_descriptors().values()
        for table in (descriptor.get("table", {}), *descriptor.get("tables", {}).values())
        for column in table.get("columns", [])
        if "array_element_kind" in column
    }
    assert declared
    assert declared <= known


def test_table_columns_without_declaration_are_not_checked(tmp_test_directory):
    table_file = _write_table(Path(tmp_test_directory) / "any.ecsv", {"x": [1.0]})
    validate_table_columns("test.path", table_file, {"value_schema": {}})


def test_nested_table_columns_are_checked_against_their_field(tmp_test_directory):
    table_file = _write_table(Path(tmp_test_directory) / "shaping.ecsv", {"sample": [0, 1]})
    descriptor = {
        "tables": {
            "shaping.table": {"columns": [{"name": "sample", "unit": None, "datatype": "int64"}]}
        }
    }
    validate_table_columns("test.path", table_file, descriptor, field="shaping.table")
    with pytest.raises(ValueError, match="missing column 'coefficient'"):
        validate_table_columns(
            "test.path",
            table_file,
            {
                "tables": {
                    "shaping.table": {
                        "columns": [{"name": "coefficient", "unit": None, "datatype": "float64"}]
                    }
                }
            },
            field="shaping.table",
        )


def test_packaged_camera_window_selector_and_branches(packaged_descriptors):
    window_type = "telescope.camera.window.model"
    assert packaged_descriptors[window_type]["selector"]["values"] == ["filter", "traced"]
    _validate_parameter_value(
        window_type, {"selected": "traced"}, packaged_descriptors[window_type]
    )
    with pytest.raises(ValueError, match="invalid value"):
        _validate_parameter_value(
            window_type, {"selected": "both"}, packaged_descriptors[window_type]
        )
    filter_path = "telescope.camera.window.filter.transmission"
    traced_path = "telescope.camera.window.traced.geometry"
    geometry = {
        "shape": "flat",
        "thickness": {"value": 0.5, "unit": "cm"},
        "aperture_diameter": {"value": 235.15, "unit": "cm"},
        "outer_diameter": {"value": 250.34, "unit": "cm"},
        "flange_offset": {"value": 2.0, "unit": "cm"},
    }
    for selected in ("filter", "traced"):
        _validate_resolved_model(
            {
                window_type: {"selected": selected},
                filter_path: {"table": "transmission-1.0.0.ecsv"},
                traced_path: geometry,
            },
            packaged_descriptors,
        )


def test_packaged_camera_window_geometry_shape_rules(packaged_descriptors):
    path = "telescope.camera.window.traced.geometry"
    geometry = {
        "shape": "sphere",
        "radius_of_curvature": {"value": 3.5, "unit": "m"},
        "thickness": {"value": 0.005, "unit": "m"},
        "aperture_diameter": {"value": 2.3515, "unit": "m"},
        "outer_diameter": {"value": 2.5034, "unit": "m"},
        "flange_offset": {"value": 0.02, "unit": "m"},
    }
    _validate_parameter_value(path, geometry, packaged_descriptors[path])
    flat = {key: value for key, value in geometry.items() if key != "radius_of_curvature"}
    flat["shape"] = "flat"
    _validate_parameter_value(path, flat, packaged_descriptors[path])
    with pytest.raises(ValueError, match="invalid value"):
        _validate_parameter_value(path, geometry | {"shape": "flat"}, packaged_descriptors[path])
    with pytest.raises(ValueError, match="invalid value"):
        _validate_parameter_value(path, flat | {"shape": "sphere"}, packaged_descriptors[path])
    _validate_parameter_value(
        path, geometry | {"thickness": {"value": 0.5, "unit": "cm"}}, packaged_descriptors[path]
    )
    with pytest.raises(ValueError, match="invalid value"):
        _validate_parameter_value(
            path,
            geometry | {"thickness": {"value": 0.5, "unit": "ns"}},
            packaged_descriptors[path],
        )


def _position_set(system):
    return {
        "frame": system,
        "site": "North",
        "x": {"value": 1.0, "unit": "m"},
        "y": {"value": 2.0, "unit": "m"},
        "z": {"value": 3.0, "unit": "m"},
        **({"reference_point": "ground_level"} if system == "utm" else {}),
    }


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ({"ground": _position_set("ground")}, True),
        ({"utm": _position_set("utm")}, True),
        ({"authoritative": "ground", "ground": _position_set("ground")}, True),
        ({"authoritative": "utm", "utm": _position_set("utm")}, True),
        ({"authoritative": "utm", "ground": _position_set("ground")}, False),
        (
            {
                "authoritative": "utm",
                "ground": _position_set("ground"),
                "utm": _position_set("utm"),
            },
            True,
        ),
        ({"ground": _position_set("ground"), "utm": _position_set("utm")}, False),
        ({"authoritative": "utm"}, False),
    ],
)
def test_telescope_position_allows_ground_utm_or_both(value, valid):
    if valid:
        validate_value("telescope.position", value)
    else:
        with pytest.raises(ValueError, match=r"telescope\.position"):
            validate_value("telescope.position", value)


def test_photons_per_pulse_has_at_least_one_of_at_pixel_and_emitted():
    validate_value("light_source.emission.photons_per_pulse", {"at_pixel": 245})
    validate_value("light_source.emission.photons_per_pulse", {"emitted": 10**10})
    validate_value("light_source.emission.photons_per_pulse", {"at_pixel": 1, "emitted": 2})
    for value in ({}, {"relative_jitter": {"value": 0.1}}):
        with pytest.raises(ValueError, match="photons_per_pulse"):
            validate_value("light_source.emission.photons_per_pulse", value)


def test_camera_body_groups_shape_diameter_and_depth():
    body = {
        "shape": {"type": "square", "rotation": {"value": 0.0, "unit": "deg"}},
        "diameter": {"value": 2.9, "unit": "m"},
        "depth": {"value": 0.0, "unit": "m"},
    }
    validate_value("telescope.camera.body", body)
    with pytest.raises(ValueError, match=r"telescope\.camera\.body"):
        validate_value("telescope.camera.body", {k: v for k, v in body.items() if k != "depth"})


@pytest.mark.parametrize(("opaque_rim", "valid"), [(True, True), (False, True), (1, False)])
def test_traced_window_geometry_accepts_boolean_opaque_rim(opaque_rim, valid):
    path = "telescope.camera.window.traced.geometry"
    value = {
        "shape": "flat",
        "thickness": {"value": 0.01, "unit": "m"},
        "aperture_diameter": {"value": 1.0, "unit": "m"},
        "outer_diameter": {"value": 1.1, "unit": "m"},
        "flange_offset": {"value": 0.0, "unit": "m"},
        "opaque_rim": opaque_rim,
    }
    if valid:
        validate_value(path, value)
    else:
        with pytest.raises(ValueError, match="invalid value"):
            validate_value(path, value)


def test_validate_table_checks_columns_of_the_given_field(make_ecsv):
    table = Table.read(
        make_ecsv({"time": ("ns", [0.0]), "amplitude": (None, [1.0])}).splitlines(),
        format="ascii.ecsv",
    )
    validate_table("telescope.camera.signal_chain.pulse_shape", table)
    validate_table("telescope.camera.signal_chain.pulse_shape", table, "table")

    wrong = Table.read(make_ecsv({"time": ("s", [0.0])}).splitlines(), format="ascii.ecsv")
    with pytest.raises(ValueError, match="invalid"):
        validate_table("telescope.camera.signal_chain.pulse_shape", wrong)
    validate_table("telescope.camera.signal_chain.pulse_shape", wrong, "not.a.table.field")


@pytest.mark.parametrize(
    ("path", "invalid"),
    [
        ("array.trigger.coincidence_window", {"value": -1, "unit": "ns"}),
        ("array.layout", {"value": [{"name": "pair", "elements": ["LSTN-01", "LSTN-01"]}]}),
        ("environment.nsb.scaling", {"value": -1}),
        ("environment.nsb.scaling", {"value": 1001}),
        ("environment.nsb.reference_brightness", {"value": -1, "unit": "1/(sr*ns*cm**2)"}),
        (
            "light_source.emission.pulse_shape",
            {"type": "unknown", "width": {"value": 1, "unit": "ns"}},
        ),
        (
            "light_source.emission.pulse_shape",
            {"type": "gaussian", "sigma": {"value": -1, "unit": "ns"}},
        ),
        (
            "light_source.emission.spectrum",
            {"type": "monochromatic", "wavelength": {"value": 0, "unit": "nm"}},
        ),
        ("telescope.camera.number_of_pixels", {"value": 0}),
        ("telescope.camera.photodetector.sipm.cell_count", {"value": -1}),
        ("telescope.camera.signal_chain.sampling_rate", {"value": 0, "unit": "GHz"}),
        ("telescope.camera.readout.window", {"bins": {"value": -1}, "offset": {"value": -2}}),
    ],
)
def test_invalid_physical_values(path, invalid):
    with pytest.raises(ValueError, match="invalid value"):
        validate_value(path, invalid)


@pytest.mark.parametrize(
    ("field", "unit", "limit"),
    [
        ("latitude", "deg", 90),
        ("longitude", "deg", 180),
        ("latitude", "rad", math.pi / 2),
        ("longitude", "rad", math.pi),
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_location_angular_bounds(field, unit, limit, sign):
    length = {"value": 1, "unit": "m"}
    reference = {
        "altitude": length,
        "utm_east": length,
        "utm_north": length,
        "latitude": {"unit": "deg", "value": 0},
        "longitude": {"unit": "deg", "value": 0},
    }
    location = {
        "coordinate_system": {"value": "EPSG:32628"},
        "observation_level": length,
        "reference_point": reference,
    }
    reference[field] = {"unit": unit, "value": sign * limit}
    validate_value("array.location", location)
    reference[field]["value"] = sign * (limit + 0.01)
    with pytest.raises(ValueError, match="invalid value"):
        validate_value("array.location", location)


@pytest.mark.parametrize("upper_nm", [300, 400])
def test_wavelength_range_requires_ordered_physical_values(upper_nm):
    path = "physics.cherenkov_photon_wavelength_range"
    band = {"minimum": {"value": 0.0004, "unit": "mm"}, "maximum": {"value": 500, "unit": "nm"}}
    validate_value(path, band)
    band["maximum"]["value"] = upper_nm
    with pytest.raises(ValueError, match="minimum wavelength must be below maximum"):
        validate_value(path, band)


def test_packaged_selector_enums_agree_with_declared_choices(packaged_descriptors):
    for path, descriptor in packaged_descriptors.items():
        if "selector" not in descriptor:
            continue
        schema = descriptor["value_schema"]
        choices = set(descriptor["selector"]["values"])
        for branch in schema.get("oneOf", [schema]):
            properties = branch["properties"]
            if "selected" in properties:
                assert set(properties["selected"]["enum"]) == choices, path
            if "available" in properties:
                assert set(properties["available"]["items"]["enum"]) == choices, path


@pytest.mark.parametrize(
    ("wavelength", "reflectivity", "message"),
    [
        (0.0, 0.5, "wavelength.*must be > 0"),
        (400.0, -0.1, "reflectivity.*must be >= 0"),
        (400.0, 1.1, "reflectivity.*must be <= 1"),
        (400.0, math.nan, "reflectivity.*finite"),
    ],
)
def test_reflectivity_table_physical_bounds(wavelength, reflectivity, message):
    path = "telescope.optics.primary.reflectivity"
    table = Table({"wavelength": [300.0, 500.0] * u.nm, "reflectivity": [0.0, 1.0]})
    validate_table(path, table)
    table["wavelength"][1] = wavelength
    table["reflectivity"][1] = reflectivity
    with pytest.raises(ValueError, match=message):
        validate_table(path, table)


@pytest.mark.parametrize("scale", [0, 1000])
def test_nsb_scaling_endpoints(scale):
    validate_value("environment.nsb.scaling", {"value": scale})


def test_signed_readout_offset_and_disabled_sum():
    validate_value(
        "telescope.camera.readout.window", {"bins": {"value": 0}, "offset": {"value": -1}}
    )


@pytest.mark.parametrize(
    ("column", "descriptor", "valid", "invalid"),
    [
        ("refractive_index", "refractive_index", 1.5, 0.0),
        ("transmittance", "internal_transmittance", 0.8, 1.1),
    ],
)
def test_traced_window_material_tables(column, descriptor, valid, invalid):
    path = f"telescope.camera.window.traced.{descriptor}"
    table = Table({"wavelength": [400.0] * u.nm, column: [valid]})
    validate_table(path, table)
    table[column][0] = invalid
    with pytest.raises(ValueError, match=column):
        validate_table(path, table)


@pytest.mark.parametrize(("unit", "upper"), [("ns", 100), ("us", 0.1), ("ms", 0.0001), ("s", 1e-7)])
def test_trigger_times_in_equivalent_units(unit, upper):
    descriptor = all_descriptors()["telescope.camera.trigger.logic"]
    schema = _trigger_part("majority")["properties"]["rise_time"]
    assert not descriptor.field_errors(schema, {"value": upper, "unit": unit})
    errors = descriptor.field_errors(schema, {"value": 2 * upper, "unit": unit})
    assert any("maximum of 100 ns" in error for error in errors)


@pytest.mark.parametrize(
    ("unit", "lower", "upper"),
    [("nm", 100, 2000), ("mm", 0.0001, 0.002), ("cm", 0.00001, 0.0002), ("m", 1e-7, 2e-6)],
)
def test_wavelength_limits_preserve_supplied_units(unit, lower, upper):
    path = "physics.cherenkov_photon_wavelength_range"
    band = {"minimum": {"value": lower, "unit": unit}, "maximum": {"value": upper, "unit": unit}}
    original = json.dumps(band)
    validate_value(path, band)
    assert json.dumps(band) == original
    band["minimum"]["value"] = lower / 2
    with pytest.raises(ValueError, match="minimum of 100 nm"):
        validate_value(path, band)


def test_energy_cutoffs_in_mixed_units():
    path = "physics.particle_kinetic_energy_cutoff"
    cutoffs = {
        "hadrons": {"value": 0.05, "unit": "GeV"},
        "muons": {"value": 10, "unit": "MeV"},
        "electrons": {"value": 5e-8, "unit": "TeV"},
        "photons": {"value": 0.05, "unit": "MeV"},
    }
    validate_value(path, cutoffs)
    cutoffs["electrons"]["value"] = 4e-8
    with pytest.raises(ValueError, match=r"minimum of 0\.05 MeV"):
        validate_value(path, cutoffs)


@pytest.mark.parametrize(
    "invalid",
    [None, {"value": "bad"}, {"value": 1, "unit": "m"}, {"value": math.nan, "unit": "ns"}],
)
def test_range_does_not_mask_invalid_quantities(invalid):
    descriptor = all_descriptors()["telescope.camera.trigger.logic"]
    schema = _trigger_part("majority")["properties"]["rise_time"]
    assert descriptor.field_errors(schema, invalid)


@pytest.mark.parametrize(
    ("multiplier", "divisor", "valid"), [(0, 0, True), (1, 0, False), (1, 2, True), (0.5, 2, False)]
)
def test_digital_prescale_division(multiplier, divisor, valid):
    schema = _trigger_part("digital_sum")
    prescale = {"multiplier": {"value": multiplier}, "divisor": {"value": divisor}}
    assert Draft202012Validator(schema["properties"]["prescale"]).is_valid(prescale) is valid


WINDOW_GEOMETRY = "telescope.camera.window.traced.geometry"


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
def test_camera_window_geometry_accepts_valid_shapes(window_parameters):
    validate_value(WINDOW_GEOMETRY, window_parameters)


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
            "not valid under any",
        ),
        (
            {
                "shape": "sphere",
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
def test_camera_window_geometry_rejects_invalid_shapes(window_parameters, error):
    with pytest.raises(ValueError, match=error):
        validate_value(WINDOW_GEOMETRY, window_parameters)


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
def test_camera_window_geometry_requires_length_quantities(thickness, flange_offset, error):
    window_parameters = {
        "shape": "flat",
        "thickness": thickness,
        "aperture_diameter": {"value": 235.15, "unit": "cm"},
        "outer_diameter": {"value": 250.34, "unit": "cm"},
        "flange_offset": flange_offset,
    }
    with pytest.raises(ValueError, match=error):
        validate_value(WINDOW_GEOMETRY, window_parameters)


def test_validate_envelope_reports_all_errors():
    with pytest.raises(ValueError, match=r"parameter_version.*value|value.*parameter_version"):
        validate_envelope(
            {"parameter": "telescope.a", "instrument": "X", "schema_version": "1.0.0"},
            "record.schema.yml",
        )
