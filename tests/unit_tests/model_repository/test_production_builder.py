import io
import json
import re
from pathlib import Path

import jsonschema
import pytest

from simtools.io import ascii_handler
from simtools.model_repository import production_builder as builder

ACTIVITY_ID = "01a1d4ab-310b-770d-9c6c-63a507e80182"
OTHER_ACTIVITY_ID = "01a1d4ab-310b-770d-9c6c-63a507e80183"
POSITION_PATH = "telescope.position"
POSITION_V1 = {
    "authoritative": "utm",
    "ground": {
        "frame": "ground",
        "site": "North",
        "x": {"unit": "m", "value": -70.91},
        "y": {"unit": "m", "value": -52.35},
        "z": {"unit": "m", "value": 45.0},
    },
    "utm": {
        "frame": "utm",
        "reference_point": "ground_level",
        "site": "North",
        "x": {"unit": "m", "value": 217659.6},
        "y": {"unit": "m", "value": 3184995.1},
        "z": {"unit": "m", "value": 2185.0},
    },
}
POSITION_V2 = {
    "authoritative": "utm",
    "ground": {
        "frame": "ground",
        "site": "North",
        "x": {"unit": "m", "value": -69.91},
        "y": {"unit": "m", "value": -52.35},
        "z": {"unit": "m", "value": 45.0},
    },
    "utm": {
        "frame": "utm",
        "reference_point": "ground_level",
        "site": "North",
        "x": {"unit": "m", "value": 217659.6},
        "y": {"unit": "m", "value": 3184995.1},
        "z": {"unit": "m", "value": 2185.0},
    },
}
DESIGN_PATH = "telescope.camera.number_of_pixels"
DEGRADATION_PATH = "telescope.optics.primary.degradation"
DESIGN_VALUE = {"value": 1764}
PULSE_SHAPE_PATH = "telescope.camera.signal_chain.pulse_shape"
PULSE_SHAPE_TABLE = "fadc_pulse_shape-1.0.0.ecsv"
BASE_VERSION = "7.0.0"
MODEL_VERSION = "8.0.0"


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _record(instrument, path, version, value, activity_id=None):
    record = {
        "instrument": instrument,
        "parameter": path,
        "parameter_version": version,
        "schema_version": "1.0.0",
        "value": value,
    }
    if activity_id is not None:
        record["provenance"] = {"activity_id": activity_id}
    return record


@pytest.fixture
def pulse_shape_table(make_ecsv):
    return make_ecsv({"time": ("ns", [0.0, 1.0, 2.0]), "amplitude": (None, [0.0, 1.0, 0.5])})


@pytest.fixture
def simulation_models(tmp_test_directory):
    """Synthetic model with production 7.0.0 (base) and a production 8.0.0 directory."""
    root = Path(str(tmp_test_directory)) / "model"
    model = root / "simulation-models"
    productions = model / "productions"
    _write_json(
        productions / BASE_VERSION / "LSTN-design.json",
        {
            "model_version": BASE_VERSION,
            "parameters": {
                "telescope": {
                    "camera": {"number_of_pixels": "1.0.0"},
                    "optics": {"primary": {"degradation": "1.0.0"}},
                }
            },
            "production_table_name": "LSTN-design",
        },
    )
    _write_json(
        productions / BASE_VERSION / "LSTN-01.json",
        {
            "design": "LSTN-design",
            "model_version": BASE_VERSION,
            "parameters": {"telescope": {"position": "1.0.0"}},
            "production_table_name": "LSTN-01",
        },
    )
    _write_json(
        productions / BASE_VERSION / "global.json",
        {"model_version": BASE_VERSION, "parameters": {}, "production_table_name": "global"},
    )
    _write_json(productions / BASE_VERSION / "info.yml", {"model_version": BASE_VERSION})
    _write_json(
        model
        / "model_parameters"
        / "LSTN-design"
        / "telescope"
        / "camera"
        / "number_of_pixels"
        / "number_of_pixels-1.0.0.json",
        _record("LSTN-design", DESIGN_PATH, "1.0.0", DESIGN_VALUE),
    )
    _write_json(
        model / "model_parameters" / "LSTN-01" / "telescope" / "position" / "position-1.0.0.json",
        _record("LSTN-01", POSITION_PATH, "1.0.0", POSITION_V1),
    )
    _write_json(
        model
        / "model_parameters"
        / "LSTN-design"
        / "telescope"
        / "optics"
        / "primary"
        / "degradation"
        / "degradation-1.0.0.json",
        _record("LSTN-design", DEGRADATION_PATH, "1.0.0", {"factor": {"value": 1}}),
    )
    return root


@pytest.fixture
def setting_repository(tmp_test_directory, pulse_shape_table):
    """Synthetic setting repository with one pulse-shape activity and one position activity."""
    root = Path(str(tmp_test_directory)) / "setting"
    pulse_directory = (
        root
        / "output"
        / "LSTN-01"
        / "telescope.camera.signal_chain.pulse_shape"
        / ACTIVITY_ID
        / "telescope"
        / "camera"
        / "signal_chain"
        / "pulse_shape"
    )
    _write_json(
        pulse_directory / "pulse_shape-1.0.0.json",
        _record("LSTN-01", PULSE_SHAPE_PATH, "1.0.0", {"table": PULSE_SHAPE_TABLE}, ACTIVITY_ID),
    )
    (pulse_directory / PULSE_SHAPE_TABLE).write_text(pulse_shape_table, encoding="utf-8")
    position_directory = (
        root
        / "output"
        / "LSTN-01"
        / "telescope.position"
        / OTHER_ACTIVITY_ID
        / "telescope"
        / "position"
    )
    _write_json(
        position_directory / "position-2.0.0.json",
        _record("LSTN-01", POSITION_PATH, "2.0.0", POSITION_V2, OTHER_ACTIVITY_ID),
    )
    return root


def _info(changes, **overrides):
    info = {
        "model_version": MODEL_VERSION,
        "schema_version": builder.INFO_SCHEMA_VERSION,
        "model_update": "full_update",
        "model_version_history": [BASE_VERSION],
        "model_status": "development",
        "description": "test production",
        "changes": changes,
    }
    info.update(overrides)
    return info


def _write_info(model_root, info):
    directory = builder.production_directory(model_root, MODEL_VERSION)
    directory.mkdir(parents=True, exist_ok=True)
    ascii_handler.write_data_to_file(info, directory / "info.yml")


def _full_changes():
    return {
        "LSTN-01": {
            POSITION_PATH: {"version": "2.0.0", "activity_id": OTHER_ACTIVITY_ID},
            PULSE_SHAPE_PATH: {"version": "1.0.0", "activity_id": ACTIVITY_ID},
        },
        "LSTN-02": {
            "design": "LSTN-design",
            DEGRADATION_PATH: {"version": None},
        },
    }


def _build(model_root, setting_root, **kwargs):
    builder.build_production(
        model_root, MODEL_VERSION, setting_repository_path=setting_root, **kwargs
    )


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_build_writes_tables_records_and_tables(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))

    _build(simulation_models, setting_repository)

    production = builder.production_directory(simulation_models, MODEL_VERSION)
    lstn01 = _load(production / "LSTN-01.json")
    assert lstn01["design"] == "LSTN-design"
    assert lstn01["model_version"] == MODEL_VERSION
    assert lstn01["parameters"]["telescope"]["position"] == "2.0.0"
    assert lstn01["parameters"]["telescope"]["camera"]["signal_chain"]["pulse_shape"] == "1.0.0"
    lstn02 = _load(production / "LSTN-02.json")
    assert lstn02["design"] == "LSTN-design"
    assert lstn02["parameters"] == {"telescope": {"optics": {"primary": {"degradation": None}}}}
    assert _load(production / "global.json")["parameters"] == {}

    pulse_file = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "camera"
        / "signal_chain"
        / "pulse_shape"
        / "pulse_shape-1.0.0.json"
    )
    pulse = _load(pulse_file)
    assert pulse["provenance"] == {"activity_id": ACTIVITY_ID}
    assert pulse["value"] == {"table": PULSE_SHAPE_TABLE}
    assert pulse_file.with_name(PULSE_SHAPE_TABLE).is_file()
    position_file = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    assert _load(position_file)["value"] == POSITION_V2
    assert _load(position_file)["provenance"] == {"activity_id": OTHER_ACTIVITY_ID}


def test_build_record_files_use_repository_format(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))

    _build(simulation_models, setting_repository)

    position_file = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    expected = json.dumps(_load(position_file), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert position_file.read_text(encoding="utf-8") == expected


def test_build_resolves_new_element_with_design(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))

    _build(simulation_models, setting_repository)

    from simtools.model_repository.repository import ModelRepository

    repository = ModelRepository.from_files(simulation_models)
    resolved = repository.resolve(MODEL_VERSION, "LSTN-02")
    assert resolved.absent == [DEGRADATION_PATH]
    assert resolved.parameters[DESIGN_PATH]["owner"] == "LSTN-design"
    assert POSITION_PATH not in resolved.parameters
    resolved_01 = repository.resolve(MODEL_VERSION, "LSTN-01")
    assert resolved_01.parameters[POSITION_PATH]["parameter_version"] == "2.0.0"
    assert resolved_01.parameters[DESIGN_PATH]["owner"] == "LSTN-design"


def test_build_removes_local_record(simulation_models, setting_repository):
    changes = {"LSTN-01": {POSITION_PATH: {"version": None}}}
    _write_info(simulation_models, _info(changes))

    _build(simulation_models, setting_repository)

    table = _load(builder.production_directory(simulation_models, MODEL_VERSION) / "LSTN-01.json")
    assert "telescope" not in table["parameters"]


def test_build_existing_identical_record_is_accepted(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)

    _build(simulation_models, setting_repository)


def test_build_existing_different_record_requires_ignore_flag(
    simulation_models, setting_repository
):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    record_file = (
        setting_repository
        / "output"
        / "LSTN-01"
        / "telescope.position"
        / OTHER_ACTIVITY_ID
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    changed = _load(record_file)
    changed["value"]["utm"]["x"]["value"] = 42
    _write_json(record_file, changed)

    with pytest.raises(FileExistsError, match="ignore_existing_parameter_version"):
        _build(simulation_models, setting_repository)

    _build(simulation_models, setting_repository, ignore_existing=True)
    target = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    assert _load(target)["value"]["utm"]["x"]["value"] == 42


def test_build_activity_path_for_multi_record_activity(simulation_models, setting_repository):
    _write_json(
        setting_repository
        / "output"
        / "LSTN-01"
        / "telescope"
        / OTHER_ACTIVITY_ID
        / "telescope"
        / "position"
        / "position-2.0.0.json",
        _record("LSTN-01", POSITION_PATH, "2.0.0", POSITION_V2, OTHER_ACTIVITY_ID),
    )
    _write_json(
        setting_repository
        / "output"
        / "LSTN-01"
        / "telescope"
        / OTHER_ACTIVITY_ID
        / "telescope"
        / "camera"
        / "number_of_pixels"
        / "number_of_pixels-1.0.0.json",
        _record("LSTN-01", DESIGN_PATH, "1.0.0", DESIGN_VALUE, OTHER_ACTIVITY_ID),
    )
    activity = {"activity_id": OTHER_ACTIVITY_ID, "activity_path": "telescope"}
    changes = {
        "LSTN-01": {
            POSITION_PATH: {"version": "2.0.0", **activity},
            DESIGN_PATH: {"version": "1.0.0", **activity},
        }
    }
    _write_info(simulation_models, _info(changes))

    _build(simulation_models, setting_repository)

    table = _load(builder.production_directory(simulation_models, MODEL_VERSION) / "LSTN-01.json")
    assert table["parameters"]["telescope"]["position"] == "2.0.0"
    assert table["parameters"]["telescope"]["camera"]["number_of_pixels"] == "1.0.0"


def test_build_missing_activity_record_raises(simulation_models, setting_repository):
    changes = {"LSTN-01": {POSITION_PATH: {"version": "3.0.0", "activity_id": ACTIVITY_ID}}}
    _write_info(simulation_models, _info(changes))

    with pytest.raises(FileNotFoundError, match="Parameter-setting output not found"):
        _build(simulation_models, setting_repository)


def test_build_rejects_activity_with_other_activity_id(simulation_models, setting_repository):
    changes = {
        "LSTN-01": {
            POSITION_PATH: {
                "version": "2.0.0",
                "activity_id": ACTIVITY_ID,
                "activity_path": "telescope.position",
            }
        }
    }
    _write_info(simulation_models, _info(changes))
    misplaced = (
        setting_repository
        / "output"
        / "LSTN-01"
        / "telescope.position"
        / ACTIVITY_ID
        / "telescope"
        / "position"
    )
    _write_json(
        misplaced / "position-2.0.0.json",
        _record("LSTN-01", POSITION_PATH, "2.0.0", POSITION_V2, OTHER_ACTIVITY_ID),
    )

    with pytest.raises(ValueError, match="record activity_id differs"):
        _build(simulation_models, setting_repository)


def test_build_rejects_value_entry_with_table_reference(simulation_models, setting_repository):
    changes = {
        "LSTN-01": {PULSE_SHAPE_PATH: {"version": "1.0.0", "value": {"table": PULSE_SHAPE_TABLE}}}
    }
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match="cannot reference table files"):
        _build(simulation_models, setting_repository)


def test_build_version_only_entry_must_exist(simulation_models, setting_repository):
    _write_info(
        simulation_models,
        _info({"LSTN-01": {POSITION_PATH: {"version": "1.0.0"}}}),
    )
    _build(simulation_models, setting_repository)

    _write_info(
        simulation_models,
        _info({"LSTN-01": {POSITION_PATH: {"version": "9.0.0"}}}),
    )
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _build(simulation_models, setting_repository)


def test_build_value_entry_is_written_and_validated(simulation_models, setting_repository):
    changes = {"LSTN-01": {POSITION_PATH: {"version": "3.0.0", "value": POSITION_V1}}}
    _write_info(simulation_models, _info(changes))

    _build(simulation_models, setting_repository)

    record = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "position"
        / "position-3.0.0.json"
    )
    written = _load(record)
    assert written["instrument"] == "LSTN-01"
    assert written["parameter_version"] == "3.0.0"
    assert "provenance" not in written


def test_build_value_entry_with_unknown_path_raises(simulation_models, setting_repository):
    changes = {"LSTN-01": {"telescope.unknown_parameter": {"version": "1.0.0", "value": 1}}}
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match="Unknown model parameter path"):
        _build(simulation_models, setting_repository)


def test_build_rejects_design_of_existing_element(simulation_models, setting_repository):
    changes = {"LSTN-01": {"design": "LSTN-design"}}
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match="design can only be set for a new element"):
        _build(simulation_models, setting_repository)


def test_build_rejects_unknown_design(simulation_models, setting_repository):
    changes = {"LSTN-03": {"design": "LSTN-unknown", POSITION_PATH: {"version": "1.0.0"}}}
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match="is not a production table of the base"):
        _build(simulation_models, setting_repository)


def test_build_rejects_record_path_conflict(simulation_models, setting_repository):
    changes = {
        "LSTN-01": {
            "telescope": {"version": "1.0.0"},
            POSITION_PATH: {"version": "2.0.0"},
        }
    }
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match=r"conflicts|namespace"):
        _build(simulation_models, setting_repository)


def test_check_passes_after_build(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)

    builder.check_production(simulation_models, MODEL_VERSION)


def test_check_reports_all_differences(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    production = builder.production_directory(simulation_models, MODEL_VERSION)
    table_file = production / "LSTN-01.json"
    table = _load(table_file)
    table["parameters"]["telescope"]["position"] = "1.0.0"
    _write_json(table_file, table)
    (production / "LSTN-99.json").write_text("{}", encoding="utf-8")
    changes = _full_changes()
    changes["LSTN-01"][POSITION_PATH] = {"version": "2.0.0", "value": POSITION_V1}
    changes["LSTN-01"][PULSE_SHAPE_PATH]["activity_id"] = OTHER_ACTIVITY_ID
    changes["LSTN-01"]["telescope.optics.primary"] = {"version": "1.0.0"}
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match="check failed") as exc_info:
        builder.check_production(simulation_models, MODEL_VERSION)

    message = str(exc_info.value)
    assert "production table differs from info.yml: LSTN-01" in message
    assert "unexpected production table: LSTN-99" in message
    assert "record value differs from info.yml" in message
    assert "record activity_id differs" in message
    assert "record missing: LSTN-01 telescope.optics.primary 1.0.0" in message


def test_check_reports_missing_tables(simulation_models, setting_repository):
    _write_info(simulation_models, _info({}))

    with pytest.raises(ValueError, match="missing production table: LSTN-01"):
        builder.check_production(simulation_models, MODEL_VERSION)


def test_check_reports_broken_reference(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    production = builder.production_directory(simulation_models, MODEL_VERSION)
    table_file = production / "LSTN-01.json"
    table = _load(table_file)
    table["parameters"]["telescope"]["position"] = "9.9.9"
    _write_json(table_file, table)

    with pytest.raises(ValueError, match="cannot resolve production table LSTN-01"):
        builder.check_production(simulation_models, MODEL_VERSION)


def test_check_without_base_still_resolves(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    info = _info(_full_changes())
    info["model_version_history"] = []
    _write_info(simulation_models, info)

    builder.check_production(simulation_models, MODEL_VERSION)

    production = builder.production_directory(simulation_models, MODEL_VERSION)
    table = _load(production / "LSTN-01.json")
    table["parameters"]["telescope"]["position"] = "9.9.9"
    _write_json(production / "LSTN-01.json", table)
    with pytest.raises(ValueError, match="cannot resolve production table LSTN-01"):
        builder.check_production(simulation_models, MODEL_VERSION)


def test_initialize_production_patch_and_full_update(simulation_models):
    base_info = {
        "model_version": BASE_VERSION,
        "model_update": "patch_update",
        "model_version_history": ["6.0.0"],
        "setting_workflows_git_tag": "main",
        "setting_workflows_git_repository": "https://example.org/repo.git",
    }
    _write_json(
        builder.production_directory(simulation_models, BASE_VERSION) / "info.yml", base_info
    )
    builder.initialize_production(simulation_models, MODEL_VERSION, BASE_VERSION, "patch_update")
    created = ascii_handler.collect_data_from_file(
        builder.production_directory(simulation_models, MODEL_VERSION) / "info.yml"
    )
    assert created["model_version_history"] == ["6.0.0", BASE_VERSION]
    assert created["model_update"] == "patch_update"
    assert created["setting_workflows_git_tag"] == "main"
    assert created["changes"] == {}
    assert created["schema_version"] == builder.INFO_SCHEMA_VERSION

    other = "8.0.1"
    builder.initialize_production(simulation_models, other, BASE_VERSION, "full_update")
    full = ascii_handler.collect_data_from_file(
        builder.production_directory(simulation_models, other) / "info.yml"
    )
    assert full["model_version_history"] == [BASE_VERSION]


def test_initialize_production_patch_of_full_base_keeps_only_base(simulation_models):
    _write_json(
        builder.production_directory(simulation_models, BASE_VERSION) / "info.yml",
        {"model_version": BASE_VERSION, "model_update": "full_update"},
    )

    builder.initialize_production(simulation_models, MODEL_VERSION, BASE_VERSION, "patch_update")

    created = ascii_handler.collect_data_from_file(
        builder.production_directory(simulation_models, MODEL_VERSION) / "info.yml"
    )
    assert created["model_version_history"] == [BASE_VERSION]


def test_initialize_production_errors(simulation_models):
    with pytest.raises(ValueError, match="Unsupported production update type"):
        builder.initialize_production(simulation_models, MODEL_VERSION, BASE_VERSION, "other")
    with pytest.raises(FileNotFoundError, match="Base production info file"):
        builder.initialize_production(simulation_models, MODEL_VERSION, "6.0.0")
    _write_json(
        builder.production_directory(simulation_models, BASE_VERSION) / "info.yml",
        {"model_version": BASE_VERSION},
    )
    builder.initialize_production(simulation_models, MODEL_VERSION, BASE_VERSION)
    with pytest.raises(FileExistsError, match="already exists"):
        builder.initialize_production(simulation_models, MODEL_VERSION, BASE_VERSION)


def test_load_info_validates_schema_and_version(simulation_models):
    _write_info(simulation_models, _info({}, schema_version="0.2.0"))
    with pytest.raises(ValueError, match=re.escape("schema_version must be 0.3.0")):
        builder.load_info(simulation_models, MODEL_VERSION)

    _write_info(simulation_models, _info({}, model_version="8.0.1"))
    with pytest.raises(ValueError, match=re.escape("model_version 8.0.1")):
        builder.load_info(simulation_models, MODEL_VERSION)

    _write_info(simulation_models, _info({"LSTN-01": {POSITION_PATH: {"unit": "m"}}}))
    with pytest.raises(jsonschema.ValidationError, match="'version' is a required property"):
        builder.load_info(simulation_models, MODEL_VERSION)


def test_load_info_missing_file(simulation_models):
    with pytest.raises(FileNotFoundError, match=re.escape("No info.yml")):
        builder.load_info(simulation_models, "9.9.9")


def test_base_model_version_requires_history():
    assert builder.base_model_version({"model_version_history": ["7.0.0", "7.0.1"]}) == "7.0.1"
    with pytest.raises(ValueError, match="model_version_history"):
        builder.base_model_version({"model_version_history": []})


def test_base_tables_must_match_file_names(simulation_models):
    _write_json(
        simulation_models / "simulation-models" / "productions" / "9.0.0" / "LSTN-01.json",
        {"production_table_name": "LSTN-02", "parameters": {}},
    )
    with pytest.raises(ValueError, match="must match the file name"):
        builder._read_base_tables(  # pylint: disable=protected-access
            simulation_models / "simulation-models", "9.0.0"
        )
    with pytest.raises(FileNotFoundError, match=re.escape("Base production 9.9.9 not found")):
        builder._read_base_tables(  # pylint: disable=protected-access
            simulation_models / "simulation-models", "9.9.9"
        )


def test_set_and_pop_leaf_helpers():
    parameters = {"a": {"b": {"c": "1.0.0"}}}
    builder._set_leaf(parameters, ["a", "b", "d"], "2.0.0")  # pylint: disable=protected-access
    assert parameters == {"a": {"b": {"c": "1.0.0", "d": "2.0.0"}}}
    builder._pop_leaf(parameters, ["a", "b", "c"])  # pylint: disable=protected-access
    builder._pop_leaf(parameters, ["a", "b", "d"])  # pylint: disable=protected-access
    assert parameters == {}
    builder._pop_leaf(parameters, ["x", "y"])  # pylint: disable=protected-access
    assert parameters == {}
    with pytest.raises(ValueError, match="conflicts"):
        builder._set_leaf(  # pylint: disable=protected-access
            {"a": "1.0.0"}, ["a", "b"], "2.0.0"
        )
    with pytest.raises(ValueError, match="namespace"):
        builder._set_leaf(  # pylint: disable=protected-access
            {"a": {"b": {"c": "1.0.0"}}}, ["a", "b"], "2.0.0"
        )


def test_table_reference_helpers():
    value = {"table": "a.ecsv", "nested": {"table": "dir/b.ecsv"}, "items": [{"table": "c.ecsv"}]}
    assert builder.table_references(value) == [
        ("table", "a.ecsv"),
        ("nested.table", "dir/b.ecsv"),
        ("items.table", "c.ecsv"),
    ]
    assert builder.with_table_names(value) == {
        "table": "a.ecsv",
        "nested": {"table": "b.ecsv"},
        "items": [{"table": "c.ecsv"}],
    }
    assert builder.table_references(3) == []


def test_create_setting_source(tmp_test_directory):
    info = {"setting_workflows_git_tag": "info-tag", "setting_workflows_git_repository": "r"}
    local = builder.create_setting_source(info, setting_repository_path=tmp_test_directory)
    assert isinstance(local, builder.LocalSettingSource)
    with pytest.raises(ValueError, match="either a local setting repository path"):
        builder.create_setting_source(
            info, setting_repository_path=tmp_test_directory, setting_workflows_git_tag="x"
        )
    git = builder.create_setting_source(info, setting_workflows_git_tag="cmd-tag")
    assert isinstance(git, builder.GitSettingSource)
    assert git._tag == "cmd-tag"  # pylint: disable=protected-access
    assert builder.create_setting_source(info)._tag == "info-tag"  # pylint: disable=protected-access
    default = builder.create_setting_source({})
    assert default._tag == builder.DEFAULT_GIT_TAG  # pylint: disable=protected-access


def test_local_setting_source_reads_files(tmp_test_directory):
    root = Path(str(tmp_test_directory))
    _write_json(root / "output" / "a.json", {"key": 1})
    source = builder.LocalSettingSource(root)
    assert source.read_json("output/a.json") == {"key": 1}
    assert source.read_bytes("output/a.json").endswith(b"\n")
    with pytest.raises(FileNotFoundError, match="Parameter-setting output not found"):
        source.read_bytes("output/missing.json")


def test_git_setting_source_urls(mocker):
    collect = mocker.patch.object(builder.ascii_handler, "collect_data_from_git", return_value={})
    source = builder.GitSettingSource("https://example.org/repo.git/", "tag")
    assert source.read_json("output/a.json") == {}
    collect.assert_called_once_with(
        file_name="output/a.json", git_repository="https://example.org/repo.git", git_branch="tag"
    )

    urlopen = mocker.patch.object(builder.urllib.request, "urlopen")
    urlopen.return_value.__enter__.return_value.read.return_value = b"data"
    assert source.read_bytes("output/a.ecsv") == b"data"
    assert urlopen.call_args.args[0] == "https://example.org/repo/-/raw/tag/output/a.ecsv"

    raw = builder.GitSettingSource("https://example.org/repo/-/raw", "main")
    raw.read_bytes("output/b.ecsv")
    assert urlopen.call_args.args[0] == "https://example.org/repo/-/raw/main/output/b.ecsv"

    error = builder.urllib.error.HTTPError("url", 404, "Not Found", None, io.BytesIO(b""))
    urlopen.side_effect = error
    with pytest.raises(FileNotFoundError, match="Failed to download"):
        source.read_bytes("output/c.ecsv")


def test_write_file_refuses_different_content(tmp_test_directory):
    target = Path(str(tmp_test_directory)) / "nested" / "file.json"
    builder._write_file(target, b"one", overwrite=False)  # pylint: disable=protected-access
    builder._write_file(target, b"one", overwrite=False)  # pylint: disable=protected-access
    with pytest.raises(FileExistsError, match="ignore_existing_parameter_version"):
        builder._write_file(target, b"two", overwrite=False)  # pylint: disable=protected-access
    builder._write_file(target, b"two", overwrite=True)  # pylint: disable=protected-access
    assert target.read_bytes() == b"two"


def test_validate_record_tables_uses_declared_columns(make_ecsv):
    tables = {
        "good.ecsv": make_ecsv({"time": ("ns", [0.0]), "amplitude": (None, [1.0])}).encode(),
        "bad.ecsv": make_ecsv({"time": ("s", [0.0])}).encode(),
    }
    builder.validate_record_tables(
        PULSE_SHAPE_PATH,
        {"table": "good.ecsv"},
        lambda name: tables[name],
    )
    with pytest.raises(ValueError, match="invalid"):
        builder.validate_record_tables(
            PULSE_SHAPE_PATH,
            {"table": "bad.ecsv"},
            lambda name: tables[name],
        )


def test_encode_json_matches_repository_format():
    assert builder.encode_json({"b": 1, "a": "\u00e9"}) == (b'{\n  "a": "\xc3\xa9",\n  "b": 1\n}\n')


def test_build_rejects_setting_record_with_other_version(simulation_models, setting_repository):
    changes = {"LSTN-01": {POSITION_PATH: {"version": "2.0.0", "activity_id": OTHER_ACTIVITY_ID}}}
    record = (
        setting_repository
        / "output"
        / "LSTN-01"
        / "telescope.position"
        / OTHER_ACTIVITY_ID
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    data = _load(record)
    data["parameter_version"] = "2.0.1"
    _write_json(record, data)
    _write_info(simulation_models, _info(changes))

    with pytest.raises(ValueError, match="parameter_version"):
        _build(simulation_models, setting_repository)


def test_build_rejects_setting_record_without_value_or_schema_version(
    simulation_models, setting_repository
):
    _write_info(
        simulation_models,
        _info({"LSTN-01": {POSITION_PATH: {"version": "2.0.0", "activity_id": OTHER_ACTIVITY_ID}}}),
    )
    record = (
        setting_repository
        / "output"
        / "LSTN-01"
        / "telescope.position"
        / OTHER_ACTIVITY_ID
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    data = _load(record)
    del data["value"]
    _write_json(record, data)
    with pytest.raises(ValueError, match="has no value"):
        _build(simulation_models, setting_repository)

    data["value"] = POSITION_V2
    data["schema_version"] = "9.9.9"
    _write_json(record, data)
    with pytest.raises(ValueError, match="schema_version does not match"):
        _build(simulation_models, setting_repository)


def test_check_reports_record_version_difference(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    record = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    data = _load(record)
    data["parameter_version"] = "2.0.1"
    _write_json(record, data)

    with pytest.raises(ValueError, match=re.escape("record version differs")):
        builder.check_production(simulation_models, MODEL_VERSION)


def _write_position_record(simulation_models, provenance):
    record = (
        simulation_models
        / "simulation-models"
        / "model_parameters"
        / "LSTN-01"
        / "telescope"
        / "position"
        / "position-2.0.0.json"
    )
    data = _record("LSTN-01", POSITION_PATH, "2.0.0", POSITION_V2)
    if provenance is not None:
        data["provenance"] = provenance
    _write_json(record, data)


def test_check_accepts_legacy_source_activity_id(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    _write_position_record(
        simulation_models,
        {"legacy_sources": [{"activity_id": OTHER_ACTIVITY_ID, "version": "2.0.0"}]},
    )

    builder.check_production(simulation_models, MODEL_VERSION)


def test_check_warns_for_record_without_provenance(simulation_models, setting_repository, caplog):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    _write_position_record(simulation_models, None)

    with caplog.at_level("WARNING"):
        builder.check_production(simulation_models, MODEL_VERSION)

    assert "record has no provenance, activity_id not verified" in caplog.text


def test_check_rejects_provenance_without_matching_activity(simulation_models, setting_repository):
    _write_info(simulation_models, _info(_full_changes()))
    _build(simulation_models, setting_repository)
    _write_position_record(
        simulation_models,
        {"activity_id": "other", "legacy_sources": [{"activity_id": "else"}]},
    )

    with pytest.raises(ValueError, match=re.escape("record activity_id differs")):
        builder.check_production(simulation_models, MODEL_VERSION)


def test_record_changes_skip_design_and_legacy_entries():
    changes = {
        "design": "LSTN-design",
        POSITION_PATH: {"version": "1.0.0", "activity_id": ACTIVITY_ID},
        "calibration_devices": {"version": "2.0.0", "activity_id": ACTIVITY_ID, "legacy": True},
    }
    assert list(builder._record_changes(changes)) == [POSITION_PATH]
