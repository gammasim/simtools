"""Check workflow creation, submission, conflicts, and reruns through the CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

from simtools.constants import METADATA_JSON_SCHEMA, SCHEMA_PATH
from simtools.data_model import schema
from simtools.io import ascii_handler
from simtools.testing import options

_TRIGGER_LOGIC_RECORD = {
    "type": "analog_sum",
    "clipping": {"value": 9999.0, "unit": "mV"},
    "delay_compensation": {"value": 0.0, "unit": "ns"},
    "minimum_signal_sum": {"value": 7.8, "unit": "mV ns"},
    "minimum_time": {"value": 0.5, "unit": "ns"},
    "shaping_offset": {"value": 0.0, "unit": "ns"},
    "threshold": {"value": 200, "unit": "mV"},
}


def _environment_with_interpreter_scripts():
    """Return the environment of an activated interpreter, so ``--run`` finds its applications."""
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    return {**os.environ, "PATH": path}


@pytest.mark.model_version_independent
@pytest.mark.parametrize(
    ("parameter", "value", "changed_value", "field", "expected", "unit"),
    [
        (
            "software.telescope_simulation.photon_threshold",
            '{"value": 121}',
            '{"value": 122}',
            None,
            121,
            None,
        ),
        (
            "telescope.camera.trigger.logic",
            json.dumps(_TRIGGER_LOGIC_RECORD),
            json.dumps({**_TRIGGER_LOGIC_RECORD, "threshold": {"value": 122, "unit": "mV"}}),
            "threshold",
            200,
            "mV",
        ),
    ],
)
def test_setting_workflow_round_trip(
    tmp_test_directory,
    simtools_root_path,
    request,
    parameter,
    value,
    changed_value,
    field,
    expected,
    unit,
):
    """Create, run, rerun and conflict-check one setting for a whole or grouped record."""
    model_source = _model_source_arguments(request, simtools_root_path)
    if model_source is None:
        pytest.skip("A simulation-models checkout is required.")
    root = Path(tmp_test_directory) / "settings"
    command = [
        sys.executable,
        "-m",
        "simtools.applications.create_setting_workflow",
        "--instrument",
        "LSTN-design",
        "--parameter",
        parameter,
        "--parameter_version",
        "99.0.1",
        "--value",
        value,
        "--description",
        "Example setting",
        "--source_url",
        "https://example.org/measurement",
        "--output_path",
        str(root),
        "--workflow_runtime_file",
        str(Path(simtools_root_path) / "tests/integration_tests/setting_workflow_runtime.yaml"),
        "--ignore_runtime_environment",
        *model_source,
        "--disable_log_file",
    ]
    environment = _environment_with_interpreter_scripts()
    subprocess.run(command, capture_output=True, text=True, check=True, env=environment)
    (config_file,) = (root / "input").rglob("config.yml")
    metadata_file = config_file.with_name("input.meta.yml")
    runtime = ascii_handler.collect_data_from_file(config_file.with_name("runtime.yml"))
    assert runtime["runtime_environment"]["image"] == "example.invalid/simtools:test"
    original_inputs = (config_file.read_bytes(), metadata_file.read_bytes())
    assert not (root / "output").exists()
    schema.validate_dict_using_schema(
        ascii_handler.collect_data_from_file(config_file),
        schema_file=SCHEMA_PATH / "application_workflow.metaschema.yml",
        offline=True,
    )
    subprocess.run([*command, "--run"], capture_output=True, text=True, check=True, env=environment)
    output_file_name = f"{parameter.rsplit('.', 1)[-1]}-99.0.1.json"
    (parameter_file,) = (root / "output").rglob(output_file_name)
    output = json.loads(parameter_file.read_text(encoding="utf-8"))
    record_value = output["value"] if field is None else output["value"][field]
    assert record_value["value"] == pytest.approx(expected)
    assert record_value.get("unit") == unit
    assert output["parameter_version"] == "99.0.1"
    jsonschema.validate(
        {key: item for key, item in output.items() if key != "unique_id"},
        ascii_handler.collect_data_from_file(SCHEMA_PATH / "model" / "record.schema.yml"),
    )
    output_metadata = ascii_handler.collect_data_from_file(parameter_file.with_suffix(".meta.yml"))
    schema.validate_dict_using_schema(
        output_metadata, schema_file=METADATA_JSON_SCHEMA, offline=True
    )
    assert output_metadata["ctao"]["activity"]["id"] == config_file.parent.name
    assert (
        "https://example.org/measurement"
        in output_metadata["ctao"]["context"]["associated_data"][0]["description"]
    )
    original_output = json.loads(parameter_file.read_text(encoding="utf-8"))
    subprocess.run([*command, "--run"], capture_output=True, text=True, check=True, env=environment)
    retried_output = json.loads(parameter_file.read_text(encoding="utf-8"))
    original_output.pop("unique_id", None)
    retried_output.pop("unique_id", None)
    assert retried_output == original_output
    assert len(list((root / "output").rglob(output_file_name))) == 1
    assert (config_file.read_bytes(), metadata_file.read_bytes()) == original_inputs
    changed = list(command)
    changed[changed.index("--value") + 1] = changed_value
    conflict = subprocess.run(changed, capture_output=True, text=True, check=False, env=environment)
    assert conflict.returncode != 0
    assert "Conflicting inputs" in conflict.stderr
    assert (config_file.read_bytes(), metadata_file.read_bytes()) == original_inputs


def _model_source_arguments(request, simtools_root_path):
    """Return CLI arguments for the configured filesystem or Git model source."""
    model_path = options.get_mirrored_option(request.config, "simulation_models_path")
    if model_path:
        model_path = Path(model_path)
        if not model_path.is_absolute():
            model_path = Path(simtools_root_path) / model_path
        return (
            ["--simulation_models_path", str(model_path.resolve())] if model_path.is_dir() else None
        )

    git_path = options.get_mirrored_option(request.config, "simulation_models_git_path")
    if git_path:
        git_path = Path(git_path)
        if not git_path.is_absolute():
            git_path = Path(simtools_root_path) / git_path
        git_revision = (
            options.get_mirrored_option(request.config, "simulation_models_git_revision") or "HEAD"
        )
        return [
            "--simulation_models_git_path",
            str(git_path.resolve()),
            "--simulation_models_git_revision",
            git_revision,
        ]

    model_path = Path(simtools_root_path).parent / "simulation-models"
    if model_path.is_dir():
        return ["--simulation_models_path", str(model_path.resolve())]
    return None
