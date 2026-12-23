"""Tests for the CORSIKA simulation stage."""

import pathlib
import shlex

import astropy.units as u
import pytest

from simtools.runners.chain_spec import parse_chain
from simtools.runners.corsika_stage import CorsikaStage
from simtools.runners.stages import StageInputs, StreamTo
from simtools.runners.stream_fanout import main as stream_fanout_main


def test_corsika_stage_directories(corsika_stage_mock_array_model):
    stage = corsika_stage_mock_array_model

    assert "corsika_sim_telarray" not in str(stage.runner_service.directory)
    assert "corsika" in str(stage.runner_service.directory)
    assert isinstance(stage.runner_service.directory, pathlib.Path)


def test_instances_use_first_shower_configuration(corsika_config_mock_array_model):
    inputs = StageInputs(
        array_models=(),
        simulation_parameters=(),
        shower_configurations=(corsika_config_mock_array_model, None),
        args={"sequential": True, "save_corsika_output": True},
    )

    (stage,) = CorsikaStage.instances(inputs, label="test")

    assert stage.corsika_config is corsika_config_mock_array_model
    assert stage.sequential
    assert stage.save_output


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (["corsika", "corsika_to_stream"], True),
        (["corsika", "sim_telarray"], False),
        (["corsika"], False),
    ],
)
def test_instances_select_direct_stream_for_stream_readers_only(
    corsika_config_mock_array_model, items, expected
):
    inputs = StageInputs(
        array_models=(),
        simulation_parameters=(),
        shower_configurations=(corsika_config_mock_array_model,),
        args={},
        context=corsika_config_mock_array_model.context,
        chain=parse_chain(items),
    )

    (stage,) = CorsikaStage.instances(inputs)

    assert stage.direct_stream is expected


def test_prepare_writes_corsika_lines(corsika_stage_mock_array_model):
    lines = corsika_stage_mock_array_model.prepare(run_number=1)

    assert lines[0].startswith("export CORSIKA_DATA=")
    assert lines[-2] == "# Running corsika"
    assert "corsika" in lines[-1]
    assert "corsika_output" in corsika_stage_mock_array_model.file_list


def test_prepare_rejects_input_and_invalid_runs(corsika_stage_mock_array_model):
    with pytest.raises(ValueError, match="CORSIKA does not read an input product"):
        corsika_stage_mock_array_model.prepare(run_number=1, input_file="input")
    with pytest.raises(ValueError, match=r"^Invalid type of run number"):
        corsika_stage_mock_array_model.prepare(run_number=-2)
    with pytest.raises(ValueError, match=r"^could not convert string to float"):
        corsika_stage_mock_array_model.prepare(run_number="test")


def test_prepare_streams_to_downstream_commands(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-stream",
        sequential=True,
        context=corsika_stage_mock_array_model.context,
    )

    stage.prepare(run_number=1, output=StreamTo(("first command", "second command")))

    config = stage.stream_service.get_file_name("multi_pipe_config", run_number=1)
    assert config.read_text(encoding="utf-8") == "first command\n\nsecond command\n\n"
    script = stage.stream_service.get_file_name("multi_pipe_script", run_number=1)
    script_text = script.read_text(encoding="utf-8")
    assert "multipipe_corsika" in script_text
    assert "--sequential" in script_text
    assert "multi_pipe_config" in stage.file_list


def test_prepare_uses_direct_script_for_one_downstream_command(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-direct-stream",
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True

    stage.prepare(run_number=1, output=StreamTo(("obdeect camera run -",)))

    script = stage.stream_service.get_file_name("multi_pipe_script", run_number=1)
    script_text = script.read_text(encoding="utf-8")
    assert script_text.startswith("#!/usr/bin/env bash\nset +e\n")
    assert "status=$?" in script_text
    assert f"printf '%s\\n' \"$status\" > {shlex.quote(str(stage.stream_status_file))}" in (
        script_text
    )
    assert 'exit "$status"' in script_text
    assert "multipipe_corsika" not in script_text
    assert "obdeect camera run -" in script_text
    assert "multi_pipe_config" not in stage.file_list
    assert script.stat().st_mode & 0o111


def _check_status_argv(run_lines):
    """Return the stream_fanout argument vector of the status-check line from prepare."""
    return shlex.split(run_lines[-1])[3:]


def test_prepare_appends_status_check_for_direct_stream(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-status-check",
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True

    lines = stage.prepare(run_number=1, output=StreamTo(("obdeect camera run -",)))

    assert stage.stream_status_file is not None
    assert (
        stage.stream_status_file.parent
        == stage.stream_service.get_file_name("multi_pipe_script", run_number=1).parent
    )
    assert stage.stream_status_file.name.startswith(
        stage.stream_service.get_file_name("multi_pipe_script", run_number=1).name
    )
    command = shlex.split(lines[-1])
    assert command[1:3] == ["-m", "simtools.runners.stream_fanout"]
    assert _check_status_argv(lines) == ["--check-status", str(stage.stream_status_file)]


def test_prepare_has_no_status_check_without_direct_stream(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-no-status-check",
        context=corsika_stage_mock_array_model.context,
    )

    lines = stage.prepare(run_number=1, output=StreamTo(("sim_telarray -",)))

    assert stage.stream_status_file is None
    assert "--check-status" not in "\n".join(lines)


def test_check_status_success_path(corsika_stage_mock_array_model, mocker, capsys):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-status-success",
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True
    lines = stage.prepare(run_number=1, output=StreamTo(("obdeect camera run -",)))
    stage.stream_status_file.write_text("0\n", encoding="utf-8")

    mocker.patch("sys.argv", ["stream_fanout", *_check_status_argv(lines)])
    assert stream_fanout_main() == 0
    assert capsys.readouterr().err == ""


def test_check_status_failure_path(corsika_stage_mock_array_model, mocker, capsys):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-status-failure",
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True
    lines = stage.prepare(run_number=1, output=StreamTo(("obdeect camera run -",)))
    stage.stream_status_file.write_text("3\n", encoding="utf-8")

    mocker.patch("sys.argv", ["stream_fanout", *_check_status_argv(lines)])
    assert stream_fanout_main() == 1
    assert "CORSIKA stream consumer exited with status 3." in capsys.readouterr().err


def test_check_status_missing_marker_fails(corsika_stage_mock_array_model, mocker, capsys):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-status-missing",
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True
    lines = stage.prepare(run_number=1, output=StreamTo(("obdeect camera run -",)))
    stage.stream_status_file.unlink(missing_ok=True)

    mocker.patch("sys.argv", ["stream_fanout", *_check_status_argv(lines)])
    assert stream_fanout_main() == 1
    assert "Cannot read successful CORSIKA stream status" in capsys.readouterr().err


def test_prepare_fans_out_and_saves_obdeect_stream(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-direct-fanout",
        save_output=True,
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True

    stage.prepare(
        run_number=1,
        output=StreamTo(("obdeect consumer-a -", "obdeect consumer-b -")),
    )

    script = stage.stream_service.get_file_name("multi_pipe_script", run_number=1)
    script_text = script.read_text(encoding="utf-8")
    assert "simtools.runners.stream_fanout" in script_text
    assert "--command 'obdeect consumer-a -'" in script_text
    assert "--command 'obdeect consumer-b -'" in script_text
    assert f"--command 'zstd > {stage.output_file(1)}'" in script_text
    assert "multipipe_corsika" not in script_text
    assert "multi_pipe_config" not in stage.file_list


def test_prepare_uses_sequential_spooling_for_obdeect(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-sequential",
        sequential=True,
        context=corsika_stage_mock_array_model.context,
    )
    stage.direct_stream = True

    stage.prepare(run_number=1, output=StreamTo(("obdeect camera run -",)))

    script = stage.stream_service.get_file_name("multi_pipe_script", run_number=1)
    script_text = script.read_text(encoding="utf-8")
    assert "simtools.runners.stream_fanout" in script_text
    assert "--sequential" in script_text
    assert "multipipe_corsika" not in script_text


def test_prepare_keeps_simtel_sequential_on_multipipe(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-simtel-sequential",
        sequential=True,
        context=corsika_stage_mock_array_model.context,
    )

    stage.prepare(run_number=1, output=StreamTo(("sim_telarray -",)))

    script = stage.stream_service.get_file_name("multi_pipe_script", run_number=1)
    script_text = script.read_text(encoding="utf-8")
    assert "multipipe_corsika" in script_text
    assert "--sequential" in script_text


def test_prepare_stream_saves_corsika_output(corsika_stage_mock_array_model):
    stage = CorsikaStage(
        corsika_stage_mock_array_model.corsika_config,
        label="test-save",
        save_output=True,
        context=corsika_stage_mock_array_model.context,
    )

    stage.prepare(run_number=1, output=StreamTo(("command",)))

    config_text = stage.stream_service.get_file_name("multi_pipe_config", run_number=1).read_text(
        encoding="utf-8"
    )
    assert config_text.count("zstd >") == 1
    assert f"zstd > {stage.output_file(1)}" in config_text


def test_corsika_executable(corsika_stage_mock_array_model):
    stage = corsika_stage_mock_array_model
    stage.corsika_config.use_curved_atmosphere = False
    assert stage._corsika_executable() == stage.context.software.corsika_path / "corsika"
    stage.corsika_config.use_curved_atmosphere = True
    assert stage._corsika_executable() == stage.context.software.corsika_path / "corsika_curved"


@pytest.mark.parametrize("transition_energy", [None, 120 * u.GeV])
def test_environment(corsika_stage_mock_array_model, transition_energy):
    stage = corsika_stage_mock_array_model
    stage.context.software.he_interaction = "qgs3"
    stage.context.software.le_interaction = "urqmd"
    stage.context = stage.context.replace(
        args={"corsika_hadronic_transition_energy": transition_energy},
    )

    expected = {
        "SIMTOOLS_CORSIKA_HE_INTERACTION": "qgs3",
        "SIMTOOLS_CORSIKA_LE_INTERACTION": "urqmd",
    }
    if transition_energy is not None:
        expected["SIMTOOLS_CORSIKA_HADRONIC_TRANSITION_ENERGY_GEV"] = "120.0"
    assert stage.environment() == expected


def test_resources(corsika_stage_mock_array_model):
    assert corsika_stage_mock_array_model.get_resources(runtime=2.5)["runtime"] == pytest.approx(
        2.5
    )


def test_output_paths_are_shell_quoted(corsika_stage_mock_array_model, tmp_test_directory):
    stage = corsika_stage_mock_array_model
    stage.runner_service.directory = pathlib.Path(tmp_test_directory) / "space ; $(touch marker)"
    stage.runner_service.directory.mkdir(parents=True)
    stage.save_output = True

    lines = stage.prepare(run_number=1, output=StreamTo(("command",)))

    output = stage.output_file(1)
    assert lines[0] == f"export CORSIKA_DATA={shlex.quote(str(output.parent))}"
    config = stage.stream_service.get_file_name("multi_pipe_config", run_number=1)
    assert config.read_text(encoding="utf-8").splitlines()[-1] == (
        f"zstd > {shlex.quote(str(output))}"
    )


def test_output_directory_rejects_line_breaks(corsika_stage_mock_array_model, tmp_test_directory):
    stage = corsika_stage_mock_array_model
    stage.runner_service.directory = pathlib.Path(tmp_test_directory) / "invalid\npath"
    with pytest.raises(ValueError, match="output directory cannot contain line breaks"):
        stage.prepare(run_number=1)
