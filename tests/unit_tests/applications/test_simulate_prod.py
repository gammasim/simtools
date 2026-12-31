#!/usr/bin/python3

"""Tests for the simulate_prod application."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import astropy.units as u
import pytest
from jsonschema.exceptions import ValidationError

import simtools.applications.simulate_prod as app
from simtools.configuration.commandline_parser import CommandLineParser
from simtools.io import ascii_handler
from simtools.job_execution.job import ExecutionOptions, JobSpec, SubmissionHandle
from simtools.production_configuration import jobs_io

pytestmark = pytest.mark.usefixtures("_mock_settings_env_vars")


@pytest.fixture
def job_grid_file(tmp_test_directory):
    """Return a two-row production job grid file for parser tests."""
    grid_file = tmp_test_directory / "grid.ecsv"
    row = {
        "run_number": 7,
        "primary": "gamma",
        "azimuth_angle": 45 * u.deg,
        "zenith_angle": 20 * u.deg,
        "ha": 123 * u.deg,
        "dec": -45 * u.deg,
        "energy_min": 30 * u.GeV,
        "energy_max": 10 * u.TeV,
        "cores_per_shower": 10,
        "core_scatter_max": 200 * u.m,
        "view_cone_min": 0 * u.deg,
        "view_cone_max": 5 * u.deg,
        "showers_per_run": 1000,
        "nsb_rate": 0.24,
        "model_version": "7.0.0",
        "array_layout_name": "CTAO-North-Alpha",
        "corsika_le_interaction": "urqmd",
        "corsika_he_interaction": "epos",
    }
    jobs_io.serialize_job_grid(
        [
            row,
            {
                **row,
                "run_number": 11,
                "zenith_angle": 40 * u.deg,
                "array_layout_name": "CTAO-North-Beta",
            },
        ],
        grid_file,
        metadata={"site": "North", "simulation_software": ["corsika", "sim_telarray"]},
    )
    return grid_file


def _parse_with_args(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["simulate_prod.py", *map(str, args)])
    return app.APPLICATION._parse()


def _job_grid_args(job_grid_file, *extra_args):
    return ["--job_grid_file", job_grid_file, *extra_args]


def _parse_with_config_sources(job_grid_file, cli_keys=(), yaml_keys=()):
    args = {"job_grid_file": str(job_grid_file), "job_grid_row": 1}
    app.resolve_job_grid_arguments(
        args,
        {
            **dict.fromkeys(yaml_keys, "yaml"),
            **dict.fromkeys(cli_keys, "cli"),
        },
        argparse.ArgumentParser(),
    )
    return args


def _mock_application_context(mock_application_start, label="test"):
    mock_application_start.return_value = MagicMock(
        args={
            "label": label,
            "reduced_event_lists": True,
            "save_file_lists": False,
            "output_path": Path("output"),
            "grid_output_path": None,
        }
    )


def test_add_arguments_registers_job_grid_file_and_row():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)
    args = parser.parse_args(["--job_grid_file", "my_grid.ecsv", "--job_grid_row", "3"])

    assert args.job_grid_file == "my_grid.ecsv"
    assert args.job_grid_row == 3


def test_add_arguments_registers_production_id():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)
    args = parser.parse_args(["--production_id", "production-42"])

    assert args.production_id == "production-42"


def test_add_arguments_job_grid_row_defaults_to_one():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)
    args = parser.parse_args([])

    assert args.job_grid_file is None
    assert args.job_grid_row == 1
    assert args.save_corsika_output is False
    assert args.wait is False


def test_application_parser_includes_show_options():
    parser = app.APPLICATION.build_parser()
    actions = {action.dest: action for action in parser._actions}

    assert "show_options" in actions


def test_add_arguments_save_corsika_output():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)

    args = parser.parse_args(["--save_corsika_output"])

    assert args.save_corsika_output is True


def test_list_available_corsika_models_exits_with_table(tmp_test_directory, capsys):
    build_options = tmp_test_directory / "build_opts.yml"
    build_options.write_text(
        "variant:\n"
        "  - executable: corsika_qgs3_urqmd_flat\n"
        "    config: config_qgs3_urqmd_flat\n"
        "    atmosphere_geometry: flat\n"
        "    he_hadronic_model: qgs3\n"
        "    le_hadronic_model: urqmd\n",
        encoding="utf-8",
    )
    executable = Path(tmp_test_directory) / "corsika_qgs3_urqmd_flat"
    executable.touch()
    executable.chmod(0o755)

    with pytest.raises(SystemExit) as exc:
        app._list_available_corsika_models(
            {"corsika_path": tmp_test_directory}, argparse.ArgumentParser()
        )

    assert exc.value.code == 0
    assert "qgs3" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("row_args", "expected"),
    [
        (
            (),
            {
                "run_number": 7,
                "primary": "gamma",
                "site": "North",
                "ha": 123 * u.deg,
                "dec": -45 * u.deg,
            },
        ),
        (("--job_grid_row", 2), {"run_number": 11, "zenith_angle": 40 * u.deg}),
    ],
)
def test_parse_job_grid_file_selects_row(
    monkeypatch, job_grid_file, tmp_test_directory, row_args, expected
):
    args = _parse_with_args(
        monkeypatch,
        _job_grid_args(job_grid_file, *row_args, "--output_path", tmp_test_directory),
    )

    for key, value in expected.items():
        assert args[key] == value
    assert args["simulation_software"] == ["corsika", "sim_telarray"]


@pytest.mark.parametrize("backend", ["local", "htcondor"])
def test_parse_job_grid_reads_array_layout_from_selected_row(
    monkeypatch, job_grid_file, tmp_test_directory, backend
):
    """Grid execution uses the selected row's layout without a global fallback."""
    args = _parse_with_args(
        monkeypatch,
        _job_grid_args(
            job_grid_file,
            "--backend",
            backend,
            "--job_grid_row",
            2,
            "--output_path",
            tmp_test_directory,
        ),
    )

    if backend == "local":
        assert args["array_layout_name"] == "CTAO-North-Beta"
    else:
        assert args.get("array_layout_name") is None
        assert len(args["_job_grid_rows"]) == 1
        assert args["_job_grid_rows"][0]["array_layout_name"] == "CTAO-North-Beta"


def test_parse_job_grid_preserves_layout_per_row(monkeypatch, job_grid_file, tmp_test_directory):
    args = _parse_with_args(
        monkeypatch,
        _job_grid_args(
            job_grid_file,
            "--backend",
            "htcondor",
            "--output_path",
            tmp_test_directory,
        ),
    )

    assert args.get("array_layout_name") is None
    assert [row["array_layout_name"] for row in args["_job_grid_rows"]] == [
        "CTAO-North-Alpha",
        "CTAO-North-Beta",
    ]
    assert args["_defer_simulation_dependency_validation"] is True


def test_parse_local_job_grid_keeps_dependency_validation_local(
    monkeypatch, job_grid_file, tmp_test_directory
):
    args = _parse_with_args(
        monkeypatch,
        _job_grid_args(job_grid_file, "--output_path", tmp_test_directory),
    )

    assert args["_defer_simulation_dependency_validation"] is False


def test_parse_accepts_simulation_models_path(monkeypatch, job_grid_file, tmp_test_directory):
    args = _parse_with_args(
        monkeypatch,
        _job_grid_args(
            job_grid_file,
            "--output_path",
            tmp_test_directory,
            "--simulation_models_path",
            tmp_test_directory,
        ),
    )

    assert args["simulation_models_path"] == Path(tmp_test_directory)


def test_parse_job_grid_row_without_file_fails(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse_with_args(monkeypatch, ["--job_grid_row", 2])

    stderr = capsys.readouterr().err
    assert "job_grid_row" in stderr
    assert "job_grid_file" in stderr


def test_sim_telarray_only_does_not_require_primary(monkeypatch):
    args = _parse_with_args(
        monkeypatch,
        ["--simulation_software", "sim_telarray", "--array_layout_name", "alpha"],
    )

    assert args["primary"] is None


def test_parse_without_job_grid_requires_array_layout(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse_with_args(monkeypatch, ["--simulation_software", "sim_telarray"])

    assert "--array_layout_name" in capsys.readouterr().err


def test_parse_rejects_array_element_list(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse_with_args(
            monkeypatch,
            [
                "--simulation_software",
                "sim_telarray",
                "--array_element_list",
                "MSTN-01",
            ],
        )

    assert "unrecognized arguments: --array_element_list" in capsys.readouterr().err


def test_parse_rejects_telescope(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse_with_args(
            monkeypatch,
            ["--simulation_software", "sim_telarray", "--telescope", "LSTN-01"],
        )

    assert "unrecognized arguments: --telescope" in capsys.readouterr().err


def test_parser_excludes_redundant_telescope_argument():
    actions = {action.dest for action in app.APPLICATION.build_parser()._actions}

    assert "array_layout_name" in actions
    assert "telescope" not in actions


def test_corsika_requires_primary(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse_with_args(
            monkeypatch,
            ["--simulation_software", "corsika", "--array_layout_name", "alpha"],
        )

    assert "--primary" in capsys.readouterr().err


@pytest.mark.parametrize("source", ["cli", "yaml"])
def test_job_grid_file_rejects_explicit_production_parameter(capsys, job_grid_file, source):
    source_kwargs = {f"{source}_keys": {"zenith_angle"}}

    with pytest.raises(SystemExit):
        _parse_with_config_sources(job_grid_file, **source_kwargs)

    assert "zenith_angle" in capsys.readouterr().err


def test_job_grid_file_allows_operational_parameters(job_grid_file):
    args = _parse_with_config_sources(
        job_grid_file,
        cli_keys={"save_file_lists"},
        yaml_keys={"job_grid_file", "label", "log_level", "output_path"},
    )

    assert args["run_number"] == 7
    assert args["primary"] == "gamma"


@pytest.mark.parametrize("wait", [False, True])
def test_execute_job_grid_submits_or_waits(mocker, tmp_test_directory, wait):
    """HTCondor grid jobs detach unless explicitly asked to wait."""
    job_specs = [MagicMock()]
    mocker.patch.object(app, "prepare_jobs", side_effect=lambda jobs, *_: jobs)
    mocker.patch(
        "simtools.applications.simulate_prod.build_simulate_prod_job_specs", return_value=job_specs
    )
    mocker.patch("simtools.applications.simulate_prod.options_from_args")
    mocker.patch(
        "simtools.applications.simulate_prod.get_backend"
    ).return_value.supports_submit_only = False
    execute = mocker.patch("simtools.applications.simulate_prod.execute_jobs")
    submit = mocker.patch("simtools.applications.simulate_prod.submit_jobs")

    app._execute_job_grid(
        {
            "_job_grid_rows": [{}],
            "_job_grid_metadata": {},
            "output_path": tmp_test_directory,
            "wait": wait,
        }
    )

    expected = execute if wait else submit
    expected.assert_called_once()
    (submit if wait else execute).assert_not_called()


def test_execute_job_grid_submits_in_paced_bursts(mocker, tmp_test_directory):
    jobs = [MagicMock() for _ in range(5)]
    mocker.patch.object(app, "prepare_jobs", side_effect=lambda specs, *_: specs)
    mocker.patch(
        "simtools.applications.simulate_prod.build_simulate_prod_job_specs", return_value=jobs
    )
    mocker.patch("simtools.applications.simulate_prod.options_from_args")
    mocker.patch.object(app, "get_backend").return_value.supports_submit_only = True
    submit = mocker.patch("simtools.applications.simulate_prod.submit_jobs")
    sleep = mocker.patch("simtools.applications.simulate_prod.time.sleep")

    app._execute_job_grid(
        {
            "_job_grid_rows": [{}],
            "_job_grid_metadata": {},
            "output_path": tmp_test_directory,
            "submission_burst_size": 2,
            "submission_burst_delay_seconds": 3,
        }
    )

    assert [call.args[0] for call in submit.call_args_list] == [jobs[:2], jobs[2:4], jobs[4:]]
    assert sleep.call_args_list == [((3.0,),), ((3.0,),)]


def test_execute_job_grid_waits_after_all_scheduler_bursts(mocker, tmp_test_directory):
    jobs = [MagicMock() for _ in range(3)]
    mocker.patch.object(app, "prepare_jobs", side_effect=lambda specs, *_: specs)
    mocker.patch.object(app, "build_simulate_prod_job_specs", return_value=jobs)
    mocker.patch.object(app, "options_from_args")
    mocker.patch.object(app, "get_backend").return_value.supports_submit_only = True
    events = []
    mocker.patch.object(
        app, "submit_jobs", side_effect=lambda burst, _: events.append(burst) or burst
    )
    mocker.patch.object(
        app, "wait_for_submission", side_effect=lambda handle, **_: events.append(handle)
    )

    app._execute_job_grid(
        {
            "_job_grid_rows": [{}],
            "output_path": tmp_test_directory,
            "wait": True,
            "submission_burst_size": 2,
            "submission_burst_delay_seconds": 0,
        }
    )

    assert events == [jobs[:2], jobs[2:], jobs[:2], jobs[2:]]


@patch("simtools.applications.simulate_prod.Simulator")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_uses_explicit_application_definition(mock_application_start, mock_simulator_class):
    _mock_application_context(mock_application_start)
    mock_simulator_class.return_value = MagicMock()

    with patch("simtools.applications.simulate_prod._write_job_metadata") as mock_write_metadata:
        app.main()

    mock_application_start.assert_called_once_with()
    assert "sim_telarray" in app.APPLICATION.needs
    assert app.APPLICATION.post_parse == app._post_parse
    mock_write_metadata.assert_called_once()


@patch("simtools.applications.simulate_prod.Simulator")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_runs_simulator_and_reports(mock_application_start, mock_simulator_class):
    _mock_application_context(mock_application_start, label="myprod")
    mock_application_start.return_value.args["job_grid_file"] = "grid.ecsv"
    mock_simulator = MagicMock()
    mock_simulator_class.return_value = mock_simulator

    with patch("simtools.applications.simulate_prod._write_job_metadata") as mock_write_metadata:
        app.main()

    mock_simulator_class.assert_called_once_with(
        label="myprod", context=mock_application_start.return_value
    )
    mock_simulator.simulate.assert_called_once()
    mock_simulator.validate_simulations.assert_called_once()
    mock_simulator.report.assert_called_once()
    mock_write_metadata.assert_called_once()


@patch("simtools.applications.simulate_prod.write_data_to_file")
@patch("simtools.applications.simulate_prod.check_manifest")
@patch("simtools.applications.simulate_prod.validate_required_production_outputs")
@patch("simtools.applications.simulate_prod.build_production_job_manifest")
@patch("simtools.applications.simulate_prod.Simulator")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_writes_job_metadata_to_output_path(
    mock_application_start,
    mock_simulator_class,
    mock_build_metadata,
    mock_validate_outputs,
    mock_check_manifest,
    mock_write_data,
):
    _mock_application_context(mock_application_start)
    mock_simulator = MagicMock()
    mock_simulator_class.return_value = mock_simulator
    manifest = {
        "configuration": {
            "run_number": 7,
            "simulation_software": ["corsika", "sim_telarray"],
        },
        "files": {"sim_telarray": ["gamma.simtel.zst"]},
    }
    mock_build_metadata.return_value = manifest

    app.main()

    mock_build_metadata.assert_called_once_with(
        mock_application_start.return_value.args,
        mock_simulator,
        Path("output"),
    )
    mock_simulator.pack_for_register.assert_not_called()
    mock_validate_outputs.assert_called_once_with(
        manifest["files"],
        ["corsika", "sim_telarray"],
        Path("output"),
    )
    assert mock_check_manifest.call_args.args[0].data == manifest
    mock_write_data.assert_called_once_with(manifest, Path("output") / app._JOB_METADATA_FILE)


@patch("simtools.applications.simulate_prod.write_data_to_file")
@patch("simtools.applications.simulate_prod.check_manifest")
@patch("simtools.applications.simulate_prod.validate_required_production_outputs")
@patch("simtools.applications.simulate_prod.build_production_job_manifest")
@patch("simtools.applications.simulate_prod.Simulator")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_writes_job_metadata_to_grid_output_path(
    mock_application_start,
    mock_simulator_class,
    mock_build_metadata,
    mock_validate_outputs,
    mock_check_manifest,
    mock_write_data,
):
    _mock_application_context(mock_application_start)
    mock_application_start.return_value.args["grid_output_path"] = Path("grid-output")
    mock_simulator = MagicMock()
    mock_simulator_class.return_value = mock_simulator
    manifest = {
        "configuration": {
            "run_number": 7,
            "simulation_software": ["corsika", "sim_telarray"],
        },
        "files": {"sim_telarray": ["gamma.simtel.zst"]},
    }
    mock_build_metadata.return_value = manifest

    app.main()

    mock_build_metadata.assert_called_once_with(
        mock_application_start.return_value.args,
        mock_simulator,
        Path("grid-output"),
    )
    mock_simulator.pack_for_register.assert_called_once_with(Path("grid-output"))
    mock_validate_outputs.assert_called_once_with(
        manifest["files"],
        ["corsika", "sim_telarray"],
        Path("grid-output"),
    )
    assert mock_check_manifest.call_args.args[0].data == manifest
    mock_write_data.assert_called_once_with(manifest, Path("grid-output") / app._JOB_METADATA_FILE)


@patch("simtools.applications.simulate_prod.write_data_to_file")
@patch("simtools.applications.simulate_prod.Simulator")
@patch("simtools.application.definition.ApplicationDefinition.start")
def test_main_does_not_write_job_metadata_when_validation_fails(
    mock_application_start, mock_simulator_class, mock_write_data
):
    _mock_application_context(mock_application_start)
    mock_application_start.return_value.args["grid_output_path"] = Path("grid-output")
    mock_simulator_class.return_value.validate_simulations.side_effect = RuntimeError(
        "invalid output"
    )

    with pytest.raises(RuntimeError, match="invalid output"):
        app.main()

    mock_write_data.assert_not_called()


def test_application_parser_registers_base_seed():
    parser = app.APPLICATION.build_parser()

    assert parser.parse_args([]).base_seed is None
    assert parser.parse_args(["--base_seed", "42"]).base_seed == 42


def test_resume_requires_asynchronous_grid(monkeypatch, job_grid_file, capsys):
    with pytest.raises(SystemExit):
        _parse_with_args(monkeypatch, _job_grid_args(job_grid_file, "--resume_submission"))
    assert "requires an HTCondor grid" in capsys.readouterr().err


def test_resume_preserves_job_identity(tmp_test_directory):
    root = Path(tmp_test_directory) / "resume"
    root.mkdir()
    jobs = [
        JobSpec(f"job-{i}", i, command=("simulate", str(i)), output_paths=(root / f"job-{i}",))
        for i in range(3)
    ]
    options = ExecutionOptions(backend="htcondor", work_dir=root)
    assert app._remaining_jobs(jobs, options) == jobs
    assert sorted(path.name for path in root.iterdir()) == ["submission-plan.json"]
    directory = root / "htcondor-1"
    directory.mkdir()
    with pytest.raises(ValueError, match="Missing manifest"):
        app._remaining_jobs(jobs, options)
    handle = SubmissionHandle("htcondor", directory, ("job-1",), 12, {"job-1": 0})
    manifest = directory / "submission.json"
    manifest.write_text(json.dumps(handle.as_dict()), encoding="utf-8")
    assert app._remaining_jobs(jobs, options) == [jobs[0], jobs[2]]
    with pytest.raises(ValueError, match="Submission plan changed"):
        app._remaining_jobs(jobs[:-1], options)
    jobs[0].output_paths[0].mkdir()
    with pytest.raises(ValueError, match="Unrecorded job outputs"):
        app._remaining_jobs(jobs, options)
    handle.process_ids = {}
    manifest.write_text(json.dumps(handle.as_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        app._remaining_jobs(jobs, options)


def test_resume_completed_grid_and_lock(tmp_test_directory):
    root = Path(tmp_test_directory) / "finished"
    options = ExecutionOptions(backend="htcondor", work_dir=root)
    jobs = [JobSpec("job", 0, command=("simulate",))]
    directory = root / "htcondor-1"
    directory.mkdir(parents=True)
    handle = SubmissionHandle("htcondor", directory, ("job",), 42, {"job": 0})
    manifest = directory / "submission.json"
    manifest.write_text(json.dumps(handle.as_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="no matching plan"):
        app._resume_grid(jobs, options, 1, 0)
    manifest.unlink()
    directory.rmdir()
    app._remaining_jobs(jobs, options)
    directory.mkdir()
    manifest.write_text(json.dumps(handle.as_dict()), encoding="utf-8")
    app._resume_grid(jobs, options, 1, 0)
    with (root / "submission.lock").open("a", encoding="utf-8") as lock:
        app.fcntl.flock(lock, app.fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="already running"):
            app._resume_grid(jobs, options, 1, 0)
    handle.job_ids = ("unknown",)
    handle.process_ids = {"unknown": 0}
    manifest.write_text(json.dumps(handle.as_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected jobs"):
        app._resume_grid(jobs, options, 1, 0)


def test_resume_accepts_changed_image_contents(tmp_test_directory):
    root = Path(tmp_test_directory)
    image = root / "container.sif"
    image.write_bytes(b"first")
    options = ExecutionOptions(
        backend="htcondor", work_dir=root, backend_config={"container_image": str(image)}
    )
    jobs = [JobSpec("job", 0, command=("simulate",))]
    assert app._remaining_jobs(jobs, options) == jobs
    image.write_bytes(b"second")
    assert app._remaining_jobs(jobs, options) == jobs
    other = ExecutionOptions(
        backend="htcondor",
        work_dir=root,
        backend_config={"container_image": str(root / "other.sif")},
    )
    assert app._remaining_jobs(jobs, other) == jobs
    with pytest.raises(ValueError, match="Submission plan changed"):
        app._remaining_jobs([JobSpec("other", 0, command=("simulate",))], other)


def test_resume_rejects_changed_commands_with_same_job_ids(tmp_test_directory):
    root = Path(tmp_test_directory) / "commands"
    root.mkdir()
    options = ExecutionOptions(backend="htcondor", work_dir=root)
    jobs = [JobSpec("job-0", 0, command=("simulate", "first"))]
    assert app._remaining_jobs(jobs, options) == jobs
    changed = [JobSpec("job-0", 0, command=("simulate", "second"))]
    with pytest.raises(ValueError, match="worker commands differ"):
        app._remaining_jobs(changed, options)
    assert json.loads((root / "submission-plan.json").read_text())["commands_sha256"] == (
        app._sha256({"job-0": ("simulate", "first")})
    )


def test_resume_updates_plan_for_changed_backend_config_only(tmp_test_directory):
    root = Path(tmp_test_directory) / "backend"
    root.mkdir()
    jobs = [JobSpec("job-0", 0, command=("simulate",))]
    first = ExecutionOptions(
        backend="htcondor", work_dir=root, backend_config={"container_image": "a.sif"}
    )
    app._remaining_jobs(jobs, first)
    second = ExecutionOptions(
        backend="htcondor", work_dir=root, backend_config={"container_image": "b.sif"}
    )
    assert app._remaining_jobs(jobs, second) == jobs
    stored = json.loads((root / "submission-plan.json").read_text(encoding="utf-8"))
    assert stored["backend_config_sha256"] == app._sha256({"container_image": "b.sif"})


def _legacy_plan(root, digest):
    """Write a plan with one combined digest of the commands and backend configuration."""
    root.mkdir()
    (root / "submission-plan.json").write_text(
        json.dumps({"job_ids": ["job-0"], "sha256": digest}), encoding="utf-8"
    )
    options = ExecutionOptions(backend="htcondor", work_dir=root, backend_config={})
    return [JobSpec("job-0", 0, command=("simulate",))], options


def test_resume_upgrades_verified_legacy_plan(tmp_test_directory):
    root = Path(tmp_test_directory) / "legacy"
    jobs, options = _legacy_plan(root, app._sha256([{"job-0": ("simulate",)}, {}]))
    assert app._remaining_jobs(jobs, options) == jobs
    stored = json.loads((root / "submission-plan.json").read_text(encoding="utf-8"))
    assert "commands_sha256" in stored
    assert "sha256" not in stored


def test_resume_rejects_unverifiable_legacy_plan(tmp_test_directory):
    """A changed grid with the same number of jobs must not mix worker commands."""
    root = Path(tmp_test_directory) / "legacy"
    jobs, options = _legacy_plan(root, "0" * 64)
    plan = (root / "submission-plan.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="cannot verify that the worker commands"):
        app._remaining_jobs(jobs, options)
    assert (root / "submission-plan.json").read_text(encoding="utf-8") == plan


def _metadata_args(**updates):
    args = {
        "array_layout_name": "CTAO-South-Alpha",
        "site": "South",
        "primary": "Gamma",
        "azimuth_angle": 190 * u.deg,
        "zenith_angle": 20 * u.deg,
        "view_cone": (0 * u.deg, 1.5 * u.deg),
        "energy_range": (0.03 * u.TeV, 300 * u.TeV),
        "core_scatter": (10, 500 * u.m),
        "showers_per_run": 100,
        "model_version": "7.0.0",
        "production_id": "production-42",
        "simulation_software": ["corsika", "sim_telarray"],
    }
    args.update(updates)
    return args


def _metadata_simulator(seeds, run_number=12):
    return SimpleNamespace(
        array_models=[SimpleNamespace(array_elements=dict.fromkeys(["MSTS-01"]))],
        run_number=run_number,
        corsika_configurations=[None],
        overwrite_model_parameter_dict={},
        seed_record=lambda: seeds,
    )


def _job_output_directory(tmp_test_directory):
    output_directory = Path(tmp_test_directory) / "job-000012"
    output_directory.mkdir()
    for name in (
        "gamma_run000012.simtel.zst",
        "gamma_run000012.corsika.zst",
        "gamma_run000012.log_hist.tar.gz",
    ):
        (output_directory / name).touch()
    return output_directory


def test_write_job_metadata_stores_seeds_of_run(tmp_test_directory):
    seeds = {
        "derived": {"atmosphere": 8, "corsika0": 7, "telescope:1": 9},
        "sim_telarray": {
            "6.0.2": {"instrument": 5, "simulation": 6},
            "7.0.0": {"instrument": 15, "simulation": 16},
        },
    }
    output_directory = _job_output_directory(tmp_test_directory)

    app._write_job_metadata(_metadata_args(), _metadata_simulator(seeds), output_directory)

    written = ascii_handler.collect_data_from_file(
        output_directory / "simulate_prod_job_metadata.yml"
    )
    assert written["seeds"] == seeds


def test_write_job_metadata_rejects_incomplete_sim_telarray_seeds(tmp_test_directory):
    seeds = {"derived": {"corsika0": 7}, "sim_telarray": {"7.0.0": {"instrument": 5}}}
    output_directory = _job_output_directory(tmp_test_directory)

    with pytest.raises(ValidationError, match="'simulation' is a required property"):
        app._write_job_metadata(_metadata_args(), _metadata_simulator(seeds), output_directory)

    assert not (output_directory / "simulate_prod_job_metadata.yml").exists()
