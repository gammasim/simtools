"""Tests for PSF execution worker limits."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.job_execution.backends.htcondor import HTCondorBackend
from simtools.job_execution.job import JobResult
from simtools.ray_tracing import psf_evaluation as evaluation

BACKEND = "backend"
BACKEND_ERROR = "Backend failed"
FINAL_RESULT = "final result"
EXECUTE_JOBS = "execute_jobs"


@pytest.mark.parametrize("cleanup", [False, True])
@pytest.mark.parametrize("failure", [None, "simulation", BACKEND])
def test_dispatch_cleanup_removes_all_evaluation_files(
    tmp_test_directory, mocker, failure, cleanup, run_context
):
    output = Path(tmp_test_directory)
    final = output / "final.ecsv"
    final.write_text(FINAL_RESULT)
    context = run_context.replace(args={}, model_reader=SimpleNamespace(source_config=None))
    paths = []
    args = {"cleanup": cleanup}

    def execute(jobs, _options):
        for job in jobs:
            path = job.item.output_dir
            paths.append(path)
            nested = path / "model"
            nested.mkdir(parents=True)
            (nested / "config.dat").write_text("intermediate")
        if failure == BACKEND:
            raise RuntimeError(BACKEND_ERROR)
        return [
            JobResult(job.job_id, job.index, None if failure and job.index else 1.0) for job in jobs
        ]

    mocker.patch.object(evaluation, EXECUTE_JOBS, side_effect=execute)
    if failure == BACKEND:
        with pytest.raises(RuntimeError, match=BACKEND_ERROR):
            evaluation.dispatch_evaluations(
                [{}, {}], args, {}, None, output, 2, execute, context=context
            )
    else:
        result = evaluation.dispatch_evaluations(
            [{}, {}], args, {}, None, output, 2, execute, context=context
        )
        assert result == [1.0, None if failure else 1.0]
    assert paths[0].parents[1].name == "parallel_evaluations"
    assert paths[0].exists() == (not cleanup)
    assert paths[1].exists() == (not cleanup)
    assert paths[0].parents[1].exists() == (not cleanup)
    assert final.read_text() == FINAL_RESULT


@pytest.mark.parametrize("source_key", [None, "path", "repository"])
def test_dispatch_mounts_external_model_and_output_roots(
    tmp_test_directory, mocker, source_key, run_context, monkeypatch
):
    for name in (
        "SIMTOOLS_SIMULATION_MODELS_PATH",
        "SIMTOOLS_SIMULATION_MODELS_GIT_PATH",
        "SIMTOOLS_SIMULATION_MODELS_GIT_REVISION",
    ):
        monkeypatch.delenv(name, raising=False)
    root = Path(tmp_test_directory).resolve()
    output = root / "external-output"
    model = root / "external-model"
    model.mkdir()
    source = {source_key: str(model)} if source_key else None
    reader = SimpleNamespace(source_config=source) if source else None
    context = run_context.replace(args={}, model_reader=reader)
    execute = mocker.patch.object(evaluation, EXECUTE_JOBS, return_value=[])
    evaluation.dispatch_evaluations([{}], {}, {}, None, output, 1, str, context=context)
    jobs = execute.call_args.args[0]
    assert output.is_dir()
    assert jobs[0].item.output_dir.is_relative_to(output)
    expected = (output, model) if source else (output,)
    assert jobs[0].mount_paths == expected
    working = root / "working"
    binds = HTCondorBackend._build_container_bind_paths(True, None, working / "runs", jobs)
    assert output in binds
    assert (model in binds) == bool(source)


def test_dispatch_carries_environment_configured_model_source(
    tmp_test_directory, mocker, monkeypatch, run_context
):
    """A model source configured only in the environment reaches the job payload and mounts."""
    root = Path(tmp_test_directory).resolve()
    output = root / "output"
    model = root / "models"
    for required in ("simulation-models/productions", "simulation-models/model_parameters"):
        (model / required).mkdir(parents=True)
    monkeypatch.setenv("SIMTOOLS_SIMULATION_MODELS_PATH", str(model))
    monkeypatch.delenv("SIMTOOLS_SIMULATION_MODELS_GIT_PATH", raising=False)
    context = run_context.replace(args={}, model_reader=None)
    execute = mocker.patch.object(evaluation, EXECUTE_JOBS, return_value=[])

    evaluation.dispatch_evaluations([{}], {}, {}, None, output, 1, str, context=context)

    job = execute.call_args.args[0][0]
    assert job.context_spec["model_source"] == {"path": str(model)}
    assert job.mount_paths == (output, model)
