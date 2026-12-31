"""Tests for the generic execution facade."""

import json
import sys
import types
from pathlib import Path

import pytest
import yaml

from simtools.job_execution import execution
from simtools.job_execution.backends.base import BackendConfigurationError, BackendExecutionError
from simtools.job_execution.backends.htcondor import HTCondorBackend
from simtools.job_execution.execution import (
    JobExecutionError,
    collect_submission,
    determine_max_workers,
    execute_jobs,
    load_submission,
    map_ordered,
    options_from_args,
    read_submission_plan,
    recover_submission,
    resumable_jobs,
    submit_jobs,
    wait_for_submission,
)
from simtools.job_execution.job import ExecutionOptions, JobSpec, SubmissionHandle
from simtools.job_execution.worker import run as run_worker
from simtools.job_execution.worker import write_job_payload
from simtools.runtime.context import RunContext


def _square(value):
    return value * value


def _raise_keyboard_interrupt(_submission):
    raise KeyboardInterrupt


class _RemoteBackend:
    """Small scheduler-like backend for facade tests."""

    supports_submit_only = True

    def __init__(self, results=()):
        self.results = list(results)
        self.cancelled = []

    def submit(self, jobs, options):
        return SubmissionHandle(
            backend="remote",
            work_dir=Path(options.work_dir),
            job_ids=tuple(job.job_id for job in jobs),
        )

    def wait(self, _submission):
        return self.results

    def cancel(self, submission):
        self.cancelled.append(submission)


def _recovery_backend(mocker):
    """Return a scheduler mock that finds and configures submissions like HTCondor."""
    backend = mocker.Mock(name="backend")
    backend.name = HTCondorBackend.name
    backend.supports_recovery = True
    backend.submission_directories = HTCondorBackend.submission_directories
    backend.retry_options = HTCondorBackend.retry_options
    return backend


def test_determine_max_workers_handles_defaults_and_explicit_values(monkeypatch):
    """Worker-count selection handles CPU discovery and explicit limits."""
    monkeypatch.setattr("simtools.job_execution.execution.os.cpu_count", lambda: 10)

    assert determine_max_workers() == 6
    assert determine_max_workers(3) == 3
    assert determine_max_workers(0) == 10


def test_determine_max_workers_handles_missing_cpu_count(monkeypatch):
    """CPU discovery always leaves at least one usable worker."""
    monkeypatch.setattr("simtools.job_execution.execution.os.cpu_count", lambda: None)

    assert determine_max_workers() == 1
    assert determine_max_workers(-1) == 1


def test_run_command_returns_captured_output_and_runtime():
    result = execution.run_command([sys.executable, "-c", "print('captured')"])
    assert result.return_code == 0
    assert result.output.strip() == "captured"
    assert result.runtime >= 0


def test_recover_submission_retries_only_failed_jobs_and_persists_handle(
    tmp_test_directory, mocker
):
    work_dir = Path(tmp_test_directory) / "original"
    work_dir.mkdir()
    submission = SubmissionHandle(
        "htcondor",
        work_dir,
        ("job-1", "job-2"),
        metadata={
            "expected_outputs": {},
            "container_target_dir": None,
            "python_executable": None,
            "priority": 0,
            "working_directory": str(work_dir),
        },
    )
    backend = _recovery_backend(mocker)
    backend.is_finished.return_value = True
    backend.failed_job_ids.return_value = {"job-2"}
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    (work_dir / "partial.dat").write_text("partial", encoding="utf-8")
    job = JobSpec("job-2", 1, command=("true",), output_paths=(Path("partial.dat"),))
    mocker.patch("simtools.job_execution.execution.load_job_payload", return_value=job)
    retry = SubmissionHandle("htcondor", Path(tmp_test_directory) / "retry", ("job-2",))
    submit = mocker.patch("simtools.job_execution.execution.submit_jobs", return_value=retry)

    finished = recover_submission(submission, Path(tmp_test_directory) / "recovery")

    assert not finished
    assert [item.job_id for item in submit.call_args.args[0]] == ["job-2"]
    assert submit.call_args.args[0][0].output_paths == (work_dir / "partial.dat",)
    assert not (work_dir / "partial.dat").exists()
    assert submit.call_args.args[1].backend_config == {
        "priority": 0,
        "working_directory": str(work_dir),
    }
    assert submission.metadata["recovery"]["attempt"] == 1
    assert submission.metadata["recovery"]["handle"]["job_ids"] == ["job-2"]


def test_recover_submission_rejects_backend_without_recovery(tmp_test_directory):
    submission = SubmissionHandle("local", Path(tmp_test_directory), ("job",))
    with pytest.raises(ValueError, match="Recovery is not supported for backend local"):
        recover_submission(submission, Path(tmp_test_directory) / "recovery")


def test_recover_submission_does_not_resubmit_active_retry(tmp_test_directory, mocker):
    retry = SubmissionHandle("htcondor", Path(tmp_test_directory) / "retry", ("job-2",))
    submission = SubmissionHandle(
        "htcondor",
        Path(tmp_test_directory) / "original",
        ("job-2",),
        metadata={"recovery": {"attempt": 1, "handle": retry.as_dict()}},
    )
    backend = _recovery_backend(mocker)
    backend.is_finished.side_effect = [True, False]
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    submit = mocker.patch("simtools.job_execution.execution.submit_jobs")

    assert not recover_submission(submission, Path(tmp_test_directory) / "recovery")
    submit.assert_not_called()


@pytest.mark.parametrize("failed", [False, True])
def test_recover_submission_finished_retry_promotes_results_and_exhausts(
    tmp_test_directory, mocker, failed
):
    root = Path(tmp_test_directory)
    retry = SubmissionHandle("htcondor", root / "retry", ("job",))
    submission = SubmissionHandle(
        "htcondor",
        root / "original",
        ("job",),
        metadata={"recovery": {"attempt": 1, "handle": retry.as_dict()}},
    )
    result_dir = retry.work_dir / "results"
    result_dir.mkdir(parents=True)
    (result_dir / "job.json").write_bytes(b"result")
    backend = _recovery_backend(mocker)
    backend.is_finished.return_value = True
    backend.failed_job_ids.return_value = {"job"} if failed else set()
    if failed:
        backend.collect.side_effect = RuntimeError("failed retry")
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    submit = mocker.patch("simtools.job_execution.execution.submit_jobs")
    if failed:
        with pytest.raises(RuntimeError, match="Recovery exhausted"):
            recover_submission(submission, root / "recovery", max_attempts=1)
    else:
        assert recover_submission(submission, root / "recovery", max_attempts=1)
        assert (submission.work_dir / "results" / "job.json").read_bytes() == b"result"
    submit.assert_not_called()
    backend.collect.assert_called_once()


def test_recover_submission_resumes_from_latest_failed_jobs(tmp_test_directory, mocker):
    """A crash after a retry must not resubmit jobs that an earlier attempt recovered."""
    root = Path(tmp_test_directory)
    original_dir = root / "original"
    retry_dir = root / "retry"
    retry = SubmissionHandle("htcondor", retry_dir, ("job-1", "job-2"))
    submission = SubmissionHandle(
        "htcondor",
        original_dir,
        ("job-1", "job-2"),
        metadata={
            "expected_outputs": {},
            "working_directory": str(original_dir),
            "recovery": {"attempt": 1, "handle": retry.as_dict()},
        },
    )

    def failed_job_ids(handle):
        if handle.work_dir == retry_dir:
            return {"job-2"}
        return {"job-1", "job-2"}

    backend = _recovery_backend(mocker)
    backend.is_finished.return_value = True
    backend.failed_job_ids.side_effect = failed_job_ids
    backend.collect.side_effect = BackendExecutionError("job-2 failed")
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    mocker.patch(
        "simtools.job_execution.execution.load_job_payload",
        side_effect=lambda path: JobSpec(path.stem, 0, command=("true",)),
    )
    submit = mocker.patch(
        "simtools.job_execution.execution.submit_jobs",
        side_effect=[
            RuntimeError("interrupted"),
            SubmissionHandle("htcondor", root / "r2", ("job-2",)),
        ],
    )

    with pytest.raises(RuntimeError, match="interrupted"):
        recover_submission(submission, root / "recovery")
    assert submission.metadata["recovery"]["handle"] is None
    assert submission.metadata["recovery"]["failed_job_ids"] == ["job-2"]

    assert not recover_submission(submission, root / "recovery")
    assert [job.job_id for job in submit.call_args.args[0]] == ["job-2"]


def _reload(submission):
    """Return the submission as persisted in its manifest."""
    return execution.load_submission(
        submission.work_dir / execution.product_filename("submission_manifest")
    )


def _interrupted_retry(root, mocker):
    """Return an original submission whose retry submission was interrupted before recording."""
    original_dir = root / "original"
    original_dir.mkdir()
    submission = SubmissionHandle(
        "htcondor",
        original_dir,
        ("job-1", "job-2"),
        metadata={"expected_outputs": {}, "working_directory": str(original_dir)},
    )
    backend = _recovery_backend(mocker)
    backend.is_finished.return_value = True
    backend.failed_job_ids.return_value = {"job-2"}
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    mocker.patch(
        "simtools.job_execution.execution.load_job_payload",
        side_effect=lambda path: JobSpec(path.stem, 0, command=("true",)),
    )
    submit = mocker.patch(
        "simtools.job_execution.execution.submit_jobs", side_effect=KeyboardInterrupt
    )
    with pytest.raises(KeyboardInterrupt):
        recover_submission(submission, root / "recovery")
    return _reload(submission), backend, submit


def test_recover_submission_persists_pending_retry_before_submission(tmp_test_directory, mocker):
    root = Path(tmp_test_directory)
    submission, _, _ = _interrupted_retry(root, mocker)
    state = submission.metadata["recovery"]
    assert state["pending_attempt"] == 1
    assert state["failed_job_ids"] == ["job-2"]
    assert state["attempt"] == 0
    assert not state.get("handle")


def test_recover_submission_resubmits_pending_retry_without_cluster(tmp_test_directory, mocker):
    root = Path(tmp_test_directory)
    submission, _, submit = _interrupted_retry(root, mocker)
    retry = SubmissionHandle("htcondor", root / "recovery" / "submissions" / "1", ("job-2",))
    submit.side_effect = None
    submit.return_value = retry

    assert not recover_submission(submission, root / "recovery")

    assert [job.job_id for job in submit.call_args.args[0]] == ["job-2"]
    state = _reload(submission).metadata["recovery"]
    assert "pending_attempt" not in state
    assert state["attempt"] == 1
    assert state["handle"]["job_ids"] == ["job-2"]
    assert [entry["attempt"] for entry in state["history"]] == [1]


def test_recover_submission_adopts_interrupted_retry_cluster(tmp_test_directory, mocker):
    """A retry that reached HTCondor before it was recorded is adopted, not submitted again."""
    root = Path(tmp_test_directory)
    submission, backend, submit = _interrupted_retry(root, mocker)
    cluster = root / "recovery" / "submissions" / "1" / "htcondor-1"
    execution._write_manifest(SubmissionHandle("htcondor", cluster, ("job-2",), 7, {"job-2": 0}))
    backend.is_finished.side_effect = [True, False]
    submit.reset_mock()

    assert not recover_submission(submission, root / "recovery")

    submit.assert_not_called()
    state = _reload(submission).metadata["recovery"]
    assert "pending_attempt" not in state
    assert state["attempt"] == 1
    assert state["failed_job_ids"] == []
    assert state["handle"]["scheduler_id"] == 7
    assert Path(state["handle"]["work_dir"]) == cluster


@pytest.mark.parametrize(
    ("clusters", "message"),
    [
        ({"htcondor-1": None}, "Missing manifest"),
        ({"htcondor-1": ("job-2",), "htcondor-2": ("job-2",)}, "Several retry submissions"),
        ({"htcondor-1": ("job-1",)}, "Unexpected retry jobs"),
    ],
)
def test_recover_submission_refuses_ambiguous_pending_retry(
    tmp_test_directory, mocker, clusters, message
):
    root = Path(tmp_test_directory)
    submission, _, submit = _interrupted_retry(root, mocker)
    for name, job_ids in clusters.items():
        cluster = root / "recovery" / "submissions" / "1" / name
        cluster.mkdir(parents=True)
        if job_ids:
            processes = {job_id: index for index, job_id in enumerate(job_ids)}
            execution._write_manifest(SubmissionHandle("htcondor", cluster, job_ids, 7, processes))
    submit.reset_mock()

    with pytest.raises(ValueError, match=message):
        recover_submission(submission, root / "recovery")
    submit.assert_not_called()


def test_retry_result_replaces_read_only_original(tmp_test_directory):
    root = Path(tmp_test_directory)
    original = SubmissionHandle("htcondor", root / "original", ("job",))
    retry = SubmissionHandle("htcondor", root / "retry", ("job",))
    original_results = original.work_dir / "results"
    retry_results = retry.work_dir / "results"
    original_results.mkdir(parents=True)
    retry_results.mkdir(parents=True)
    old = original_results / "job.json"
    old.write_bytes(b"failed")
    old.chmod(0o444)
    successful = retry_results / "job.json"
    successful.write_bytes(b"success")
    successful.chmod(0o644)

    execution._copy_successful_retry_results(original, retry, set())

    assert old.read_bytes() == b"success"
    assert old.stat().st_mode & 0o777 == 0o644
    assert list(original_results.iterdir()) == [old]


def test_run_command_errors_include_return_code_and_log_excerpt(tmp_test_directory):
    stderr = Path(tmp_test_directory) / "error.log"
    with pytest.raises(JobExecutionError, match="Error log excerpt"):
        execution.run_command(
            [sys.executable, "-c", "import sys; sys.stderr.write('bad'); sys.exit(3)"],
            stderr=stderr,
        )
    result = execution.run_command([sys.executable, "-c", "import sys; sys.exit(3)"], check=False)
    assert result.return_code == 3

    with pytest.raises(JobExecutionError, match=r"return code 3(.|\n)*boom"):
        execution.run_command(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]
        )


def test_run_command_captures_error_output_and_reads_stdin_path(tmp_test_directory):
    stdin = Path(tmp_test_directory) / "stdin.txt"
    stdin.write_text("from file", encoding="utf-8")
    result = execution.run_command(
        [sys.executable, "-c", "import sys; print(sys.stdin.read()); sys.stderr.write('warn')"],
        stdin=stdin,
    )
    assert result.output.strip() == "from file"
    assert result.error_output == "warn"


def test_map_ordered_returns_input_order():
    assert map_ordered(abs, [-9, -1, -4], max_workers=2, mp_start_method="spawn") == [9, 1, 4]


def test_map_ordered_serializes_runtime_for_remote_jobs(mocker, run_context):
    execute = mocker.patch("simtools.job_execution.execution.execute_jobs", return_value=[])
    args = {"output_path": "output", "sim_telarray_path": "simtel"}
    context = RunContext.from_arguments(args)
    assert map_ordered(_square, [2], backend="htcondor", context=context) == []

    job = execute.call_args.args[0][0]
    assert job.context_spec == context.to_spec()


def test_execute_jobs_empty_input_does_not_resolve_backend():
    assert execute_jobs([], ExecutionOptions(backend="not-installed")) == []


def test_execute_jobs_persists_remote_manifest_and_sorts_results(mocker, tmp_test_directory):
    output = Path(tmp_test_directory) / "output.txt"
    output.touch()
    backend = _RemoteBackend(
        [
            types.SimpleNamespace(index=1, value="second"),
            types.SimpleNamespace(index=0, value="first"),
        ]
    )
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    jobs = [
        JobSpec("job-000000", 0, function=_square, item=1, output_paths=(output,)),
        JobSpec("job-000001", 1, function=_square, item=2),
    ]

    results = execute_jobs(jobs, ExecutionOptions(backend="remote", work_dir=tmp_test_directory))

    assert [result.value for result in results] == ["first", "second"]
    manifest = load_submission(Path(tmp_test_directory) / "submission.json")
    assert manifest.metadata["state"] == "completed"
    assert manifest.metadata["expected_outputs"] == {"job-000000": [str(output.resolve())]}


def test_submit_jobs_returns_immediately_for_scheduler_backend(mocker, tmp_test_directory):
    backend = _RemoteBackend()
    mocker.patch("simtools.job_execution.execution.get_backend", return_value=backend)
    submission = submit_jobs(
        [JobSpec("job-000000", 0, function=_square, item=1)],
        ExecutionOptions(backend="remote", work_dir=tmp_test_directory),
    )
    assert submission.metadata["state"] == "submitted"
    assert Path(tmp_test_directory, "submission.json").is_file()


def test_submit_jobs_keeps_local_execution_blocking():
    jobs = [JobSpec("job-000000", 0, function=_square, item=1)]
    submission = submit_jobs(jobs, ExecutionOptions(backend="local"))
    assert submission.metadata["direct_results"][0].value == 1


@pytest.mark.parametrize(
    ("jobs", "message"),
    [
        (
            [
                JobSpec("same", 0, function=_square, item=1),
                JobSpec("same", 1, function=_square, item=2),
            ],
            "job IDs",
        ),
        (
            [
                JobSpec("first", 0, function=_square, item=1),
                JobSpec("second", 0, function=_square, item=2),
            ],
            "indices",
        ),
    ],
)
def test_execute_jobs_rejects_duplicate_identifiers(jobs, message):
    with pytest.raises(ValueError, match=message):
        execute_jobs(jobs)


def test_execute_jobs_rejects_duplicate_output_paths(tmp_test_directory):
    output = Path(tmp_test_directory) / "output.txt"
    jobs = [
        JobSpec("first", 0, function=_square, item=1, output_paths=(output,)),
        JobSpec("second", 1, function=_square, item=2, output_paths=(output,)),
    ]
    with pytest.raises(ValueError, match="duplicate expected output"):
        execute_jobs(jobs)


def test_wait_for_submission_marks_failure_when_expected_output_is_missing(tmp_test_directory):
    backend = _RemoteBackend([types.SimpleNamespace(index=0, value=1)])
    submission = SubmissionHandle(
        backend="remote",
        work_dir=Path(tmp_test_directory),
        job_ids=("job-000000",),
        metadata={"expected_outputs": {"job-000000": [str(Path(tmp_test_directory) / "missing")]}},
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        wait_for_submission(submission, backend=backend)
    assert submission.metadata["state"] == "failed"


def test_wait_for_submission_cancels_interrupted_configured_submission(tmp_test_directory):
    backend = _RemoteBackend()
    backend.wait = _raise_keyboard_interrupt
    submission = SubmissionHandle(
        backend="remote", work_dir=Path(tmp_test_directory), job_ids=("job-000000",)
    )
    with pytest.raises(KeyboardInterrupt):
        wait_for_submission(
            submission,
            backend=backend,
            options=ExecutionOptions(backend_config={"cancel_on_interrupt": True}),
        )
    assert submission.metadata["state"] == "interrupted"
    assert backend.cancelled == [submission]


def test_options_from_args_reads_yaml_and_inline_configuration(tmp_test_directory):
    config_file = Path(tmp_test_directory) / "backend.yml"
    config_file.write_text("request_cpus: 2\nrequest_memory: 1GB\n", encoding="utf-8")
    options = options_from_args(
        {"backend": "htcondor", "backend_config": str(config_file)},
        work_dir=tmp_test_directory,
    )
    assert options.backend == "htcondor"
    assert options.backend_config["request_cpus"] == 2
    assert options.work_dir == Path(tmp_test_directory)

    assert options_from_args({"backend_config": None}).backend_config == {}
    inline = options_from_args({"backend_config": {"request_cpus": 2}})
    assert inline.backend == "local"
    assert inline.backend_config == {"request_cpus": 2}


@pytest.mark.parametrize("content", ["- request_cpus\n", "request_cpus: ["])
def test_options_from_args_rejects_invalid_yaml_configuration(tmp_test_directory, content):
    config_file = Path(tmp_test_directory) / "backend.yml"
    config_file.write_text(content, encoding="utf-8")
    with pytest.raises((ValueError, yaml.YAMLError)):
        options_from_args({"backend_config": config_file})


def test_submission_handle_round_trip(tmp_test_directory):
    handle = SubmissionHandle(
        backend="htcondor",
        work_dir=Path(tmp_test_directory),
        job_ids=("job-000000",),
        scheduler_id=17,
        process_ids={"job-000000": 0},
        metadata={"expected_outputs": [str(Path(tmp_test_directory) / "output.hdf5")]},
    )
    assert SubmissionHandle.from_dict(handle.as_dict()) == handle


def test_load_submission_reads_manifest(tmp_test_directory):
    manifest = Path(tmp_test_directory) / "submission.json"
    manifest.write_text(
        '{"backend": "htcondor", "work_dir": "run", "job_ids": []}\n', encoding="utf-8"
    )
    restored = load_submission(manifest)
    assert restored.backend == "htcondor"
    assert restored.work_dir == Path("run")


def test_worker_writes_result_and_info_log(tmp_test_directory):
    run_directory = Path(tmp_test_directory)
    input_directory = run_directory / "inputs"
    input_directory.mkdir()
    result_directory = run_directory / "results"
    result_directory.mkdir()
    write_job_payload(
        JobSpec("job-000000", 0, command=(sys.executable, "-c", "pass")),
        input_directory / "job-000000.json",
    )
    assert run_worker(run_directory, "job-000000") == 0
    with (result_directory / "job-000000.json").open(encoding="utf-8") as handle:
        assert json.load(handle) == {"version": 1, "ok": True, "value": 0}

    write_job_payload(
        JobSpec("job-000001", 1, command=(sys.executable, "-c", "raise ValueError('failure')")),
        input_directory / "job-000001.json",
    )
    log_file = run_directory / "logs" / "job-000001.log"
    assert run_worker(run_directory, "job-000001", log_file) == 1
    assert "Job job-000001 failed" in log_file.read_text(encoding="utf-8")


def test_worker_rejects_path_traversal_job_id(tmp_test_directory):
    with pytest.raises(ValueError, match="Invalid job ID"):
        run_worker(tmp_test_directory, "../payload")


def test_htcondor_backend_reports_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "htcondor2", None)
    with pytest.raises(BackendConfigurationError, match=r"gammasimtools\[htcondor\]"):
        HTCondorBackend()._load_htcondor()


def test_htcondor_submit_creates_one_process_per_job(monkeypatch, tmp_test_directory):
    captured = {}

    class _Submit(dict):
        pass

    class _Result:
        def cluster(self):
            return 17

        def first_proc(self):
            return 0

    class _Schedd:
        def submit(self, description, itemdata):
            captured["description"] = description
            captured["itemdata"] = list(itemdata)
            return _Result()

    monkeypatch.setitem(
        sys.modules, "htcondor2", types.SimpleNamespace(Submit=_Submit, Schedd=lambda: _Schedd())
    )
    jobs = [
        JobSpec("job-000000", 0, command=(sys.executable, "-c", "pass")),
        JobSpec("job-000001", 1, command=(sys.executable, "-c", "pass")),
    ]
    options = ExecutionOptions(
        backend="htcondor",
        work_dir=Path(tmp_test_directory),
        backend_config={"request_cpus": 1, "priority": 42},
    )
    handle = HTCondorBackend().submit(jobs, options)

    assert handle.scheduler_id == 17
    assert captured["itemdata"] == [{"job_id": "job-000000"}, {"job_id": "job-000001"}]
    assert captured["description"]["request_cpus"] == "1"
    assert captured["description"]["priority"] == "42"
    arguments = captured["description"]["arguments"]
    assert "--job-id $(job_id)" in arguments
    assert arguments.endswith("logs/$(job_id).log")
    assert handle.metadata["job_log_dir"] == str(handle.work_dir / "logs")


def test_htcondor_event_log_uses_integer_poll_deadline(tmp_test_directory):
    captured = {}

    class _Event(dict):
        cluster = 17
        proc = 0
        type = "JOB_TERMINATED"

    class _EventLog:
        def events(self, stop_after):
            captured["stop_after"] = stop_after
            return iter([_Event(ReturnValue=0)])

    backend = HTCondorBackend()
    backend._htcondor = types.SimpleNamespace(JobEventLog=lambda _path: _EventLog())
    submission = SubmissionHandle(
        backend="htcondor",
        work_dir=Path(tmp_test_directory),
        job_ids=("job-000000",),
        scheduler_id=17,
        process_ids={"job-000000": 0},
        metadata={"poll_interval": 60.0, "timeout": 1},
    )
    assert backend._wait_for_processes(submission) == []
    assert captured["stop_after"] == 60


def test_htcondor_preserves_artifacts_when_expected_output_is_missing(
    monkeypatch, tmp_test_directory
):
    work_dir = Path(tmp_test_directory)
    input_dir = work_dir / "inputs"
    result_dir = work_dir / "results"
    input_dir.mkdir()
    result_dir.mkdir()
    (input_dir / "job-000000.json").touch()
    with (result_dir / "job-000000.json").open("w", encoding="utf-8") as handle:
        json.dump({"version": 1, "ok": True, "value": 1}, handle)
    submission = SubmissionHandle(
        backend="htcondor",
        work_dir=work_dir,
        job_ids=("job-000000",),
        scheduler_id=17,
        process_ids={"job-000000": 0},
        metadata={
            "indices": {"job-000000": 0},
            "expected_outputs": {"job-000000": [str(work_dir / "missing.hdf5")]},
        },
    )
    backend = HTCondorBackend()
    backend._htcondor = object()
    monkeypatch.setattr(backend, "_wait_for_processes", lambda _submission: [])

    with pytest.raises(BackendExecutionError, match="job job-000000"):
        backend.wait(submission)
    assert input_dir.exists()
    assert result_dir.exists()


@pytest.mark.parametrize(("finished", "failed"), [(False, False), (True, False), (True, True)])
def test_collect_submission_never_waits(tmp_test_directory, mocker, finished, failed):
    submission = SubmissionHandle(
        backend="htcondor",
        work_dir=Path(tmp_test_directory),
        job_ids=("job",),
        metadata={"state": "submitted"},
    )
    backend = mocker.Mock()
    backend.is_finished.return_value = finished
    backend.collect.return_value = []
    if failed:
        backend.collect.side_effect = BackendExecutionError("worker failed")
        with pytest.raises(BackendExecutionError, match="worker failed"):
            collect_submission(submission, backend=backend)
        expected = "failed"
    else:
        result = collect_submission(submission, backend=backend)
        assert result == ([] if finished else None)
        expected = "completed" if finished else "submitted"
    assert submission.metadata["state"] == expected
    assert backend.collect.call_count == int(finished)
    backend.wait.assert_not_called()


@pytest.fixture
def grid(tmp_test_directory):
    root = Path(tmp_test_directory) / "resume"
    jobs = [
        JobSpec(f"job-{i}", i, command=("simulate", str(i)), output_paths=(root / f"job-{i}",))
        for i in range(3)
    ]
    return jobs, ExecutionOptions(backend="htcondor", work_dir=root)


def _resume(jobs, options):
    with resumable_jobs(jobs, options) as remaining:
        return remaining


def test_resume_preserves_identity_and_holds_lock(grid):
    jobs, options = grid
    with resumable_jobs(jobs, options) as remaining:
        assert remaining == jobs
        with pytest.raises(RuntimeError, match="already running"):
            _resume(jobs, options)
    directory = options.work_dir / "htcondor-1"
    directory.mkdir()
    with pytest.raises(ValueError, match="Missing manifest"):
        _resume(jobs, options)
    handle = SubmissionHandle("htcondor", directory, ("job-1",), 12, {"job-1": 0})
    execution._write_manifest(handle)
    assert _resume(jobs, options) == [jobs[0], jobs[2]]
    jobs[0].output_paths[0].mkdir()
    with pytest.raises(ValueError, match="Unrecorded job outputs"):
        _resume(jobs, options)


def test_resume_completed_grid(grid):
    jobs, options = grid
    handle = SubmissionHandle(
        "htcondor", options.work_dir / "htcondor-1", ("job-0",), 42, {"job-0": 0}
    )
    execution._write_manifest(handle)
    with pytest.raises(ValueError, match="no matching plan"):
        _resume(jobs, options)
    fresh = ExecutionOptions(backend="htcondor", work_dir=options.work_dir / "fresh")
    assert _resume(jobs[:1], fresh) == jobs[:1]
    handle.work_dir = fresh.work_dir / "htcondor-1"
    execution._write_manifest(handle)
    assert _resume(jobs[:1], fresh) == []


@pytest.mark.parametrize(
    ("scheduler", "processes", "message"),
    [
        (None, {"job-0": 0}, "Unrecognized"),
        (42, {}, "Ambiguous"),
        (42, {"other": 0}, "Unexpected jobs"),
    ],
)
def test_resume_invalid_submission(grid, scheduler, processes, message):
    jobs, options = grid
    _resume(jobs, options)
    handle = SubmissionHandle(
        "htcondor", options.work_dir / "htcondor-1", tuple(processes), scheduler, processes
    )
    execution._write_manifest(handle)
    with pytest.raises(ValueError, match=message):
        _resume(jobs, options)


def test_resume_rejects_grid_changes(grid):
    jobs, options = grid
    _resume(jobs, options)
    plan = options.work_dir / execution.SUBMISSION_PLAN
    stored = plan.read_bytes()
    with pytest.raises(ValueError, match="Submission plan changed"):
        _resume(jobs[:-1], options)
    jobs[0] = JobSpec("job-0", 0, command=("simulate", "changed"))
    with pytest.raises(ValueError, match="worker commands differ"):
        _resume(jobs, options)
    assert plan.read_bytes() == stored


def test_resume_accepts_changed_backend_and_image_contents(grid):
    jobs, options = grid
    image = options.work_dir.parent / "container.sif"
    image.write_bytes(b"first")
    options.backend_config = {"container_image": str(image)}
    _resume(jobs, options)
    plan = options.work_dir / execution.SUBMISSION_PLAN
    stored = read_submission_plan(plan)
    image.write_bytes(b"second")
    assert _resume(jobs, options) == jobs
    assert read_submission_plan(plan) == stored
    options.backend_config = {"container_image": "other.sif"}
    assert _resume(jobs, options) == jobs
    updated = read_submission_plan(plan)
    assert updated["commands_sha256"] == stored["commands_sha256"]
    assert updated["backend_config_sha256"] != stored["backend_config_sha256"]


def test_resume_rejects_invalid_grid(grid):
    jobs, options = grid
    with pytest.raises(ValueError, match="backend from: htcondor"):
        _resume(jobs, ExecutionOptions())
    with pytest.raises(ValueError, match="non-empty grid"):
        _resume([], options)
    with pytest.raises(ValueError, match="unique job IDs"):
        _resume([jobs[0], jobs[0]], options)


@pytest.mark.parametrize(
    ("ids", "message"),
    [([], "No jobs"), (["a", "a"], "duplicate job IDs"), ([{}], "Invalid"), ("a", "Invalid")],
)
def test_read_invalid_submission_plan(tmp_test_directory, ids, message):
    plan = Path(tmp_test_directory) / execution.SUBMISSION_PLAN
    plan.write_text(json.dumps({"job_ids": ids}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_submission_plan(plan)
