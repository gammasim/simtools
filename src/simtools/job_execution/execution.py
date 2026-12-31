"""Public execution facade used by long-running applications."""

import fcntl
import hashlib
import json
import logging
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import yaml

from simtools.io.file_type import product_filename
from simtools.io.log_inspector import get_log_excerpt
from simtools.job_execution.backends.registry import get_backend
from simtools.job_execution.job import (
    CommandOptions,
    ExecutionOptions,
    JobResult,
    JobSpec,
    SubmissionHandle,
)
from simtools.job_execution.worker import execute_command, load_job_payload
from simtools.model_repository.reader import with_resolved_model_reader
from simtools.runtime.context import RunContext

logger = logging.getLogger(__name__)

SUBMISSION_PLAN = "submission-plan.json"


class JobExecutionError(RuntimeError):
    """Raised when a command job fails."""


def run_command(
    command,
    *,
    stdin=None,
    stdout=None,
    stderr=None,
    env=None,
    runtime_environment=None,
    configuration=None,
    application_log=None,
    check=True,
    capture_output=True,
):
    """
    Run one command synchronously through the execution worker.

    Parameters
    ----------
    command : str or list[str] or Path
        Command (a string or script path runs through the shell) or argument list.
    stdin : file object or str or Path, optional
        Standard input: an open file, or a file path that is opened for reading.
    stdout, stderr : str or Path, optional
        Files receiving standard output and standard error.
    env : dict, optional
        Environment variables added to the current environment.
    runtime_environment : str or list[str], optional
        Command prefix running the command in a container.
    configuration : dict, optional
        Application configuration appended as command-line arguments.
    application_log : str or Path, optional
        Application log; an excerpt is added to the error message on failure.
    check : bool, optional
        Raise ``JobExecutionError`` on a non-zero return code.
    capture_output : bool, optional
        Capture standard output and error that are not written to files; otherwise they are
        inherited.

    Returns
    -------
    JobResult
        Return code, wall-clock runtime and the captured output (``output``) and error
        output (``error_output``).

    Raises
    ------
    JobExecutionError
        If the command fails and ``check`` is True; the message contains the return code,
        the captured standard error and excerpts from the log files.
    """
    job = JobSpec(
        job_id="command",
        index=0,
        command=tuple(command) if isinstance(command, list) else command,
        options=CommandOptions(
            stdin=stdin,
            stdout=Path(stdout) if stdout is not None else None,
            stderr=Path(stderr) if stderr is not None else None,
            env=dict(env or {}),
            runtime_environment=runtime_environment,
            configuration=configuration,
            application_log=Path(application_log) if application_log else None,
            check=check,
            capture_output=capture_output,
        ),
    )
    try:
        return_code, runtime, output, error_output = execute_command(job)
    except subprocess.CalledProcessError as exc:
        _raise_command_error(exc, job)
    return JobResult(
        job_id=job.job_id,
        index=job.index,
        return_code=return_code,
        runtime=runtime,
        output=output,
        error_output=error_output,
    )


def _raise_command_error(exc, job):
    """Raise a command error with the return code, captured stderr and log excerpts."""
    details = [f"Command failed with return code {exc.returncode}."]
    if exc.stderr:
        details.append(f"Standard error:\n{exc.stderr}")
    for label, path in (("Output", job.options.stdout), ("Error", job.options.stderr)):
        if path is not None:
            details.append(f"{label} log excerpt from {path}:\n{get_log_excerpt(path)}")
    log = job.options.application_log
    if log and log.exists() and (time.time() - log.stat().st_mtime) / 60 < 5:
        details.append(f"Application log excerpt from {log}:\n{get_log_excerpt(log)}")
    raise JobExecutionError("\n".join(details)) from exc


def execute_jobs(job_specs, options=None):
    """Execute ordered jobs through the selected backend."""
    options = options or ExecutionOptions()
    jobs = list(job_specs)
    _validate_jobs(jobs)
    if not jobs:
        return []
    backend = get_backend(options.backend)
    logger.info("Executing %d job(s) with backend %s", len(jobs), options.backend)
    submission = _submit_validated(jobs, options, backend)
    results = wait_for_submission(submission, options=options, backend=backend)
    logger.info("Completed %d job(s) with backend %s", len(results), options.backend)
    return sorted(results, key=lambda result: result.index)


def submit_jobs(job_specs, options=None):
    """Submit independent jobs, detaching when the backend supports it.

    Scheduler-backed implementations return without waiting. Backends that do
    not advertise submit-only support complete synchronously.
    """
    options = options or ExecutionOptions()
    jobs = list(job_specs)
    _validate_jobs(jobs)
    if not jobs:
        return SubmissionHandle(
            backend=options.backend,
            work_dir=Path(options.work_dir or Path.cwd()),
            job_ids=(),
        )
    backend = get_backend(options.backend)
    submission = _submit_validated(jobs, options, backend)
    supports_submit_only = getattr(backend, "supports_submit_only", False)
    if not supports_submit_only:
        wait_for_submission(submission, options=options, backend=backend)
    if jobs:
        if supports_submit_only:
            logger.info(
                "Submitted %d job(s) with backend %s; manifest: %s",
                len(jobs),
                options.backend,
                submission.work_dir / product_filename("submission_manifest"),
            )
        else:
            logger.info(
                "Completed %d job(s) synchronously with backend %s",
                len(jobs),
                options.backend,
            )
    return submission


def wait_for_submission(submission, *, options=None, backend=None):
    """Wait for a previously submitted job set and validate its outputs."""
    backend = backend or get_backend(submission.backend)
    try:
        results = backend.wait(submission)
        _validate_manifest_outputs(submission)
    except KeyboardInterrupt:
        _mark_submission(submission, "interrupted")
        _cancel_if_requested(backend, submission, options)
        raise
    except Exception:
        _mark_submission(submission, "failed")
        raise
    _mark_submission(submission, "completed")
    return sorted(results, key=lambda result: result.index)


def collect_submission(submission, *, backend=None):
    """Collect finished scheduler jobs without waiting for active jobs.

    Parameters
    ----------
    submission : SubmissionHandle
        Persisted scheduler submission to inspect.
    backend : object or None
        Execution backend; constructed from the submission when omitted.

    Returns
    -------
    list[JobResult] or None
        Completed results, or None while jobs remain in the scheduler queue.
    """
    backend = backend or get_backend(submission.backend)
    if not backend.is_finished(submission):
        return None
    try:
        results = backend.collect(submission)
        _validate_manifest_outputs(submission)
    except Exception:
        _mark_submission(submission, "failed")
        raise
    _mark_submission(submission, "completed")
    return results


def recover_submission(submission, recovery_root, *, max_attempts=3):
    """Retry failed jobs of a finished HTCondor submission and persist retry progress.

    Successful jobs are retained. Failed job specifications are loaded from the original
    trusted worker payloads and submitted with their original commands and output paths.
    A retry is recorded as pending before it is submitted: a later call adopts the retry
    cluster of an interrupted submission instead of submitting the jobs again.

    Returns ``False`` while an original or retry cluster is active, and ``True`` when every
    job has a successful result and its declared outputs exist.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    if submission.backend != "htcondor":
        raise ValueError(f"Recovery is not supported for backend {submission.backend}.")
    backend = get_backend(submission.backend)
    if not backend.is_finished(submission):
        return False
    state = submission.metadata.get("recovery", {"attempt": 0})
    if state.get("pending_attempt") is not None:
        retry = _pending_retry(state, recovery_root)
        if retry is not None:
            _record_retry(submission, state, retry, recovery_root)
    if state.get("handle"):
        if not _collect_retry(submission, state):
            return False
    elif "failed_job_ids" not in state:
        # No recovery has run yet: the original submission defines the failed jobs.
        state["failed_job_ids"] = sorted(backend.failed_job_ids(submission))
        submission.metadata["recovery"] = state
    # Otherwise state["failed_job_ids"] holds the jobs that failed in the latest completed
    # attempt; recomputing from the original submission would resubmit recovered jobs.
    if not state["failed_job_ids"]:
        return True
    if state["attempt"] >= max_attempts:
        state["last_error"] = f"Recovery exhausted with failed jobs: {state['failed_job_ids']}"
        submission.metadata["recovery"] = state
        _write_manifest(submission)
        raise RuntimeError(
            f"Recovery exhausted {max_attempts} attempts; failed jobs: {state['failed_job_ids']}"
        )
    attempt = state["attempt"] + 1
    job_specs = _retry_job_specs(submission, state["failed_job_ids"])
    _archive_retry_outputs(job_specs, _retry_archive(recovery_root, attempt))
    state["pending_attempt"] = attempt
    submission.metadata["recovery"] = state
    _write_manifest(submission)
    retry = submit_jobs(job_specs, _retry_options(submission, recovery_root, attempt))
    _record_retry(submission, state, retry, recovery_root)
    return False


def _collect_retry(submission, state):
    """Promote the results of a finished retry cluster; return False while it is active."""
    retry = SubmissionHandle.from_dict(state["handle"])
    retry_backend = get_backend(retry.backend)
    if not retry_backend.is_finished(retry):
        return False
    failed = retry_backend.failed_job_ids(retry)
    _copy_successful_retry_results(submission, retry, failed)
    try:
        collect_submission(retry, backend=retry_backend)
        failed = set()
    except OSError, RuntimeError, ValueError:
        pass
    state["handle"] = None
    state["failed_job_ids"] = sorted(failed)
    submission.metadata["recovery"] = state
    _write_manifest(submission)
    return True


def _retry_submissions(recovery_root, attempt):
    """Return the directory holding the HTCondor submission of a retry attempt."""
    return Path(recovery_root) / "submissions" / str(attempt)


def _retry_archive(recovery_root, attempt):
    """Return the directory receiving the outputs moved aside before a retry attempt."""
    return Path(recovery_root) / "attempts" / str(attempt)


def _pending_retry(state, recovery_root):
    """Return the retry cluster of a pending attempt, or None if it never reached HTCondor.

    Refuse a retry submission without a complete manifest, several retry submissions, or
    a retry of other jobs than the recorded failed jobs.
    """
    directory = _retry_submissions(recovery_root, state["pending_attempt"])
    clusters = list(directory.glob("htcondor-*"))
    if not clusters:
        return None
    if len(clusters) > 1:
        raise ValueError(
            f"Check HTCondor before recovering. Several retry submissions: {directory}"
        )
    if _recorded_jobs(directory) != set(state["failed_job_ids"]):
        raise ValueError(f"Check HTCondor before recovering. Unexpected retry jobs: {directory}")
    return load_submission(clusters[0] / product_filename("submission_manifest"))


def _record_retry(submission, state, retry, recovery_root):
    """Persist a submitted retry cluster and clear the pending attempt."""
    attempt = state.pop("pending_attempt")
    state.setdefault("history", []).append(
        {
            "attempt": attempt,
            "job_ids": list(retry.job_ids),
            "archived_outputs": str(_retry_archive(recovery_root, attempt)),
        }
    )
    state.update({"attempt": attempt, "handle": retry.as_dict(), "failed_job_ids": []})
    submission.metadata["recovery"] = state
    _write_manifest(submission)


def _retry_job_specs(submission, failed_job_ids):
    """Load the stored worker payloads of failed jobs with absolute output and mount paths."""
    job_specs = [
        load_job_payload(submission.work_dir / "inputs" / f"{job_id}.json")
        for job_id in failed_job_ids
    ]
    if any(job.job_id != job_id for job, job_id in zip(job_specs, failed_job_ids, strict=True)):
        raise ValueError("Stored worker payload job ID does not match its submission manifest.")
    working_directory = Path(submission.metadata.get("working_directory", Path.cwd()))
    return [
        replace(
            job,
            output_paths=tuple(working_directory / path for path in job.output_paths),
            mount_paths=tuple(working_directory / path for path in job.mount_paths),
        )
        for job in job_specs
    ]


def _retry_options(submission, recovery_root, attempt):
    """Return HTCondor options of a retry attempt with the original backend configuration."""
    config_keys = (
        "working_directory",
        "request_cpus",
        "request_memory",
        "request_disk",
        "priority",
        "container_image",
        "container_target_dir",
        "python_executable",
        "environment_file",
        "poll_interval",
        "timeout",
        "cancel_on_interrupt",
        "keep_successful_artifacts",
        "extra_submit_attributes",
    )
    backend_config = {
        key: submission.metadata[key]
        for key in config_keys
        if submission.metadata.get(key) is not None
    }
    return ExecutionOptions(
        backend="htcondor",
        work_dir=_retry_submissions(recovery_root, attempt),
        backend_config=backend_config,
    )


def _copy_successful_retry_results(original, retry, failed_job_ids):
    """Promote only successful retry result payloads into the original submission."""
    original_results = original.work_dir / "results"
    original_results.mkdir(parents=True, exist_ok=True)
    retry_results = retry.work_dir / "results"
    for job_id in set(retry.job_ids) - set(failed_job_ids):
        source = retry_results / f"{job_id}.json"
        if source.is_file():
            with tempfile.NamedTemporaryFile(dir=original_results, delete=False) as temporary:
                temporary_path = Path(temporary.name)
            try:
                shutil.copy2(source, temporary_path)
                temporary_path.replace(original_results / source.name)
            finally:
                temporary_path.unlink(missing_ok=True)


def _archive_retry_outputs(job_specs, archive_root):
    """Move pre-existing failed-job output paths aside before rerunning the commands."""
    for job in job_specs:
        for index, output in enumerate(job.output_paths):
            path = Path(output)
            if path.exists():
                destination = archive_root / job.job_id / f"output-{index}-{path.name}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, destination)


def load_submission(path):
    """Load a submission handle from a JSON manifest."""
    manifest = Path(path)
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"Submission manifest not found: {manifest}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid submission manifest: {manifest}") from exc
    return SubmissionHandle.from_dict(payload)


def read_submission_plan(path):
    """Load a grid plan and check that its job identifiers are unambiguous.

    Parameters
    ----------
    path : pathlib.Path
        Submission plan file.

    Returns
    -------
    dict
        Planned job identifiers and configuration digests.
    """
    plan = json.loads(path.read_text(encoding="utf-8"))
    jobs = plan.get("job_ids") if isinstance(plan, dict) else None
    if not jobs:
        raise ValueError(f"No jobs in submission plan: {path}")
    if (
        not isinstance(jobs, list)
        or not all(isinstance(job, str) and job for job in jobs)
        or len(jobs) != len(set(jobs))
    ):
        raise ValueError(f"Invalid or duplicate job IDs in submission plan: {path}")
    return plan


@contextmanager
def resumable_jobs(jobs, options):
    """Hold the grid lock from plan reconciliation through the final submission.

    Parameters
    ----------
    jobs : list[JobSpec]
        All command jobs in the original order.
    options : ExecutionOptions
        HTCondor execution options with the grid output directory.

    Yields
    ------
    list[JobSpec]
        Jobs without a recorded submission, retaining their original identifiers.
    """
    if options.backend != "htcondor" or not options.work_dir:
        raise ValueError("Resuming requires HTCondor and a submission directory.")
    if not jobs or any(job.command is None for job in jobs):
        raise ValueError("Resuming requires a non-empty grid of command jobs.")
    _validate_jobs(jobs)
    options.work_dir.mkdir(parents=True, exist_ok=True)
    with (options.work_dir / "submission.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Submission already running in {options.work_dir}.") from exc
        yield _remaining_jobs(jobs, options)


def _recorded_jobs(directory):
    """Refuse ambiguous scheduler state, including interrupted manifest writes."""
    recorded = set()
    for path in directory.glob("htcondor-*"):
        manifest = path / product_filename("submission_manifest")
        if not manifest.is_file():
            raise ValueError(f"Check HTCondor before resuming. Missing manifest: {manifest}")
        submission = load_submission(manifest)
        jobs = set(submission.job_ids)
        if (
            submission.backend != "htcondor"
            or submission.work_dir.resolve() != path.resolve()
            or submission.scheduler_id is None
        ):
            raise ValueError(f"Unrecognized HTCondor submission: {manifest}")
        if (
            not jobs
            or len(jobs) != len(submission.job_ids)
            or jobs != submission.process_ids.keys()
            or len(set(submission.process_ids.values())) != len(jobs)
            or recorded.intersection(jobs)
        ):
            raise ValueError(f"Ambiguous HTCondor submission: {manifest}")
        recorded.update(jobs)
    return recorded


def _sha256(data):
    """Return the SHA-256 hex digest of a JSON-serializable value."""
    return hashlib.sha256(json.dumps(data, default=str, sort_keys=True).encode()).hexdigest()


def _remaining_jobs(jobs, options):
    """Verify worker commands before resuming, allowing changes to the backend configuration."""
    directory = options.work_dir
    recorded = _recorded_jobs(directory)
    plan = directory / SUBMISSION_PLAN
    commands = {job.job_id: job.command for job in jobs}
    expected = {
        "job_ids": list(commands),
        "commands_sha256": _sha256(commands),
        "backend_config_sha256": _sha256(options.backend_config),
    }
    stored = None
    if plan.exists():
        stored = read_submission_plan(plan)
        if stored["job_ids"] != expected["job_ids"]:
            raise ValueError(f"Submission plan changed. Check the grid against {plan}.")
        if stored.get("commands_sha256") != expected["commands_sha256"]:
            raise ValueError(
                f"Submission plan changed: worker commands differ from {plan}. "
                "Restore the original grid or use a new output directory."
            )
    elif recorded:
        raise ValueError(f"Existing submissions have no matching plan: {plan}")
    if recorded - commands.keys():
        raise ValueError(f"Unexpected jobs outside submission plan: {plan}")
    remaining = [job for job in jobs if job.job_id not in recorded]
    if any(path.exists() for job in remaining for path in job.output_paths):
        raise ValueError(f"Unrecorded job outputs in {directory}. Check HTCondor before resuming.")
    if stored != expected:
        _write_json(plan, expected)
    return remaining


def _submit_validated(jobs, options, backend):
    """Submit validated jobs and persist a remote manifest."""
    submission = backend.submit(jobs, options)
    submission.metadata["expected_outputs"] = {
        job.job_id: [str(Path(path).expanduser().resolve()) for path in job.output_paths]
        for job in jobs
        if job.output_paths
    }
    _mark_submission(submission, "submitted")
    return submission


def _validate_jobs(jobs):
    """Validate stable identifiers and expected outputs before submission."""
    if len({job.job_id for job in jobs}) != len(jobs):
        raise ValueError("Execution jobs must have unique job IDs.")
    if len({job.index for job in jobs}) != len(jobs):
        raise ValueError("Execution jobs must have unique input-order indices.")
    expected_outputs = [
        Path(path).expanduser().resolve() for job in jobs for path in job.output_paths
    ]
    if len(expected_outputs) != len(set(expected_outputs)):
        raise ValueError("Execution jobs contain duplicate expected output paths.")


def _mark_submission(submission, state):
    """Update the remote submission manifest when applicable."""
    if submission.backend == "local":
        return
    submission.metadata["state"] = state
    _write_manifest(submission)


def _cancel_if_requested(backend, submission, options):
    """Cancel a remote submission when interruption policy requests it."""
    configured = submission.metadata.get("cancel_on_interrupt", False)
    if options is not None:
        configured = configured or (options.backend_config or {}).get("cancel_on_interrupt", False)
    if configured:
        backend.cancel(submission)


def _validate_manifest_outputs(submission):
    """Validate output paths recorded in a durable submission manifest."""
    expected = submission.metadata.get("expected_outputs", {})
    if isinstance(expected, list):
        expected = {"unknown": expected}
    missing_outputs = [
        path for paths in expected.values() for path in paths if not Path(path).exists()
    ]
    if missing_outputs:
        raise FileNotFoundError(
            "Execution completed without expected output(s): " + ", ".join(missing_outputs)
        )


def map_ordered(
    function,
    items,
    *,
    backend="local",
    max_workers=None,
    backend_config=None,
    initializer=None,
    initargs=(),
    mp_start_method="fork",
    work_dir=None,
    context=None,
):
    """Apply ``function`` to items and return values in input order."""
    context = with_resolved_model_reader(context or RunContext.from_environment())
    job_specs = [
        JobSpec(
            job_id=f"job-{index:06d}",
            index=index,
            function=function,
            item=item,
            initializer=initializer if backend != "local" else None,
            initargs=tuple(initargs) if backend != "local" else (),
            context_spec=context.to_spec(),
        )
        for index, item in enumerate(items)
    ]
    execution_config = _load_backend_config(backend_config)
    if backend == "local":
        execution_config.setdefault("mp_start_method", mp_start_method)
    options = ExecutionOptions(
        backend=backend,
        max_workers=max_workers,
        work_dir=Path(work_dir) if work_dir else None,
        backend_config=execution_config,
        initializer=initializer,
        initargs=tuple(initargs),
    )
    return [result.value for result in execute_jobs(job_specs, options)]


def options_from_args(args, *, max_workers=None, work_dir=None):
    """Build execution options from an application argument dictionary."""
    config_value = args.get("backend_config")
    backend_config = _load_backend_config(config_value)
    return ExecutionOptions(
        backend=args.get("backend", "local"),
        max_workers=max_workers,
        work_dir=Path(work_dir) if work_dir else None,
        backend_config=backend_config,
    )


def _load_backend_config(config_value):
    """Load an inline or file-based backend configuration."""
    if isinstance(config_value, dict):
        return dict(config_value)
    if config_value:
        config_path = Path(config_value)
        if not config_path.is_file():
            raise FileNotFoundError(f"Backend configuration file not found: {config_path}")
        with config_path.open(encoding="utf-8") as handle:
            backend_config = yaml.safe_load(handle) or {}
        if not isinstance(backend_config, dict):
            raise ValueError("Backend configuration must contain a mapping.")
    else:
        return {}
    return backend_config


def _write_manifest(submission):
    """Write a durable submission manifest."""
    submission.work_dir.mkdir(parents=True, exist_ok=True)
    manifest = submission.work_dir / product_filename("submission_manifest")
    _write_json(manifest, submission.as_dict())


def _write_json(path, payload):
    """Publish a complete manifest or plan atomically."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)
