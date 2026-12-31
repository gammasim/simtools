"""Protocol and exceptions shared by execution backends."""

from pathlib import Path
from typing import Any, Protocol

from simtools.job_execution.job import (
    ExecutionOptions,
    JobResult,
    JobRuntime,
    JobSpec,
    SubmissionHandle,
)


class BackendError(RuntimeError):
    """Base class for backend failures."""


class BackendConfigurationError(BackendError):
    """Raised when backend configuration is invalid or unavailable."""


class BackendSubmissionError(BackendError):
    """Raised when a backend cannot submit a job set."""


class BackendExecutionError(BackendError):
    """Raised when one or more submitted jobs fail."""


class ExecutionBackend(Protocol):
    """Protocol implemented by all job-execution backends.

    Callers select behavior through the capability attributes and never through the
    backend name. ``submission_directories``, ``failed_job_ids`` and ``retry_options``
    are required when ``supports_resume`` or ``supports_recovery`` is true.
    """

    name: str
    # Return from submit() before the jobs have finished.
    supports_submit_only: bool
    # Persist submissions that a later call can reconcile with a submission plan.
    supports_resume: bool
    # Resubmit the failed jobs of a finished submission.
    supports_recovery: bool
    # Run jobs on the submitting host, with the environment of the submitting process.
    runs_on_submit_host: bool

    def check_access(self) -> None:
        """Raise BackendConfigurationError if jobs cannot be submitted now."""

    def job_runtime(
        self, config: dict[str, Any], resources: dict[str, Any] | None = None
    ) -> JobRuntime:
        """Return the runtime of jobs submitted with a configuration and job resources."""

    def high_priority_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of a configuration whose jobs start before other queued jobs."""

    def submission_directories(self, root: Path) -> list[Path]:
        """Return the submission directories this backend created below ``root``."""

    def failed_job_ids(self, submission: SubmissionHandle) -> set[str]:
        """Return the IDs of the jobs of a finished submission that did not succeed."""

    def retry_options(self, submission: SubmissionHandle, work_dir: Path) -> ExecutionOptions:
        """Return options resubmitting jobs of a submission with its original configuration."""

    def submit(self, job_specs: list[JobSpec], options: ExecutionOptions) -> SubmissionHandle:
        """Submit jobs and return a handle."""

    def wait(self, submission: SubmissionHandle) -> list[JobResult]:
        """Wait for completion and return ordered results."""

    def is_finished(self, submission: SubmissionHandle) -> bool:
        """Return whether a submission has completed."""

    def collect(self, submission: SubmissionHandle) -> list[JobResult]:
        """Collect results after a submission has finished."""

    def cancel(self, submission: SubmissionHandle) -> None:
        """Cancel an active submission."""
