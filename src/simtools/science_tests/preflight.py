"""Pre-submission path checks for science-test production runs.

Checks run on the submit host and in one high-priority worker job using the production
backend and its configuration. Checked are all absolute context paths and the absolute ``*_PATH``
entries of the job environment file.
"""

import copy
import shlex
from pathlib import Path

from simtools.job_execution.backends.registry import get_backend
from simtools.job_execution.execution import submit_jobs, wait_for_submission
from simtools.job_execution.job import ExecutionOptions, JobSpec
from simtools.runtime import software_catalog
from simtools.science_tests.acceptance import nonempty
from simtools.science_tests.axes import RELEASE_FIELDS, SOFTWARE_AXES, check_single_axis
from simtools.science_tests.definitions import DECLARED_AXIS_KEY
from simtools.workflows.simtools_runner import resolve_nested_configuration_files

_CONFIGURATION_OVERRIDES_KEY = "configuration_overrides"
_SIMULATION_SOFTWARE_TEST = "production.gamma.grid"
_SIMULATION_SOFTWARE_KEY = "simulation_software"
_CHECK_PATH_FUNCTION = (
    "check_path() {\n"
    '  if ! test -r "$2" || ! find -L "$2" -type f -size +0c -print -quit | grep -q .; then\n'
    '    echo "PREFLIGHT_FAILED: $1 ($2)" >&2; exit 1\n'
    "  fi\n"
    '  echo "PREFLIGHT_OK: $1 ($2)"\n'
    "}"
)


def context_paths(context):
    """Return the absolute paths configured in a science-test context.

    Parameters
    ----------
    context : dict
        Science-test context.

    Returns
    -------
    dict
        Absolute paths by context key.
    """
    return {
        key: Path(value).expanduser()
        for key, value in context.items()
        if isinstance(value, str) and Path(value).expanduser().is_absolute()
    }


def validate_context_paths(context):
    """Require every absolute context path to be a non-empty file or directory.

    Parameters
    ----------
    context : dict
        Science-test context.
    """
    errors = [
        f"{key} is missing or empty: {path}"
        for key, path in context_paths(context).items()
        if not nonempty(path)
    ]
    if errors:
        raise ValueError("Science-test preflight failed:\n- " + "\n- ".join(errors))


def check_scheduler_access(tests):
    """Require access to the backends of production tests before any job is submitted.

    Parameters
    ----------
    tests : iterable of simtools.science_tests.execution.PreparedTest
        Prepared production tests.

    Raises
    ------
    BackendConfigurationError
        If a scheduler cannot be reached or rejects the current credentials.
    """
    names = {
        _application_configuration(test, application).get("backend", "local")
        for test in tests
        for application in test.workflow["applications"]
    }
    for name in sorted(names):
        get_backend(name).check_access()


def _application_configuration(test, application):
    """Return the runner arguments overridden by the configuration of one application."""
    return test.args | application.get("configuration", {})


def provenance_from_release(release, software=None):
    """Return the provenance axes of one release configuration.

    Parameters
    ----------
    release : dict
        Release configuration (``release.yml`` contents).
    software : dict, optional
        Simulation-software versions of the release runtime, as returned by
        :func:`simtools.runtime.provenance.runtime_software`.

    Returns
    -------
    dict
        Provenance keyed by ``simtools.science_tests.axes.AXES``. The simulation software
        defaults to the air-shower chain unless the gamma grid overrides it; axes not set in
        the release or in ``software`` are ``None`` (unknown).
    """
    overrides = release.get(_CONFIGURATION_OVERRIDES_KEY, {})
    chain = overrides.get(_SIMULATION_SOFTWARE_TEST, {}).get(_SIMULATION_SOFTWARE_KEY)
    if chain is None:
        chain = list(software_catalog.default_chain(software_catalog.AIR_SHOWER_SOURCE))
    provenance = {
        axis: release.get(field) for axis, field in RELEASE_FIELDS.items() if field is not None
    }
    provenance[_SIMULATION_SOFTWARE_KEY] = chain
    provenance |= {axis: (software or {}).get(axis) for axis in SOFTWARE_AXES}
    return provenance


def check_declared_axis(candidate_release, baseline_release, candidate_software, baseline_software):
    """Require that the declared axis is the only provenance difference to the baseline.

    Does nothing when the candidate release does not declare ``declared_axis``.

    Parameters
    ----------
    candidate_release : dict
        Candidate release configuration.
    baseline_release : dict
        Baseline release configuration.
    candidate_software, baseline_software : dict
        Simulation-software versions of the candidate and baseline runtimes.
    """
    declared_axis = candidate_release.get(DECLARED_AXIS_KEY)
    if declared_axis is None:
        return
    result = check_single_axis(
        provenance_from_release(baseline_release, baseline_software),
        provenance_from_release(candidate_release, candidate_software),
        declared_axis,
    )
    if not result["ok"]:
        raise ValueError(f"Science-test preflight failed:\n- {result['message']}")


def run_worker_canary(test, context, work_dir):
    """Run one worker job checking the context and environment paths in the container.

    Parameters
    ----------
    test : simtools.science_tests.execution.PreparedTest
        Prepared production test whose first application defines the backend running jobs
        in a container image.
    context : dict
        Science-test context.
    work_dir : pathlib.Path
        Work directory for the canary job.
    """
    applications = copy.deepcopy(test.workflow["applications"][:1])
    resolve_nested_configuration_files(applications, test.replacements)
    configuration = _application_configuration(test, applications[0]) if applications else {}
    backend = get_backend(configuration.get("backend", "local"))
    config = configuration.get("backend_config")
    config = config if isinstance(config, dict) else {}
    runtime = backend.job_runtime(config)
    if not runtime.container_image:
        raise ValueError(
            f"Preflight requires a backend running jobs in a container image: {test.result['id']}"
        )
    paths = {key: str(path) for key, path in context_paths(context).items() if path.is_dir()}
    paths |= _environment_paths(runtime.environment_file)
    checks = [f"check_path {shlex.quote(key)} {shlex.quote(path)}" for key, path in paths.items()]
    command = ("sh", "-c", "\n".join(["set -eu", _CHECK_PATH_FUNCTION, *checks]))
    options = ExecutionOptions(
        backend=backend.name,
        work_dir=Path(work_dir),
        backend_config=backend.high_priority_config(config),
    )
    submission = submit_jobs([JobSpec("science-preflight", 0, command=command)], options)
    wait_for_submission(submission, options=options)


def _environment_paths(environment_file):
    """Return absolute ``*_PATH`` entries of a job environment file."""
    if not environment_file:
        return {}
    paths = {}
    for line in Path(environment_file).read_text(encoding="utf-8").splitlines():
        key, separator, value = line.strip().removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if separator and key.endswith("_PATH") and value.startswith("/") and "$" not in value:
            paths[key] = value
    return paths
