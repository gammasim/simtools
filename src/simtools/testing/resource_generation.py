"""Generate and collect versioned resources used by simtools integration tests."""

import hashlib
import logging
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from simtools.io import ascii_handler
from simtools.job_execution import execution
from simtools.job_execution.backends.registry import get_backend
from simtools.job_execution.job import JobSpec
from simtools.workflows import simtools_runner

logger = logging.getLogger(__name__)
_WORKFLOW_THREAD = threading.local()
STATIC_MANIFEST = "static_manifest.yml"
# Scratch directory below the integration-test directory (not the system temporary directory).
SCRATCH_DIRECTORY = "tmp"
APPLICATION_OUTPUT_DIRECTORY = "tmp_application_output"
_PRESERVED_INTEGRATION_TEST_DIRECTORIES = {
    "config_files",
    "generated",
    "log_files",
    "static",
    APPLICATION_OUTPUT_DIRECTORY,
}


def get_integration_test_directory(test_directory, simtools_version):
    """Return the integration-test directory for a simtools release.

    Parameters
    ----------
    test_directory : str or pathlib.Path
        Root directory of the ``simtools-tests`` repository (or a directory containing it).
    simtools_version : str
        Version directory to use, for example ``v0.32.0``.

    Returns
    -------
    pathlib.Path
        Path to the release-specific ``integration_tests`` directory.
    """
    test_directory = Path(test_directory)
    repo_root = (
        test_directory / "simtools-tests"
        if (test_directory / "simtools-tests").is_dir()
        else test_directory
    )
    return repo_root / simtools_version / "integration_tests"


def get_resource_generation_directory(test_directory, simtools_version):
    """Return the configuration directory for resource generation.

    Parameters
    ----------
    test_directory : str or pathlib.Path
        Root directory of the ``simtools-tests`` repository.
    simtools_version : str
        Version directory to use, for example ``v0.32.0``.

    Returns
    -------
    pathlib.Path
        Existing release-specific ``config_files`` directory.

    Raises
    ------
    FileNotFoundError
        If the configuration directory does not exist.
    """
    config_dir = get_integration_test_directory(test_directory, simtools_version) / "config_files"
    if not config_dir.is_dir():
        raise FileNotFoundError(f"Resource-generation directory does not exist: {config_dir}")
    return config_dir


def initialize_test_resources(test_directory, simtools_version, template_version):
    """Create a release-specific resource directory from an existing version.

    Only workflow inputs are copied. Generated, downloaded, and log files are
    deliberately left out so the new release gets a clean resource set.
    """
    target_dir = get_integration_test_directory(test_directory, simtools_version)
    template_dir = get_integration_test_directory(test_directory, template_version)
    if target_dir.exists():
        raise FileExistsError(f"Target integration-test directory already exists: {target_dir}")
    if not template_dir.is_dir():
        raise FileNotFoundError(
            f"Template integration-test directory does not exist: {template_dir}"
        )

    target_dir.mkdir(parents=True)
    shutil.copytree(template_dir / "config_files", target_dir / "config_files")
    shutil.copytree(template_dir / "static", target_dir / "static")
    runtime_file = template_dir / "run_time.yml"
    if runtime_file.is_file():
        shutil.copy2(runtime_file, target_dir / runtime_file.name)
    return target_dir


def run_configured_applications(
    args_dict,
    config_dir,
    log_dir,
    run_time,
    replacements,
    unique_tmp_directories=False,
    context=None,
):
    """Run all resource-generation workflows using one prepared runtime.

    Parameters
    ----------
    args_dict : dict
        Dictionary containing command line arguments.
    config_dir : str or pathlib.Path
        Directory containing the ``*.config.yml`` workflow files.
    log_dir : str or pathlib.Path
        Destination directory for one log file per workflow.
    run_time : list or None
        Prepared runtime command. If provided, reuse it instead of preparing
        the runtime environment from the workflow configuration.
    replacements : dict[str, str] or None
        Placeholders replaced recursively in each workflow configuration.
    unique_tmp_directories : bool
        Use a fresh temporary subtree for each workflow invocation.

    Raises
    ------
    ValueError
        If parallel workflows share a config name.
    RuntimeError
        If workflows run in parallel (``args_dict["n_workers"] > 1``) and one or more fail.
        All workflows are run before the error is raised.
    """
    config_dir = Path(config_dir)
    log_dir = Path(log_dir)
    workflow_configs = _get_selected_config_files(config_dir, args_dict.get("config_file"))

    n_workers_requested = args_dict.get("n_workers") or 1

    remote = not get_backend(args_dict.get("backend", "local")).runs_on_submit_host

    def workflow_input(workflow_config):
        return _workflow_input(
            args_dict,
            workflow_config,
            log_dir,
            run_time,
            replacements,
            unique_tmp_directories,
            unique_provenance=remote or n_workers_requested > 1,
        )

    if remote:
        _check_unique_workflow_names(workflow_configs)
        options = execution.options_from_args(args_dict, work_dir=log_dir / "jobs")
        jobs = [
            JobSpec(
                job_id=config.name.removesuffix(".config.yml"),
                index=index,
                function=_execute_workflow,
                item=workflow_input(config),
                context_spec=context.to_spec() if context is not None else None,
            )
            for index, config in enumerate(workflow_configs)
        ]
        execution.execute_jobs(jobs, options)
        return

    def run_workflow(workflow_config):
        _execute_workflow(workflow_input(workflow_config), context=context)

    n_workers = min(n_workers_requested, len(workflow_configs))
    if n_workers <= 1:
        for workflow_config in workflow_configs:
            run_workflow(workflow_config)
        return
    _check_unique_workflow_names(workflow_configs)
    _run_workflows_in_parallel(workflow_configs, run_workflow, n_workers)


def _check_unique_workflow_names(workflow_configs):
    """Raise an error if workflows share a name, as logs and provenance files would collide."""
    names = [config.name.removesuffix(".config.yml") for config in workflow_configs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            "Workflow config names must be unique to run workflows in parallel: "
            + ", ".join(duplicates)
        )


class _WorkflowProgress:
    """Thread-safe progress reporting for workflows running in parallel."""

    def __init__(self, total):
        self.total = total
        self.running = 0
        self.finished = 0
        self.failed = 0
        self._lock = threading.Lock()

    def _status(self):
        pending = self.total - self.running - self.finished
        return (
            f"running {self.running}, pending {pending}, "
            f"finished {self.finished}/{self.total} ({self.failed} failed)"
        )

    def started(self, name):
        """Log the start of a workflow."""
        with self._lock:
            self.running += 1
            logger.info("Started %s (%s)", name, self._status())

    def completed(self, name, duration, success):
        """Log the end of a workflow."""
        with self._lock:
            self.running -= 1
            self.finished += 1
            self.failed += 0 if success else 1
            logger.info(
                "%s %s after %.0f s (%s)",
                "Finished" if success else "FAILED",
                name,
                duration,
                self._status(),
            )


@contextmanager
def _workflow_log_prefix():
    """Prefix log records emitted from workflow threads with the workflow name."""
    factory = logging.getLogRecordFactory()

    def record_factory(*args, **kwargs):
        record = factory(*args, **kwargs)
        name = getattr(_WORKFLOW_THREAD, "name", None)
        if name:
            record.msg = f"[{name.replace('%', '%%')}] {record.msg}"
        return record

    logging.setLogRecordFactory(record_factory)
    try:
        yield
    finally:
        logging.setLogRecordFactory(factory)


def _run_workflows_in_parallel(workflow_configs, run_workflow, n_workers):
    """Run all workflows in a thread pool and raise one error listing all failures."""
    progress = _WorkflowProgress(len(workflow_configs))
    logger.info("Running %d workflows with %d workers", len(workflow_configs), n_workers)

    def run_tracked(workflow_config):
        name = workflow_config.name.removesuffix(".config.yml")
        progress.started(name)
        start = time.monotonic()
        success = False
        _WORKFLOW_THREAD.name = name
        try:
            run_workflow(workflow_config)
            success = True
        finally:
            _WORKFLOW_THREAD.name = None
            progress.completed(name, time.monotonic() - start, success)

    with _workflow_log_prefix(), ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(run_tracked, config): config for config in workflow_configs}
    failures = [
        f"{workflow_config.name}: {future.exception()}"
        for future, workflow_config in futures.items()
        if future.exception() is not None
    ]
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(workflow_configs)} workflows failed:\n- "
            + "\n- ".join(failures)
        )


def _workflow_paths(workflow_config, replacements):
    """Expand workflow scratch paths before their shared directory prefixes."""
    root = Path(replacements["__INTEGRATION_TESTS_DIRECTORY__"])
    scratch = root / SCRATCH_DIRECTORY / f"{workflow_config.stem}-{uuid.uuid4().hex}"
    paths = {}
    for prefix in (
        "__INTEGRATION_TESTS_DIRECTORY__",
        "__TEST_DIRECTORY__/simtools-tests/__SIMTOOLS_VERSION__/integration_tests",
    ):
        paths[f"{prefix}/{SCRATCH_DIRECTORY}/"] = f"{scratch}/"
        paths[f"{prefix}/{APPLICATION_OUTPUT_DIRECTORY}"] = str(
            scratch / APPLICATION_OUTPUT_DIRECTORY
        )
    return paths | {key: value for key, value in replacements.items() if key not in paths}


def _workflow_input(
    args_dict,
    workflow_config,
    log_dir,
    run_time,
    replacements,
    unique_tmp_directories,
    unique_provenance,
):
    """Prepare serializable arguments for one local or scheduled workflow."""
    workflow_replacements = replacements
    if unique_tmp_directories:
        workflow_replacements = _workflow_paths(workflow_config, replacements)
    tmp_args_dict = {
        "config_file": str(workflow_config),
        "log_file": str(log_dir / f"{workflow_config.name.removesuffix('.config.yml')}.log"),
        "steps": None,
        "ignore_runtime_environment": args_dict.get("ignore_runtime_environment", False),
        "overwrite_collection_files": args_dict.get("overwrite_collection_files", False),
    }
    if unique_provenance:
        tmp_args_dict["provenance_path"] = str(
            log_dir / "provenance" / f"{workflow_config.name.removesuffix('.config.yml')}.yml"
        )
    for key in (
        "simulation_models_path",
        "simulation_models_git_path",
        "simulation_models_git_revision",
    ):
        if args_dict.get(key) is not None:
            tmp_args_dict[key] = args_dict[key]
    if "runtime_environment" in args_dict:
        tmp_args_dict["runtime_environment"] = args_dict["runtime_environment"]
    return tmp_args_dict, run_time, workflow_replacements


def _execute_workflow(item, context=None):
    """Run all steps and collect outputs within a single worker."""
    args, run_time, replacements = item
    logger.info("Executing applications configured in %s", args["config_file"])
    simtools_runner.run_applications(
        args, run_time=run_time, replacements=replacements, context=context
    )


def _get_selected_config_files(config_dir, config_file=None):
    """Return the workflow config files to execute."""
    config_dir = Path(config_dir)
    available_configs = sorted(config_dir.rglob("*.config.yml"))

    if config_file is None:
        return available_configs

    resolved_map = {path.resolve(): path for path in available_configs}
    requested_path = Path(config_file)
    for candidate in (requested_path, config_dir / requested_path):
        resolved_candidate = candidate.resolve()
        if resolved_candidate in resolved_map:
            return [resolved_map[resolved_candidate]]

    raise FileNotFoundError(
        f"Selected workflow config does not exist in {config_dir}: {requested_path}"
    )


def _construct_download_url(base_url_info, base_key, path):
    """Construct the full download URL from base URL info, base key, and path.

    Parameters
    ----------
    base_url_info : dict
        Dictionary containing 'url' and 'version' keys for the base URL.
    base_key : str
        The key identifying the base URL configuration.
    path : str
        The path component which may contain version placeholders.

    Returns
    -------
    str
        The fully constructed download URL.
    """
    version = base_url_info["version"]
    placeholder = f"__{base_key.upper()}_VERSION__"
    if placeholder in path:
        path = path.replace(placeholder, version)
    if version and not path.startswith(version + "/"):
        path_with_version = version + "/" + path.lstrip("/")
    else:
        path_with_version = path
    return base_url_info["url"].rstrip("/") + "/" + path_with_version.lstrip("/")


def _validate_download_entry(entry, index):
    """Validate a download entry from YAML configuration."""
    if not isinstance(entry, dict):
        raise ValueError(f"Download entry {index} must be a dictionary.")

    required_keys = ("base_url_key", "path", "description", "target_path")
    missing_keys = [key for key in required_keys if not entry.get(key)]
    if missing_keys:
        raise ValueError(f"Download entry {index} missing required keys: {', '.join(missing_keys)}")

    target_path = Path(entry["target_path"])
    if target_path.is_absolute() or ".." in target_path.parts:
        raise ValueError(
            f"Download entry {index} has invalid target_path: {target_path.as_posix()}"
        )


def download_files(config_file, target_dir):
    """Download external files listed in a resource-generation configuration.

    Parameters
    ----------
    config_file : str or pathlib.Path
        YAML file containing ``base_urls`` and ``files`` entries.
    target_dir : str or pathlib.Path
        Base directory for each entry's relative ``target_path``.

    Raises
    ------
    FileNotFoundError
        If the configuration or a remote file does not exist.
    ValueError
        If the configuration structure is invalid or a version placeholder is unresolved.

    Returns
    -------
    list[pathlib.Path]
        Downloaded file paths.
    """
    if not Path(config_file).is_file():
        raise FileNotFoundError(f"Download configuration file does not exist: {config_file}")

    download_config = ascii_handler.collect_data_from_file(config_file)
    if not isinstance(download_config, dict):
        raise ValueError("Download configuration must be a YAML mapping.")

    file_entries = download_config.get("files", [])
    if not isinstance(file_entries, list):
        raise ValueError("Download configuration key 'files' must be a list.")

    base_urls = download_config.get("base_urls", {})
    if not isinstance(base_urls, dict):
        raise ValueError("Download configuration key 'base_urls' must be a dictionary.")

    processed_base_urls = {}
    for base_key, base_info in base_urls.items():
        if isinstance(base_info, dict):
            url = base_info.get("url", "")
            version = base_info.get("version", "")
            processed_base_urls[base_key] = {"url": url, "version": version}

    downloaded_files = []
    for index, entry in enumerate(file_entries):
        _validate_download_entry(entry, index)

        base_key = entry["base_url_key"]
        if base_key not in processed_base_urls:
            raise ValueError(f"Base URL key '{base_key}' not found in base_urls configuration")

        base_url_info = processed_base_urls[base_key]
        url = _construct_download_url(base_url_info, base_key, entry["path"])

        destination = Path(target_dir) / entry["target_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s from %s to %s", entry["description"], url, destination)
        try:
            urllib.request.urlretrieve(url, destination)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise FileNotFoundError(
                f"Failed to download '{entry['description']}' from {url}"
            ) from exc
        downloaded_files.append(destination)
    return downloaded_files


def _remove_empty_download_directories(downloaded_files, target_dir):
    """Remove empty nonstandard top-level directories created for downloads."""
    target_dir = Path(target_dir).resolve()
    candidate_directories = set()
    for downloaded_file in downloaded_files or []:
        try:
            relative_path = Path(downloaded_file).resolve().relative_to(target_dir)
        except ValueError:
            continue
        if len(relative_path.parts) > 1:
            candidate_directories.add(target_dir / relative_path.parts[0])

    for directory in sorted(candidate_directories):
        if directory.name in _PRESERVED_INTEGRATION_TEST_DIRECTORIES:
            continue
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
            logger.info("Removed empty download directory %s", directory)


def _calculate_sha256(file_path):
    """Return the SHA-256 checksum of a file."""
    checksum = hashlib.sha256()
    with Path(file_path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _validate_static_manifest_entry(entry, index, static_dir, declared_files):
    """Validate one static-file manifest entry and return discovered errors."""
    if not isinstance(entry, dict) or not entry.get("file_name") or not entry.get("sha256"):
        return [f"Manifest entry {index} requires file_name and sha256 values."]

    relative_path = Path(entry["file_name"])
    file_name = relative_path.as_posix()
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return [f"Invalid manifest path: {file_name}"]
    if file_name in declared_files:
        return [f"Duplicate manifest entry: {file_name}"]

    declared_files.add(file_name)
    static_file = static_dir / relative_path
    if not static_file.is_file():
        return [f"Missing static file: {file_name}"]
    if _calculate_sha256(static_file) != str(entry["sha256"]):
        return [f"Checksum mismatch: {file_name}"]
    return []


def validate_static_files(manifest_file):
    """Validate static integration-test files against their manifest.

    Parameters
    ----------
    manifest_file : str or pathlib.Path
        YAML manifest containing relative ``file_name`` and ``sha256`` values.

    Raises
    ------
    FileNotFoundError
        If the manifest does not exist.
    ValueError
        If entries are invalid, files are missing or unlisted, or checksums differ.
    """
    manifest_file = Path(manifest_file)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Static-file manifest does not exist: {manifest_file}")

    manifest = ascii_handler.collect_data_from_file(manifest_file)
    entries = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Static-file manifest key 'files' must be a list.")

    static_dir = manifest_file.parent
    declared_files = set()
    errors = []
    for index, entry in enumerate(entries):
        errors.extend(_validate_static_manifest_entry(entry, index, static_dir, declared_files))

    actual_files = {
        path.relative_to(static_dir).as_posix()
        for path in static_dir.rglob("*")
        if path.is_file() and path != manifest_file
    }
    errors.extend(
        f"File not listed in manifest: {name}" for name in sorted(actual_files - declared_files)
    )

    if errors:
        raise ValueError("Static-file validation failed:\n- " + "\n- ".join(errors))
    logger.info("Validated %d static files using %s", len(declared_files), manifest_file)


def generate_test_resources(args_dict, run_time=None, context=None):
    """Download inputs and run resource-generation workflows for a release.

    Parameters
    ----------
    args_dict : dict
        Dictionary containing command line arguments.
        Optional key ``overwrite_collection_files`` (bool) allows collection
        output files to be overwritten when different source files have the
        same basename. Defaults to False.
    run_time : list or None
        Prepared runtime command. If provided, reuse it instead of preparing
        the runtime environment from the workflow configuration.
    """
    test_directory = Path(args_dict["test_directory"])
    simtools_version = args_dict["simtools_version"]
    integration_test_dir = get_integration_test_directory(test_directory, simtools_version)

    template_version = args_dict.get("template_version")
    if template_version and not integration_test_dir.exists():
        initialize_test_resources(test_directory, simtools_version, template_version)
    if args_dict.get("test_static_files"):
        validate_static_files(integration_test_dir / "static" / STATIC_MANIFEST)
        return

    config_dir = get_resource_generation_directory(test_directory, simtools_version)
    replacements = {
        "__TEST_DIRECTORY__": str(test_directory),
        "__SIMTOOLS_VERSION__": simtools_version,
        "__INTEGRATION_TESTS_DIRECTORY__": str(integration_test_dir),
    }
    downloaded_files = []
    if not args_dict.get("config_file"):
        downloaded_files = download_files(config_dir / "download_files.yml", integration_test_dir)
    if args_dict.get("download_only"):
        return

    try:
        run_configured_applications(
            args_dict=args_dict,
            config_dir=config_dir,
            log_dir=integration_test_dir / "log_files",
            run_time=run_time,
            replacements=replacements,
            unique_tmp_directories=True,
            context=context,
        )
    finally:
        _remove_empty_download_directories(downloaded_files, integration_test_dir)
