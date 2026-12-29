"""Runtime control shared by simtools applications."""

import logging
import os
import re
from pathlib import Path

from astropy.utils import iers

from simtools import version
from simtools.application.model_reader import create_model_reader_from_configuration
from simtools.chain import chain_spec
from simtools.corsika.build_options import with_installed_build_variants
from simtools.io.output_paths import OutputPaths
from simtools.model_repository import dependency_versions
from simtools.model_repository.compatibility import validate_release
from simtools.runtime import installed_software, provenance, software_catalog, software_versions
from simtools.runtime.context import RunContext
from simtools.visualization import visualize
from simtools.workflows.simtools_runner import prepare_runtime_environment

_DEFER_SIMULATION_VALIDATION = "_defer_simulation_dependency_validation"

SECRET_ENV_VAR_NAMES = []
SECRET_KEY_PATTERNS = [
    r"(?:password|passwd|pwd|secret|token|api[_-]?key|auth)",
]


def _configure_iers_from_env():
    """
    Configure Astropy IERS behavior based on environment variables.

    This disables network access for IERS tables when running in offline mode.

    Controlled via:
        SIMTOOLS_OFFLINE_IERS=1
    """
    if os.getenv("SIMTOOLS_OFFLINE_IERS") != "1":
        return

    if iers is None:
        return  # nothing to configure

    iers.conf.auto_download = False
    iers.conf.use_network = False
    iers.conf.iers_degraded_accuracy = "warn"


def setup_logging(logger_name=None, log_level="INFO", log_file=None, activity_id=None):
    """
    Set up logging configuration.

    Parameters
    ----------
    logger_name : str, optional
        Name for the logger. If None, uses the root logger. Default is None.
    log_level : str, optional
        Logging level as a string (e.g., "DEBUG", "INFO"). Default is "INFO".
    log_file : str or pathlib.Path, optional
        Path to a log file. If provided, a file handler is added and log messages
        are written to this file. If None, logging to file is disabled. Default is None.
    """
    if logger_name:
        logger = logging.getLogger(logger_name)
    else:
        logger = logging.getLogger()
    possible_levels = {
        "info": logging.INFO,
        "debug": logging.DEBUG,
        "warning": logging.WARNING,
        "error": logging.ERROR,
    }
    level = log_level.lower() if isinstance(log_level, str) else log_level
    if level not in possible_levels:
        raise ValueError(
            f"'{log_level}' is not a logging level, only possible ones are {list(possible_levels)}"
        )
    logger.setLevel(possible_levels[level])

    if logger.hasHandlers():
        for handler in logger.handlers[:]:
            handler.close()
        logger.handlers.clear()

    redact_filter = RedactFilter()

    console_format = logging.Formatter("%(levelname)s: %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_format)
    console_handler.addFilter(redact_filter)
    logger.addHandler(console_handler)

    # 3. File Handler
    if log_file:
        log_file_path = Path(log_file)
        if log_file_path.parent:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_format = logging.Formatter(f"{activity_id} - %(name)s - %(levelname)s - %(message)s")
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setFormatter(file_format)
        file_handler.addFilter(redact_filter)
        logger.addHandler(file_handler)
        logger.info(f"Log messages will be written to: {log_file_path}")

    return logger


def get_log_file(args_dict, activity_id=None):
    """
    Get log file path.

    Generate log file path if needed from application name and application ID.

    Returns
    -------
    Path, str or None
        Log file path, or None if no logging to file is configured.
    """
    if args_dict.get("disable_log_file"):
        return None
    if args_dict.get("log_file") is not None:
        return args_dict["log_file"]
    log_file_path = args_dict.get("log_file_path") or args_dict.get("output_path")
    if args_dict.get("application_label") is None or log_file_path is None:
        return None

    log_file = f"{args_dict['application_label']}_{activity_id}.log"
    Path(log_file_path).mkdir(parents=True, exist_ok=True)
    return Path(log_file_path) / log_file


class RedactFilter(logging.Filter):
    """
    Filter to redact sensitive information from log messages.

    This filter dynamically retrieves secret values from environment variables
    and uses pattern matching to identify and redact sensitive key-value pairs.
    """

    def filter(self, record):
        """Filter log record to redact sensitive information."""
        msg = record.getMessage()

        for env_var_name in SECRET_ENV_VAR_NAMES:
            secret_value = os.getenv(env_var_name)
            if secret_value:
                # Environment-variable-based redaction is intentionally case-sensitive
                # and only guarantees removal of the exact secret value.
                msg = msg.replace(secret_value, "***REDACTED***")

        for pattern in SECRET_KEY_PATTERNS:
            # Handles: 'key': 'value', "key": "value", 'key': "value", etc.
            msg = re.sub(
                rf"(['\"][^'\"]{{0,1000}}{pattern}[^'\"]{{0,1000}}['\"])\s*:\s*"
                rf"(['\"][^'\"]{{0,1000}}['\"])",
                lambda m: f"{m.group(1)}: '***REDACTED***'",
                msg,
                flags=re.IGNORECASE,
            )
            # Match environment variable style: KEY=value (with word boundaries)
            msg = re.sub(
                rf"\b([A-Z_]*{pattern}[A-Z_]*)=([^\s,}}]+)",
                lambda m: f"{m.group(1)}=***REDACTED***",
                msg,
                flags=re.IGNORECASE,
            )

        record.msg = msg
        record.args = ()
        return True


def initialize_runtime(
    args_dict,
    needs=(),
):
    """Initialize common runtime services for parsed application configuration.

    Parameters
    ----------
    args_dict : dict
        Parsed application configuration.
    needs : tuple of str, optional
        Runtime services required by the application.

    Returns
    -------
    RunContext
        Configuration and services for the application run.

    """
    _configure_iers_from_env()

    context = RunContext.from_arguments(
        args_dict, paths=OutputPaths(args_dict.get("output_path"), args_dict.get("model_path"))
    )
    if "corsika" in needs:
        context = context.replace(software=with_installed_build_variants(context.software))
    validate_simulation_dependencies = bool(software_catalog.response_software() & set(needs))
    if validate_simulation_dependencies and not args_dict.get(_DEFER_SIMULATION_VALIDATION, False):
        software = chain_spec.parse_chain(
            args_dict.get("simulation_software", ["sim_telarray"])
        ).software
        installed_software.validate_simulation_dependencies(software, context=context)

    logger = setup_logging(
        log_level=args_dict["log_level"],
        log_file=get_log_file(args_dict, context.activity.activity_id),
        activity_id=context.activity.activity_id,
    )
    logger.info(
        f"simtools application {args_dict.get('application_label')}"
        f" started with activity ID {context.activity.activity_id}"
    )

    if validate_simulation_dependencies and not args_dict.get(_DEFER_SIMULATION_VALIDATION, False):
        _validate_model_compatibility(args_dict)

    model_reader = None
    if "model" in needs:
        model_reader = create_model_reader_from_configuration(args_dict)
        context = context.replace(model_reader=model_reader)
        _resolve_model_version_to_latest_patch(args_dict, logger, model_reader)
    _version_info(args_dict, context.paths, logger, context)

    run_time = _prepare_runtime_environment_from_cli(args_dict)

    visualize.configure_figure_output(context.args)
    return context.replace(logger=logger, run_time=run_time)


def _prepare_runtime_environment_from_cli(args_dict):
    """Prepare runtime environment from CLI arguments when requested."""
    runtime_environment_file = args_dict.get("runtime_environment_file")
    if runtime_environment_file is None or args_dict.get("ignore_runtime_environment"):
        return None

    runtime_environment, run_time = prepare_runtime_environment(runtime_environment_file)
    args_dict["runtime_environment"] = runtime_environment
    args_dict["run_time"] = run_time
    return run_time


def _resolve_model_version_to_latest_patch(args_dict, logger, model_reader):
    """
    Update model_version in args_dict to latest patch version if needed.

    Patch-version resolution uses the selected simulation-model reader.

    Parameters
    ----------
    args_dict : dict
        Parsed command line arguments and configuration.
    logger : logging.Logger
        Logger instance for logging information.
    """
    mv = args_dict.get("model_version")
    if not mv:
        return

    versions = mv if isinstance(mv, list) else [mv]
    kinds = [version.version_kind(v) for v in versions]
    if all(k == version.MAJOR_MINOR_PATCH for k in kinds):
        return

    try:
        model_versions = model_reader.get_model_versions()
    except (ValueError, KeyError, OSError) as exc:
        logger.warning(f"Could not resolve model versions, using version(s) as-is. Error: {exc}")
        return

    def resolve(v, k):
        if k == version.MAJOR_MINOR_PATCH:
            return v
        try:
            latest = version.resolve_version_to_latest_patch(v, model_versions)
            logger.info(f"Resolved {v} to {latest}")
            return latest
        except (ValueError, KeyError) as exc:
            logger.warning(f"Could not resolve {v}, using as-is. Error: {exc}")
            return v

    resolved = [resolve(v, k) for v, k in zip(versions, kinds)]
    args_dict["model_version"] = resolved if isinstance(mv, list) else resolved[0]


def _version_info(args_dict, paths, logger, context):
    """Print and optionally write version information."""
    try:
        build_options = software_versions.get_build_options(args_dict.get("run_time"), context)
    except FileNotFoundError:
        logger.debug("No build options found.")
        build_options = {}

    logger.info(
        f"simtools: {version.__version__} "
        f"CORSIKA: {build_options.get('corsika_build_id')} "
        f"sim_telarray: {build_options.get('simtel_tag')}"
    )
    logger.debug(f"Build options:\n {build_options}")

    if args_dict.get("export_build_info"):
        output_path = (
            paths.get_output_file(args_dict["export_build_info"])
            if paths
            else args_dict["export_build_info"]
        )
        provenance.export_build_info(output_path, args_dict.get("run_time"), context)


def _validate_model_compatibility(args):
    """Validate direct simulations before reading configuration parameters."""
    filesystem_path = args.get("simulation_models_path")
    path = filesystem_path or args.get("simulation_models_git_path")
    if path:
        catalog = dependency_versions.load_dependency_catalog()
        revision = None if filesystem_path else args.get("simulation_models_git_revision")
        if not filesystem_path and revision is None:
            revision = dependency_versions.model_repository_revision(catalog)
        args["_dependency_compatibility"] = validate_release(
            path,
            catalog,
            revision=revision,
            development=version.is_development_build or bool(args.get("test")),
        )
