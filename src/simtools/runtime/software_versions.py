"""Versions of the simulation software and the build options of its installation."""

import logging
import re
import subprocess
from pathlib import Path

import yaml

from simtools.io import ascii_handler
from simtools.runtime import context as run_context
from simtools.runtime import software_catalog
from simtools.utils import general as gen
from simtools.version import __version__

_logger = logging.getLogger(__name__)


SIMTEL_METADATA_BUILD_OPTION_KEYS = {
    "avx_flag",
    "build_date",
    "corsika_config_tag",
    "corsika_opt_patch_tag",
    "corsika_build_id",
    "corsika_source_tag",
    "extra_defines",
    "hessio_tag",
    "iact_atmo_version",
    "simtel_tag",
    "stdtools_tag",
}


LEGACY_BUILD_OPTION_KEYS = {
    "corsika_config_version": "corsika_config_tag",
    "corsika_opt_patch_version": "corsika_opt_patch_tag",
    "corsika_version": "corsika_build_id",
    "hessio_version": "hessio_tag",
    "simtel_version": "simtel_tag",
    "stdtools_version": "stdtools_tag",
}


def get_version_string(run_time=None, include_software_versions=True, context=None):
    """
    Print the versions of the dependencies.

    Parameters
    ----------
    run_time : list, optional
        Runtime environment command (e.g., Docker).
    include_software_versions : bool, optional
        If True, query sim_telarray/CORSIKA executables and include their runtime versions.
        If False, skip executable checks and report these values as ``None``.

    Returns
    -------
    str
        String containing the versions of the dependencies.

    """
    context = context or run_context.RunContext.from_environment()
    simtel_version = None
    corsika_version = None
    simtel_exe = None
    corsika_exe = None

    def _safe_get_executable(path_getter):
        """Return executable path string, or None if environment is not configured."""
        try:
            return path_getter()
        except FileNotFoundError, TypeError:
            return None

    if include_software_versions:
        simtel_version = get_sim_telarray_version(run_time, context)
        corsika_version = get_corsika_version(run_time, context)
        simtel_exe = _safe_get_executable(lambda: context.software.sim_telarray_exe)
        corsika_exe = _safe_get_executable(lambda: context.software.corsika_exe)

    build_options = None
    if include_software_versions:
        build_options = get_build_options(run_time, context)

    return (
        f"simtools version: {__version__}\n"
        f"Model source: {get_model_source_info(context)}\n"
        f"sim_telarray version: {simtel_version}\n"
        f"sim_telarray exe: {simtel_exe if simtel_exe else 'None'}\n"
        f"CORSIKA version: {corsika_version}\n"
        f"CORSIKA exe: {corsika_exe if corsika_exe else 'None'}\n"
        f"Build options: {build_options}\n"
        f"Runtime environment: {run_time if run_time else 'None'}\n"
    )


def get_software_version(software, context=None):
    """
    Return the version of the specified software package.

    Parameters
    ----------
    software : str
        Name of the software package.

    Returns
    -------
    str
        Version of the specified software package.
    """
    if software.lower() == "simtools":
        return __version__

    try:
        version_call = f"get_{software.lower()}_version"
        return globals()[version_call](context=context)
    except KeyError as exc:
        raise ValueError(f"Unknown software: {software}") from exc


def get_model_source_info(context=None):
    """Return the configured model-source selection for provenance output."""
    context = context or run_context.RunContext.from_environment()
    model_reader = context.model_reader
    source_config = getattr(model_reader, "source_config", None)
    if isinstance(source_config, dict):
        return dict(source_config)
    return None


def get_sim_telarray_version(run_time=None, context=None):
    """
    Get the version of the sim_telarray package using 'sim_telarray --version'.

    Version strings for sim_telarray are of the form "2024.271.0" (year.day_of_year.patch).

    Parameters
    ----------
    run_time : list, optional
        Runtime environment command (e.g., Docker).

    Returns
    -------
    str
        Version of the sim_telarray package.
    """
    context = context or run_context.RunContext.from_environment()
    if context.software.sim_telarray_exe is None:
        _logger.warning("sim_telarray environment not configured.")
        return None
    if run_time is None:
        command = [str(context.software.sim_telarray_exe), "--version"]
    else:
        command = [*run_time, str(context.software.sim_telarray_exe), "--version"]

    _logger.debug(f"Running command: {command}")
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    # expect stdout with e.g. a line 'Release: 2024.271.0 from 2024-09-27'
    match = re.search(r"^Release:\s+(.+)", result.stdout, re.MULTILINE)
    if match:
        return match.group(1).split()[0]

    _logger.debug(f"Command output stdout: {result.stdout} stderr: {result.stderr}")

    raise ValueError(f"sim_telarray release not found in {result.stdout}")


def get_corsika_version(run_time=None, context=None):
    """
    Get the version of the CORSIKA package.

    Version strings for CORSIKA are of the form "7.7550" (major.minor with 4-digit minor).

    Parameters
    ----------
    run_time : list, optional
        Runtime environment command (e.g., Docker).

    Returns
    -------
    str
        Version of the CORSIKA package.
    """
    context = context or run_context.RunContext.from_environment()
    if context.software.corsika_exe is None:
        _logger.warning("CORSIKA environment not configured.")
        return None

    if run_time is None:
        command = [str(context.software.corsika_exe)]
    else:
        command = [*run_time, str(context.software.corsika_exe)]

    process = subprocess.Popen(  # pylint: disable=consider-using-with
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE,
        text=True,
    )

    version = None
    for line in process.stdout:
        # Extract the version from the line "NUMBER OF VERSION :  7.7550"
        if "NUMBER OF VERSION" in line:
            version = line.split(":")[1].strip()
            break
        # Check for a specific prompt or indication that the program is waiting for input
        if "DATA CARDS FOR RUN STEERING ARE EXPECTED FROM STANDARD INPUT" in line:
            break

    process.terminate()
    # Check it's a valid version string
    if version and re.match(r"\d+\.\d+", version):
        return version
    try:
        build_opts = get_build_options(run_time, context)
    except FileNotFoundError, TypeError, ValueError:
        _logger.warning("Could not get CORSIKA version.")
        return None
    _logger.debug("Getting the CORSIKA version from the build options.")
    return build_opts.get("corsika_build_id")


def get_build_options(run_time=None, context=None):
    """
    Return CORSIKA / sim_telarray config and build options.

    For CORSIKA / sim_telarray build for simtools version >0.25.0:
    expects build_opts.yml file in each CORSIKA and sim_telarray
    directories.

    For CORSIKA / sim_telarray build for simtools version <=0.25.0:
    expects a build_opts.yml file in the sim_telarray directory.

    Parameters
    ----------
    run_time : list, optional
        Runtime environment command (e.g., Docker).

    Returns
    -------
    dict
        CORSIKA / sim_telarray build options.
    """
    context = context or run_context.RunContext.from_environment()
    build_opts = {}
    for package in ["corsika", "sim_telarray"]:
        path = _get_package_path(package, context)
        if not path:
            continue
        try:
            build_opts.update(_get_build_options_from_file(path / "build_opts.yml", run_time))
        except FileNotFoundError, TypeError, ValueError:
            # legacy fallback only for the response software (sim_telarray)
            if package in software_catalog.response_software():
                try:
                    legacy_path = path.parent / "build_opts.yml"
                    build_opts.update(_get_build_options_from_file(legacy_path, run_time))
                except FileNotFoundError, TypeError, ValueError:
                    _logger.debug(f"No build options found for {package}.")
    if not build_opts:
        raise FileNotFoundError("No build option file found.")

    return normalize_build_options(build_opts)


def normalize_build_options(build_options):
    """Return canonical build-option names while accepting old image metadata."""
    normalized = {
        key: value for key, value in build_options.items() if key not in LEGACY_BUILD_OPTION_KEYS
    }
    for legacy_key, canonical_key in LEGACY_BUILD_OPTION_KEYS.items():
        if canonical_key not in normalized and legacy_key in build_options:
            normalized[canonical_key] = build_options[legacy_key]
    return normalized


def _get_package_path(package, context=None):
    """Get the package path from settings or environment variables."""
    context = context or run_context.RunContext.from_environment()
    path = getattr(context.software, f"{package}_path")
    if path is None:
        path = gen.load_environment_variables().get(f"{package}_path")
    return Path(path) if path else None


def _get_build_options_from_file(build_opts_path, run_time=None):
    """Read build options from file."""
    if run_time is None:
        try:
            return ascii_handler.collect_data_from_file(build_opts_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError("No build option file found.") from exc

    command = [*run_time, "cat", str(build_opts_path)]
    _logger.debug(f"Reading build option with command: {command}")

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise FileNotFoundError(f"No build option file found in container: {result.stderr}")

    try:
        return yaml.safe_load(result.stdout)
    except yaml.YAMLError as exc:
        raise ValueError(f"Error parsing build_opts.yml from container: {exc}") from exc
