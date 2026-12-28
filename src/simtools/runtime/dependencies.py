"""
Simtools dependencies version management.

This modules provides two main functionalities:

- retrieve the versions of simtools dependencies (e.g., model repositories, sim_telarray, CORSIKA)
- provide space for future implementations of version management

"""

import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import time
import tomllib
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import yaml
from packaging.requirements import InvalidRequirement, Requirement

from simtools.io import ascii_handler
from simtools.runtime import context as run_context
from simtools.runtime import software_catalog
from simtools.utils import general as gen
from simtools.utils.geometry import source_zenith_angle
from simtools.version import __version__

_logger = logging.getLogger(__name__)

DEPENDENCY_MANIFEST_PATH = Path("/opt/simtools/provenance/dependency-manifest.json")
DEPENDENCY_MANIFEST_SCHEMA_VERSION = "0.1.0"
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
DEPENDENCY_METADATA_KEYS = (
    "simtools_dependency_manifest_sha256",
    "simtools_git_revision",
    "simtools_python_version",
)
LEGACY_BUILD_OPTION_KEYS = {
    "corsika_config_version": "corsika_config_tag",
    "corsika_opt_patch_version": "corsika_opt_patch_tag",
    "corsika_version": "corsika_build_id",
    "hessio_version": "hessio_tag",
    "simtel_version": "simtel_tag",
    "stdtools_version": "stdtools_tag",
}
_CORSIKA_TABLE_MANIFEST_SCHEMA_MAJOR = 1
_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1\n"
_TABLE_COPY_ATTEMPTS = 3
_TABLE_COPY_CHUNK_SIZE = 1024 * 1024


def validate_simulation_dependencies(software, context=None):
    """Validate external software and data required by a simulation.

    Parameters
    ----------
    software : iterable of str
        Software needed by the stages of the simulation chain (names of the software catalog,
        ``resources/simulation_software.yml``; its ``dependency`` selects the check).

    Raises
    ------
    ValueError
        If the software is unknown, the CORSIKA interaction-table manifest is
        invalid, or a required dependency is unavailable.
    """
    context = context or run_context.RunContext.from_environment()
    required = frozenset({software} if isinstance(software, str) else software)
    unknown = required - set(software_catalog.software_names())
    if unknown:
        raise ValueError(f"Unknown simulation software: {', '.join(sorted(unknown))}")

    errors = []
    for name in sorted(required):
        entry = software_catalog.software(name)
        _DEPENDENCY_CHECKS[entry["dependency"]](errors, name, entry, context)
    if errors:
        raise ValueError("Simulation dependencies are unavailable:\n- " + "\n- ".join(errors))


def _python_package(package):
    """Return the location of a Python package; raise ValueError if it is not installed."""
    specification = importlib.util.find_spec(package)
    if specification is None:
        raise ValueError(f"the {package} package is not installed")
    return specification.origin or next(iter(specification.submodule_search_locations))


def _check_python_package(errors, name, entry, _context):
    """Check a software installed as a Python package (catalog ``package``)."""
    _collect_dependency_error(errors, name, lambda: _python_package(entry["package"]))


def _check_sim_telarray(errors, name, _entry, context):
    """Check the sim_telarray executable."""
    _collect_dependency_error(errors, name, lambda: context.software.sim_telarray_exe)


def _check_corsika(errors, _name, _entry, context):
    """Check the CORSIKA executable of the atmosphere geometry and the interaction tables."""
    geometry = "curved" if _uses_curved_atmosphere(context) else "flat"
    _collect_dependency_error(
        errors, f"CORSIKA ({geometry})", lambda: _corsika_executable(geometry, context)
    )
    try:
        table_path = context.software.corsika_interaction_table_path
        errors.extend(_validate_corsika_interaction_tables(table_path, context))
    except (FileNotFoundError, PermissionError, TypeError, ValueError) as exc:
        errors.append(f"CORSIKA interaction tables: {exc}")


#: Installation checks by the ``dependency`` of a software catalog entry.
_DEPENDENCY_CHECKS = {
    "python_package": _check_python_package,
    "sim_telarray": _check_sim_telarray,
    "corsika": _check_corsika,
}


def _collect_dependency_error(errors, name, getter):
    """Append a dependency access error to a shared validation result."""
    try:
        if getter() is None:
            raise FileNotFoundError("not configured")
    except (FileNotFoundError, PermissionError, TypeError, ValueError) as exc:
        errors.append(f"{name}: {exc}")


def _uses_curved_atmosphere(context=None):
    """Return whether the primary zenith (pointing and source offset) selects curved CORSIKA."""
    try:
        context = context or run_context.RunContext.from_environment()
        args = context.args
        return source_zenith_angle(args, default_zenith=None) >= args[
            "curved_atmosphere_min_zenith_angle"
        ].to_value("deg")
    except AttributeError, KeyError, TypeError:
        return False


def _corsika_executable(geometry, context=None):
    """Return the configured CORSIKA executable for an atmosphere geometry."""
    context = context or run_context.RunContext.from_environment()
    variants = getattr(context.software, "corsika_build_variants", None)
    if variants is not None:
        requested = (
            context.software.he_interaction.lower(),
            context.software.le_interaction.lower(),
            geometry.lower(),
        )
        for variant in variants:
            available = (
                variant.he_hadronic_model,
                variant.le_hadronic_model,
                variant.atmosphere_geometry,
            )
            if available == requested:
                return context.software.corsika_path / variant.executable
        available_text = ", ".join(
            sorted(
                f"{variant.he_hadronic_model}/{variant.le_hadronic_model}/"
                f"{variant.atmosphere_geometry}"
                for variant in variants
            )
        )
        raise ValueError(
            "Unsupported CORSIKA build variant "
            f"{requested[0]}/{requested[1]}/{requested[2]}. Available variants: {available_text}"
        )
    if geometry == "curved":
        return getattr(context.software, "corsika_exe_curved", None)
    return context.software.corsika_exe


def _validate_corsika_interaction_tables(table_path, context=None):
    """Return errors for the selected CORSIKA interaction-table files."""
    manifest_path = Path(table_path) / "manifest.yaml"
    try:
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read manifest {manifest_path}: {exc}") from exc

    _validate_table_manifest_structure(manifest, manifest_path)
    context = context or run_context.RunContext.from_environment()
    he_model, le_model = context.software.corsika_interaction_models
    entries = [
        *_manifest_entries(manifest, "common"),
        *_manifest_entries(manifest, "electromagnetic", "egs4"),
        *_manifest_entries(manifest, "low_energy", le_model),
        *_manifest_entries(manifest, "high_energy", he_model),
    ]
    return _validate_table_entries(entries, Path(table_path))


def stage_corsika_interaction_tables(table_path, destination, he_model, le_model):
    """Copy selected CORSIKA tables and verify each copy against its SHA-256 manifest.

    The destination is installed atomically only after every selected file matches the manifest's
    size and digest. Failed copies are retried up to three times. The staged manifest lists only
    the selected interaction models.

    Parameters
    ----------
    table_path : pathlib.Path or str
        Source interaction-table directory.
    destination : pathlib.Path or str
        New destination directory.
    he_model : str
        Selected high-energy interaction model.
    le_model : str
        Selected low-energy interaction model.

    Returns
    -------
    pathlib.Path
        Destination directory with verified tables and a reduced manifest.

    Raises
    ------
    ValueError
        If the manifest is invalid or copied data does not match its size or SHA-256 digest.
    OSError
        If files cannot be read or the destination cannot be written.
    """
    table_path = Path(table_path)
    destination = Path(destination)
    manifest_path = table_path / "manifest.yaml"
    try:
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read manifest {manifest_path}: {exc}") from exc

    _validate_table_manifest_structure(manifest, manifest_path)
    selected_groups = {
        "common": _manifest_entries(manifest, "common"),
        "electromagnetic": {"egs4": _manifest_entries(manifest, "electromagnetic", "egs4")},
        "low_energy": {le_model: _manifest_entries(manifest, "low_energy", le_model)},
        "high_energy": {he_model: _manifest_entries(manifest, "high_energy", he_model)},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"CORSIKA table destination already exists: {destination}")
    partial_destination = destination.with_name(f".{destination.name}.partial")
    partial_destination.mkdir()
    committed = False
    try:
        for entries in _selected_table_entries(selected_groups):
            for entry in entries:
                file_name, size, digest = _copy_verified_table_file(
                    table_path, partial_destination, entry
                )
                _logger.info(
                    "Staged CORSIKA table %s (%d bytes, SHA-256 %s)", file_name, size, digest
                )

        staged_manifest = dict(manifest)
        staged_manifest["files"] = selected_groups
        (partial_destination / "manifest.yaml").write_text(
            yaml.safe_dump(staged_manifest, sort_keys=False), encoding="utf-8"
        )
        partial_destination.replace(destination)
        committed = True
    finally:
        if not committed:
            shutil.rmtree(partial_destination, ignore_errors=True)
    return destination


def _selected_table_entries(groups):
    """Flatten selected table manifest groups."""
    return (
        groups["common"],
        groups["electromagnetic"]["egs4"],
        *groups["low_energy"].values(),
        *groups["high_energy"].values(),
    )


def _copy_verified_table_file(source_dir, destination_dir, entry):
    """Copy one manifest file, retrying reads that fail its recorded integrity check."""
    file_name, expected_size, expected_sha256 = _table_copy_metadata(entry)
    source_file = source_dir / file_name
    destination_file = destination_dir / file_name
    last_error = None
    for attempt in range(1, _TABLE_COPY_ATTEMPTS + 1):
        try:
            size, digest = _copy_table_attempt(
                source_file, destination_file, attempt, expected_size, expected_sha256
            )
            return file_name, size, digest
        except (OSError, ValueError) as exc:
            last_error = exc
            if attempt < _TABLE_COPY_ATTEMPTS:
                time.sleep(attempt)
    raise ValueError(
        f"failed to stage {source_file} after {_TABLE_COPY_ATTEMPTS} attempts: {last_error}"
    ) from last_error


def _table_copy_metadata(entry, require_digest=True):
    """Validate and return the path, size, and digest for one manifest entry."""
    if not isinstance(entry, dict):
        raise ValueError("invalid manifest table entry")
    file_name = entry.get("path")
    expected_size = entry.get("size")
    expected_sha256 = entry.get("sha256")
    if not isinstance(file_name, str) or Path(file_name).name != file_name:
        raise ValueError(f"invalid manifest table path: {file_name!r}")
    if not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError(f"invalid manifest table size for {file_name}")
    if (expected_sha256 is not None or require_digest) and (
        not isinstance(expected_sha256, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256)
    ):
        raise ValueError(f"missing or invalid SHA-256 digest for {file_name}")
    return file_name, expected_size, expected_sha256


def _copy_table_attempt(source_file, destination_file, attempt, expected_size, expected_sha256):
    """Copy and verify a single table file once."""
    partial_file = destination_file.with_name(f".{destination_file.name}.{attempt}.partial")
    digest = hashlib.sha256()
    copied_size = 0
    try:
        with source_file.open("rb") as source, partial_file.open("wb") as target:
            while chunk := source.read(_TABLE_COPY_CHUNK_SIZE):
                target.write(chunk)
                digest.update(chunk)
                copied_size += len(chunk)
        actual_sha256 = digest.hexdigest()
        _verify_table_copy(source_file, copied_size, actual_sha256, expected_size, expected_sha256)
        partial_file.replace(destination_file)
        return copied_size, actual_sha256
    except OSError, ValueError:
        partial_file.unlink(missing_ok=True)
        raise


def _verify_table_copy(source_file, copied_size, actual_sha256, expected_size, expected_sha256):
    """Raise if a copied table file differs from its manifest entry."""
    differences = []
    if copied_size != expected_size:
        differences.append(f"size {copied_size} != {expected_size}")
    if actual_sha256.lower() != expected_sha256.lower():
        differences.append(f"SHA-256 {actual_sha256} != {expected_sha256.lower()}")
    if differences:
        raise ValueError(
            f"size or SHA-256 mismatch while staging {source_file}: " + "; ".join(differences)
        )


def _validate_table_manifest_structure(manifest, manifest_path):
    """Validate the manifest structure needed by simtools."""
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest root is not a mapping: {manifest_path}")
    schema_version = manifest.get("schema_version")
    try:
        schema_major = int(str(schema_version).split(".", maxsplit=1)[0])
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid schema_version in {manifest_path}: {schema_version!r}") from exc
    if schema_major != _CORSIKA_TABLE_MANIFEST_SCHEMA_MAJOR:
        raise ValueError(f"unsupported schema_version in {manifest_path}: {schema_version!r}")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"manifest.files is not a mapping: {manifest_path}")
    required_categories = {"common", "electromagnetic", "low_energy", "high_energy"}
    missing_categories = required_categories - files.keys()
    if missing_categories:
        missing = ", ".join(sorted(missing_categories))
        raise ValueError(f"manifest.files is missing category group(s): {missing}")


def _manifest_entries(manifest, category, model=None):
    """Return one manifest entry group after validating its container type."""
    value = manifest["files"].get(category)
    if model is not None:
        if not isinstance(value, dict) or model not in value:
            raise ValueError(f"manifest model group is missing: files.{category}.{model}")
        value = value[model]
    if not isinstance(value, list):
        location = f"files.{category}" if model is None else f"files.{category}.{model}"
        raise ValueError(f"manifest group is not a list: {location}")
    return value


def _validate_table_entries(entries, table_path):
    """Return missing, truncated, or unhydrated interaction-table files."""
    errors = []
    for entry in entries:
        error = _validate_table_entry(entry, table_path)
        if error:
            errors.append(error)
    return errors


def _validate_table_entry(entry, table_path):
    """Check one manifest entry's file presence, size, and SHA-256 digest."""
    try:
        path_value, expected_size, expected_digest = _table_copy_metadata(
            entry, require_digest=False
        )
    except ValueError as exc:
        return str(exc)
    return _validate_table_file(table_path / path_value, expected_size, expected_digest)


def _validate_table_file(table_file, expected_size, expected_sha256=None):
    """Check file accessibility and size, and verify SHA-256 when supplied."""
    error = None
    if not table_file.is_file():
        error = f"missing file: {table_file}"
    elif not os.access(table_file, os.R_OK):
        error = f"file is not readable: {table_file}"
    elif _is_git_lfs_pointer(table_file):
        error = f"Git LFS pointer is not hydrated: {table_file}"
    else:
        actual_size = table_file.stat().st_size
        if actual_size != expected_size:
            error = f"size mismatch for {table_file}: {actual_size} != {expected_size}"
        elif expected_sha256 is not None:
            try:
                stat = table_file.stat()
                actual_sha256 = _sha256_file(
                    str(table_file.resolve()), actual_size, stat.st_mtime_ns
                )
            except OSError as exc:
                error = f"cannot read file for SHA-256 verification: {table_file}: {exc}"
            else:
                if actual_sha256 != expected_sha256.lower():
                    error = f"SHA-256 mismatch for {table_file}"
    return error


@lru_cache(maxsize=128)
def _sha256_file(file_path, file_size, modified_time_ns):
    """Return a cached digest keyed by path and file stat data."""
    del file_size, modified_time_ns
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_git_lfs_pointer(path):
    """Return whether a file contains an unhydrated Git LFS pointer."""
    try:
        with path.open("rb") as stream:
            return stream.read(len(_GIT_LFS_POINTER_PREFIX)) == _GIT_LFS_POINTER_PREFIX
    except OSError:
        return False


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
        f"Model source: {_get_model_source_info(context)}\n"
        f"sim_telarray version: {simtel_version}\n"
        f"sim_telarray exe: {simtel_exe if simtel_exe else 'None'}\n"
        f"CORSIKA version: {corsika_version}\n"
        f"CORSIKA exe: {corsika_exe if corsika_exe else 'None'}\n"
        f"Build options: {build_options}\n"
        f"Runtime environment: {run_time if run_time else 'None'}\n"
    )


def get_dependency_manifest(run_time=None, context=None):
    """Return the installed dependency manifest or a discovered fallback.

    Parameters
    ----------
    run_time : list, optional
        Runtime command used to read a manifest from a container.

    Returns
    -------
    dict
        Dependency manifest.

    Raises
    ------
    FileNotFoundError
        If an explicitly requested container does not contain a manifest.
    ValueError
        If the manifest contains invalid JSON.
    """
    context = context or run_context.RunContext.from_environment()
    manifest_path = Path(os.getenv("SIMTOOLS_DEPENDENCY_MANIFEST", str(DEPENDENCY_MANIFEST_PATH)))
    try:
        return _read_dependency_manifest(manifest_path, run_time)
    except FileNotFoundError:
        if run_time is not None:
            raise
    return build_dependency_manifest(context)


def _read_dependency_manifest(manifest_path, run_time=None):
    """Read a dependency manifest locally or through a runtime command."""
    if run_time is None:
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise FileNotFoundError(f"Dependency manifest not found: {manifest_path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid dependency manifest: {manifest_path}") from exc

    result = subprocess.run(
        [*run_time, "cat", str(manifest_path)], capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise FileNotFoundError(f"Dependency manifest not found in container: {result.stderr}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid dependency manifest in container.") from exc


def build_dependency_manifest(context=None):
    """Build a deterministic manifest from the active runtime environment.

    Returns
    -------
    dict
        Discovered dependency manifest.
    """
    context = context or run_context.RunContext.from_environment()
    try:
        build_options = get_build_options(context=context)
    except FileNotFoundError, TypeError, ValueError:
        build_options = {}
    return {
        "schema_version": DEPENDENCY_MANIFEST_SCHEMA_VERSION,
        "source": (
            "container-build"
            if os.getenv("SIMTOOLS_CONTAINER_BUILD") == "1"
            else "runtime-discovery"
        ),
        "simtools": {
            "version": __version__,
            "revision": os.getenv("SIMTOOLS_GIT_REVISION") or _get_simtools_revision(),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "pip_version": _distribution_version("pip"),
            "direct_python_dependencies": get_direct_python_dependency_versions(),
        },
        "build_options": _sanitize_build_options(build_options),
        "container": {
            key: value
            for key, value in {
                "base_image": os.getenv("SIMTOOLS_BASE_IMAGE"),
                "corsika_image": os.getenv("SIMTOOLS_CORSIKA_IMAGE"),
                "sim_telarray_image": os.getenv("SIMTOOLS_SIMTEL_IMAGE"),
            }.items()
            if value
        },
    }


def _sanitize_build_options(build_options):
    """Remove nondeterministic values from build options used in a manifest."""
    return {key: value for key, value in build_options.items() if key != "build_date"}


def get_direct_python_dependency_versions():
    """Return installed versions of direct simtools Python dependencies.

    Includes optional dependencies (extras) that are installed.

    Returns
    -------
    dict
        Normalized distribution names mapped to installed versions.
    """
    try:
        requirements = metadata.requires("gammasimtools") or []
    except metadata.PackageNotFoundError:
        return {}
    versions = {}
    for requirement in requirements:
        try:
            parsed_requirement = Requirement(requirement)
        except InvalidRequirement:
            continue
        name = parsed_requirement.name.lower().replace("_", "-")
        installed_version = _distribution_version(name)
        if installed_version is not None:
            versions[name] = installed_version
    return dict(sorted(versions.items()))


def _distribution_version(name):
    """Return an installed distribution version or None."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _get_simtools_revision():
    """Return the installed simtools VCS revision when available."""
    try:
        direct_url = metadata.distribution("gammasimtools").read_text("direct_url.json")
        vcs_info = json.loads(direct_url or "{}").get("vcs_info", {})
        return vcs_info.get("commit_id")
    except metadata.PackageNotFoundError, json.JSONDecodeError:
        return None


def canonical_manifest_bytes(manifest):
    """Serialize a manifest deterministically for hashing.

    Parameters
    ----------
    manifest : dict
        Dependency manifest.

    Returns
    -------
    bytes
        Canonical UTF-8 JSON representation.
    """
    return json.dumps(
        manifest,
        default=str,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def get_dependency_manifest_digest(run_time=None, context=None):
    """Return the SHA-256 digest of the dependency manifest."""
    manifest = get_dependency_manifest(run_time, context)
    return hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()


def write_dependency_manifest(output_file, context=None):
    """Write the active dependency manifest and its SHA-256 file.

    Parameters
    ----------
    output_file : str or Path
        JSON manifest output path.
    """
    _write_manifest(build_dependency_manifest(context), output_file)


def write_development_dependency_manifest(output_file, project_file, build_option_files):
    """Write provenance for a development image without installing simtools.

    Parameters
    ----------
    output_file : str or Path
        JSON manifest output path.
    project_file : str or Path
        Project file declaring direct Python dependencies.
    build_option_files : iterable of str or Path
        CORSIKA and sim_telarray build-options files to merge when available.
    """
    manifest = {
        "schema_version": DEPENDENCY_MANIFEST_SCHEMA_VERSION,
        "source": "container-build",
        "simtools": {
            "version": "not-installed",
            "revision": os.getenv("SIMTOOLS_GIT_REVISION"),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "pip_version": _distribution_version("pip"),
            "direct_python_dependencies": _project_dependency_versions(project_file),
        },
        "build_options": _build_options_from_files(build_option_files),
        "container": {
            key: value
            for key, value in {
                "base_image": os.getenv("SIMTOOLS_BASE_IMAGE"),
                "corsika_image": os.getenv("SIMTOOLS_CORSIKA_IMAGE"),
                "sim_telarray_image": os.getenv("SIMTOOLS_SIMTEL_IMAGE"),
            }.items()
            if value
        },
    }
    _write_manifest(manifest, output_file)


def _project_dependency_versions(project_file):
    """Return installed versions of direct (and installed optional) dependencies of a project."""
    with Path(project_file).open("rb") as file:
        project = tomllib.load(file)["project"]
    requirements = list(project["dependencies"])
    for optional in project.get("optional-dependencies", {}).values():
        requirements.extend(optional)
    versions = {}
    for requirement in requirements:
        match = re.match(r"^([A-Za-z0-9_.-]+)", requirement)
        if match:
            name = match.group(1).lower().replace("_", "-")
            installed_version = _distribution_version(name)
            if installed_version is not None:
                versions[name] = installed_version
    return dict(sorted(versions.items()))


def _build_options_from_files(build_option_files):
    """Merge deterministic build options from existing YAML files."""
    options = {}
    for build_options_file in build_option_files:
        path = Path(build_options_file)
        if path.is_file():
            options.update(
                _sanitize_build_options(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
            )
    return _normalize_build_options(options)


def _write_manifest(manifest, output_file):
    """Write a manifest and its canonical SHA-256 digest."""
    output_path = Path(output_file)
    content = json.dumps(manifest, default=str, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()
    output_path.with_suffix(output_path.suffix + ".sha256").write_text(
        f"{digest}  {output_path.name}\n", encoding="utf-8"
    )


def get_dependency_summary(run_time=None, context=None):
    """Return a compact human-readable dependency summary."""
    manifest = get_dependency_manifest(run_time, context)
    build_options = manifest.get("build_options", {})
    simtools_info = manifest.get("simtools", {})
    runtime = manifest.get("runtime", {})
    return (
        f"simtools: {simtools_info.get('version', __version__)}\n"
        f"revision: {simtools_info.get('revision')}\n"
        f"Python: {runtime.get('python_version')}\n"
        f"CORSIKA: {build_options.get('corsika_build_id')}\n"
        f"sim_telarray: {build_options.get('simtel_tag')}\n"
        f"dependency manifest SHA-256: "
        f"{hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()}"
    )


def get_dependency_metadata(context=None):
    """Return compact scalar provenance values for simulation metadata."""
    manifest = get_dependency_manifest(context=context)
    values = {
        "simtools_dependency_manifest_sha256": hashlib.sha256(
            canonical_manifest_bytes(manifest)
        ).hexdigest(),
        "simtools_git_revision": manifest.get("simtools", {}).get("revision"),
        "simtools_python_version": manifest.get("runtime", {}).get("python_version"),
    }
    return {key: value for key, value in values.items() if value is not None}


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


def _get_model_source_info(context=None):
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
            # legacy fallback only for sim_telarray
            if package == "sim_telarray":
                try:
                    legacy_path = path.parent / "build_opts.yml"
                    build_opts.update(_get_build_options_from_file(legacy_path, run_time))
                except FileNotFoundError, TypeError, ValueError:
                    _logger.debug(f"No build options found for {package}.")
    if not build_opts:
        raise FileNotFoundError("No build option file found.")

    return _normalize_build_options(build_opts)


def _normalize_build_options(build_options):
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


def export_build_info(output_file, run_time=None, context=None):
    """
    Export build and version information to a file.

    Parameters
    ----------
    output_file : str
        Path to the output file.
    run_time : list, optional
        Runtime environment command (e.g., Docker).
    """
    try:
        build_options = get_build_options(run_time, context)
    except FileNotFoundError:
        build_options = {}
    manifest = get_dependency_manifest(run_time, context)
    model_source = _get_model_source_info(context)
    build_info = {
        "schema_version": DEPENDENCY_MANIFEST_SCHEMA_VERSION,
        "dependency_manifest": manifest,
        "dependency_manifest_sha256": hashlib.sha256(
            canonical_manifest_bytes(manifest)
        ).hexdigest(),
        "runtime": {
            "model_source": model_source,
        },
        "build_options": build_options,
        **build_options,
        "simtools": __version__,
        "model_source": model_source,
    }
    ascii_handler.write_data_to_file(data=build_info, output_file=Path(output_file))
