"""Stage and verify the CORSIKA interaction tables."""

import hashlib
import logging
import os
import re
import shutil
import time
from functools import lru_cache
from pathlib import Path

import yaml

from simtools.runtime import context as run_context

_logger = logging.getLogger(__name__)


_CORSIKA_TABLE_MANIFEST_SCHEMA_MAJOR = 1


_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1\n"


_TABLE_COPY_ATTEMPTS = 3


_TABLE_COPY_CHUNK_SIZE = 1024 * 1024


def validate_corsika_interaction_tables(table_path, context=None):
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
