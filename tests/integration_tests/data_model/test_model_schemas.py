"""Validate installed model records, production tables and resolved bundles.

The checks read the ``simulation-models`` directory named by the environment variable
``SIMTOOLS_MODEL_VALIDATION_PATH`` and, for resolved bundles, the directory named by
``SIMTOOLS_MODEL_BUNDLE_PATH`` (the directory of one model version: one subdirectory with
``model.json`` per instrument).
Without these variables the tests are skipped.

Records that are inconsistent with the documented record conventions are listed in
``KNOWN_DATA_DEFECTS``. The descriptors are not loosened for them; the tests fail if a
listed defect is fixed (so that the list is updated) and for every other failure.
"""

import json
import os
from pathlib import Path

import jsonschema
import pytest

from simtools.constants import MODEL_SCHEMA_PATH
from simtools.data_model.model_schema import (
    _load_descriptors,
    _validate_parameter_value,
    _validate_table_columns,
)

MODEL_PATH_ENV = "SIMTOOLS_MODEL_VALIDATION_PATH"
BUNDLE_PATH_ENV = "SIMTOOLS_MODEL_BUNDLE_PATH"
MODEL_PATH = os.environ.get(MODEL_PATH_ENV)
BUNDLE_PATH = os.environ.get(BUNDLE_PATH_ENV)

requires_model = pytest.mark.skipif(
    not MODEL_PATH, reason=f"{MODEL_PATH_ENV} not set (simulation-models directory)"
)
requires_bundles = pytest.mark.skipif(
    not BUNDLE_PATH, reason=f"{BUNDLE_PATH_ENV} not set (resolved bundles)"
)

# The descriptor makes the SiPM gain value optional, so no record contradicts a descriptor now.
KNOWN_DATA_DEFECTS: dict[str, str] = {}

# Parameter paths whose records in the installed model contradict the descriptor (see
# KNOWN_DATA_DEFECTS). Their bundle copies inherit the same defect.
KNOWN_BUNDLE_DEFECT_PATHS: set[str] = set()


def _model_root():
    return Path(MODEL_PATH)


def _record_files():
    return sorted((_model_root() / "model_parameters").rglob("*.json"))


def _installed_records():
    return [json.loads(record_file.read_text(encoding="utf-8")) for record_file in _record_files()]


def _unrecorded_selector_alternatives(descriptors, records):
    """Return descriptor paths of selector alternatives that no installed record can select.

    A descriptor with ``applies_to`` applies only when its selector selects one of the listed
    values. Such a descriptor may have no records if every selector of ``applies_to`` has
    installed selector records and none of them selects a listed value (for example the
    traced camera window while all installed window types are ``filter``). Any other
    descriptor without records is reported by the tests.
    """
    selections = {}
    for record in records:
        selector = descriptors.get(record["parameter"], {}).get("selector")
        if selector is not None:
            selections.setdefault(record["parameter"], set()).add(record["value"]["selected"])
    installed = {record["parameter"] for record in records}
    unrecorded = set()
    for path, descriptor in descriptors.items():
        if path in installed or not descriptor.get("applies_to"):
            continue
        if all(
            selector in selections and not selections[selector] & set(values)
            for selector, values in descriptor["applies_to"].items()
        ):
            unrecorded.add(path)
    return unrecorded


def _relative(path):
    return path.relative_to(_model_root() / "model_parameters").as_posix()


def _shared_schema(name):
    return json.loads((Path(MODEL_SCHEMA_PATH) / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def descriptors():
    return _load_descriptors()


def _record_errors(record_file, descriptors, record_schema):
    """Return the validation errors of one installed record (empty if it is valid)."""
    record = json.loads(record_file.read_text(encoding="utf-8"))
    try:
        jsonschema.validate(record, record_schema)
    except jsonschema.ValidationError as exc:
        return [f"envelope: {exc.message}"]
    descriptor = descriptors.get(record["parameter"])
    if descriptor is None:
        return [f"no descriptor for {record['parameter']}"]
    try:
        _validate_parameter_value(record["parameter"], record["value"], descriptor)
    except ValueError as exc:
        return [str(exc)]
    errors = []
    tables = _table_references(record["value"])
    for table in tables:
        try:
            _validate_table_columns(record["parameter"], record_file.parent / table, descriptor)
        except ValueError as exc:
            errors.append(str(exc))
    return errors


TABLE_ALTERNATIVES_NOT_RECORDED = {"light_source.emission.spectrum"}
TABLE_DEFINITION_REFS = ("#/$defs/table_file", "#/$defs/table_reference")


def _declares_table(schema):
    """Return whether a value schema declares a table reference (property or table-file reference)."""
    if isinstance(schema, dict):
        if "table" in schema.get("properties", {}):
            return True
        if str(schema.get("$ref", "")).endswith(TABLE_DEFINITION_REFS):
            return True
        return any(_declares_table(item) for item in schema.values())
    if isinstance(schema, list):
        return any(_declares_table(item) for item in schema)
    return False


def _table_references(value):
    """Return table file names referenced by a value (at any depth)."""
    if isinstance(value, dict):
        found = [value["table"]] if isinstance(value.get("table"), str) else []
        for item in value.values():
            found.extend(_table_references(item))
        return found
    if isinstance(value, list):
        return [table for item in value for table in _table_references(item)]
    return []


@requires_model
def test_descriptors_cover_exactly_the_installed_parameter_paths(descriptors):
    records = _installed_records()
    installed = {record["parameter"] for record in records}
    unrecorded = _unrecorded_selector_alternatives(descriptors, records)
    assert set(descriptors) - unrecorded == installed, (
        f"descriptors without records: {sorted(set(descriptors) - installed - unrecorded)}; "
        f"records without descriptors: {sorted(installed - set(descriptors))}"
    )


@requires_model
def test_descriptor_table_sections_match_table_valued_records(descriptors):
    records = _installed_records()
    table_paths = {record["parameter"] for record in records if _table_references(record["value"])}
    unrecorded = _unrecorded_selector_alternatives(descriptors, records)
    with_section = {
        path
        for path, descriptor in descriptors.items()
        if "table" in descriptor or "tables" in descriptor
    }
    # the emission spectrum may be a table; the installed records are monochromatic
    with_section -= TABLE_ALTERNATIVES_NOT_RECORDED
    assert with_section - unrecorded == table_paths
    for path in table_paths:
        assert _declares_table(descriptors[path]["value_schema"]), path


@requires_model
def test_every_installed_record_validates(descriptors):
    record_schema = _shared_schema("record.schema.json")
    failures = {}
    for record_file in _record_files():
        errors = _record_errors(record_file, descriptors, record_schema)
        if errors:
            failures[_relative(record_file)] = errors
    unexpected = {
        name: errors for name, errors in failures.items() if name not in KNOWN_DATA_DEFECTS
    }
    assert not unexpected, f"{len(unexpected)} records fail: {list(unexpected.items())[:5]}"
    fixed = sorted(set(KNOWN_DATA_DEFECTS) - set(failures))
    assert not fixed, f"known data defects no longer fail; remove them from the list: {fixed}"


@requires_model
def test_installed_table_references_exist(descriptors):
    for record_file in _record_files():
        record = json.loads(record_file.read_text(encoding="utf-8"))
        for table in _table_references(record["value"]):
            assert (record_file.parent / table).is_file(), f"{_relative(record_file)}: {table}"


def _production_versions():
    """Return the production model versions installed in the model directory."""
    if not MODEL_PATH:
        return []
    return sorted(path.name for path in (_model_root() / "productions").iterdir() if path.is_dir())


@requires_model
@pytest.mark.parametrize("production_version", _production_versions())
def test_production_tables_validate_and_reference_installed_records(production_version):
    production_schema = _shared_schema("production.schema.json")
    installed = {}
    for record_file in _record_files():
        record = json.loads(record_file.read_text(encoding="utf-8"))
        installed.setdefault(record["parameter"], set()).add(record["parameter_version"])

    production_files = sorted((_model_root() / "productions" / production_version).glob("*.json"))
    assert production_files, f"no production tables for {production_version}"
    for production_file in production_files:
        production = json.loads(production_file.read_text(encoding="utf-8"))
        jsonschema.validate(production, production_schema)
        for path, version in _production_leaves(production["parameters"]):
            assert version in installed.get(path, set()), (
                f"{production_file.name}: {path} version {version} is not installed"
            )


def _production_leaves(node, prefix=""):
    """Yield (parameter path, version) for every selected leaf of a production tree."""
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _production_leaves(value, path)
        elif value is not None:
            yield path, value


@requires_bundles
def test_resolved_bundles_validate(descriptors):
    bundle_schema = _shared_schema("resolved_bundle.schema.json")
    bundle_files = sorted(Path(BUNDLE_PATH).glob("*/model.json"))
    assert bundle_files, f"no <instrument>/model.json bundles found in {BUNDLE_PATH}"
    failures = {}
    for bundle_file in bundle_files:
        errors = _bundle_errors(bundle_file, descriptors, bundle_schema)
        if errors:
            failures[bundle_file.parent.name] = errors
    assert not failures, f"{len(failures)} bundles fail: {list(failures.items())[:5]}"


def _bundle_errors(bundle_file, descriptors, bundle_schema):
    bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
    try:
        jsonschema.validate(bundle, bundle_schema)
    except jsonschema.ValidationError as exc:
        return [f"schema: {exc.message}"]
    errors = _absent_path_errors(bundle)
    for path, entry in bundle["parameters"].items():
        errors.extend(_parameter_errors(bundle_file, path, entry, descriptors))
    return errors


def _absent_path_errors(bundle):
    """Return errors in the sorting and resolved/absent split of a bundle."""
    errors = []
    if bundle["absent"] != sorted(bundle["absent"]):
        errors.append("absent paths are not sorted")
    if set(bundle["absent"]) & set(bundle["parameters"]):
        errors.append("a path is both absent and resolved")
    return errors


def _parameter_errors(bundle_file, path, entry, descriptors):
    """Return errors of one resolved parameter: descriptor, value and bundle assets."""
    descriptor = descriptors.get(path)
    if descriptor is None:
        return [f"{path}: no descriptor"]
    if path in KNOWN_BUNDLE_DEFECT_PATHS:
        return []
    try:
        _validate_parameter_value(path, entry["value"], descriptor)
    except ValueError as exc:
        return [str(exc)]
    return [
        f"{path}: missing bundle asset {table}"
        for table in _table_references(entry["value"])
        if not table.startswith("assets/") or not (bundle_file.parent / table).is_file()
    ]
