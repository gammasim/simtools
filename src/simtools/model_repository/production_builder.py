"""Build simulation-model production tables and model records from ``info.yml``.

A production version is described by ``simulation-models/productions/<version>/info.yml``.
Its production tables are copied from the base version (the last entry of
``model_version_history``) and changed as listed under ``changes``:

- ``{version, activity_id}``: the record is copied from the parameter-setting repository
  (output of a setting activity) into ``model_parameters``;
- ``{version, value}``: the record is written from the value;
- ``{version}``: the record must already exist in the model;
- ``{version: null}``: the record is removed from the production table;
- ``{version, activity_id, legacy: true}``: history only (parameter not in the model); skipped.

Records are written as JSON with sorted keys, two-space indentation and a trailing newline.
"""

import copy
import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from astropy.table import Table

from simtools.constants import DEFAULT_SIMULATION_WORKFLOWS, SCHEMA_PATH
from simtools.data_model import model_schema, schema, schema_loader
from simtools.io import ascii_handler
from simtools.model_repository.bundle import TABLE_KEY
from simtools.model_repository.repository import MODEL_ROOT, ModelRepository

_logger = logging.getLogger(__name__)

INFO_FILE_NAME = "info.yml"
INFO_SCHEMA_FILE = SCHEMA_PATH / "simulation_models_info.schema.yml"
INFO_SCHEMA_VERSION = "0.3.0"
PATCH_UPDATE = "patch_update"
FULL_UPDATE = "full_update"
UPDATE_TYPES = (PATCH_UPDATE, FULL_UPDATE)
DEFAULT_GIT_TAG = "main"
SETTING_OUTPUT_DIRECTORY = "output"
_DESIGN_KEY = "design"
_ACTIVITY_ID_KEY = "activity_id"
_ACTIVITY_PATH_KEY = "activity_path"
_VALUE_KEY = "value"
_LEGACY_KEY = "legacy"
_WORKFLOW_ASSET_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class RecordFiles:
    """Record file and the table files it references, to be written into the model."""

    target: Path
    data: bytes
    tables: dict


class LocalSettingSource:
    """Parameter-setting outputs from a local checkout of the setting repository."""

    def __init__(self, root):
        """Create a source rooted at the setting repository checkout."""
        self._root = Path(root)

    def read_json(self, relative):
        """Return the parsed JSON object at a repository-relative path."""
        return json.loads(self.read_bytes(relative).decode("utf-8"))

    def read_bytes(self, relative):
        """Return the bytes of a repository-relative file."""
        file_path = self._root / relative
        if not file_path.is_file():
            raise FileNotFoundError(f"Parameter-setting output not found: {file_path}")
        return file_path.read_bytes()


class GitSettingSource:
    """Parameter-setting outputs from a Git repository, read through its raw file URLs."""

    def __init__(self, repository, tag):
        """Create a source for one branch or tag of a setting repository."""
        self._repository = str(repository).rstrip("/")
        self._tag = tag

    def read_json(self, relative):
        """Return the parsed JSON object at a repository-relative path."""
        return ascii_handler.collect_data_from_git(
            file_name=relative, git_repository=self._repository, git_branch=self._tag
        )

    def read_bytes(self, relative):
        """Return the bytes of a repository-relative file."""
        if "/-/raw" in self._repository:
            url = f"{self._repository}/{self._tag}/{relative}"
        else:
            url = f"{self._repository.removesuffix('.git')}/-/raw/{self._tag}/{relative}"
        try:
            with urllib.request.urlopen(url, timeout=_WORKFLOW_ASSET_TIMEOUT_SECONDS) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            exc.close()
            raise FileNotFoundError(f"Failed to download parameter-setting file {url}") from exc


def production_directory(simulation_models_path, model_version):
    """Return the production directory of a model version."""
    return Path(simulation_models_path) / MODEL_ROOT / "productions" / str(model_version)


def model_parameter_file(simulation_models_path, element, path, version):
    """Return the model record file of a parameter path, element and version."""
    segments = path.split(".")
    return (
        Path(simulation_models_path)
        / MODEL_ROOT
        / "model_parameters"
        / element
        / Path(*segments)
        / f"{segments[-1]}-{version}.json"
    )


def encode_json(data):
    """Encode a model JSON document as in the model repository (sorted keys, indent 2)."""
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def table_references(node, prefix=""):
    """Return ``(dotted field, reference)`` for every table reference of a record value."""
    if isinstance(node, dict):
        references = []
        for key, item in node.items():
            dotted = f"{prefix}.{key}" if prefix else key
            if key == TABLE_KEY and isinstance(item, str):
                references.append((dotted, item))
            else:
                references.extend(table_references(item, dotted))
        return references
    if isinstance(node, list):
        return [reference for item in node for reference in table_references(item, prefix)]
    return []


def with_table_names(node):
    """Return a record value whose table references are reduced to file names."""
    if isinstance(node, dict):
        result = {}
        for key, item in node.items():
            if key == TABLE_KEY and isinstance(item, str):
                result[key] = Path(item).name
            else:
                result[key] = with_table_names(item)
        return result
    if isinstance(node, list):
        return [with_table_names(item) for item in node]
    return node


def validate_record_tables(path, value, read_bytes):
    """Validate the columns of every ECSV table a record value references.

    Parameters
    ----------
    path : str
        Parameter path of the record.
    value : object
        Record value; table references are file names or bundle-relative paths.
    read_bytes : callable
        Returns the bytes of a table reference.
    """
    for field, reference in table_references(value):
        table = Table.read(read_bytes(reference).decode("utf-8").splitlines(), format="ascii.ecsv")
        model_schema.validate_table(path, table, field)


def load_info(simulation_models_path, model_version):
    """Read and validate the ``info.yml`` of a production version (schema 0.3.0)."""
    info_file = production_directory(simulation_models_path, model_version) / INFO_FILE_NAME
    if not info_file.is_file():
        raise FileNotFoundError(
            f"No {INFO_FILE_NAME} for model version {model_version}: {info_file}"
        )
    info = ascii_handler.collect_data_from_file(info_file)
    if info.get("schema_version") != INFO_SCHEMA_VERSION:
        raise ValueError(f"{info_file}: schema_version must be {INFO_SCHEMA_VERSION}")
    schema.validate_dict_using_schema(
        info,
        json_schema=schema_loader.load_schema(INFO_SCHEMA_FILE, INFO_SCHEMA_VERSION),
        offline=True,
    )
    if str(info["model_version"]) != str(model_version):
        raise ValueError(f"{info_file}: model_version {info['model_version']} != {model_version}")
    return info


def base_model_version(info):
    """Return the base model version of a production (last entry of the history)."""
    history = info.get("model_version_history") or []
    if not history:
        raise ValueError("model_version_history must list the base model version as last entry.")
    return str(history[-1])


def initialize_production(
    simulation_models_path, model_version, base_version, update_type=PATCH_UPDATE
):
    """
    Create the ``info.yml`` of a new production version based on an existing version.

    Parameters
    ----------
    simulation_models_path : str or Path
        Path containing the ``simulation-models`` directory.
    model_version : str
        Production version to create.
    base_version : str
        Existing production version the new version is derived from.
    update_type : str
        ``patch_update`` or ``full_update``.

    Raises
    ------
    ValueError
        If the update type is not supported.
    FileExistsError
        If the production directory of the version already exists.
    FileNotFoundError
        If the base version has no ``info.yml``.
    """
    if update_type not in UPDATE_TYPES:
        raise ValueError(f"Unsupported production update type: {update_type}")
    target = production_directory(simulation_models_path, model_version)
    if target.exists():
        raise FileExistsError(f"Production directory already exists: {target}")
    base_info_file = production_directory(simulation_models_path, base_version) / INFO_FILE_NAME
    if not base_info_file.is_file():
        raise FileNotFoundError(f"Base production info file does not exist: {base_info_file}")
    base_info = ascii_handler.collect_data_from_file(base_info_file)

    history = [str(base_version)]
    if update_type == PATCH_UPDATE and base_info.get("model_update") == PATCH_UPDATE:
        history = [*base_info.get("model_version_history", []), str(base_version)]
    info = {
        "schema_version": INFO_SCHEMA_VERSION,
        "model_version": str(model_version),
        "model_update": update_type,
        "model_version_history": history,
        "model_status": "development",
        "description": f"Initial configuration based on production model {base_version}",
        "changes": {},
    }
    for key in ("setting_workflows_git_repository", "setting_workflows_git_tag"):
        if key in base_info:
            info[key] = base_info[key]
    target.mkdir(parents=True)
    ascii_handler.write_data_to_file(info, target / INFO_FILE_NAME)


def build_tables(info, base_tables, model_version):
    """
    Return the production tables of a version: base tables with the changes applied.

    Parameters
    ----------
    info : dict
        Validated ``info.yml`` content.
    base_tables : dict
        ``{table name: table}`` of the base version (not modified).
    model_version : str
        Production version the tables belong to.

    Returns
    -------
    dict
        ``{table name: table}`` of the new version.
    """
    tables = copy.deepcopy(base_tables)
    for element, changes in info.get("changes", {}).items():
        table = _element_table(tables, element, changes.get(_DESIGN_KEY))
        for path, entry in _record_changes(changes).items():
            _apply_change(tables, table, path, entry)
    for table in tables.values():
        table["model_version"] = str(model_version)
    return tables


def _element_table(tables, element, design):
    """Return the table of an element, creating a new one (with its design) when needed."""
    if element in tables:
        if design is not None:
            raise ValueError(f"{element}: design can only be set for a new element.")
        return tables[element]
    if design is not None and design not in tables:
        raise ValueError(f"{element}: design {design} is not a production table of the base.")
    table = {"parameters": {}, "production_table_name": element}
    if design is not None:
        table["design"] = design
    tables[element] = table
    return table


def _record_changes(changes):
    """Return ``{record path: entry}`` of an element's changes (no design or legacy keys)."""
    return {
        path: entry
        for path, entry in changes.items()
        if path != _DESIGN_KEY and not entry.get(_LEGACY_KEY)
    }


def _apply_change(tables, table, path, entry):
    """Set, or remove, one record path in an element table."""
    parameters = table.setdefault("parameters", {})
    segments = path.split(".")
    if entry["version"] is not None:
        _set_leaf(parameters, segments, entry["version"])
        return
    design = table.get("design")
    if design is not None and path in _inherited_paths(tables, design):
        _set_leaf(parameters, segments, None)
    else:
        _pop_leaf(parameters, segments)


def _inherited_paths(tables, name, chain=()):
    """Return the record paths with a version selected by a table and its designs."""
    if name in chain or name not in tables:
        return set()
    table = tables[name]
    paths = set(_selected_leaves(table.get("parameters", {})))
    if table.get("design") is not None:
        paths |= _inherited_paths(tables, table["design"], (*chain, name))
    return paths


def _selected_leaves(node, prefix=()):
    """Yield dotted paths of the record versions (not null masks) of a parameter tree."""
    for key, item in node.items():
        if isinstance(item, dict):
            yield from _selected_leaves(item, (*prefix, key))
        elif isinstance(item, str):
            yield ".".join((*prefix, key))


def _set_leaf(parameters, segments, value):
    """Set the leaf of a dotted path in a parameter tree, creating its namespaces."""
    node = parameters
    for key in segments[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"Record path conflicts with the record at {key}.")
        node = child
    if isinstance(node.get(segments[-1]), dict):
        raise ValueError(f"Record path {'.'.join(segments)} is a namespace of other records.")
    node[segments[-1]] = value


def _pop_leaf(parameters, segments):
    """Remove the leaf of a dotted path and namespaces left empty."""
    nodes = [parameters]
    for key in segments[:-1]:
        child = nodes[-1].get(key)
        if not isinstance(child, dict):
            return
        nodes.append(child)
    nodes[-1].pop(segments[-1], None)
    for depth in range(len(segments) - 1, 0, -1):
        if nodes[depth]:
            break
        del nodes[depth - 1][segments[depth - 1]]


def _descriptor_schema_version(path):
    """Return the schema version of a parameter descriptor."""
    try:
        return model_schema.get_descriptor(path)["schema_version"]
    except KeyError as exc:
        raise ValueError(f"Unknown model parameter path: {path}") from exc


def _value_record(element, path, version, value):
    """Return the model record of a value entry (validated against its descriptor)."""
    schema_version = _descriptor_schema_version(path)
    if table_references(value):
        raise ValueError(f"{element} {path}: value entries cannot reference table files.")
    model_schema.validate_value(path, value)
    return {
        "instrument": element,
        "parameter": path,
        "parameter_version": version,
        "schema_version": schema_version,
        "value": value,
    }


def _activity_record(source, simulation_models_path, element, path, entry):
    """Return the record files of an activity entry, copied from the setting repository."""
    version = entry["version"]
    activity_id = entry[_ACTIVITY_ID_KEY]
    activity_path = entry.get(_ACTIVITY_PATH_KEY, path)
    leaf = path.split(".")[-1]
    record_directory = PurePosixPath(
        SETTING_OUTPUT_DIRECTORY, element, activity_path, activity_id
    ) / Path(*path.split("."))
    record_relative = record_directory / f"{leaf}-{version}.json"
    record = source.read_json(record_relative.as_posix())
    _check_activity_record(record, element, path, version, activity_id)
    tables = {}

    def read_table(name):
        return source.read_bytes((record_directory / name).as_posix())

    validate_record_tables(path, record[_VALUE_KEY], read_table)
    for _field, name in table_references(record[_VALUE_KEY]):
        tables[name] = read_table(name)
    return RecordFiles(
        target=model_parameter_file(simulation_models_path, element, path, version),
        data=encode_json(record),
        tables=tables,
    )


def _check_activity_record(record, element, path, version, activity_id):
    """Check that a setting output record matches the change entry that refers to it."""
    checks = {
        "instrument": element,
        "parameter": path,
        "parameter_version": version,
    }
    for key, expected in checks.items():
        if record.get(key) != expected:
            raise ValueError(
                f"{element} {path}: setting output has {key}={record.get(key)!r}, "
                f"expected {expected!r}."
            )
    problems = _activity_problems(record, activity_id, f"{element} {path} {version}")
    if problems:
        raise ValueError(
            f"{element} {path}: setting output {problems[0]}, expected {activity_id!r}."
        )
    if _VALUE_KEY not in record:
        raise ValueError(f"{element} {path}: setting output has no value.")
    if record.get("schema_version") != _descriptor_schema_version(path):
        raise ValueError(f"{element} {path}: schema_version does not match the descriptor.")


def _record_files(simulation_models_path, source, element, path, entry):
    """Return the record files to write for one entry, or None when only existence is checked."""
    version = entry["version"]
    if _VALUE_KEY in entry:
        record = _value_record(element, path, version, entry[_VALUE_KEY])
        target = model_parameter_file(simulation_models_path, element, path, version)
        return RecordFiles(target=target, data=encode_json(record), tables={})
    if isinstance(entry.get(_ACTIVITY_ID_KEY), str):
        return _activity_record(source, simulation_models_path, element, path, entry)
    target = model_parameter_file(simulation_models_path, element, path, version)
    if not target.is_file():
        raise FileNotFoundError(f"{element} {path}: record {version} does not exist: {target}")
    return None


def create_setting_source(info, setting_repository_path=None, setting_workflows_git_tag=None):
    """
    Return the source of parameter-setting outputs.

    A local setting repository checkout is used if given; otherwise the Git repository of
    ``info.yml`` at the tag given on the command line, in ``info.yml``, or ``main``.

    Raises
    ------
    ValueError
        If a local checkout and a Git tag are both given.
    """
    if setting_repository_path is not None:
        if setting_workflows_git_tag is not None:
            raise ValueError(
                "Use either a local setting repository path or a setting workflows git tag."
            )
        return LocalSettingSource(setting_repository_path)
    tag = setting_workflows_git_tag or info.get("setting_workflows_git_tag") or DEFAULT_GIT_TAG
    repository = info.get("setting_workflows_git_repository", DEFAULT_SIMULATION_WORKFLOWS)
    return GitSettingSource(repository, tag)


def _write_file(target, data, overwrite):
    """Write one file; an existing file with other content needs ``overwrite``."""
    if target.is_file():
        if target.read_bytes() == data:
            return
        if not overwrite:
            raise FileExistsError(
                f"Model file exists with different content: {target}. Use "
                "--ignore_existing_parameter_version to replace it."
            )
        _logger.warning(f"Overwriting existing model file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _check_existing(files, overwrite):
    """Raise before any write if a record or table file exists with different content."""
    for record_files in files:
        for target, data in [(record_files.target, record_files.data)] + [
            (record_files.target.parent / name, content)
            for name, content in record_files.tables.items()
        ]:
            if target.is_file() and target.read_bytes() != data and not overwrite:
                raise FileExistsError(
                    f"Model file exists with different content: {target}. Use "
                    "--ignore_existing_parameter_version to replace it."
                )


def build_production(
    simulation_models_path,
    model_version,
    setting_repository_path=None,
    setting_workflows_git_tag=None,
    ignore_existing=False,
):
    """
    Build the production tables and model records of a version from its ``info.yml``.

    The base tables are copied, the changes are applied, activity and value records are
    written to ``model_parameters``, and the resolved tables are validated.

    Parameters
    ----------
    simulation_models_path : str or Path
        Path containing the ``simulation-models`` directory.
    model_version : str
        Production version to build.
    setting_repository_path : str or Path, optional
        Local checkout of the parameter-setting repository.
    setting_workflows_git_tag : str, optional
        Git branch or tag of the parameter-setting repository (overrides ``info.yml``).
    ignore_existing : bool
        Replace existing model files that differ from the new content.
    """
    model_root = Path(simulation_models_path) / MODEL_ROOT
    info = load_info(simulation_models_path, model_version)
    base_tables = _read_base_tables(model_root, base_model_version(info))
    tables = build_tables(info, base_tables, model_version)

    source = create_setting_source(info, setting_repository_path, setting_workflows_git_tag)
    files = []
    for element, changes in info.get("changes", {}).items():
        for path, entry in _record_changes(changes).items():
            if entry["version"] is None:
                continue
            record_files = _record_files(simulation_models_path, source, element, path, entry)
            if record_files is not None:
                files.append(record_files)
    _check_existing(files, ignore_existing)

    for record_files in files:
        _write_file(record_files.target, record_files.data, ignore_existing)
        for name, content in record_files.tables.items():
            _write_file(record_files.target.parent / name, content, ignore_existing)
    target = production_directory(simulation_models_path, model_version)
    for name, table in tables.items():
        _write_file(target / f"{name}.json", encode_json(table), overwrite=True)
    _validate_model(simulation_models_path, model_version, tables)
    _logger.info(f"Built production {model_version} with {len(tables)} production tables.")


def _read_base_tables(model_root, base_version):
    """Return ``{table name: table}`` of the base production version."""
    folder = model_root / "productions" / str(base_version)
    if not folder.is_dir():
        raise FileNotFoundError(f"Base production {base_version} not found: {folder}")
    tables = {}
    for file_path in sorted(folder.glob("*.json")):
        table = ascii_handler.collect_data_from_file(file_path)
        if table.get("production_table_name") != file_path.stem:
            raise ValueError(f"{file_path}: production_table_name must match the file name.")
        tables[file_path.stem] = table
    return tables


def _validate_model(simulation_models_path, model_version, tables):
    """Resolve every production table of a version and validate the resolved values."""
    repository = ModelRepository.from_files(simulation_models_path)
    for name in tables:
        resolved = repository.resolve(model_version, name)
        model_schema.validate_resolved_model(
            {path: record["value"] for path, record in resolved.parameters.items()}
        )


def check_production(simulation_models_path, model_version):
    """
    Verify the stored production version (no files are written).

    Every production table is resolved through the model reader with descriptor validation;
    all missing or invalid records are reported. If ``info.yml`` has a ``model_version_history``
    base, the stored tables and records are also compared with the rebuilt ones. Productions
    without a base (e.g. 5.0.0, 6.0.0) skip only this comparison.

    Raises
    ------
    ValueError
        If a table cannot be resolved or differs from ``info.yml``; the message lists all
        problems.
    """
    model_root = Path(simulation_models_path) / MODEL_ROOT
    problems = _resolve_problems(simulation_models_path, model_version)
    info = load_info(simulation_models_path, model_version)
    if info.get("model_version_history"):
        base_tables = _read_base_tables(model_root, base_model_version(info))
        tables = build_tables(info, base_tables, model_version)
        problems += _table_differences(model_root, model_version, tables)
        problems += _record_differences(simulation_models_path, info)
    else:
        _logger.info(f"Production {model_version} has no base; skipping {INFO_FILE_NAME} rebuild.")
    if problems:
        raise ValueError(f"Production {model_version} check failed:\n" + "\n".join(problems))
    _logger.info(f"Production {model_version} passed all checks.")


def _resolve_problems(simulation_models_path, model_version):
    """Resolve every stored production table (validated); return one message per failure."""
    folder = production_directory(simulation_models_path, model_version)
    repository = ModelRepository.from_files(simulation_models_path, validate=True)
    problems = []
    for file_path in sorted(folder.glob("*.json")):
        try:
            repository.resolve(model_version, file_path.stem)
        except (ValueError, OSError, KeyError) as exc:
            problems.append(f"cannot resolve production table {file_path.stem}: {exc}")
    return problems


def _table_differences(model_root, model_version, tables):
    """Return the differences between the stored and the expected production tables."""
    folder = model_root / "productions" / str(model_version)
    stored = {
        file_path.stem: ascii_handler.collect_data_from_file(file_path)
        for file_path in sorted(folder.glob("*.json"))
    }
    problems = []
    for name in sorted(set(tables) | set(stored)):
        if name not in stored:
            problems.append(f"missing production table: {name}")
        elif name not in tables:
            problems.append(f"unexpected production table: {name}")
        elif stored[name] != tables[name]:
            problems.append(f"production table differs from info.yml: {name}")
    return problems


def _record_differences(simulation_models_path, info):
    """Return the differences between the change entries and the stored model records."""
    problems = []
    for element, changes in info.get("changes", {}).items():
        for path, entry in _record_changes(changes).items():
            if entry["version"] is None:
                continue
            problems += _record_entry_differences(simulation_models_path, element, path, entry)
    return problems


def _activity_problems(record, activity_id, label):
    """Return the activity-id differences of a record; a record without provenance only warns."""
    provenance = record.get("provenance") or {}
    if not provenance:
        _logger.warning(f"record has no provenance, activity_id not verified: {label}")
        return []
    activity_ids = {provenance.get("activity_id")} | {
        source.get("activity_id") for source in provenance.get("legacy_sources", [])
    }
    if activity_id in activity_ids:
        return []
    return [
        f"record activity_id differs: {label} (provenance has {sorted(map(str, activity_ids))})"
    ]


def _record_entry_differences(simulation_models_path, element, path, entry):
    """Return the differences of one change entry with its stored model record."""
    version = entry["version"]
    file_path = model_parameter_file(simulation_models_path, element, path, version)
    label = f"{element} {path} {version}"
    if not file_path.is_file():
        return [f"record missing: {label} ({file_path})"]
    record = ascii_handler.collect_data_from_file(file_path)
    problems = []
    if record.get("parameter_version") != version:
        problems.append(f"record version differs: {label}")
    activity_id = entry.get(_ACTIVITY_ID_KEY)
    if isinstance(activity_id, str):
        problems += _activity_problems(record, activity_id, label)
    if _VALUE_KEY in entry and record.get(_VALUE_KEY) != entry[_VALUE_KEY]:
        problems.append(f"record value differs from info.yml: {label}")
    return problems
