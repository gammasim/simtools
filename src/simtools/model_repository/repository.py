"""Read the simulation model and resolve production tables to bundles.

Resolution: design inheritance, explicit ``null`` masks and owner attribution. Bundles are
``model.json`` (format ``simulation-model.resolved``) plus copies of the referenced assets.

Storage layout (relative to the repository root that contains ``simulation-models/``)::

    simulation-models/productions/<model_version>/<name>.json
    simulation-models/releases/<model_version>.json
    simulation-models/model_parameters/<owner>/<dotted/path>/<leaf>-<version>.json
"""

from __future__ import annotations

import copy
import json
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.version import Version

from simtools.data_model import model_schema
from simtools.model_repository.bundle import (
    BUNDLE_FORMAT,
    BUNDLE_FORMAT_VERSION,
    Bundle,
)
from simtools.model_repository.storage import DirectoryStorage, GitStorage

MODEL_ROOT = "simulation-models"
GLOBAL_TABLE = "global"
_TABLE_KEY = "table"
# Telescope site from the instrument name (e.g. LSTN-01 -> North, MSTS-01 -> South).
_NAME_SITE = re.compile(r"^[A-Z]{3}([NS])[-_]")
_SITE_BY_NAME_LETTER = {"N": "OBS-North", "S": "OBS-South"}
# Telescope site from telescope.position (ground.site).
_SITE_BY_POSITION = {"North": "OBS-North", "South": "OBS-South"}


class ModelRepositoryError(ValueError):
    """The model is incomplete or inconsistent, or a bundle cannot be written."""


@dataclass(frozen=True)
class ResolvedModel:
    """Resolved parameters of one production table.

    Attributes
    ----------
    model_version : str
        Production model version.
    instrument : str
        Production table name.
    design : str or None
        Design production table the table inherits from.
    parameters : dict
        Resolved, applicable leaves: ``{path: {value, parameter_version, owner,
        schema_version}}``. Table references in ``value`` are bundle-relative paths.
    absent : list of str
        Paths cleared by an explicit ``null`` after inheritance (sorted).
    assets : dict
        Bundle-relative asset path to storage path (repository-relative).
    """

    model_version: str
    instrument: str
    design: str | None
    parameters: dict[str, dict[str, Any]]
    absent: list[str]
    assets: dict[str, str]


def _safe_segment(value: Any) -> bool:
    """Return whether a value is a single safe path segment (validate.safe_segment)."""
    return (
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
    )


def _flatten(node: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], str | None]:
    """Flatten a nested parameter tree into ``{path: version or None}`` (validate.flatten)."""
    if isinstance(node, dict):
        result: dict[tuple[str, ...], str | None] = {}
        for key, value in node.items():
            if not _safe_segment(key):
                raise ModelRepositoryError(f"invalid path component below {'.'.join(path)}")
            result.update(_flatten(value, (*path, key)))
        return result
    if path and (isinstance(node, str) or node is None):
        return {path: node}
    raise ModelRepositoryError(
        f"selection at {'.'.join(path) or '<root>'} must be a version string, null, or namespace"
    )


def _check_path_conflicts(selection: dict[tuple[str, ...], Any], name: str) -> None:
    """Reject a leaf that is also a namespace of another leaf (validate._check_path_conflicts)."""
    paths = set(selection)
    for path in paths:
        for length in range(1, len(path)):
            if path[:length] in paths:
                raise ModelRepositoryError(f"{name}: parameter path conflicts at {'.'.join(path)}")


def _rewrite(node: Any, owner: str, dotted: str, folder: str, copies: dict[str, str]) -> Any:
    """Rewrite ``"table": <file>`` to ``assets/<owner>/<dotted>/<file>`` and record the copy."""
    if isinstance(node, dict):
        result = {}
        for key, item in node.items():
            if key == _TABLE_KEY and isinstance(item, str):
                if "/" in item or "\\" in item or item in {"", ".", ".."}:
                    raise ModelRepositoryError(f"unsafe asset name {item!r} in {owner}:{dotted}")
                relative = f"assets/{owner}/{dotted}/{item}"
                copies[relative] = f"{folder}/{item}"
                result[key] = relative
            else:
                result[key] = _rewrite(item, owner, dotted, folder, copies)
        return result
    if isinstance(node, list):
        return [_rewrite(item, owner, dotted, folder, copies) for item in node]
    return node


def _encode(data: dict[str, Any]) -> bytes:
    """Encode model.json (sorted keys, two-space indent, trailing newline)."""
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


class ModelRepository:
    """Read-only access to the simulation model through a storage implementation."""

    def __init__(self, storage, source_config=None, validate=True):
        """Create a repository from storage whose root contains ``simulation-models/``.

        ``source_config`` is the serializable source selection (for worker processes).
        ``validate`` enforces the descriptors (selection rules, required parameters) on every
        resolved model.
        """
        self._storage = storage
        self._validate = validate
        self.source_config = source_config
        self._tables: dict[tuple[str, str], dict[str, Any]] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._selections: dict[tuple[str, str], dict[tuple[str, ...], tuple[str | None, str]]] = {}
        self._bundles: dict[tuple[str, str], Bundle] = {}

    @classmethod
    def from_files(cls, path, validate=True):
        """Create a repository from a checkout directory or the ``simulation-models`` directory.

        Parameters
        ----------
        path : str or Path
            Either the directory containing ``simulation-models/`` or the
            ``simulation-models`` directory itself.
        validate : bool
            Enforce the descriptors on every resolved model.
        """
        root = Path(path).expanduser().resolve()
        if _is_model_directory(root / MODEL_ROOT):
            storage = DirectoryStorage(root)
        elif root.name == MODEL_ROOT and _is_model_directory(root):
            storage = DirectoryStorage(root.parent)
        else:
            raise FileNotFoundError(
                f"No simulation model found at {root} "
                f"(expected {MODEL_ROOT}/productions and {MODEL_ROOT}/model_parameters)"
            )
        return cls(storage, {"path": str(root)}, validate)

    @classmethod
    def from_git(cls, repository_path, revision, object_store=None, validate=True):
        """Create a repository from one immutable revision of a local Git checkout."""
        return cls(
            GitStorage(repository_path, revision, object_store=object_store),
            {"repository": str(repository_path), "revision": revision},
            validate,
        )

    @property
    def source_name(self):
        """Return the storage's user-facing identity."""
        return self._storage.name

    def model_versions(self):
        """Return production model versions, sorted by version number."""
        prefix = PurePosixPath(MODEL_ROOT, "productions")
        versions = {
            PurePosixPath(path).relative_to(prefix).parts[0]
            for path in self._list(prefix.as_posix())
            if len(PurePosixPath(path).relative_to(prefix).parts) > 1
        }
        return sorted(versions, key=Version)

    def production_table_names(self, model_version):
        """Return the production table names (instruments, designs, sites, global) of a version."""
        folder = self._production_folder(model_version)
        return sorted(
            PurePosixPath(path).stem
            for path in self._list(folder)
            if posixpath.dirname(path) == folder and path.endswith(".json")
        )

    def release_info(self, model_version):
        """Return the release record of a production version, or None when there is none.

        The record is the JSON object stored in ``simulation-models/releases/<version>.json``.
        Its keys are ``model_version``, ``model_update``, ``model_version_history``,
        ``model_status`` and ``description``.

        Parameters
        ----------
        model_version : str
            Production model version.

        Returns
        -------
        dict or None
            Release record of the version, or None if the version has no release file.
        """
        model_version = str(model_version)
        if not _safe_segment(model_version):
            raise ModelRepositoryError(f"unsafe production model version {model_version!r}")
        path = f"{MODEL_ROOT}/releases/{model_version}.json"
        if not self._exists(path):
            return None
        return self._read_json(path)

    def production_table(self, model_version, name):
        """Return a copy of one production table as stored (identity checked)."""
        return copy.deepcopy(self._table(str(model_version), str(name)))

    def resolve(self, model_version, name):
        """Resolve a production table to its applicable parameters, assets and absent paths.

        Parameters
        ----------
        model_version : str
            Production model version.
        name : str
            Production table name (instrument, design, site or ``global``).

        Returns
        -------
        ResolvedModel

        Raises
        ------
        ValueError
            If the resolved values violate the descriptors (selection rules, required parameters).
        """
        model_version, name = str(model_version), str(name)
        table = self._table(model_version, name)
        parameters: dict[str, dict[str, Any]] = {}
        absent: list[str] = []
        assets: dict[str, str] = {}
        for path, (version, owner) in sorted(self._selection(model_version, name).items()):
            dotted = ".".join(path)
            if version is None:
                absent.append(dotted)
                continue
            parameters[dotted], copies = self._load_record(owner, path, version)
            assets.update(copies)
        if self._validate:
            model_schema.validate_resolved_model(
                {path: record["value"] for path, record in parameters.items()}
            )
        # Sorted as strings (tuple order differs for names with '-').
        return ResolvedModel(
            model_version=model_version,
            instrument=name,
            design=table.get("design"),
            parameters=parameters,
            absent=sorted(absent),
            assets=assets,
        )

    def resolve_record_version(self, owner, record_path, version):
        """Return one stored record version of an element, as the production would select it.

        Parameters
        ----------
        owner : str
            Element holding the record (``LSTN-01``, ``LSTN-design``, ``OBS-North``, ...).
        record_path : str
            Dotted record path (e.g. ``telescope.camera.signal_chain.pulse_shape``).
        version : str
            Stored parameter version (e.g. ``2.0.0``).

        Returns
        -------
        tuple[dict, dict]
            The resolved record (``value``, ``parameter_version``, ``owner``,
            ``schema_version``; table references are bundle-relative) and the bytes of its
            table assets by bundle-relative path.

        Raises
        ------
        ModelRepositoryError
            If the record version is not stored for the owner or is invalid.
        """
        record, copies = self._load_record(owner, tuple(record_path.split(".")), str(version))
        return record, {
            relative: self._storage.read_bytes(source) for relative, source in copies.items()
        }

    def _load_record(self, owner, path, version):
        """Return ``(resolved record, {asset path: repository path})`` of a stored record."""
        record_path = self._record_path(owner, path, version)
        record = self._record(record_path)
        if "value" not in record or "schema_version" not in record:
            raise ModelRepositoryError(f"{record_path}: record is missing schema_version or value")
        copies: dict[str, str] = {}
        value = _rewrite(
            record["value"], owner, ".".join(path), posixpath.dirname(record_path), copies
        )
        return {
            "value": value,
            "parameter_version": version,
            "owner": owner,
            "schema_version": record["schema_version"],
        }, copies

    def bundle(self, model_version, name):
        """Return the resolved parameters of a production table as an in-memory bundle.

        Bundles are cached per repository; callers that modify a bundle must copy it first
        (see ``copy.deepcopy``).
        """
        key = (str(model_version), str(name))
        if key not in self._bundles:
            resolved = self.resolve(*key)
            assets = dict(resolved.assets)

            def read_asset(relative):
                if relative not in assets:
                    raise ModelRepositoryError(f"{key[1]}: unknown asset {relative}")
                return self._storage.read_bytes(assets[relative])

            self._bundles[key] = Bundle(
                model_version=resolved.model_version,
                instrument=resolved.instrument,
                parameters=resolved.parameters,
                read_asset=read_asset,
                design=resolved.design,
                absent=resolved.absent,
            )
        return self._bundles[key]

    def site_of(self, model_version, element):
        """Return the site production table (``OBS-North`` or ``OBS-South``) of a telescope."""
        return self._site_for_telescope(str(element), self.resolve(model_version, element))

    def write_bundle(self, model_version, name, output_dir):
        """Write one self-contained bundle (``model.json`` and assets) into a new directory.

        Parameters
        ----------
        model_version : str
            Production model version.
        name : str
            Production table name.
        output_dir : str or Path
            New directory to create; it must not exist.

        Returns
        -------
        Path
            The bundle directory.
        """
        return self._write(self.resolve(model_version, name), Path(output_dir))

    def write_telescope_bundles(self, model_version, telescope, output_dir):
        """Write the telescope, its site and the global bundle into ``output_dir/<name>/``.

        The site is ``OBS-North`` or ``OBS-South``. It is taken from the resolved
        ``telescope.position`` (``ground.site``, ``North``/``South``); the N/S letter in the
        telescope name (e.g. ``LSTN-01``) must agree when present, otherwise an error is raised.

        Parameters
        ----------
        model_version : str
            Production model version.
        telescope : str
            Telescope production table name (instrument).
        output_dir : str or Path
            Parent directory; the bundles are written to new subdirectories.

        Returns
        -------
        dict
            ``{"telescope": Path, "site": Path, "global": Path}`` (bundle directories).
        """
        model_version, telescope = str(model_version), str(telescope)
        site = self._site_for_telescope(telescope, self.resolve(model_version, telescope))
        names = {"telescope": telescope, "site": site, "global": GLOBAL_TABLE}
        output_dir = Path(output_dir)
        targets = {}
        for role, name in names.items():
            target = output_dir / name
            if target.exists():
                raise ModelRepositoryError(f"output must be a new directory: {target}")
            targets[role] = target
        for role, name in names.items():
            self._write(self.resolve(model_version, name), targets[role])
        return targets

    @staticmethod
    def _site_for_telescope(telescope, resolved):
        """Return the site production table of a telescope (see write_telescope_bundles)."""
        position = resolved.parameters.get("telescope.position", {}).get("value")
        position_sites = {}
        if isinstance(position, dict):
            for coordinate_system in ("ground", "utm"):
                coordinates = position.get(coordinate_system)
                if isinstance(coordinates, dict) and coordinates.get("site") is not None:
                    site = coordinates["site"]
                    if site not in _SITE_BY_POSITION:
                        raise ModelRepositoryError(
                            f"{telescope}: unknown telescope.position {coordinate_system} "
                            f"site {site!r}"
                        )
                    position_sites[coordinate_system] = _SITE_BY_POSITION[site]
        match = _NAME_SITE.match(telescope)
        from_name = _SITE_BY_NAME_LETTER[match.group(1)] if match else None
        if from_name is not None:
            position_sites["name"] = from_name
        if not position_sites:
            raise ModelRepositoryError(f"cannot determine the site of telescope {telescope}")
        if len(set(position_sites.values())) > 1:
            raise ModelRepositoryError(
                f"{telescope}: sites disagree between telescope.position and the name: "
                + ", ".join(f"{source}={site}" for source, site in position_sites.items())
            )
        return next(iter(position_sites.values()))

    def _write(self, resolved, output):
        """Write a resolved model as a bundle; the output directory must not exist."""
        if output.exists():
            raise ModelRepositoryError(f"output must be a new directory: {output}")
        output.mkdir(parents=True)
        for relative, source in sorted(resolved.assets.items()):
            try:
                data = self._storage.read_bytes(source)
            except FileNotFoundError as exc:
                raise ModelRepositoryError(f"missing asset {source}") from exc
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        document = {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "model_version": resolved.model_version,
            "instrument": resolved.instrument,
            "design": resolved.design,
            "parameters": resolved.parameters,
            "absent": resolved.absent,
        }
        model_schema.validate_envelope(document, "resolved_bundle.schema.yml")
        (output / "model.json").write_bytes(_encode(document))
        return output

    def _production_folder(self, model_version):
        """Return the repository-relative production folder of a version (safe names only)."""
        model_version = str(model_version)
        if not _safe_segment(model_version):
            raise ModelRepositoryError(f"unsafe production model version {model_version!r}")
        return f"{MODEL_ROOT}/productions/{model_version}"

    def _table(self, model_version, name):
        """Return one production table (not copied; internal use only)."""
        if not _safe_segment(name):
            raise ModelRepositoryError(f"unsafe production table name {name!r}")
        key = (model_version, name)
        if key not in self._tables:
            path = f"{self._production_folder(model_version)}/{name}.json"
            data = self._read_json(path)
            if (
                data.get("production_table_name") != name
                or data.get("model_version") != model_version
            ):
                raise ModelRepositoryError(f"{path}: production table identity/version mismatch")
            if not isinstance(data.get("parameters"), dict):
                raise ModelRepositoryError(f"{path}: parameters must be an object")
            self._tables[key] = data
        return self._tables[key]

    def _selection(self, model_version, name, chain=()):
        """Return ``{path: (version or None, owner)}`` with design inheritance applied."""
        key = (model_version, name)
        if key in self._selections:
            return self._selections[key]
        if name in chain:
            raise ModelRepositoryError("design inheritance cycle: " + " -> ".join((*chain, name)))
        table = self._table(model_version, name)
        result: dict[tuple[str, ...], tuple[str | None, str]] = {}
        design = table.get("design")
        if design is not None:
            if not _safe_segment(design):
                raise ModelRepositoryError(f"{name}: design must name one production table")
            try:
                result.update(self._selection(model_version, design, (*chain, name)))
            except ModelRepositoryError as exc:
                raise ModelRepositoryError(
                    f"{name}: cannot resolve design {design!r}: {exc}"
                ) from exc
        for path, version in _flatten(table["parameters"]).items():
            if self._validate and version is None:
                model_schema.validate_value(".".join(path), None)
            result[path] = (version, name)
        _check_path_conflicts(result, name)
        self._selections[key] = result
        return result

    def _record_path(self, owner, path, version):
        """Return the repository path of a parameter record (validate.record_path)."""
        if not _safe_segment(owner) or not _safe_segment(version):
            raise ModelRepositoryError(f"unsafe record {owner}:{'.'.join(path)}@{version}")
        folder = "/".join([MODEL_ROOT, "model_parameters", owner, *path])
        expected = f"{folder}/{path[-1]}-{version}.json"
        if not self._exists(expected):
            raise ModelRepositoryError(
                f"missing record {owner}:{'.'.join(path)}@{version} (expected {expected})"
            )
        return expected

    def _record(self, path):
        """Return a parameter record (cached; callers must not modify it)."""
        if path not in self._records:
            record = self._read_json(path)
            if self._validate:
                try:
                    model_schema.validate_envelope(record, "record.schema.yml")
                except ValueError as exc:
                    raise ModelRepositoryError(f"{path}: invalid record: {exc}") from exc
            self._records[path] = record
        return self._records[path]

    def _read_json(self, path):
        """Read a repository JSON object."""
        try:
            value = json.loads(self._storage.read_bytes(path).decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelRepositoryError(f"cannot read {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ModelRepositoryError(f"{path} must contain a JSON object")
        return value

    def _list(self, prefix):
        """List repository files below a prefix; an absent prefix has no files."""
        try:
            return self._storage.iter_files(prefix)
        except FileNotFoundError:
            return []

    def _exists(self, path):
        """Return whether a repository file exists."""
        return self._storage.exists(path)


def _is_model_directory(path):
    """Return whether a directory holds productions and model parameters."""
    return (path / "productions").is_dir() and (path / "model_parameters").is_dir()
