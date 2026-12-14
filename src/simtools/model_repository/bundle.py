"""Resolved parameters of one production table, in memory or read from a bundle directory.

A bundle holds the applicable records of one element (telescope, design, light source, site
or ``global``) after design inheritance: ``{path: {value, parameter_version, owner,
schema_version}}``. Table references in values are bundle-relative (``assets/...``) or
absolute file paths (in-memory overrides).
"""

import json
from pathlib import Path

from astropy.table import Table
from packaging.version import Version

TABLE_KEY = "table"
BUNDLE_FORMAT = "ctao.simulation-model.resolved"
BUNDLE_FORMAT_VERSION = "1.0.0"
MODEL_FILE_NAME = "model.json"
ASSET_DIRECTORY = "assets"


def field_value(value, field, default=None):
    """Return the node at a dotted field path below a record value (``default`` when absent)."""
    node = value
    for key in field.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


class Bundle:
    """Resolved parameters of one element with access to their table assets.

    Parameters
    ----------
    model_version : str
        Production model version.
    instrument : str
        Production table name (element).
    parameters : dict
        ``{path: record}``; each record has ``value``, ``parameter_version``, ``owner`` and
        ``schema_version``.
    read_asset : callable
        Returns the bytes of a bundle-relative asset path.
    design : str or None
        Design the element inherits from.
    absent : list of str, optional
        Paths cleared by an explicit ``null`` after inheritance.
    """

    def __init__(self, model_version, instrument, parameters, read_asset, design=None, absent=()):
        """Create a bundle."""
        self.model_version = model_version
        self.instrument = instrument
        self.design = design
        self.parameters = parameters
        self.absent = list(absent)
        self._read_asset = read_asset
        self._extra_assets = {}

    @classmethod
    def from_directory(cls, directory):
        """Read a bundle written as ``model.json`` plus ``assets/``.

        Raises
        ------
        ValueError
            If the format, its major format version or the model version is missing or
            does not match the bundle format written by simtools.
        """
        directory = Path(directory)
        model = json.loads((directory / MODEL_FILE_NAME).read_text(encoding="utf-8"))
        if model.get("format") != BUNDLE_FORMAT:
            raise ValueError(
                f"{directory}: unsupported bundle format {model.get('format')!r} "
                f"(expected {BUNDLE_FORMAT!r})"
            )
        format_version = str(model.get("format_version") or "")
        if not format_version or (
            Version(format_version).major != Version(BUNDLE_FORMAT_VERSION).major
        ):
            raise ValueError(
                f"{directory}: unsupported bundle format version {format_version!r} "
                f"(major version of {BUNDLE_FORMAT_VERSION} required)"
            )
        if not model.get("model_version"):
            raise ValueError(f"{directory}: bundle has no model_version")
        return cls(
            model_version=model["model_version"],
            instrument=model["instrument"],
            parameters=model["parameters"],
            read_asset=lambda relative: (directory / relative).read_bytes(),
            design=model.get("design"),
            absent=model.get("absent", []),
        )

    def has(self, path):
        """Return whether a path is resolved for this element."""
        return path in self.parameters

    def record(self, path):
        """Return the record of a path (raises KeyError when absent)."""
        return self.parameters[path]

    def value(self, path, default=None):
        """Return the record value of a path, or ``default`` when absent."""
        record = self.parameters.get(path)
        return default if record is None else record["value"]

    def parameter_version(self, path):
        """Return the parameter version of a path."""
        return self.parameters[path]["parameter_version"]

    def table_bytes(self, reference):
        """Return the bytes of a table reference (bundle-relative or absolute path)."""
        if Path(reference).is_absolute():
            return Path(reference).read_bytes()
        if reference in self._extra_assets:
            return self._extra_assets[reference]
        return self._read_asset(reference)

    def table_text(self, path, field=TABLE_KEY):
        """Return the ECSV text of the table referenced at a dotted field of a path's value.

        ``field`` is the dotted path of the table reference below the record value
        (``"table"`` for a top-level table, ``"shaping.table"`` for a nested one).
        """
        reference = field_value(self.value(path), field)
        if not isinstance(reference, str):
            raise KeyError(f"{path} does not reference a table in field '{field}'")
        return self.table_bytes(reference).decode("utf-8")

    def table(self, path, field=TABLE_KEY):
        """Return the table referenced at a dotted field of a path's value as an astropy Table."""
        return Table.read(self.table_text(path, field).splitlines(), format="ascii.ecsv")

    def set_value(self, path, value, parameter_version=None, owner=None):
        """Replace the value of a resolved path in memory.

        ``owner``, if given, becomes the element that owns the record.
        """
        record = dict(self.parameters[path])
        record["value"] = value
        if parameter_version is not None:
            record["parameter_version"] = parameter_version
        if owner is not None:
            record["owner"] = owner
        self.parameters = {**self.parameters, path: record}

    def select_record(self, path, record, assets):
        """Replace the resolved record of a path by another stored record version.

        ``record`` has ``value``, ``parameter_version``, ``owner`` and ``schema_version``;
        ``assets`` holds the bytes of its bundle-relative table references.
        """
        self.parameters = {**self.parameters, path: dict(record)}
        self._extra_assets = {**self._extra_assets, **assets}

    def write(self, directory):
        """
        Write the bundle as ``model.json`` plus ``assets/`` into a new directory.

        Every table reference is copied into ``assets/<owner>/<path>/`` and rewritten to that
        bundle-relative location, so the written bundle is self-contained (in-memory overrides
        with absolute table files included).

        Parameters
        ----------
        directory : str or Path
            New directory (must not exist).

        Returns
        -------
        Path
            The bundle directory.
        """
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(f"Bundle output must be a new directory: {directory}")
        directory.mkdir(parents=True)
        parameters = {}
        for path, record in sorted(self.parameters.items()):
            copies = {}
            value = _relocate_tables(record["value"], record["owner"], path, copies)
            parameters[path] = {**record, "value": value}
            for relative, reference in copies.items():
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.table_bytes(reference))
        document = {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "model_version": self.model_version,
            "instrument": self.instrument,
            "design": self.design,
            "parameters": parameters,
            "absent": self.absent,
        }
        (directory / MODEL_FILE_NAME).write_text(
            json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return directory


def _relocate_tables(node, owner, path, copies):
    """Return a copy of a record value whose table references are bundle-relative.

    ``copies`` collects ``{bundle-relative path: original reference}`` for every table.
    """
    if isinstance(node, dict):
        result = {}
        for key, item in node.items():
            if key == TABLE_KEY and isinstance(item, str):
                result[key] = _relocated_reference(item, owner, path, copies)
            else:
                result[key] = _relocate_tables(item, owner, path, copies)
        return result
    if isinstance(node, list):
        return [_relocate_tables(item, owner, path, copies) for item in node]
    return node


def _relocated_reference(reference, owner, path, copies):
    """Return the bundle-relative location of one table reference."""
    if reference.startswith(f"{ASSET_DIRECTORY}/"):
        relative = reference
    else:
        relative = f"{ASSET_DIRECTORY}/{owner}/{path}/{Path(reference).name}"
    copies[relative] = reference
    return relative
