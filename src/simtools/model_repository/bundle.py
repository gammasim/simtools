"""Resolved parameters of one production table, in memory or read from a bundle directory.

A bundle holds the applicable records of one element (telescope, design, light source, site
or ``global``) after design inheritance: ``{path: {value, parameter_version, owner,
schema_version}}``. Table references in values are bundle-relative (``assets/...``) or
absolute file paths (in-memory overrides).
"""

import json
from pathlib import Path

from astropy.table import Table

TABLE_KEY = "table"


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

    @classmethod
    def from_directory(cls, directory):
        """Read a bundle written as ``model.json`` plus ``assets/``."""
        directory = Path(directory)
        model = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        return cls(
            model_version=model.get("model_version"),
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

    def set_value(self, path, value, parameter_version=None):
        """Replace the value of a resolved path in memory."""
        record = dict(self.parameters[path])
        record["value"] = value
        if parameter_version is not None:
            record["parameter_version"] = parameter_version
        self.parameters = {**self.parameters, path: record}
