"""Convert the resolved model of an instrument, its site and the global records into sim_telarray.

Input are bundles (:class:`simtools.model_repository.bundle.Bundle`, or bundle directories)
of the instrument, its site and the global records. Output are sim_telarray parameter
entries and the ECSV tables that file parameters reference. Each entry carries its sim_telarray
value, unit, type and file flag, and its provenance (model path, parameter version, owner).
sim_telarray names, types, units and table contracts come from
:mod:`simtools.model.sim_telarray_registry`.

Conventions:

- Model quantities are converted to the sim_telarray unit of each parameter.
- Named model values are converted to sim_telarray integer codes, lists and sentinels as
  documented next to each mapping.

sim_telarray references used for the inverse conventions:

- ``common/sim_config.c``: ``fadc_max_sum`` is applied only when
  ``0 < limit <= max_signal * sum_bins``; the sim_telarray "no limit" value is 16777215.
- ``common/sim_config.c``: a negative ``fadc_lg_*`` value inherits the high-gain value.
- ``common/sim_signal.c``: digital-sum trigger inputs are not used by analog-sum or
  majority triggers and vice versa.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from astropy.table import Column, Table

from simtools.model import sim_telarray_registry
from simtools.model_repository.bundle import Bundle, field_value

# Unit conversions between model and sim_telarray units: (model, sim_telarray) -> factor.
_CONVERSIONS: dict[tuple[str, str], float] = {
    ("m", "cm"): 100.0,
    ("cm", "m"): 0.01,
    ("GHz", "MHz"): 1000.0,
    ("MHz", "GHz"): 0.001,
    ("count", "ct"): 1.0,
    ("ct", "count"): 1.0,
    ("\u00b5T", "uT"): 1.0,
    ("MB", "Mbyte"): 1.0,
    ("1/(sr*ns*cm**2)", "1 / (ns sr cm2)"): 1.0,
    ("g/cm2", "g / cm2"): 1.0,
}

SITE_NAMES = {"OBS-North": "North", "OBS-South": "South"}

TRIGGER_TYPE_NAMES = {
    "majority": "Majority",
    "analog_sum": "AnalogSum",
    "digital_sum": "DigitalSum",
}

_FACET_COLUMNS = [
    "mirror_x",
    "mirror_y",
    "mirror_diameter",
    "focal_length",
    "shape_type",
    "mirror_z",
    "mirror_panel_id",
]
_MEMBER_COLUMNS = ["group_id", "member_order", "pixel_order", "pixel_id", "required"]


class ModelExportError(ValueError):
    """The model bundle cannot be converted without guessing."""


# ----------------------------------------------------------------------------
# Bundle access
# ----------------------------------------------------------------------------


def load_bundle(source):
    """Return a bundle from a :class:`Bundle` or a bundle directory."""
    return source if isinstance(source, Bundle) else Bundle.from_directory(source)


def bundle_table_text(bundle, path, field="table"):
    """Return the ECSV text of the table referenced below a path's record value.

    ``field`` is the dotted path of the table reference below the record value.
    """
    if not isinstance(field_value(bundle.value(path), field), str):
        raise ModelExportError(f"{path} does not reference a table")
    return bundle.table_text(path, field)


# ----------------------------------------------------------------------------
# Value helpers
# ----------------------------------------------------------------------------


def convert_unit(value, source_unit, target_unit):
    """Convert a number from a model to a sim_telarray unit."""
    if value is None or source_unit in (None, target_unit) or target_unit is None:
        return value
    key = (source_unit, target_unit)
    if key not in _CONVERSIONS:
        raise ModelExportError(f"no conversion from {source_unit!r} to {target_unit!r}")
    return float(value) * _CONVERSIONS[key]


def quantity_value(node, target_unit=None):
    """Return the number of a model quantity node in the sim_telarray unit."""
    if node is None:
        return None
    if not isinstance(node, dict) or "value" not in node:
        raise ModelExportError(f"expected a quantity with a value, got {node!r}")
    return convert_unit(node["value"], node.get("unit"), target_unit)


def raw_value(node):
    """Return the scalar of a node that is either ``{"value": x}`` or a bare value."""
    if isinstance(node, dict) and "value" in node:
        return node["value"]
    return node


def sim_telarray_unit(name):
    """Return the sim_telarray unit of an exported parameter (``None`` for lists and no unit)."""
    unit = sim_telarray_registry.exported_parameter(name)[1]
    return unit if isinstance(unit, str) else None


def _cast(sim_telarray_type, value):
    """Cast a value to the sim_telarray record type."""
    if value is None:
        return None
    if isinstance(value, list):
        return [_cast(sim_telarray_type, item) for item in value]
    if sim_telarray_type.startswith(("int", "uint")):
        return round(float(value))
    if sim_telarray_type == "float64":
        return float(value)
    if sim_telarray_type == "boolean":
        return bool(value)
    return value


def _shape_code(shape_type, rotation=0.0):
    """Return the sim_telarray geometry code of a named shape (codes.shape inverse)."""
    if shape_type == "circle":
        return 0
    if shape_type == "square":
        return 2
    if shape_type == "hexagon":
        angle = float(rotation or 0.0) % 60.0
        if abs(angle) < 1e-9:
            return 3
        if abs(angle - 30.0) < 1e-9:
            return 1
        raise ModelExportError(f"hexagon rotation {rotation!r} has no sim_telarray code")
    raise ModelExportError(f"unknown shape type {shape_type!r}")


def shape_code_from_node(node):
    """Return the code of a model shape node ``{type, rotation}``."""
    rotation = quantity_value(node.get("rotation")) if node.get("rotation") else 0.0
    return _shape_code(node["type"], rotation)


PIXEL_ORIENTATION_CODES = {
    "focal_surface_normal": 0,
    "optical_axis": 1,
    "module_focal_surface_normal": 2,
    "module_optical_axis": 3,
}

ZERO_CLIPPING_CODES = {"none": 0, "after_shaping": 1, "after_presummation": -1}


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def _read_ecsv(text):
    return Table.read(text.splitlines(), format="ascii.ecsv")


def _write_ecsv(table):
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue()


def facets_table(text):
    """Canonical facets to sim_telarray mirror list (shape codes, source row order, no facet_id)."""
    table = _read_ecsv(text)
    out = Table()
    for name in ("mirror_x", "mirror_y", "mirror_diameter", "focal_length"):
        out[name] = table[name]
    codes = [
        _shape_code(str(shape), rotation)
        for shape, rotation in zip(table["shape"], table["shape_rotation"])
    ]
    out["shape_type"] = Column(codes, name="shape_type", dtype="int64")
    out["mirror_z"] = table["mirror_z"]
    out["mirror_panel_id"] = table["mirror_panel_id"]
    if list(out.colnames) != _FACET_COLUMNS:
        raise ModelExportError(f"facet columns {out.colnames} do not match the sim_telarray list")
    return _write_ecsv(out)


def trigger_groups_table(text):
    """Canonical groups to sim_telarray groups with explicit multiplicity (use_default = 0)."""
    table = _read_ecsv(text)
    group_ids = [int(value) for value in table["group_id"]]
    out = Table()
    out["group_id"] = Column(group_ids, dtype="int64")
    out["group_order"] = Column(group_ids, dtype="int64")
    out["kind"] = Column([str(kind) for kind in table["kind"]], dtype=str)
    out["use_default_multiplicity"] = Column([0] * len(group_ids), dtype="int64")
    out["multiplicity"] = Column([int(value) for value in table["multiplicity"]], dtype="int64")
    return _write_ecsv(out)


def trigger_members_table(text):
    """Canonical members (head and presummed roles) to sim_telarray member_order/pixel_order."""
    table = _read_ecsv(text)
    rows = [
        (int(g), int(m), str(role), int(p), bool(req))
        for g, m, role, p, req in zip(
            table["group_id"],
            table["member_id"],
            table["role"],
            table["pixel_id"],
            table["required"],
        )
    ]
    rows.sort(key=lambda row: (row[0], row[1], row[2] != "head", row[3]))
    pixel_order: dict[tuple[int, int], int] = {}
    out_rows = []
    for group_id, member_id, role, pixel_id, required in rows:
        key = (group_id, member_id)
        order = 0 if role == "head" else pixel_order.get(key, 0) + 1
        pixel_order[key] = order
        out_rows.append((group_id, member_id, order, pixel_id, int(required and role == "head")))
    out = Table(rows=out_rows, names=_MEMBER_COLUMNS, dtype=["int64"] * 5)
    return _write_ecsv(out)


# ----------------------------------------------------------------------------
# Output collector
# ----------------------------------------------------------------------------


def _table_with_metadata(text, name, entry):
    """Return ECSV text with the sim_telarray parameter identity of a table."""
    table = _read_ecsv(text)
    table.meta.update(
        {
            "parameter_name": name,
            "parameter_version": entry["parameter_version"],
            "owner": entry["owner"],
        }
    )
    return _write_ecsv(table)


class Output:
    """Collects sim_telarray entries and table texts for one owner scope."""

    def __init__(self):
        self.parameters: dict[str, dict[str, Any]] = {}
        self.tables: dict[str, str] = {}

    def put(self, name, value, bundle, path, *, file=None):
        """Add one sim_telarray entry; ``path`` names the model record it comes from."""
        if name in self.parameters:
            raise ModelExportError(f"sim_telarray name {name!r} produced twice")
        sim_telarray_type, unit, is_file = sim_telarray_registry.exported_parameter(name)
        record = bundle.record(path)
        self.parameters[name] = {
            "file": is_file,
            "owner": record["owner"],
            "parameter_version": record["parameter_version"],
            "path": path,
            "type": sim_telarray_type,
            "unit": unit,
            "value": file if file is not None else _cast(sim_telarray_type, value),
        }

    def put_file(self, name, text, bundle, path, *, field="table"):
        """Add a file parameter and its ECSV table.

        ``field`` is the dotted path of the table reference below the record value.
        """
        reference = field_value(bundle.value(path), field)
        if not isinstance(reference, str):
            raise ModelExportError(f"{path} does not reference a table")
        file_name = Path(reference).name
        self.put(name, None, bundle, path, file=file_name)
        self.tables[file_name] = _table_with_metadata(text, name, self.parameters[name])


def merge_outputs(outputs):
    """Merge scope outputs into one parameter dictionary and table dictionary."""
    parameters: dict[str, dict[str, Any]] = {}
    tables: dict[str, str] = {}
    for output in outputs:
        duplicates = sorted(set(parameters) & set(output.parameters))
        if duplicates:
            raise ModelExportError(f"sim_telarray names produced in two scopes: {duplicates}")
        parameters.update(output.parameters)
        tables.update(output.tables)
    return parameters, tables
