"""Registry of sim_telarray parameters: types, units, file flags, configuration names and tables.

The registry (``resources/sim_telarray_parameters.yml``) describes each parameter that the
model exports to sim_telarray, keyed by its sim_telarray parameter name. Table-valued
parameters list their serialization contracts; the first contract whose columns match an
ECSV table is used.
"""

from functools import cache

from simtools.constants import SIM_TELARRAY_PARAMETER_REGISTRY
from simtools.io import ascii_handler

_CONTRACT_KEYS = ("table_format", "columns", "row_sort_keys", "float_format", "write_comments")
_META_PARAMETER_SOURCE = "model_parameter"


@cache
def _registry():
    """Return the registry entries keyed by sim_telarray parameter name."""
    return ascii_handler.collect_data_from_file(file_name=SIM_TELARRAY_PARAMETER_REGISTRY)


def _entry(name):
    """Return one registry entry."""
    try:
        return _registry()[name]
    except KeyError as exc:
        raise KeyError(f"sim_telarray parameter {name!r} is not in the registry") from exc


def exported_parameter(name):
    """Return the sim_telarray type, unit and file flag of an exported parameter.

    Parameters
    ----------
    name : str
        sim_telarray parameter name.

    Returns
    -------
    tuple
        ``(type, unit, file)``; ``unit`` is ``None`` when the parameter has no unit.
    """
    entry = _entry(name)
    if "type" not in entry:
        raise KeyError(f"sim_telarray parameter {name!r} has no exported type")
    return entry["type"], entry.get("unit"), bool(entry.get("file", False))


def config_name(name):
    """Return the sim_telarray configuration name of a parameter (``None`` if it has none)."""
    return _registry().get(name, {}).get("config_name")


def default_values():
    """Return the sim_telarray defaults of the parameters that declare one.

    Returns
    -------
    dict
        Defaults keyed by sim_telarray configuration name.
    """
    return {
        entry["config_name"]: entry["default"]
        for entry in _registry().values()
        if "default" in entry
    }


def meta_parameter_mode(name):
    """Return the sim_telarray metadata mode (``add``, ``set``) of a parameter, or ``None``."""
    return _registry().get(name, {}).get("meta_mode")


def metadata_definitions():
    """Return the sim_telarray metadata definitions derived from the model parameters.

    Returns
    -------
    dict
        Definitions keyed by sim_telarray configuration name.
    """
    definitions = {}
    for entry in _registry().values():
        if "meta_mode" not in entry:
            continue
        definitions[entry["config_name"]] = {
            "name": entry["config_name"],
            "scope": entry["scope"],
            "mode": entry["meta_mode"],
            "source_type": _META_PARAMETER_SOURCE,
            "value_schema": entry["value_schema"],
            **({"description": entry["description"]} if "description" in entry else {}),
        }
    return definitions


def incompatible_tags(table_format):
    """Return the sim_telarray builds that cannot serialize a table format."""
    for entry in _registry().values():
        for contract in entry.get("tables", []):
            if contract["table_format"] == table_format:
                return contract.get("incompatible_tags", [])
    return []


def _allowed_columns(contract):
    """Return the columns a contract accepts."""
    allowed = set(contract.get("allowed_columns", contract["columns"]))
    return allowed | set(contract.get("optional_columns", []))


def _matches(contract, columns):
    """Return whether a table with the given columns satisfies a contract."""
    return set(contract["columns"]) <= set(columns) <= _allowed_columns(contract)


def table_contract(name, table_columns):
    """Return the sim_telarray table serialization contract of a table parameter.

    Parameters
    ----------
    name : str
        sim_telarray parameter name.
    table_columns : list of str
        Column names of the table to serialize.

    Returns
    -------
    dict
        Serialization contract with ``table_format``, ``units`` and ``incompatible_tags``
        (when declared).
    """
    for contract in _entry(name).get("tables", []):
        if _matches(contract, table_columns):
            missing = sorted({*_CONTRACT_KEYS, "units"} - set(contract))
            if missing:
                raise ValueError(f"Serialization contract of {name} is incomplete: {missing}")
            return dict(contract)
    raise ValueError(f"{name}: no sim_telarray table format matches the columns {table_columns}")
