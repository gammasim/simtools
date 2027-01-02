"""Build small, schema-valid tables for unit tests."""

from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

from simtools.constants import SCHEMA_PATH
from simtools.data_model.validate_data import DataValidator
from simtools.io import fits_stream_writer

REDUCED_EVENT_SCHEMAS = {
    "SHOWERS": "reduced_event_showers.schema.yml",
    "TRIGGERS": "reduced_event_triggers.schema.yml",
    "FILE_INFO": "reduced_event_file_info.schema.yml",
}
TRIGGER_HISTOGRAM_SCHEMAS = {
    "TRIGGER_HISTOGRAM_METADATA": "trigger_histogram_reference_metadata.schema.yml",
    "TRIGGER_HISTOGRAM_BINS": "trigger_histogram_reference_bins.schema.yml",
    "TRIGGER_TOPOLOGY_COUNTS": "trigger_histogram_topology_counts.schema.yml",
    "TRIGGER_SUBSET_HISTOGRAMS": "trigger_histogram_subset_histograms.schema.yml",
}


def reduced_event_tables(values=None, rows=1, seed=0):
    """Build schema-valid SHOWERS, TRIGGERS, and FILE_INFO tables."""
    return _build_tables(REDUCED_EVENT_SCHEMAS, values, rows, seed)


def write_reduced_event_file(file_path, simulated, triggered, telescope="LSTN-01"):
    """
    Write a reduced event file with given event counts in energy bins of 0.1 decades.

    The first bin starts at 1 TeV; the simulated range is 1 TeV to 10 TeV. Energies are
    at the logarithmic bin centers. Primary particles are protons.
    """
    energies = 10 ** (np.repeat(np.arange(len(simulated)), simulated) / 10 + 0.05)
    event_ids = np.arange(len(energies))
    first_ids = np.cumsum([0, *simulated[:-1]])
    triggered_ids = np.concatenate(
        [first + np.arange(count) for first, count in zip(first_ids, triggered)]
    )
    ids = {"shower_id": event_ids, "event_id": event_ids, "file_id": 0}
    pointing = {"zenith": 20.0, "azimuth": 0.0}
    ranges = {"energy_min": 1.0, "energy_max": 10.0, "viewcone_min": 0.0, "viewcone_max": 10.0}
    scatter = {"core_scatter_min": 0.0, "core_scatter_max": 1000.0}
    showers = reduced_event_tables(
        {
            "SHOWERS": ids
            | {"simulated_energy": energies, "shower_azimuth": 0.0, "shower_altitude": 70.0}
        },
        rows=len(energies),
    )["SHOWERS"]
    triggers = reduced_event_tables(
        {
            "TRIGGERS": {
                "shower_id": triggered_ids,
                "event_id": triggered_ids,
                "file_id": 0,
                "array_altitude": 70.0,
                "array_azimuth": 0.0,
                "telescope_list": telescope,
            }
        },
        rows=len(triggered_ids),
    )["TRIGGERS"]
    file_info = reduced_event_tables(
        {"FILE_INFO": {"particle_id": 14} | pointing | ranges | scatter}
    )["FILE_INFO"]
    tables = {"SHOWERS": showers, "TRIGGERS": triggers, "FILE_INFO": file_info}
    for name, table in tables.items():
        table.meta["EXTNAME"] = name
    fits_stream_writer.write_table_chunks([list(tables.values())], file_path)
    return file_path


def trigger_histogram_tables(values=None, rows=1, seed=0):
    """Build schema-valid trigger-histogram tables."""
    return _build_tables(TRIGGER_HISTOGRAM_SCHEMAS, values, rows, seed)


def _build_tables(schemas, values, rows, seed):
    if rows < 1:
        raise ValueError("rows must be a positive integer")
    values = values or {}
    return {
        name: _build_table(SCHEMA_PATH / schema_name, values.get(name, {}), rows, seed)
        for name, schema_name in schemas.items()
    }


def _build_table(schema_file, overrides, rows, seed):
    with Path(schema_file).open(encoding="utf-8") as stream:
        definition = yaml.safe_load(stream)
    columns = {}
    rng = np.random.default_rng(seed)
    for column in definition["data"][0]["table_columns"]:
        name = column["name"]
        if name in overrides:
            data = np.asarray(overrides[name], dtype=_numpy_dtype(column["type"]))
            if data.ndim == 0:
                data = np.repeat(data, rows)
        else:
            data = _default_values(name, column["type"], rows, rng)
        columns[name] = data
    table = Table(columns)
    for column in definition["data"][0]["table_columns"]:
        if column.get("unit"):
            table[column["name"]].unit = column["unit"]
    return DataValidator(schema_file=schema_file, data_table=table).validate_and_transform()


def _numpy_dtype(data_type):
    """Return the NumPy dtype for a schema column type (schema ``string`` is ``str``)."""
    return np.dtype(str) if data_type == "string" else np.dtype(data_type)


def _default_values(name, data_type, rows, rng):
    if name == "simulated_energy":
        values = _power_law_energies(rows, rng)
    elif name in {"x_core", "y_core"}:
        values = _disk_positions(rows, rng.bit_generator.seed_seq)[name]
    elif data_type == "string":
        values = ["test"] * rows
    elif data_type.startswith("float"):
        values = np.ones(rows)
    elif data_type.startswith("uint") or data_type.startswith("int"):
        values = np.arange(rows, dtype=np.dtype(data_type))
    else:
        raise ValueError(f"No table default is defined for column '{name}' ({data_type}).")
    return values


def _power_law_energies(rows, rng, e_min=0.1, e_max=100.0, index=2.0):
    """Draw energies [TeV] from dN/dE ~ E^-index by inverse-transform sampling."""
    exponent = 1.0 - index
    low, high = e_min**exponent, e_max**exponent
    return (low + rng.random(rows) * (high - low)) ** (1.0 / exponent)


def _disk_positions(rows, seed_sequence, radius=100.0):
    """Return core positions [m] uniform on a disk; x and y share the same draws."""
    rng = np.random.default_rng(seed_sequence)
    distance = radius * np.sqrt(rng.random(rows))
    angle = rng.uniform(0.0, 2.0 * np.pi, rows)
    return {"x_core": distance * np.cos(angle), "y_core": distance * np.sin(angle)}
