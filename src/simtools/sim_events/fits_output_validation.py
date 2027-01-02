"""Validation of reduced event and trigger-histogram FITS products."""

import logging
from tempfile import TemporaryFile

import numpy as np

from simtools.constants import METADATA_JSON_SCHEMA, SCHEMA_PATH
from simtools.data_model import schema, validate_data
from simtools.histogram.fits import HISTOGRAM_INDEX, read_histograms
from simtools.io import table_handler
from simtools.sim_events.metadata import validate_simulation_metadata
from simtools.sim_events.trigger_histogram_format import (
    TRIGGER_HISTOGRAM_BINS_TABLE,
    TRIGGER_HISTOGRAM_METADATA_TABLE,
    TRIGGER_SUBSET_HISTOGRAMS_TABLE,
    TRIGGER_TOPOLOGY_COUNTS_TABLE,
)
from simtools.utils import value_conversion

_logger = logging.getLogger(__name__)

_REDUCED_EVENT_TABLE_SCHEMAS = {
    "SHOWERS": SCHEMA_PATH / "reduced_event_showers.schema.yml",
    "TRIGGERS": SCHEMA_PATH / "reduced_event_triggers.schema.yml",
    "FILE_INFO": SCHEMA_PATH / "reduced_event_file_info.schema.yml",
}
_TRIGGER_HISTOGRAM_TABLE_SCHEMAS = {
    TRIGGER_HISTOGRAM_METADATA_TABLE: SCHEMA_PATH
    / "trigger_histogram_reference_metadata.schema.yml",
    TRIGGER_HISTOGRAM_BINS_TABLE: SCHEMA_PATH / "trigger_histogram_reference_bins.schema.yml",
    TRIGGER_TOPOLOGY_COUNTS_TABLE: SCHEMA_PATH / "trigger_histogram_topology_counts.schema.yml",
    TRIGGER_SUBSET_HISTOGRAMS_TABLE: SCHEMA_PATH / "trigger_histogram_subset_histograms.schema.yml",
}


def _raise_inconsistent(title, errors):
    """Raise a ValueError listing inconsistent entries under a title."""
    raise ValueError(f"{title}\n" + "\n".join(f" - {error}" for error in errors))


def validate_sim_events(data_files, expected_mc_events):
    """
    Validate that the number of simulated events in reduced event lists matches the expectation.

    Parameters
    ----------
    data_files: str, Path, list
        Reduced event list files (FITS).
    expected_mc_events: int
        Expected number of simulated MC events.
    """
    event_errors = []
    for data_file in value_conversion.ensure_list(data_files):
        table_handler.validate_table_path(data_file)
        try:
            mc_events, _ = table_handler.read_event_counts(data_file)
        except KeyError as exc:
            raise ValueError(f"SHOWERS table not found in reduced event list {data_file}.") from exc

        if mc_events != expected_mc_events:
            event_errors.append(
                f"Number of simulated MC events ({mc_events}) does not match "
                f"the expected number ({expected_mc_events}) in reduced event list {data_file}."
            )
        else:
            _logger.info(
                f"Consistent number of events in reduced event list: {data_file}: MC events:"
                f" {mc_events} (expected: {expected_mc_events})"
            )

    if event_errors:
        _raise_inconsistent("Inconsistent event counts found in reduced event lists:", event_errors)


def validate_reduced_event_data_file(data_file):
    """
    Validate structure, tables, metadata, and references of one reduced-event file.

    Parameters
    ----------
    data_file: str or pathlib.Path
        FITS reduced-event file to validate.

    Returns
    -------
    bool
        True when the file passes all checks.
    """
    required = [*_REDUCED_EVENT_TABLE_SCHEMAS, "SIMULATION_METADATA"]
    with _open_product(data_file, "Reduced event data") as hdus:
        _validate_product(hdus, data_file, required)
        validate_simulation_metadata(
            table_handler.read_metadata_document(hdus, "SIMULATION_METADATA")
        )
        _validate_reduced_event_table_references(hdus, data_file)
    return True


def _open_product(data_file, label):
    """Check the product path before opening it."""
    try:
        table_handler.validate_table_path(data_file)
    except ValueError as exc:
        raise ValueError(f"{label} file '{data_file}' must be a FITS file.") from exc

    return table_handler.open_fits(data_file)


def _validate_product(hdus, data_file, required):
    """Check required tables and standard metadata once per product."""
    entries = table_handler.read_table_list(hdus, [*required, "METADATA"])
    missing = [name for name, matches in entries.items() if not matches]
    duplicates = [name for name, matches in entries.items() if len(matches) > 1]
    if missing:
        raise ValueError(f"File '{data_file}' is missing required entries: {', '.join(missing)}.")
    if duplicates:
        raise ValueError(
            f"File '{data_file}' has duplicate required entries: {', '.join(duplicates)}."
        )
    metadata = table_handler.read_metadata_document(hdus, "METADATA")
    schema.validate_dict_using_schema(metadata, schema_file=METADATA_JSON_SCHEMA)


def _validate_table(table, schema_file):
    """Validate a complete table or a batch of event rows."""
    validate_data.DataValidator(schema_file=schema_file, data_table=table).validate_and_transform()


def validate_trigger_histogram_file(data_file):
    """
    Validate structure, tables, metadata, and references of one trigger-histogram file.

    Parameters
    ----------
    data_file: str or pathlib.Path
        FITS trigger-histogram file to validate.

    Returns
    -------
    bool
        True when the file passes all checks.
    """
    required = [*_TRIGGER_HISTOGRAM_TABLE_SCHEMAS, HISTOGRAM_INDEX]
    with _open_product(data_file, "Trigger histogram") as hdus:
        _validate_product(hdus, data_file, required)
        tables = table_handler.read_tables(hdus, _TRIGGER_HISTOGRAM_TABLE_SCHEMAS)
        for name, schema_file in _TRIGGER_HISTOGRAM_TABLE_SCHEMAS.items():
            _validate_table(tables[name], schema_file)
        reference_ids = _validate_trigger_histogram_table_references(tables, data_file)
        if set(read_histograms(hdus)) != reference_ids:
            raise ValueError(
                f"Trigger histogram file '{data_file}' histogram index references do not match "
                "metadata."
            )
    return True


def _validate_trigger_histogram_table_references(tables, data_file):
    """Validate reference IDs used by trigger-histogram tables."""
    ids = {name: set(map(str, table["reference_id"])) for name, table in tables.items()}
    reference_ids = ids.pop(TRIGGER_HISTOGRAM_METADATA_TABLE)
    if not reference_ids:
        raise ValueError(f"Trigger histogram file '{data_file}' has no reference metadata rows.")
    if len(reference_ids) != len(tables[TRIGGER_HISTOGRAM_METADATA_TABLE]):
        raise ValueError(f"Trigger histogram file '{data_file}' has duplicate reference IDs.")

    for table_name, table_reference_ids in ids.items():
        unknown_ids = table_reference_ids.difference(reference_ids)
        if unknown_ids:
            raise ValueError(
                f"Trigger histogram file '{data_file}' table '{table_name}' references unknown "
                f"reference IDs: {sorted(unknown_ids)}."
            )

    missing_bin_ids = reference_ids.difference(ids[TRIGGER_HISTOGRAM_BINS_TABLE])
    if missing_bin_ids:
        raise ValueError(
            f"Trigger histogram file '{data_file}' has references without histogram bins: "
            f"{sorted(missing_bin_ids)}."
        )
    return reference_ids


_EVENT_KEY = np.dtype([("file_id", "u4"), ("event_id", "u4"), ("shower_id", "u4")])
_BATCH_ROWS = 100_000


def _event_keys(hdu, file_ids, data_file):
    """Check each batch before packing its three schema-defined uint32 IDs."""
    for table in table_handler.iter_table_chunks(hdu, _BATCH_ROWS):
        _validate_table(table, _REDUCED_EVENT_TABLE_SCHEMAS[hdu.name])
        unknown = np.setdiff1d(table["file_id"], file_ids)
        if unknown.size:
            raise ValueError(
                f"Reduced event data file '{data_file}' table '{hdu.name}' references unknown "
                f"file_id values: {unknown.tolist()}."
            )
        keys = np.empty(len(table), dtype=_EVENT_KEY)
        for name in _EVENT_KEY.names:
            values = np.asarray(table[name])
            if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values > 2**32 - 1):
                raise ValueError(f"Invalid uint32 identifier in {hdu.name}.{name}.")
            keys[name] = values
        yield keys


def _validate_reduced_event_table_references(hdus, data_file):
    """Index shower keys on scratch so matches and duplicates span batch boundaries."""
    info = table_handler.read_tables(hdus, ["FILE_INFO"])["FILE_INFO"]
    _validate_table(info, _REDUCED_EVENT_TABLE_SCHEMAS["FILE_INFO"])
    file_ids = np.unique(info["file_id"])
    count = hdus["SHOWERS"].header["NAXIS2"]
    with TemporaryFile() as scratch:
        # A zero-length file cannot be mapped. Keep one spare record for an empty table.
        showers = np.memmap(scratch, dtype=_EVENT_KEY, mode="w+", shape=max(1, count))[:count]
        offset = 0
        for keys in _event_keys(hdus["SHOWERS"], file_ids, data_file):
            showers[offset : offset + len(keys)] = keys
            offset += len(keys)
        showers.sort()
        for start in range(1, count, _BATCH_ROWS):
            stop = min(start + _BATCH_ROWS, count)
            if np.any(showers[start:stop] == showers[start - 1 : stop - 1]):
                raise ValueError(
                    f"Reduced event data file '{data_file}' contains duplicate shower "
                    "composite keys."
                )
        for keys in _event_keys(hdus["TRIGGERS"], file_ids, data_file):
            positions = showers.searchsorted(keys)
            matched = positions < count
            matched[matched] = showers[positions[matched]] == keys[matched]
            if not matched.all():
                raise ValueError(
                    f"Reduced event data file '{data_file}' contains triggers without "
                    "matching showers: "
                    f"{keys[~matched][:5].tolist()}."
                )
