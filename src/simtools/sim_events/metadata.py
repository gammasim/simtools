"""Metadata helpers for reduced simulation event lists."""

from simtools import version
from simtools.data_model.metadata_collector import MetadataCollector
from simtools.data_model.metadata_keys import OBSERVATORY_KEY
from simtools.io.ascii_handler import to_builtin

SIMULATION_METADATA_SCHEMA_NAME = "simtools.reduced_event_list.simulation_metadata"
SIMULATION_METADATA_SCHEMA_VERSION = "1.0.0"


def build_standard_metadata(
    args_dict, output_file, product_data_name="reduced_event_data", context=None
):
    """
    Collect standard metadata for an embedded HDF5 product.

    Parameters
    ----------
    args_dict : dict
        Application configuration used to populate metadata.
    output_file : str or pathlib.Path
        Output HDF5 file represented by the metadata.
    product_data_name : str, optional
        Product data-model name.
    context : RunContext, optional
        Run context used to collect the metadata.

    Returns
    -------
    dict
        Standard top-level metadata.
    """
    metadata_args = dict(args_dict or {})
    metadata_args.setdefault(
        "product_curation",
        {
            "license": "CC-BY-SA-4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        },
    )
    metadata_args.update(
        {
            "output_file": str(output_file),
            "output_file_format": "HDF5",
            "metadata_product_data_name": product_data_name,
        }
    )
    if product_data_name == "reduced_event_data":
        metadata_args["product_classification"] = {
            "level": "SIM",
            "division": "Event",
            "association": "Array",
            "type": "AirShowerSim",
        }
        # The compound HDF5 layout follows the Simtools writer release.
        metadata_args["metadata_product_data_version"] = version.__version__
    metadata = MetadataCollector(
        args_dict=metadata_args, clean_meta=False, context=context
    ).get_top_level_metadata()
    instrument = metadata.get(OBSERVATORY_KEY, {}).get("instrument", {})
    if "ID" in instrument:
        instrument["id"] = instrument.pop("ID")
    return metadata


def build_simulation_metadata(
    input_files,
    array_models=None,
    simulation_software=None,
):
    """Build the versioned simulation metadata document for one output file.

    Parameters
    ----------
    input_files : list of dict
        Rich per-input-file provenance records from
        :class:`~simtools.sim_events.writer.EventDataWriter`.
    array_models : list of dict, optional
        Plain dictionaries exported from resolved ``ArrayModel`` instances.
    simulation_software : str, optional
        Simulation software name. When omitted, infer it from input provenance;
        current inputs without a software field default to sim_telarray.

    Returns
    -------
    dict
        JSON-compatible simulation metadata document.
    """
    if simulation_software is None:
        sources = {record.get("simulation_software", "sim_telarray") for record in input_files}
        simulation_software = "mixed" if len(sources) > 1 else next(iter(sources), "sim_telarray")
    model_exports = [to_builtin(model) for model in (array_models or [])]
    models_status = "complete" if model_exports else "unavailable"
    metadata = {
        "schema_name": SIMULATION_METADATA_SCHEMA_NAME,
        "schema_version": SIMULATION_METADATA_SCHEMA_VERSION,
        "provenance": {
            "source": "resolved_array_models" if model_exports else "input_files_only",
            "simulation_software": {"name": simulation_software},
            "simtools_version": version.__version__,
        },
        "inputs": {"files": to_builtin(input_files)},
        "models": {
            "status": models_status,
            "arrays": model_exports,
        },
    }
    count_fields = ("simulated_events", "triggered_events")
    if input_files and all(
        all(field in record for field in count_fields) for record in input_files
    ):
        metadata["statistics"] = {
            field: sum(record[field] for record in input_files) for field in count_fields
        }
    if not model_exports:
        metadata["models"]["reason"] = "No resolved ArrayModel snapshot was supplied."
    validate_simulation_metadata(metadata)
    return metadata


def validate_simulation_metadata(metadata):
    """Validate required structural fields of a simulation metadata document."""
    required = {"schema_name", "schema_version", "provenance", "inputs", "models"}
    missing = sorted(required.difference(metadata))
    if missing:
        raise ValueError(f"Simulation metadata is missing required field(s): {', '.join(missing)}")
    if metadata["schema_name"] != SIMULATION_METADATA_SCHEMA_NAME:
        raise ValueError(f"Unsupported simulation metadata schema '{metadata['schema_name']}'.")
    models = metadata["models"]
    if models.get("status") not in {"complete", "unavailable"}:
        raise ValueError("Simulation metadata models.status must be 'complete' or 'unavailable'.")
    if models["status"] == "unavailable" and models.get("arrays"):
        raise ValueError("Unavailable simulation metadata must not contain model arrays.")
    return metadata
