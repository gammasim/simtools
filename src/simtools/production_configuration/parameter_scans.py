"""
Parameter scan grids and NSB/proton bias-curve scan submissions.

A parameter scan expands a production job grid with the cartesian product of
scan values. Each scan combination is stored once as a named parameter set in the
ECSV metadata (``model_parameter_sets``); every expanded row references its set
via ``model_parameter_set`` and carries the combination name in ``scan_label``.

Bias curves use two scans (NSB and proton), each with a production grid, a scan
configuration, and the expanded scan grid. NSB and proton scans set
``software.telescope_simulation.photon_threshold`` to 0 and 50 and
``software.telescope_simulation.photoelectron_threshold`` to 0 and 10, respectively. Both set
``environment.nsb.scaling``.
"""

import itertools
import logging
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

from astropy.table import Table

from simtools.data_model import model_schema, product_checksum, schema
from simtools.data_model.metadata_collector import MetadataCollector, write_sidecar_metadata
from simtools.data_model.metadata_keys import LEGACY_OBSERVATORY_KEY, OBSERVATORY_KEY
from simtools.io import ascii_handler
from simtools.layout.array_layout_utils import resolve_array_layout_name
from simtools.model.model_parameter import split_record_path
from simtools.model.telescope_model import TelescopeModel
from simtools.production_configuration.grid import generate_job_grid
from simtools.production_configuration.jobs_io import read_job_grid, serialize_job_grid
from simtools.utils.value_conversion import ensure_list

_ECSV_FORMAT = "ascii.ecsv"
# Metadata keys of the scan grid: the job-grid metadata of the base grid plus the parameter sets.
_KEPT_METADATA = (
    "model_parameter_sets",
    OBSERVATORY_KEY,
    LEGACY_OBSERVATORY_KEY,
    "site",
    "simulation_software",
    "coordinate_system",
    "direction_grid_density",
    "direction_grid_density_unit",
    "corsika_limits",
    "job_grid_summary",
    "job_grid_format_version",
)
_PRODUCTION_GRID_ARGS = (
    "site",
    "model_version",
    "simulation_software",
    "azimuth_angle",
    "zenith_angle",
    "showers_per_run",
    "core_scatter",
    "view_cone",
    "number_of_runs",
    "corsika_le_interaction",
    "corsika_he_interaction",
    "corsika_hadronic_transition_energy",
)
_REQUIRED_ARGS = (
    "site",
    "model_version",
    "array_layout_name",
    "azimuth_angle",
    "zenith_angle",
    "showers_per_run",
    "core_scatter",
    "view_cone",
    "number_of_runs",
    "trigger_thresholds",
)
# curve name -> (primary, application argument holding the energy range)
_CURVES = {
    "nsb": ("gamma", "nsb_energy_range"),
    "proton": ("proton", "proton_energy_range"),
}
_logger = logging.getLogger(__name__)


class TriggerThreshold(NamedTuple):
    """Scan label and unit of the threshold of one trigger type."""

    label: str
    unit: str


#: Threshold path shared by all trigger types (the trigger type selects its unit).
TRIGGER_THRESHOLD_PATH = "telescope.camera.trigger.logic.threshold"
#: Scan label and unit of the threshold of each camera trigger type (units as in the model).
TRIGGER_THRESHOLDS = {
    "analog_sum": TriggerThreshold("asum", "mV"),
    "digital_sum": TriggerThreshold("dsum", "count"),
    "majority": TriggerThreshold("discriminator", "mV"),
}
MINIMUM_PHOTONS_PATH = "software.telescope_simulation.photon_threshold"
MINIMUM_PHOTOELECTRONS_PATH = "software.telescope_simulation.photoelectron_threshold"
NSB_SCALING_PATH = "environment.nsb.scaling"


def _format_scan_value(value):
    """Return integral floats as ints for stable YAML and file names."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _format_value_for_name(value):
    """Return a scan value string that is safe for generated names."""
    return str(_format_scan_value(value)).replace(" ", "").replace("/", "-")


def _record_value(value):
    """Return a scan value as a record value with its number formatted for stable output."""
    if isinstance(value, dict) and "value" in value:
        return {**value, "value": _format_scan_value(value["value"])}
    return value


def _split_change_path(path):
    """Return the ``[changes, element, record path]`` parts of a scan parameter path.

    A record path may contain dots, so only the first two dots separate the parts.
    """
    parts = path.split(".", 2)
    if len(parts) != 3 or parts[0] != "changes":
        raise ValueError(f"Scan parameter path must be 'changes.<element>.<path>': '{path}'.")
    return parts


def _set_nested_parameter(data, path_parts, value):
    """Set the record value at a path, creating missing intermediate dictionaries.

    The last path part is a single key (a record path may contain dots). The record value
    replaces any existing value at that key.
    """
    current = data
    for key in path_parts[:-1]:
        if current.get(key) is None:
            current[key] = {}
        if not isinstance(current[key], dict):
            raise TypeError(
                f"Cannot set parameter at '{'.'.join(path_parts)}': '{key}' is not a dict."
            )
        current = current[key]
    current[path_parts[-1]] = value


def _field_schema(record, value_schema, key):
    """Return the sub-schema of a field: a property of the value schema or of a selected part.

    Fields of a selected part are found through the ``then`` branches of ``allOf``, where
    ``$ref`` points to a ``<descriptor>/<name>.part.yml`` file next to the descriptor.
    """
    properties = value_schema.get("properties", {})
    if key in properties:
        return properties[key]
    for branch in value_schema.get("allOf", []):
        reference = branch.get("then", {}).get("$ref")
        if reference is None:
            continue
        part_file = model_schema.get_descriptor_file(record).parent / reference
        part_properties = ascii_handler.collect_data_from_file(part_file).get("properties", {})
        if key in part_properties:
            return part_properties[key]
    return None


def _validate_record_value(path, value):
    """Validate the value of a record path: a whole record or one field of a record.

    A field value is validated against the sub-schema of the field in the record descriptor.

    Raises
    ------
    ValueError
        If the path is unknown or the value is not valid for the path.
    """
    record, field = split_record_path(path)
    if field is None:
        model_schema.validate_value(record, value)
        return
    descriptor = model_schema.get_descriptor(record)
    field_schema = descriptor["value_schema"]
    for key in field.split("."):
        field_schema = _field_schema(record, field_schema, key)
        if field_schema is None:
            raise ValueError(f"{path}: '{field}' is not a field of parameter {record}.")
    errors = descriptor.field_errors(field_schema, value)
    if errors:
        raise ValueError(f"{path}: invalid value: {'; '.join(errors)}")


def _validate_overwrite(overwrite):
    """Validate every change of an overwrite as a record value of its path."""
    for changes in overwrite["changes"].values():
        for path, value in changes.items():
            _validate_record_value(path, _record_value(value))


def _validate_scan_parameters(params):
    """Validate every value of every scan parameter as a record value of its path."""
    for param in params:
        record_path = _split_change_path(param["path"])[2]
        for value in param["values"]:
            _validate_record_value(record_path, _record_value(value))


def _parameter_sets(params, overwrite_base):
    """Return ``(name, changes)`` for every cartesian combination of scan values."""
    parameter_sets = []
    for values in itertools.product(*(param["values"] for param in params)):
        overwrite = deepcopy(overwrite_base)
        name_parts = []
        for param, value in zip(params, values):
            _set_nested_parameter(
                overwrite, _split_change_path(param["path"]), _record_value(value)
            )
            label = _format_value_for_name(param["label"])
            scan_value = value["value"] if isinstance(value, dict) else value
            name_value = _format_value_for_name(scan_value)
            name_parts.append(f"{label}{param['label_separator']}{name_value}")
        parameter_sets.append(("_".join(name_parts), overwrite["changes"]))
    return parameter_sets


def _parse_parameters(param_scan):
    """Return normalized scan parameters with defaults filled in."""
    return [
        {
            "path": spec["path"],
            "values": ensure_list(spec["values"]),
            "label": spec.get("label", spec["name"]),
            "label_separator": spec.get("label_separator", "_"),
        }
        for spec in param_scan["parameters"]
    ]


def expand_job_grid_with_scan(base_grid_file, scan_config_path, output_file):
    """Expand a production job grid with parameter scan combinations.

    Parameters
    ----------
    base_grid_file : str or Path
        Base job grid file (ECSV format).
    scan_config_path : str or Path
        Parameter scan configuration file (YAML format).
    output_file : str or Path
        Output file for the expanded grid.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    scan_config = schema.validate_dict_using_schema(
        ascii_handler.collect_data_from_file(scan_config_path),
        schema_file="parameter_scan_config.schema.yml",
    )
    param_scan = scan_config["parameter_scan"]
    _validate_overwrite(param_scan["overwrite"])
    params = _parse_parameters(param_scan)
    _validate_scan_parameters(params)
    job_grid_updates = param_scan.get("job_grid_updates") or {}
    parameter_sets = _parameter_sets(params, param_scan["overwrite"])

    base_rows, metadata = read_job_grid(base_grid_file)
    _logger.info(
        f"Expanding {len(base_rows)} base rows with {len(parameter_sets)} scan combinations."
    )
    metadata = {**(metadata or {}), "model_parameter_sets": dict(parameter_sets)}
    expanded_rows = [
        {**row, "model_parameter_set": name, "scan_label": name, **job_grid_updates}
        for name, _ in parameter_sets
        for row in base_rows
    ]
    serialize_job_grid(expanded_rows, output_file, metadata=metadata)
    try:
        _clean_scan_grid_metadata(output_file)
    except OSError as e:
        _logger.warning(f"Failed to clean scan grid metadata: {e}")
    _logger.info(f"Scan grid with {len(expanded_rows)} rows written to '{output_file}'.")


def _clean_scan_grid_metadata(output_file):
    """Keep only the essential metadata fields in a scan grid file."""
    table = Table.read(output_file, format=_ECSV_FORMAT)
    table.meta = {key: table.meta[key] for key in _KEPT_METADATA if key in table.meta}
    table.write(output_file, format=_ECSV_FORMAT, overwrite=True)
    if product_checksum.embedded_sha256(output_file) is not None:
        # the rewritten metadata changes the content: update the embedded checksum
        product_checksum.write_embedded_sha256(output_file)


def _threshold_values(trigger_thresholds=None):
    """Return trigger thresholds from ``(minimum, count, step)``."""
    if trigger_thresholds is None:
        raise ValueError("trigger_thresholds must specify minimum, count, and step size.")
    if len(trigger_thresholds) != 3:
        raise ValueError(
            "trigger_thresholds must contain minimum threshold, number of thresholds, "
            "and step size."
        )
    minimum, number, step_size = trigger_thresholds
    if number < 1 or not float(number).is_integer():
        raise ValueError("Number of trigger thresholds must be a positive integer.")
    if step_size <= 0:
        raise ValueError("Trigger-threshold step size must be positive.")
    return [minimum + index * step_size for index in range(int(number))]


def _trigger_type(args, telescope, context):
    """Return the trigger type (selector of the trigger logic) of the telescope."""
    telescope_model = TelescopeModel(
        site=args["site"],
        telescope_name=telescope,
        model_version=args["model_version"],
        context=context,
    )
    return telescope_model.value("telescope.camera.trigger.logic")["type"]


def _trigger_threshold(trigger_type):
    """Return the scan label and unit of the threshold of a trigger type."""
    try:
        return TRIGGER_THRESHOLDS[trigger_type]
    except KeyError as exc:
        raise ValueError(f"Unknown trigger type '{trigger_type}'.") from exc


def _scan_config(curve_name, telescope, args):
    """Build the parameter-scan configuration for one curve."""
    nsb = curve_name == "nsb"
    threshold = _trigger_threshold(args["trigger_type"])
    threshold_values = [
        {"value": value, "unit": threshold.unit}
        for value in _threshold_values(args.get("trigger_thresholds"))
    ]
    overwrite = {
        "changes": {
            telescope: {
                MINIMUM_PHOTONS_PATH: {"value": 0 if nsb else 50},
                MINIMUM_PHOTOELECTRONS_PATH: {"value": 0 if nsb else 10},
            },
            f"OBS-{args['site']}": {NSB_SCALING_PATH: {"value": args["nsb_scaling_factor"]}},
        },
    }
    return {
        "label": curve_name,
        "parameter_scan": {
            "overwrite": overwrite,
            "parameters": [
                {
                    "name": TRIGGER_THRESHOLD_PATH,
                    "path": f"changes.{telescope}.{TRIGGER_THRESHOLD_PATH}",
                    "values": threshold_values,
                    "label": threshold.label,
                    "label_separator": "",
                }
            ],
        },
    }


def _generate_scan_grid(curve_name, curve_definition, args, telescope, io_handler, context):
    """Generate the base grid, scan configuration, and scan grid for one curve."""
    curve_directory = io_handler.get_output_directory(sub_dir=curve_name)
    base_grid_file = curve_directory / "base_grid.ecsv"
    scan_config_file = curve_directory / "scan_config.yaml"
    scan_grid_file = curve_directory / "scan_grid.ecsv"

    ascii_handler.write_data_to_file(
        _scan_config(curve_name, telescope, args), scan_config_file, sort_keys=False
    )
    write_sidecar_metadata(scan_config_file, args_dict=args, context=context)
    primary, energy_range_arg = curve_definition
    curve_args = dict(args)
    for key in ("showers_per_run", "number_of_runs"):
        override = args.get(f"{curve_name}_{key}")
        if override is not None:
            curve_args[key] = override
    production_configuration = {
        key: curve_args[key]
        for key in _PRODUCTION_GRID_ARGS
        if curve_args.get(key) not in (None, "")
    }
    production_configuration.update(
        {
            "array_layout_name": args["array_layout_name"],
            "primary": primary,
            "energy_range": args[energy_range_arg],
            "label": curve_name,
        }
    )
    generate_job_grid(
        production_configuration,
        base_grid_file,
        metadata=MetadataCollector(args, context=context).get_top_level_metadata(),
        context=context,
    )
    expand_job_grid_with_scan(base_grid_file, scan_config_file, scan_grid_file)


def generate_scan_grids(args, io_handler, context=None):
    """Generate the NSB and proton bias-curve scan grids.

    Parameters
    ----------
    args : dict
        Application arguments for the production grid and scan configuration.
    io_handler : OutputPaths
        Output paths providing the output directories.
    context : RunContext, optional
        Run context for model access.
    """
    missing = [key for key in _REQUIRED_ARGS if args.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Missing required argument: --{missing[0]}")

    telescope = resolve_array_layout_name(args["array_layout_name"], args["model_version"])
    generation_args = {
        **args,
        "trigger_type": _trigger_type(args, telescope, context),
    }
    for curve_name, curve_definition in _CURVES.items():
        _generate_scan_grid(
            curve_name, curve_definition, generation_args, telescope, io_handler, context
        )
