"""
Parameter scan grids and NSB/proton bias-curve scan submissions.

A parameter scan expands a production job grid with the cartesian product of
scan values. Each scan combination is stored once as a named parameter set in the
ECSV metadata (``model_parameter_sets``); every expanded row references its set
via ``model_parameter_set`` and carries the combination name in ``scan_label``.

Bias curves use two scans (NSB and proton), each with a production grid, a scan
configuration, and the expanded scan grid. NSB and proton scans set
``min_photons`` to 0 and 50 and ``min_photoelectrons`` to 0 and 10,
respectively. Both set ``conditions.night_sky.scaling``.
"""

import itertools
import logging
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

from astropy.table import Table

from simtools.data_model import product_checksum, schema
from simtools.data_model.metadata_collector import MetadataCollector, write_sidecar_metadata
from simtools.data_model.metadata_keys import LEGACY_OBSERVATORY_KEY, OBSERVATORY_KEY
from simtools.io import ascii_handler
from simtools.layout.array_layout_utils import resolve_array_layout_name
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
    """Model parameter path, scan label, and unit of the threshold of one trigger algorithm."""

    path: str
    label: str
    unit: str


#: Trigger threshold of each camera trigger algorithm (units as in the model descriptors).
TRIGGER_THRESHOLDS = {
    "analog_sum": TriggerThreshold("telescope.camera.trigger.analog_sum.threshold", "asum", "mV"),
    "digital_sum": TriggerThreshold(
        "telescope.camera.trigger.digital_sum.threshold", "dsum", "count"
    ),
    "majority": TriggerThreshold(
        "telescope.camera.trigger.majority.threshold", "discriminator", "mV"
    ),
}
MINIMUM_PHOTONS_PATH = "software.sim_telarray.minimum_photons"
MINIMUM_PHOTOELECTRONS_PATH = "software.sim_telarray.minimum_photoelectrons"
NSB_SCALING_PATH = "conditions.night_sky.scaling"


def _format_scan_value(value):
    """Return integral floats as ints for stable YAML and file names."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _format_value_for_name(value):
    """Return a scan value string that is safe for generated names."""
    return str(_format_scan_value(value)).replace(" ", "").replace("/", "-")


def _parameter_record(value):
    """Return the stored record of a scan value.

    A value is either a plain number or a descriptor-shaped ``{"value", "unit"}`` node.
    """
    if isinstance(value, dict):
        return {**value, "value": _format_scan_value(value["value"])}
    return {"value": _format_scan_value(value)}


def _set_nested_parameter(data, path_parts, value, version=None):
    """Set a model-parameter value at a path, keeping existing metadata.

    Missing intermediate nodes are created as dictionaries. The parameter node is
    created as ``{version, value[, unit]}`` (``version`` only if given) or updated in place.
    The last path part is a single key (a model parameter path may contain dots).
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
    entry = current.get(path_parts[-1])
    if not isinstance(entry, dict):
        entry = current[path_parts[-1]] = {}
    if version is not None:
        entry["version"] = version
    entry.update(_parameter_record(value))


def _parameter_sets(params, overwrite_base):
    """Return ``(name, changes)`` for every cartesian combination of scan values."""
    parameter_sets = []
    for values in itertools.product(*(param["values"] for param in params)):
        overwrite = deepcopy(overwrite_base)
        name_parts = []
        for param, value in zip(params, values):
            _set_nested_parameter(
                overwrite, param["path"].split(".", 2), value, version=param["version"]
            )
            label = _format_value_for_name(param["label"])
            scan_value = value["value"] if isinstance(value, dict) else value
            name_value = _format_value_for_name(scan_value)
            name_parts.append(f"{label}{param['label_separator']}{name_value}")
        parameter_sets.append(("_".join(name_parts), overwrite.get("changes", {})))
    return parameter_sets


def _parse_parameters(param_scan):
    """Return normalized scan parameters with defaults filled in."""
    return [
        {
            "path": spec["path"],
            "values": ensure_list(spec["values"]),
            "version": spec.get("version"),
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
    schema.validate_dict_using_schema(
        param_scan["overwrite"], schema_file="simulation_models_info.schema.yml"
    )
    params = _parse_parameters(param_scan)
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


def _threshold_param_name(args, telescope, context):
    """Return the threshold parameter path selected by the telescope's trigger algorithm."""
    telescope_model = TelescopeModel(
        site=args["site"],
        telescope_name=telescope,
        model_version=args["model_version"],
        context=context,
    )
    algorithm = telescope_model.value("telescope.camera.trigger.algorithm")["selected"]
    return TRIGGER_THRESHOLDS[algorithm].path


def _trigger_threshold(path):
    """Return the trigger threshold definition of a threshold parameter path."""
    for threshold in TRIGGER_THRESHOLDS.values():
        if threshold.path == path:
            return threshold
    raise ValueError(f"Unknown trigger threshold parameter '{path}'.")


def _scan_config(curve_name, telescope, args):
    """Build the parameter-scan configuration for one curve."""
    nsb = curve_name == "nsb"
    threshold = _trigger_threshold(args["threshold_parameter"])
    threshold_values = [
        {"value": value, "unit": threshold.unit}
        for value in _threshold_values(args.get("trigger_thresholds"))
    ]
    overwrite = {
        "model_version": args["model_version"],
        "model_update": "patch_update",
        "model_version_history": [args["model_version"]],
        "description": f"Tune for {'NSB' if nsb else 'proton'} telescope trigger scan",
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
                    "name": threshold.path,
                    "path": f"changes.{telescope}.{threshold.path}",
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
        "threshold_parameter": _threshold_param_name(args, telescope, context),
    }
    for curve_name, curve_definition in _CURVES.items():
        _generate_scan_grid(
            curve_name, curve_definition, generation_args, telescope, io_handler, context
        )
