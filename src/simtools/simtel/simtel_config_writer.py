#!/usr/bin/python3
"""Configuration file writer for sim_telarray."""

import logging
from copy import deepcopy
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

import simtools.version
from simtools.constants import SIM_TELARRAY_INCLUDE_FILENAME_MAX_LENGTH
from simtools.model import model_export, sim_telarray_registry
from simtools.model_repository.asset_names import (
    get_simtel_table_file_name,
    qualify_exported_tables,
)
from simtools.runtime import dependencies
from simtools.runtime.context import RunContext
from simtools.simtel import (
    segmentation,
    sim_telarray_metadata,
    simtel_file_writer,
    table_serializers,
)
from simtools.simulation.nsb import NsbSettings, scale_nsb_parameters
from simtools.utils import names, value_conversion

logger = logging.getLogger(__name__)
INCOMPATIBLE_SIMTEL_MARKER = "SIMTOOLS_INCOMPATIBLE_SIMTEL:"

_CAMERA_COMPONENT_PARAMETERS = (
    "camera_rotate",
    "camera_pixel_types",
    "camera_pixel_layout",
    "camera_pixel_relative_detection_efficiency",
    "camera_pixel_relative_gain",
    "camera_pixel_enabled",
    "camera_trigger_groups",
    "camera_trigger_members",
    "camera_trigger_type",
)
# Per-pixel tables joined to the pixel layout by pixel_id: (parameter, column, default).
# A missing table uses its default, so these parameters are optional.
_PIXEL_TABLE_JOINS = (
    ("camera_pixel_relative_detection_efficiency", "relative_detection_efficiency", 1.0),
    ("camera_pixel_relative_gain", "relative_gain", 1.0),
    ("camera_pixel_enabled", "enabled", True),
)
_REQUIRED_CAMERA_PARAMETERS = tuple(
    name
    for name in _CAMERA_COMPONENT_PARAMETERS
    if name not in {join[0] for join in _PIXEL_TABLE_JOINS}
)
_LIGHTGUIDE_KEYS = (
    ("lightguide_angle_parameter", "lightguide_angle_file"),
    ("lightguide_wavelength_parameter", "lightguide_wavelength_file"),
)
# sim_telarray defaults (hess/cta_defaults.h) of parameters the model does not define
# (parameters of trigger types a camera does not use, low-gain channel, unused mirror options).
_SIM_TELARRAY_DEFAULTS = {
    "adjust_gain": 1.0,
    "asum_clipping": 0.0,
    "asum_offset": 0.0,
    "asum_shaping_file": None,
    "asum_threshold": 0.0,
    "disc_ac_coupled": 1,
    "discriminator_amplitude": 1.0,
    "discriminator_fall_time": 1.0,
    "discriminator_gate_length": 2.0,
    "discriminator_hysteresis": 0.0,
    "discriminator_output_amplitude": 42.0,
    "discriminator_output_var_percent": 10.0,
    "discriminator_rise_time": 1.0,
    "discriminator_scale_threshold": 1.0,
    "discriminator_sigsum_over_threshold": 0.0,
    "discriminator_threshold": 4.0,
    "discriminator_time_over_threshold": 1.5,
    "discriminator_var_gate_length": 0.1,
    "discriminator_var_sigsum_over_threshold": 0.0,
    "discriminator_var_threshold": 0.2,
    "discriminator_var_time_over_threshold": 0.1,
    "dsum_clipping": 0,
    "dsum_ignore_below": 0,
    "dsum_offset": 0.0,
    "dsum_pedsub": 1,
    "dsum_pre_clipping": 0,
    "dsum_prescale": [0, 0],
    "dsum_presum_max": 0,
    "dsum_presum_shift": 0,
    "dsum_shaping_file": None,
    "dsum_shaping_renormalize": 0,
    "dsum_threshold": 0,
    "dsum_zero_clip": 0,
    "fadc_lg_amplitude": 1.0,
    "fadc_lg_compensate_pedestal": -1,
    "fadc_lg_err_compensate_pedestal": -1.0,
    "fadc_lg_err_pedestal": -1.0,
    "fadc_lg_max_signal": -1,
    "fadc_lg_noise": 1.3,
    "fadc_lg_pedestal": -1.0,
    "fadc_lg_sensitivity": -1.0,
    "fadc_lg_sysvar_pedestal": -1.0,
    "fadc_lg_var_pedestal": -1.0,
    "fadc_lg_var_sensitivity": -1.0,
    "fadc_lg_max_sum": -1,
    "fadc_max_sum": 0,
    "iobuf_maximum": 1000000000,
    "iobuf_output_maximum": 400000000,
    "mirror_align_random_horizontal": [0.0035, 28.0, 0.023, 0.0],
    "mirror_align_random_vertical": [0.0034, 28.0, 0.010, 0.0],
    "multiplicity_offset": -0.5,
    "only_triggered_telescopes": 1,
    "parabolic_dish": 0,
    "pixeltrg_time_step": 0.0,
    "pm_collection_efficiency": 1.0,
    "sampled_output": 1,
    "save_pe_with_amplitude": 1,
}
_SIM_TELARRAY_SITE_DEFAULTS = {"nsb_sky_map": None, "stars": None}
_SKIPPED_PARAMETERS = (
    *_CAMERA_COMPONENT_PARAMETERS,
    "camera_config_file",
)
# NSB settings without any scaling (factor 1.0, no airmass autoscaling)
_NEUTRAL_NSB = NsbSettings(zenith_angle=0.0, manual_factor=1.0, autoscale=False)


def get_simtel_site_parameters(site_model):
    """
    Return the sim_telarray site and global parameters of a site model.

    Parameters
    ----------
    site_model: SiteModel
        Site model providing its sim_telarray parameters.

    Returns
    -------
    dict
        sim_telarray parameter entries by name.
    """
    parameters, _ = site_model.sim_telarray_parameters()
    return parameters


def instrument_and_global_parameters(model):
    """Return the sim_telarray parameters and tables of an element's own and global scopes.

    Site entries are written with the site configuration, not with the telescope configuration.
    """
    bundles = model.bundles
    if bundles["instrument"] is None:
        # site models (no instrument bundle): site and global entries
        scopes = model_export.to_sim_telarray_site_scopes(bundles["site"], bundles["global"])
        parameters = {**scopes["site"][0], **scopes["global"][0]}
        tables = {**scopes["site"][1], **scopes["global"][1]}
        return parameters, qualify_exported_tables(parameters, tables)
    scopes = model_export.to_sim_telarray_scopes(
        bundles["instrument"], bundles["site"], bundles["global"]
    )
    parameters = {**scopes["instrument"][0], **scopes["global"][0]}
    tables = {**scopes["instrument"][1], **scopes["global"][1]}
    return parameters, qualify_exported_tables(parameters, tables)


def _global_parameter_names(site_model):
    """Return the names of the sim_telarray parameters in the global scope of a site model."""
    scopes = model_export.to_sim_telarray_site_scopes(
        site_model.bundles["site"], site_model.bundles["global"]
    )
    return set(scopes["global"][0])


def _write_numeric_columns(output_path, columns):
    """Write equally long numeric columns as whitespace-separated rows."""
    with output_path.open("w", encoding="utf-8") as file:
        for row in zip(*columns, strict=True):
            file.write(" ".join(f"{value:.12g}" for value in row) + "\n")


def _dimensionless_values(column):
    """Return a table column as dimensionless values, honoring any unit."""
    return u.Quantity(column, unit=column.unit or u.dimensionless_unscaled).to_value(
        u.dimensionless_unscaled
    )


def _is_table_reference(parameter_data):
    """Return whether a parameter entry references an ECSV table."""
    value = parameter_data.get("value")
    return isinstance(value, str) and value.lower().endswith(".ecsv")


class SimtelConfigWriter:
    """
    SimtelConfigWriter writes sim_telarray configuration files.

    It is designed to be used by model classes (TelescopeModel and ArrayModel) only.

    Parameters
    ----------
    site: str
        South or North.
    model_version: str
        Model version.
    telescope_model_name: str
        Telescope model name.
    layout_name: str
        Layout name.
    label: str
        Instance label. Important for output file naming.
    """

    TAB = " " * 3

    def __init__(
        self,
        site,
        model_version,
        layout_name=None,
        telescope_model_name=None,
        telescope_design_model=None,
        label=None,
        table_reader=None,
        context=None,
    ):
        """Initialize SimtelConfigWriter."""
        self._site = site
        self._model_version = model_version
        self._label = label
        self._layout_name = layout_name
        self._telescope_model_name = telescope_model_name
        self._telescope_design_model = telescope_design_model
        self._table_reader = table_reader
        self._context = context or RunContext.from_environment()
        self._serialized_table_cache = {}
        self._camera_file_cache = {}
        # write nsb_scaling_factor = 1.0 because simtools applied the NSB scaling
        # to the telescope rates
        self.neutral_nsb_scaling = False

    @property
    def label(self):
        """Return the label used for generated configuration files."""
        return self._label

    def write_telescope_config_file(
        self,
        config_file_path,
        parameters,
        telescope_name=None,
        telescope_design_model=None,
        additional_metadata=None,
        global_metadata=None,
    ):
        """
        Write the sim_telarray config file for a single telescope.

        Parameters
        ----------
        config_file_path: str or Path
            Path of the file to write on.
        parameters: dict
            Model parameters
        telescope_name: str
            Name of the telescope (use self._telescope_model_name if None)
        telescope_design_model: str
            Telescope design model.
        additional_metadata: dict
            Additional telescope metadata to include.
        global_metadata: dict, optional
            Global sim_telarray metadata written as ``metaparam global set`` lines.
        """
        logger.debug(f"Writing telescope config file {config_file_path}")

        telescope_name = telescope_name or self._telescope_model_name
        self._validate_config_text(telescope_name)
        _telescope_design_model = telescope_design_model or self._telescope_design_model
        simtel_par = self._get_parameters_for_sim_telarray(
            parameters, config_file_path, telescope_name=telescope_name
        )

        with open(config_file_path, "w", encoding="utf-8") as file:
            self._write_header(file, "TELESCOPE CONFIGURATION FILE")
            file.write(
                "#ifdef TELESCOPE\n"
                f"   echo Configuration for {telescope_name} - TELESCOPE $(TELESCOPE)\n"
                "#endif\n\n"
            )
            for simtel_name, simtel_value in simtel_par.items():
                self._write_telescope_parameter(file, simtel_name, simtel_value)
            metadata = self._get_sim_telarray_metadata(
                "telescope",
                parameters,
                telescope_name,
                additional_metadata=additional_metadata,
                telescope_design_model=_telescope_design_model,
                additional_meta_parameters=[
                    parameter
                    for parameter in (
                        "camera_config_file",
                        "fadc_hg_response_table",
                        "fadc_lg_response_table",
                    )
                    if parameter in simtel_par
                ],
            )
            global_lines = []
            for key, value in (global_metadata or {}).items():
                if value is not None:
                    self._validate_config_text(key)
                    self._validate_config_text(value)
                    global_lines.append(f"metaparam global set {key}={value}")
            sim_telarray_metadata.validate_metadata(global_lines)
            file.write("".join(f"{meta}\n" for meta in [*metadata, *global_lines]))

    def _table_contract(self, parameter_name, parameter_data, destination):
        """Return the sim_telarray serialization contract matching the table of a parameter."""
        table = self._read_parameter_table(parameter_data, destination)
        return sim_telarray_registry.table_contract(parameter_name, list(table.colnames))

    def _write_telescope_parameter(self, file, name, value):
        """Write a telescope parameter, including per-pixel background rates."""
        self._validate_config_text(name)
        if name == "nightsky_background" and isinstance(value, list | np.ndarray):
            if len(value) and all(rate == value[0] for rate in value):
                file.write(f"{name} = all: {value[0]}\n")
                return
            for pixel, rate in enumerate(value):
                file.write(f"{name} = ({pixel}-{pixel}): {rate}\n")
            return
        file.write(f"{name} = {self._get_value_string_for_simtel(value)}\n")

    def _get_parameters_for_sim_telarray(self, parameters, config_file_path, telescope_name=None):
        """Convert model parameters to sim_telarray names and values."""
        simtel_par = {}
        camera_file = self._write_camera_file(
            parameters, config_file_path, telescope_name=telescope_name
        )
        if camera_file is not None:
            simtel_par["camera_config_file"] = camera_file
        elif "camera_config_file" in parameters:
            simtel_par["camera_config_file"] = parameters["camera_config_file"]["value"]
        for par, value in parameters.items():
            if par in _SKIPPED_PARAMETERS:
                continue
            fadc_outputs = self._fadc_templates_for_sim_telarray(par, value, config_file_path)
            if fadc_outputs is not None:
                simtel_par.update(fadc_outputs)
                continue
            simtel_name, simtel_value = self._convert_model_parameters_to_simtel_format(
                self._get_sim_telarray_config_parameter_name(par),
                value["value"],
                config_file_path,
                None,
                parameter_name=par,
                parameter_data=value,
            )
            if simtel_name:
                simtel_par[simtel_name] = simtel_value
        self._add_required_parameters(parameters, simtel_par)

        return dict(
            sorted(self._get_flasher_parameters_for_sim_telarray(parameters, simtel_par).items())
        )

    def _fadc_templates_for_sim_telarray(self, par, value, config_file_path):
        """Return the sim_telarray outputs of a unified FADC table (None for other parameters)."""
        if par != "fadc_pulse_shape" or not _is_table_reference(value):
            return None
        contract = self._table_contract(par, value, Path(config_file_path).parent)
        if contract["table_format"] != "fadc_templates":
            return None
        return self._write_fadc_templates(value, config_file_path, contract)

    @staticmethod
    def _add_required_parameters(parameters, simtel_par):
        """Add parameters sim_telarray requires although the model does not define them."""
        if "stars" not in parameters:  # sim_telarray requires 'stars' to be set
            simtel_par["stars"] = None
        for name, default in _SIM_TELARRAY_DEFAULTS.items():
            if name.startswith("fadc_lg_") and "fadc_lg_response_table" in simtel_par:
                continue  # low-gain channel defined by the response table
            simtel_par.setdefault(name, default)
        if "discriminator_pulse_shape" not in simtel_par and "fadc_pulse_shape" in simtel_par:
            # sim_telarray reads this file at setup even though the signal is unused for
            # digital-sum triggers (the model omits it there); reuse the FADC pulse shape.
            simtel_par["discriminator_pulse_shape"] = simtel_par["fadc_pulse_shape"]

    def _write_fadc_templates(self, parameter_data, config_file_path, contract):
        """Write unified reference and response rows to sim_telarray's three inputs."""
        self._check_simtel_tag(contract)
        table = self._read_parameter_table(parameter_data, Path(config_file_path).parent)
        destination = Path(config_file_path).parent
        suffix = Path(config_file_path).stem
        outputs = {
            "fadc_pulse_shape": get_simtel_table_file_name(parameter_data)
            or f"fadc_pulse_shape-{suffix}.dat",
            "fadc_hg_response_table": f"fadc_hg_response_table-{suffix}.dat",
            "fadc_lg_response_table": f"fadc_lg_response_table-{suffix}.dat",
        }
        self._write_fadc_reference_template(table, destination / outputs["fadc_pulse_shape"])
        for gain, simtel_name in (
            ("HG", "fadc_hg_response_table"),
            ("LG", "fadc_lg_response_table"),
        ):
            self._write_fadc_gain_response(table, gain, destination / outputs[simtel_name])
        return outputs

    def _check_simtel_tag(self, contract):
        """Reject known incompatible builds for the table format of a contract."""
        incompatible = contract.get("incompatible_tags", [])
        if not incompatible:
            return
        table_format = contract["table_format"]
        try:
            tag = dependencies.get_build_options(
                run_time=self._context.run_time, context=self._context
            ).get("simtel_tag")
        except FileNotFoundError:
            logger.warning("Cannot check sim_telarray compatibility: build options unavailable")
            return
        if not tag:
            logger.warning("Cannot check sim_telarray compatibility: build tag unavailable")
            return
        if tag in incompatible:
            raise ValueError(
                f"{INCOMPATIBLE_SIMTEL_MARKER} {table_format} tables are incompatible with "
                f"sim_telarray {tag}; use a compatible build."
            )

    @staticmethod
    def _write_fadc_reference_template(table, output_path):
        """Write HG and LG unsmeared reference pulses on their shared time grid."""
        reference = table[table["template_kind"] == "single_pe"]
        channels = {}
        for gain in ("HG", "LG"):
            selected = reference[reference["gain"] == gain]
            if len(selected) == 0:
                raise ValueError(f"Unified FADC table has no {gain} reference pulse")
            selected.sort("time")
            channels[gain] = selected
        high, low = channels["HG"], channels["LG"]
        if len(high) != len(low) or list(high["time"]) != list(low["time"]):
            raise ValueError("HG and LG reference pulses must share their time grid")
        columns = (
            u.Quantity(high["time"], unit=high["time"].unit or u.ns).to_value(u.ns),
            _dimensionless_values(high["amplitude"]),
            _dimensionless_values(low["amplitude"]),
        )
        _write_numeric_columns(output_path, columns)

    @staticmethod
    def _write_fadc_gain_response(table, gain, output_path):
        """Write one gain's intensity-dependent response rows."""
        selected = table[
            (table["template_kind"] == "intensity_dependent") & (table["gain"] == gain)
        ]
        if len(selected) == 0:
            raise ValueError(f"Unified FADC table has no {gain} response templates")
        selected.sort(["intensity", "time"])
        columns = (
            _dimensionless_values(selected["intensity"]),
            u.Quantity(selected["time"], unit=selected["time"].unit or u.ns).to_value(u.ns),
            _dimensionless_values(selected["amplitude"]),
        )
        _write_numeric_columns(output_path, columns)

    def _write_camera_file(self, parameters, config_file_path, telescope_name=None):
        """Write a sim_telarray camera file from independent camera parameters."""
        present = [name for name in _CAMERA_COMPONENT_PARAMETERS if name in parameters]
        if not present:
            return None
        missing = sorted(set(_REQUIRED_CAMERA_PARAMETERS) - set(parameters))
        if missing:
            raise ValueError(f"Camera component parameters are missing: {missing}")

        destination = Path(config_file_path).parent
        telescope_name = telescope_name or Path(config_file_path).stem
        cache_key = repr(
            tuple((name, parameters.get(name)) for name in _CAMERA_COMPONENT_PARAMETERS)
        )
        shared_camera = self._telescope_design_model is not None and all(
            parameters[name].get("owner") == self._telescope_design_model for name in present
        )
        camera_name = self._telescope_design_model if shared_camera else telescope_name
        output = destination / f"camera-{camera_name}.dat"
        if output.is_file() and (shared_camera or self._camera_file_cache.get(output) == cache_key):
            return output.name

        pixel_types = self._write_lightguide_tables(parameters, destination, telescope_name)
        pixels = self._validated_camera_pixels(parameters, destination)
        configuration = {
            "rotate": self._parameter_value(parameters, "camera_rotate"),
            "pixel_types": pixel_types,
            "pixels": pixels,
            "triggers": self._camera_trigger_groups(parameters, destination),
            "trigger_members": self._camera_table_records(
                parameters, "camera_trigger_members", destination
            ),
        }
        result = simtel_file_writer.write_camera_file(configuration, output)
        self._camera_file_cache[output] = cache_key
        return result

    def write_camera_file(self, parameters, config_file_path, telescope_name):
        """Write the sim_telarray camera file of one telescope; return its file name or None."""
        return self._write_camera_file(parameters, config_file_path, telescope_name=telescope_name)

    def _write_lightguide_tables(self, parameters, destination, telescope_name):
        """Return pixel types with light-guide table references written to sim_telarray files."""
        pixel_types = deepcopy(self._parameter_value(parameters, "camera_pixel_types"))
        for pixel_type in pixel_types:
            for parameter_key, output_key in _LIGHTGUIDE_KEYS:
                parameter_name = pixel_type.pop(parameter_key, None)
                if parameter_name is not None:
                    pixel_type[output_key] = self.write_parameter_table(
                        parameter_name,
                        parameters[parameter_name],
                        destination,
                        f"{parameter_name}-{telescope_name}.dat",
                        require_rows=True,
                    )
        return pixel_types

    def _camera_trigger_groups(self, parameters, destination):
        """Return the trigger groups, each with the camera trigger type as its kind."""
        kind = self._parameter_value(parameters, "camera_trigger_type")
        return [
            {**group, "kind": kind}
            for group in self._camera_table_records(
                parameters, "camera_trigger_groups", destination
            )
        ]

    def _validated_camera_pixels(self, parameters, destination):
        """Return camera pixel rows after checking them against the expected pixel count.

        The per-pixel tables are joined by pixel_id; a missing table or pixel uses the default.
        """
        pixels = self._camera_table_records(parameters, "camera_pixel_layout", destination)
        expected_pixels = self._parameter_value(parameters, "camera_pixels")
        if expected_pixels is not None and int(expected_pixels) != len(pixels):
            raise ValueError(
                f"camera_pixels={expected_pixels} does not match camera layout rows={len(pixels)}"
            )
        for parameter_name, column, default in _PIXEL_TABLE_JOINS:
            values = self._pixel_table_values(parameters, parameter_name, column, destination)
            for pixel in pixels:
                pixel[column] = values.get(pixel["pixel_id"], default)
        return pixels

    def _pixel_table_values(self, parameters, parameter_name, column, destination):
        """Return the values of one per-pixel table keyed by pixel_id (empty if absent)."""
        if parameters.get(parameter_name) is None:
            return {}
        return {
            record["pixel_id"]: record[column]
            for record in self._camera_table_records(parameters, parameter_name, destination)
        }

    @staticmethod
    def _parameter_value(parameters, parameter_name):
        """Return a selected parameter value or ``None`` for an absent optional value."""
        return (parameters.get(parameter_name) or {}).get("value")

    def _camera_table_records(self, parameters, parameter_name, destination):
        """Return the rows of an exported camera component table as scalar dicts."""
        parameter_data = parameters.get(parameter_name)
        if parameter_data is None:
            raise ValueError(f"Camera component parameter is missing: {parameter_name}")
        table = self._read_parameter_table(parameter_data, destination)
        columns = [[getattr(v, "value", v) for v in table[column]] for column in table.colnames]
        return [dict(zip(table.colnames, row)) for row in zip(*columns)]

    def _read_parameter_table(self, parameter_data, destination):
        """Return the astropy table of a sim_telarray file entry (ECSV in the destination)."""
        if self._table_reader is not None:
            return self._table_reader(parameter_data)
        return Table.read(Path(destination) / parameter_data["value"], format="ascii.ecsv")

    def write_parameter_table(
        self, parameter_name, parameter_data, destination, default_name, require_rows=False
    ):
        """Write an ECSV model parameter as sim_telarray table unless it is already up to date.

        The ECSV file named by the parameter value is read from ``destination``; the
        sim_telarray table is written there too. Returns the name of the written table.
        """
        shared_name = get_simtel_table_file_name(parameter_data)
        output_name = shared_name or default_name
        output_path = Path(destination) / output_name
        serialization_key = repr((parameter_name, parameter_data))
        if not (
            output_path.is_file()
            and (
                shared_name is not None
                or self._serialized_table_cache.get(output_path) == serialization_key
            )
        ):
            table = self._read_parameter_table(parameter_data, destination)
            if require_rows and len(table) == 0:
                raise ValueError(f"Selected lightguide parameter is empty: {parameter_name}")
            contract = sim_telarray_registry.table_contract(parameter_name, list(table.colnames))
            table_serializers.write_simtel_table(
                table, destination, contract=contract, output_name=output_name
            )
            self._serialized_table_cache[output_path] = serialization_key
        return output_name

    @staticmethod
    def _get_sim_telarray_config_parameter_name(parameter_name):
        """Return the sim_telarray name when it is an ordinary config parameter."""
        simtel_name = sim_telarray_registry.config_name(parameter_name)
        mode = sim_telarray_registry.meta_parameter_mode(parameter_name)
        return None if simtel_name and mode == "set" else simtel_name

    def _get_flasher_parameters_for_sim_telarray(self, parameters, simtel_par):
        """Combine flasher pulse time parameters into the single sim_telarray parameter set."""
        if "flasher_pulse_shape" not in parameters:
            return simtel_par

        mapping = {
            "gauss": "laser_pulse_sigtime",
            "tophat": "laser_pulse_twidth",
            "gauss-exponential": "laser_pulse_sigtime",
        }
        shape, width, exp_decay = self._parameter_value(parameters, "flasher_pulse_shape")
        shape = shape.lower()
        simtel_par["laser_pulse_exptime"] = exp_decay if ("exponential" in shape) else 0.0
        simtel_par.update(dict.fromkeys(mapping.values(), 0.0))
        if shape in mapping:
            simtel_par[mapping[shape]] = width
        elif shape != "exponential":
            logger.warning(f"Flasher pulse shape '{shape}' without width definition")

        return simtel_par

    def _get_value_string_for_simtel(self, value):
        """Return a value string for simtel (none, 0/1 for booleans, space-separated lists)."""
        value = "none" if value is None else value  # simtel requires 'none'
        if isinstance(value, bool):
            value = 1 if value else 0
        elif isinstance(value, list | np.ndarray):
            value = value_conversion.convert_list_to_string(value, shorten_list=True)
        self._validate_config_text(value)
        return value

    @staticmethod
    def _validate_config_text(value):
        """Reject control characters in values written to configuration records."""
        if any(ord(character) < 32 or ord(character) == 127 for character in str(value)):
            raise ValueError("sim_telarray configuration values cannot contain control characters")

    def _config_type_meta_parameters(self, config_type, telescope_model_name, design_model):
        """Return the release/config header lines and metaparam prefix for a config type."""
        meta_parameters = [
            f"config_release = {self._model_version} with simtools v{simtools.version.__version__}",
            f"config_version = {self._model_version}",
        ]
        design_model = design_model or "design_model_not_set"
        if config_type == "telescope":
            meta_parameters.extend(
                [
                    f"camera_config_name = {design_model}",
                    f"camera_config_variant = {telescope_model_name}",
                    f"camera_config_version = {self._model_version}",
                    f"optics_config_name = {design_model}",
                    f"optics_config_variant = {telescope_model_name}",
                    f"optics_config_version = {self._model_version}",
                ]
            )
            return meta_parameters, "metaparam telescope"
        if config_type == "site":
            meta_parameters.extend(
                [
                    f"site_config_name = {self._site}",
                    "site_config_variant = ",
                    f"site_config_version = {self._model_version}",
                    f"array_config_name = {self._layout_name}",
                    "array_config_variant = ",
                    f"array_config_version = {self._model_version}",
                    "metaparam global add random_seed",
                ]
            )
            return meta_parameters, "metaparam global"
        raise ValueError(f"Unknown metadata type {config_type}")

    @staticmethod
    def _model_parameter_meta_lines(model_parameters, prefix):
        """Return add/set metaparam lines for model parameters known to sim_telarray."""
        lines = []
        for key, value in (model_parameters or {}).items():
            if key == "camera_config_file":
                continue
            simtel_name = sim_telarray_registry.config_name(key)
            mode = sim_telarray_registry.meta_parameter_mode(key)
            if simtel_name and mode == "add":
                lines.append(f"{prefix} add {simtel_name}")
            elif simtel_name and mode == "set":
                lines.append(f"{prefix} set {simtel_name}={value['value']}")
        return lines

    def _get_sim_telarray_metadata(
        self,
        config_type,
        model_parameters,
        telescope_model_name,
        additional_metadata=None,
        telescope_design_model=None,
        additional_meta_parameters=None,
    ):
        """Return sim_telarray metadata lines for a 'telescope' or 'site' configuration file."""
        meta_parameters, prefix = self._config_type_meta_parameters(
            config_type, telescope_model_name, telescope_design_model
        )
        meta_parameters.extend(self._model_parameter_meta_lines(model_parameters, prefix))

        for parameter in additional_meta_parameters or []:
            meta_parameters.append(f"{prefix} add {parameter}")

        for key, value in (additional_metadata or {}).items():
            if value is not None:
                meta_parameters.append(f"{prefix} set {key}={value}")

        for line in meta_parameters:
            self._validate_config_text(line)
        sim_telarray_metadata.validate_metadata(meta_parameters)
        return meta_parameters

    def write_array_config_file(
        self, config_file_path, telescope_model, site_model, additional_metadata=None
    ):
        """
        Write the sim_telarray config file for an array of telescopes.

        Parameters
        ----------
        config_file_path: str or Path
            Path of the file to write on.
        telescope_model: dict of TelescopeModel
            Dictionary of TelescopeModel's instances as used by the ArrayModel instance.
        site_model: Site model
            Site model.
        additional_metadata: dict
            Dictionary with additional metadata to include.

        Raises
        ------
        FileExistsError
            If the config file already exists.
        """
        config_file_directory = Path(config_file_path).parent
        config_file_path = Path(config_file_path)
        if config_file_path.exists():
            raise FileExistsError(f"Array config file {config_file_path} already exists.")

        with open(config_file_path, "w", encoding="utf-8") as file:
            self._write_header(file, "ARRAY CONFIGURATION FILE")

            file.write("#ifndef TELESCOPE\n# define TELESCOPE 0\n#endif\n\n")

            # TELESCOPE 0 - global parameters
            file.write(
                "#if TELESCOPE == 0\n"
                f"{self.TAB}echo *****************************\n"
                f"{self.TAB}echo Site: {self._site}\n"
                f"{self.TAB}echo LayoutName: {self._layout_name}\n"
                f"{self.TAB}echo ModelVersion: {self._model_version}\n"
                f"{self.TAB}echo *****************************\n\n"
            )

            self._write_simtools_parameters(file)

            global_names = _global_parameter_names(site_model)
            global_parameters = {
                name: parameter
                for name, parameter in get_simtel_site_parameters(site_model).items()
                if name not in global_names
            }
            if self.neutral_nsb_scaling and "nsb_scaling_factor" in global_parameters:
                global_parameters["nsb_scaling_factor"] = {
                    **global_parameters["nsb_scaling_factor"],
                    "value": 1.0,
                }
            self._write_site_parameters(
                file,
                global_parameters,
                config_file_path,
                telescope_model,
                additional_metadata,
            )

            file.write(self.TAB + f"maximum_telescopes = {len(telescope_model)}\n\n")

            # Default telescope in sim_telarray - 0th tel in telescope list
            _, first_telescope = next(iter(telescope_model.items()))
            invalid_telescope_name = "InvalidTelescope"
            invalid_telescope_config = f"{invalid_telescope_name}.cfg"
            self._validate_include_file_name_length(invalid_telescope_config)
            file.write(f"# include <{invalid_telescope_config}>\n\n")
            dummy_parameters, _ = instrument_and_global_parameters(first_telescope)
            dummy_parameters = deepcopy(dummy_parameters)
            if self.neutral_nsb_scaling:
                # telescopes inherit the dummy (default) setup; it must not autoscale NSB
                dummy_parameters = scale_nsb_parameters(dummy_parameters, _NEUTRAL_NSB, 1.0)
            self.write_dummy_telescope_configuration_file(
                dummy_parameters,
                config_file_directory / f"{invalid_telescope_name}.cfg",
                invalid_telescope_name,
            )

            for count, (tel_name, tel_model) in enumerate(telescope_model.items()):
                self._validate_config_text(tel_name)
                tel_config_file = tel_model.config_file_path.name
                self._validate_include_file_name_length(tel_config_file)
                file.write(f"% {tel_name}\n")
                file.write(f"#elif TELESCOPE == {count + 1}\n\n")
                file.write(f"# include <{tel_config_file}>\n\n")
            file.write("#endif \n\n")  # configuration files need to end with \n\n

    def _validate_include_file_name_length(self, file_name):
        """Validate include-file names against the sim_telarray parser word-length limit."""
        self._validate_config_text(file_name)
        if any(character in file_name for character in "<>"):
            raise ValueError(f"Invalid sim_telarray include filename: {file_name!r}")
        if len(file_name) > SIM_TELARRAY_INCLUDE_FILENAME_MAX_LENGTH:
            raise ValueError(
                "sim_telarray include filename exceeds parser limit "
                f"({len(file_name)}>{SIM_TELARRAY_INCLUDE_FILENAME_MAX_LENGTH}): {file_name}"
            )

    def write_single_mirror_list_file(
        self, mirror_number, mirrors, single_mirror_list_file, set_focal_length_to_zero=False
    ):
        """
        Write the sim_telarray mirror list file for a single mirror.

        Parameters
        ----------
        mirror_number: int
            Mirror number.
        mirrors: Mirrors
            Instance of Mirrors.
        single_mirror_list_file: str or Path
            Path of the file to write on.
        set_focal_length_to_zero: bool
            Flag to set the focal length to zero.
        """
        _, _, mirror_panel_diameter, focal_length, shape_type = (
            mirrors.get_single_mirror_parameters(mirror_number)
        )
        with open(single_mirror_list_file, "w", encoding="utf-8") as file:
            self._write_header(file, "MIRROR LIST FILE", "#")
            file.write(
                "# Column 1: X pos. [cm] (North/Down)\n"
                "# Column 2: Y pos. [cm] (West/Right from camera)\n"
                "# Column 3: flat-to-flat diameter [cm]\n"
                "# Column 4: focal length [cm], typically zero = adapting in sim_telarray.\n"
                "# Column 5: shape type: 0=circular, 1=hex. with flat side parallel to y, "
                "2=square, 3=other hex. (default: 0)\n"
                "# Column 6: Z pos (height above dish backplane) [cm], typ. omitted (or zero)"
                " to adapt to dish shape settings.\n"
                "#\n"
                f"0. 0. {mirror_panel_diameter.to('cm').value} "
                f"{focal_length.to('cm').value if not set_focal_length_to_zero else 0} "
                f"{shape_type} 0.\n"
            )

    def _write_header(self, file, title, comment_char="%"):
        """Write a generic header with site, model version and optional names."""
        sep = f"{comment_char}{50 * '='}"
        optional = {
            "TelescopeModelName": self._telescope_model_name,
            "LayoutName": self._layout_name,
            "Label": self._label,
        }
        lines = [
            sep,
            f"{comment_char} {title}",
            f"{comment_char} Site: {self._site}",
            f"{comment_char} ModelVersion: {self._model_version}",
            *(f"{comment_char} {key}: {val}" for key, val in optional.items() if val is not None),
            sep,
            comment_char,
        ]
        for line in lines:
            self._validate_config_text(line)
        file.write("".join(f"{line}\n" for line in lines))

    def _write_simtools_parameters(self, file):
        """Write simtools-specific parameters as metadata."""
        meta_items = {
            "simtools_version": simtools.version.__version__,
            "simtools_model_production_version": self._model_version,
            **dependencies.get_dependency_metadata(context=self._context),
        }
        try:
            build_opts = dependencies.get_build_options(context=self._context)
            for key, value in build_opts.items():
                if key in dependencies.SIMTEL_METADATA_BUILD_OPTION_KEYS:
                    meta_items[f"simtools_{key}"] = value
        except FileNotFoundError, TypeError:
            pass  # don't expect build_opts.yml to be present on all systems

        # CORSIKA executable without _flat/_curved suffix (do not know here if curved or flat)
        try:
            meta_items["simtools_corsika_exec"] = (
                self._context.software.corsika_exe.name.removesuffix("_flat")
            )
        except AttributeError as exc:
            raise AttributeError("CORSIKA executable path is not set in settings.") from exc

        file.write(f"{self.TAB}% Simtools parameters\n")
        meta_lines = [
            f"metaparam global set {key} = {value}"
            for key, value in meta_items.items()
            if not isinstance(value, list)
        ]
        for line in meta_lines:
            self._validate_config_text(line)
        sim_telarray_metadata.validate_metadata(meta_lines)
        file.write("".join(f"{self.TAB}{line}\n" for line in meta_lines))

    def _write_site_parameters(
        self, file, site_parameters, model_path, telescope_model, additional_metadata=None
    ):
        """Write site parameters and their sim_telarray metadata."""
        file.write(self.TAB + "% Site parameters\n")
        for par, value in site_parameters.items():
            simtel_name, simtel_value = self._convert_model_parameters_to_simtel_format(
                self._get_sim_telarray_config_parameter_name(par),
                value["value"],
                model_path,
                telescope_model,
                parameter_name=par,
                parameter_data=value,
            )
            if simtel_name is not None:
                self._validate_config_text(simtel_value)
                file.write(f"{self.TAB}{simtel_name} = {simtel_value}\n")
        for name, default in _SIM_TELARRAY_SITE_DEFAULTS.items():
            if name not in site_parameters:
                file.write(f"{self.TAB}{name} = {default}\n")
        for meta in self._get_sim_telarray_metadata(
            "site", site_parameters, None, additional_metadata
        ):
            file.write(f"{self.TAB}{meta}\n")
        file.write("\n")

    def _convert_model_parameters_to_simtel_format(
        self,
        simtel_name,
        value,
        model_path,
        telescope_model,
        parameter_name=None,
        parameter_data=None,
    ):
        """Convert a model parameter value to sim_telarray format (may write a table file)."""
        if simtel_name is None:
            return None, None
        if simtel_name in {"primary_segmentation", "secondary_segmentation"} and isinstance(
            value, list
        ):
            owner = parameter_data.get("owner")
            shared_output = owner is not None and owner == self._telescope_design_model
            suffix = owner if shared_output else Path(model_path).stem
            output = Path(model_path).parent / f"{parameter_name}-{suffix}.dat"
            if shared_output and output.is_file():
                return simtel_name, output.name
            return simtel_name, segmentation.write_mirror_segmentation(value, output)
        if isinstance(value, str) and value.lower().endswith(".ecsv"):
            return simtel_name, self._write_table_parameter_file(
                simtel_name, value, model_path, telescope_model, parameter_name, parameter_data
            )
        conversions = {
            "array_triggers": lambda: self._write_array_triggers_file(
                value, model_path, telescope_model
            ),
            "fadc_pulse_shape": lambda: self._write_table_parameter_file(
                "fadc_pulse_shape",
                value,
                model_path,
                telescope_model,
                parameter_name,
                parameter_data,
            ),
        }
        if simtel_name in conversions:
            value = conversions[simtel_name]()
        return simtel_name, value

    def _write_table_parameter_file(
        self,
        parameter_name,
        value,
        model_path,
        _telescope_model,
        source_parameter=None,
        parameter_data=None,
    ):
        """Write an ECSV table parameter as sim_telarray table; return its basename or value."""
        if isinstance(value, str) and value.lower().endswith(".ecsv"):
            name = source_parameter or parameter_name
            return self.write_parameter_table(
                name,
                parameter_data,
                Path(model_path).parent,
                f"{name}-{Path(model_path).stem}.dat",
            )
        if not isinstance(value, dict):
            return value
        raise TypeError("sim_telarray table writing requires a validated Astropy ECSV table")

    def _write_array_triggers_file(self, array_triggers, model_path, telescope_model):
        """Write the array trigger definition file (simtel format) and return its basename."""
        trigger_per_telescope_type = {}
        for count, tel_name in enumerate(telescope_model.keys()):
            telescope_type = names.get_array_element_type_from_name(tel_name)
            trigger_per_telescope_type.setdefault(telescope_type, []).append(count + 1)

        lines = []
        non_hardstereo_groups = {}
        all_non_hardstereo_tels = []
        for tel_type, tel_list in trigger_per_telescope_type.items():
            trigger = self._array_trigger_entry(array_triggers, tel_type, len(tel_list))
            width = trigger["width"]["value"] * u.Unit(trigger["width"]["unit"]).to("ns")
            sep = trigger.get("min_separation")
            minsep = None
            if sep is not None:
                minsep = sep["value"] * u.Unit(sep["unit"]).to("cm")
            multiplicity = trigger["multiplicity"]["value"]
            if trigger.get("hard_stereo", {}).get("value"):
                lines.append(self._trigger_line(multiplicity, tel_list, width, minsep, True))
            else:
                non_hardstereo_groups.setdefault((width, minsep, multiplicity), []).extend(tel_list)
                all_non_hardstereo_tels.extend(tel_list)

        # Individual non-hardstereo groups if they have different parameters
        if len(non_hardstereo_groups) > 1:
            lines += [
                self._trigger_line(multiplicity, tel_list, width, minsep)
                for (width, minsep, multiplicity), tel_list in non_hardstereo_groups.items()
            ]
        # Combined line with all non-hardstereo telescopes using shortest values and the
        # smallest multiplicity of the combined groups
        if all_non_hardstereo_tels:
            group_keys = list(non_hardstereo_groups)
            minseps = [minsep for _, minsep, _ in group_keys if minsep is not None]
            lines.append(
                self._trigger_line(
                    min(multiplicity for _, _, multiplicity in group_keys),
                    sorted(all_non_hardstereo_tels),
                    min(width for width, _, _ in group_keys),
                    min(minseps) if minseps else None,
                )
            )

        array_triggers_file = "array_triggers.dat"
        model_path = Path(model_path)
        model_directory = model_path if model_path.is_dir() else model_path.parent
        with open(model_directory / array_triggers_file, "w", encoding="utf-8") as file:
            file.write("# Array trigger definition\n" + "".join(f"{line}\n" for line in lines))

        return array_triggers_file

    @staticmethod
    def _array_trigger_entry(array_triggers, tel_type, n_telescopes):
        """Return the array trigger entry of a telescope type (single telescope or array)."""
        suffix = "_single_telescope" if n_telescopes == 1 else "_array"
        name = tel_type + suffix
        trigger = next((t for t in array_triggers if t["name"] == name), None)
        if trigger is None:
            raise ValueError(
                f"Array trigger entry {name!r} is missing for telescope type {tel_type!r}"
            )
        return trigger

    @staticmethod
    def _trigger_line(multiplicity, tel_list, width, minsep, hardstereo=False):
        """Return one sim_telarray 'Trigger' line."""
        line = f"Trigger {multiplicity} of " + ", ".join(map(str, tel_list)) + f" width {width}"
        if hardstereo:
            line += " hardstereo"
        if minsep is not None:
            line += f" minsep {minsep}"
        return line

    def write_dummy_telescope_configuration_file(
        self, parameters, config_file_path, telescope_name
    ):
        """
        Write 'dummy' telescope configuration file used as zeroth telescope in sim_telarray.

        Replaces key telescope configuration values with dummy values.

        Parameters
        ----------
        parameters: dict
            Telescope parameters used as template.
        config_file_path: str or Path
            Path of the dummy configuration file to write on.
        telescope_name: str
            Name of the telescope.
        """
        dummy_defaults = {
            "camera_config_file": f"{telescope_name}_single_pixel_camera.dat",
            "discriminator_pulse_shape": f"{telescope_name}_pulse.dat",
            "fadc_pulse_shape": f"{telescope_name}_pulse.dat",
            "fadc_hg_response_table": "none",
            "fadc_lg_response_table": "none",
            "mirror_list": f"{telescope_name}_single_12m_mirror.dat",
            "mirror_reflectivity": f"{telescope_name}_reflectivity.dat",
            "camera_pixels": 1,
            "trigger_pixels": 1,
            "num_gains": 1,
            "fadc_bins": 10,
            "disc_bins": 10,
            "fadc_sum_bins": 10,
            "fadc_sum_offset": 0,
            "asum_threshold": 9999,
            "dsum_threshold": 9999,
            "discriminator_threshold": 9999,
            "fadc_amplitude": 1.0,
            "discriminator_amplitude": 1.0,
        }

        for key, val in dummy_defaults.items():
            if key in parameters:
                parameters[key]["value"] = val

        parameters["camera_config_file"] = {"value": dummy_defaults["camera_config_file"]}

        camera_components = {
            n: parameters.pop(n) for n in _CAMERA_COMPONENT_PARAMETERS if n in parameters
        }
        try:
            self.write_telescope_config_file(config_file_path, parameters, telescope_name)
        finally:
            parameters.update(camera_components)

        t = telescope_name
        dummy_files = {
            f"{t}_single_12m_mirror.dat": "0 0 1200 0.0 0\n",
            f"{t}_reflectivity.dat": "".join(f"{w} 0.8\n" for w in range(200, 801, 50)),
            f"{t}_single_pixel_camera.dat": (
                f'PixType 1   0  0 300   1 300 0.00   "{t}_funnel.dat"\n'
                "Pixel 0 1 0. 0.  0  0  0 0x00 1\n"
                "Trigger 1 of 0\n"
            ),
            f"{t}_funnel.dat": "".join(f"{a} 0.78 1.5\n" for a in range(36)),
            f"{t}_pulse.dat": "0 0 0\n1 1 1\n2 2 2\n3 3 3\n4 0 0\n",
        }
        config_directory = Path(config_file_path).parent
        for file_name, text in dummy_files.items():
            (config_directory / file_name).write_text(text, encoding="utf-8")
