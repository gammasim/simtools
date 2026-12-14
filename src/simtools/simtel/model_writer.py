"""Write sim_telarray configuration and native tables from simulation models."""

import logging
from copy import deepcopy
from pathlib import Path

import astropy.units as u
from astropy.table import Table

from simtools.model import sim_telarray_registry
from simtools.model_repository.asset_names import get_simtel_table_file_name
from simtools.runtime.context import RunContext
from simtools.sim_events.formats.readers import get_reader
from simtools.sim_events.simulation_parameters import CALIBRATION_RUN_MODES
from simtools.simtel import simtel_seeds, table_serializers
from simtools.simtel.sim_telarray_metadata import get_ctao_simtel_metadata
from simtools.simtel.simtel_config_writer import (
    SimtelConfigWriter,
    get_simtel_site_parameters,
    instrument_and_global_parameters,
)
from simtools.simulation.nsb import (
    NSB_PARAMETERS,
    nsb_rate_factor,
    scale_nsb_parameters,
    site_nsb_factor,
)
from simtools.utils import names

_CORSIKA_FILE = "corsika_file"
_PRIMARY = "primary"
_ZENITH_ANGLE = "zenith_angle"
_AZIMUTH_ANGLE = "azimuth_angle"
SIMTEL_SOFTWARE = "sim_telarray"


def get_model_writer(model, simulation_software="sim_telarray", context=None):
    """Return the selected model configuration writer, retaining its table cache.

    Parameters
    ----------
    model : ModelParameter or ArrayModel
        Resolved simulation model.
    simulation_software : str
        Registered configuration writer.
    context : RunContext, optional
        Run context; the model's own context is used if not given.

    Returns
    -------
    object
        Software-specific model writer.

    Raises
    ------
    ValueError
        If the selected software is not registered.
    """
    try:
        factory = _WRITERS[simulation_software]
    except KeyError as exc:
        raise ValueError(f"Unknown model configuration writer '{simulation_software}'.") from exc
    if simulation_software not in model.configuration_writers:
        model.configuration_writers[simulation_software] = factory(model, context=context)
    return model.configuration_writers[simulation_software]


class SimtelModelWriter:
    """Export a resolved model in sim_telarray configuration formats.

    Parameters
    ----------
    model : ModelParameter or ArrayModel
        Model providing validated parameters, tables, and output paths.
    """

    def __init__(self, model, context=None):
        self.model = model
        self.context = context or getattr(model, "context", None) or RunContext.from_environment()
        self._logger = logging.getLogger(__name__)
        self._serialized_tables = {}
        self.config_writer = None
        self.single_mirror_list_file_paths = {}
        self.telescope_model_files_exported = False
        self.array_model_file_exported = False
        self.nsb_settings = None
        self.nsb_site_manual = 1.0
        # NSB parameters as written by write_sim_telarray_config_file; None if not scaled
        self.written_nsb_parameters = None

    def write_sim_telarray_config_file(
        self, additional_models=None, label=None, global_metadata=None
    ):
        """
        Write the sim_telarray configuration file.

        Parameters
        ----------
        additional_models: TelescopeModel or SiteModel
            Model object for additional parameter to be written to the config file.
        label: str or None
            Optional label override used for output file naming.
        global_metadata: dict or None
            Global sim_telarray metadata (``metaparam global set``) written to the file.
        """
        parameters, tables = instrument_and_global_parameters(self.model)
        write_table_files(tables, self.model.config_file_directory)
        if "correct_nsb_spectrum_to_telescope_altitude" in parameters:
            self.export_nsb_spectrum_to_telescope_altitude_correction_file(
                model_directory=self.model.config_file_directory
            )
        self._add_additional_models(additional_models, parameters)
        metadata = None
        if self.nsb_settings is None:
            self.written_nsb_parameters = None
        else:
            metadata = {
                "nsb_applied_scaling_factor": nsb_rate_factor(
                    parameters, self.nsb_settings, self.nsb_site_manual
                )
            }
            parameters = scale_nsb_parameters(parameters, self.nsb_settings, self.nsb_site_manual)
            self.written_nsb_parameters = {
                name: parameters[name] for name in NSB_PARAMETERS if name in parameters
            }

        # Ensure the writer label matches the config file naming label
        self._load_simtel_config_writer(label=label if label is not None else self.model.label)
        self.config_writer.write_telescope_config_file(
            config_file_path=self.model.config_file_path,
            parameters=parameters,
            additional_metadata=metadata,
            global_metadata=global_metadata,
        )
        return self.model.config_file_path

    def _add_additional_models(self, additional_models, parameters):
        """Add additional models to the current model parameters."""
        if additional_models is None:
            return

        if isinstance(additional_models, dict):
            for additional_model in additional_models.values():
                self._add_additional_models(additional_model, parameters)
            return

        additional_parameters, additional_tables = instrument_and_global_parameters(
            additional_models
        )
        # Array triggers describe the whole array and are written with the array configuration.
        additional_parameters.pop("array_triggers", None)
        parameters.update(additional_parameters)
        write_table_files(additional_tables, self.model.config_file_directory)

    def _load_simtel_config_writer(self, label=None):
        """Load the SimtelConfigWriter object."""
        desired_label = self.model.label if label is None else label
        if self.config_writer is None or desired_label != self.config_writer.label:
            self.config_writer = SimtelConfigWriter(
                site=self.model.site,
                telescope_model_name=self.model.name,
                telescope_design_model=self.model.design_model,
                model_version=self.model.model_version,
                label=desired_label,
                context=self.context,
            )

    def export_nsb_spectrum_to_telescope_altitude_correction_file(self, model_directory):
        """
        Export the NSB correction table and its native source file.

        Camera-efficiency calculations correct the NSB spectrum from the original altitude used in
        the Benn & Ellison model to the telescope altitude. The correction table is a
        simulation-software parameter and is not included in the ordinary model-parameter export.
        This method exports both the source file and the native table used by the calculation.

        Parameters
        ----------
        model_directory: Path
            Model directory to export the file to.
        """
        parameter_name = "correct_nsb_spectrum_to_telescope_altitude"
        parameters, _ = instrument_and_global_parameters(self.model)
        if parameter_name not in parameters:
            return
        parameter = deepcopy(parameters[parameter_name])
        self._export_ecsv_as_simtel_table(
            parameter_name,
            parameter,
            model_directory,
            table_format="atmospheric_transmission",
        )

    def _export_ecsv_as_simtel_table(
        self,
        parameter_name,
        parameter,
        model_directory,
        table_format,
        output_name=None,
    ):
        """Export an ECSV model asset in the native sim_telarray table format."""
        if Path(parameter["value"]).suffix.lower() != ".ecsv":
            return None

        table = Table.read(Path(model_directory) / parameter["value"], format="ascii.ecsv")
        contract = sim_telarray_registry.table_contract(parameter_name, list(table.colnames))
        contract["table_format"] = table_format
        generated_output_name = get_simtel_table_file_name(parameter)
        shared_output = generated_output_name is not None and (
            output_name is None or output_name == generated_output_name
        )
        output_name = output_name or generated_output_name
        output_name = output_name or f"{parameter_name}-{self.model.name}.dat"
        output_path = Path(model_directory) / output_name
        cache_key = repr((parameter_name, parameter, table_format, output_name))
        if output_path.is_file() and (
            shared_output or self._serialized_tables.get(output_path) == cache_key
        ):
            return output_path.name
        result = table_serializers.write_simtel_table(
            table,
            model_directory,
            contract=contract,
            output_name=output_name,
        )
        self._serialized_tables[output_path] = cache_key
        return result

    def export_model_parameter_as_simtel_file(
        self, parameter_name, model_directory, table_format, output_name
    ):
        """Export an ECSV model parameter in the native sim_telarray format."""
        parameters, tables = self.model.sim_telarray_parameters()
        parameter = parameters[parameter_name].copy()
        source_name = parameter["value"]
        if source_name in tables:
            write_table_files({source_name: tables[source_name]}, model_directory)
        return self._export_ecsv_as_simtel_table(
            parameter_name,
            parameter,
            model_directory,
            table_format=table_format,
            output_name=output_name,
        )

    def export_simtel_telescope_config_files(self):
        """Export sim_telarray configuration files for all telescopes into the model directory."""
        site_manual = 1.0
        if self.nsb_settings is not None:
            site_manual = site_nsb_factor(get_simtel_site_parameters(self.model.site_model))

        exported_models = []
        for tel_model in self.model.telescope_models.values():
            name = tel_model.name
            if name not in exported_models:
                writer = get_model_writer(tel_model, context=self.context)
                writer.nsb_settings = self.nsb_settings
                writer.nsb_site_manual = site_manual
                writer.write_sim_telarray_config_file(
                    additional_models=self.model.calibration_models.get(tel_model.name)
                )
                exported_models.append(name)
            else:
                self._logger.debug(
                    f"Configuration file for telescope {name} already exists - skipping"
                )

        self.telescope_model_files_exported = True

    def export_sim_telarray_config_file(self):
        """Export sim_telarray configuration file for the array into the model directory."""
        _, site_tables = self.model.site_model.sim_telarray_parameters()
        write_table_files(site_tables, self.model.get_config_directory())

        self._logger.info(f"Writing array configuration file into {self.model.config_file_path}")
        simtel_writer = SimtelConfigWriter(
            site=self.model.site_model.site,
            layout_name=self.model.layout_name,
            model_version=self.model.model_version,
            label=self.model.label,
            context=self.context,
        )
        simtel_writer.neutral_nsb_scaling = self.nsb_settings is not None
        simtel_writer.write_array_config_file(
            config_file_path=self.model.config_file_path,
            telescope_model=self.model.telescope_models,
            site_model=self.model.site_model,
            additional_metadata=self._get_additional_simtel_metadata(),
        )
        self.array_model_file_exported = True

    def export_all_simtel_config_files(self):
        """
        Export sim_telarray config file for the array and for each individual telescope.

        Config files are exported into the output model directory.
        """
        if not self.telescope_model_files_exported:
            self.export_simtel_telescope_config_files()
        if not self.array_model_file_exported:
            self.export_sim_telarray_config_file()

    def _get_additional_simtel_metadata(self):
        """
        Collect additional metadata to be included in sim_telarray output.

        Returns
        -------
        dict
            Dictionary with additional metadata.
        """
        args = dict(self.context.args)
        if args.get(_CORSIKA_FILE):
            reader = get_reader(args[_CORSIKA_FILE], args.get("simulation_file_format", "eventio"))
            shower = reader.read_simulation_parameters()
            args.update(
                primary=shower["primary_particle"].name,
                primary_id_type="common_name",
                zenith_angle=shower[_ZENITH_ANGLE],
                azimuth_angle=shower[_AZIMUTH_ANGLE],
            )
        metadata = {
            "nsb_integrated_flux": self.model.site_model.get_nsb_integrated_flux(),
        }
        if self.nsb_settings is not None:
            metadata["nsb_autoscaling"] = int(self.nsb_settings.autoscale)
        for metadata_key, args_key in {
            _PRIMARY: _PRIMARY,
            _AZIMUTH_ANGLE: _AZIMUTH_ANGLE,
            _ZENITH_ANGLE: _ZENITH_ANGLE,
            "ha_angle": "ha",
            "dec_angle": "dec",
        }.items():
            value = args.get(args_key)
            if value is not None:
                metadata[metadata_key] = (
                    value.to_value(u.deg) if hasattr(value, "to_value") else value
                )
        calibration = args.get(_PRIMARY) is None
        if not calibration or args.get("run_mode") in CALIBRATION_RUN_MODES:
            metadata.update(
                get_ctao_simtel_metadata(
                    args, self.model.site_model, calibration=calibration, context=self.context
                )
            )
        return metadata

    def write_config_file(self, additional_models=None, label=None):
        """Write telescope or calibration configuration in sim_telarray format.

        Parameters
        ----------
        additional_models : ModelParameter or dict, optional
            Additional models included in the configuration.
        label : str, optional
            File naming label.

        Returns
        -------
        pathlib.Path
            Written native configuration file.
        """
        return self.write_sim_telarray_config_file(additional_models, label)

    def export_config_files(self):
        """Write array and telescope configurations in sim_telarray format."""
        return self.export_all_simtel_config_files()

    def export_atmospheric_transmission_file(self, model_directory):
        """
        Export the atmospheric profile source and sim_telarray table files.

        Parameters
        ----------
        model_directory: Path
            Model directory to export the file to.
        """
        parameters, tables = self.model.sim_telarray_parameters()
        write_table_files(tables, model_directory)
        atmospheric_profile = parameters["atmospheric_profile"].copy()
        atmospheric_profile["qualify_filename"] = False
        self._export_ecsv_as_simtel_table(
            parameter_name="atmospheric_profile",
            parameter=atmospheric_profile,
            model_directory=model_directory,
            table_format="plain",
            output_name=self.get_atmospheric_profile_file_name(atmospheric_profile),
        )

    def get_atmospheric_profile_file_name(self, parameter=None):
        """Return the native filename used for the CORSIKA atmospheric profile."""
        if parameter is None:
            parameter, _ = self.model.sim_telarray_parameters()
            parameter = parameter["atmospheric_profile"]
        parameter = parameter.copy()
        parameter["qualify_filename"] = False
        file_name = get_simtel_table_file_name(parameter)
        if file_name is not None:
            return file_name
        value_path = Path(parameter["value"])
        if value_path.suffix.lower() == ".ecsv":
            return value_path.with_suffix(".dat").name
        return value_path.name

    def export_table_parameter(self, parameter_name, parameter, directory):
        """
        Write a table parameter in sim_telarray format.

        Parameters
        ----------
        parameter_name: str
            sim_telarray parameter name.
        parameter: dict
            sim_telarray parameter entry; its value names the ECSV file in ``directory``.
        directory: Path
            Directory of the ECSV file and of the written table.

        Returns
        -------
        Path
            Written sim_telarray table.
        """
        self._load_simtel_config_writer()
        output_name = self.config_writer.write_parameter_table(
            parameter_name, parameter, directory, f"{parameter_name}-{self.model.name}.dat"
        )
        return Path(directory) / output_name

    def export_single_mirror_list_file(self, mirror_number: int, set_focal_length_to_zero: bool):
        """
        Export a mirror list file with a single mirror in it.

        Parameters
        ----------
        mirror_number: int
            Number index of the mirror.
        set_focal_length_to_zero: bool
            Set the focal length to zero if True.
        """
        if mirror_number > self.model.mirrors.number_of_mirrors:
            self._logger.error("mirror_number > number_of_mirrors")
            return

        file_name = names.simtel_single_mirror_list_file_name(
            self.model.site,
            self.model.name,
            self.model.model_version,
            mirror_number,
            self.model.label,
        )
        self.single_mirror_list_file_paths[mirror_number] = (
            self.model.config_file_directory.joinpath(file_name)
        )

        # Using SimtelConfigWriter
        self._load_simtel_config_writer()
        self.config_writer.write_single_mirror_list_file(
            mirror_number,
            self.model.mirrors,
            self.single_mirror_list_file_paths[mirror_number],
            set_focal_length_to_zero,
        )

    def initialize_seeds(self, zenith_angle=None, azimuth_angle=None):
        """Initialize sim_telarray seeds for instrument and shower simulations."""
        self.model.sim_telarray_seed = simtel_seeds.SimtelSeeds(
            output_path=self.model.get_config_directory(),
            site=self.model.site_model.site,
            model_version=self.model.model_version,
            zenith_angle=zenith_angle,
            azimuth_angle=azimuth_angle,
            context=self.context,
        )

    def get_single_mirror_list_file(self, mirror_number, set_focal_length_to_zero=False):
        """Return the native single-mirror file, writing it from the mirror model.

        Parameters
        ----------
        mirror_number : int
            Mirror index.
        set_focal_length_to_zero : bool
            Write zero focal length for the selected mirror.

        Returns
        -------
        pathlib.Path
            Single-mirror configuration file.
        """
        self.export_single_mirror_list_file(mirror_number, set_focal_length_to_zero)
        return self.single_mirror_list_file_paths[mirror_number]


def write_table_files(tables, destination):
    """Write ECSV table texts of a model's sim_telarray parameters into a directory.

    Parameters
    ----------
    tables: dict
        ECSV text by table file name.
    destination: Path
        Directory to write into.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for file_name, text in tables.items():
        (destination / file_name).write_text(text, encoding="utf-8")


_WRITERS = {"sim_telarray": SimtelModelWriter}
