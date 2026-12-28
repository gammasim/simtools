"""Light emission simulation (e.g. illuminators or flashers)."""

import hashlib
import logging
import shlex
from dataclasses import replace
from pathlib import Path

import astropy.units as u
import numpy as np
from eventio import SimTelFile

from simtools.constants import SIMTEL_MAX_SEED
from simtools.job_execution import execution, runner_services
from simtools.job_execution.process_accounting import build_accounting_command
from simtools.job_execution.runner_services import RunnerBase
from simtools.model.calibration_model import CalibrationModel
from simtools.model.flasher_geometry import (
    flasher_distance_m,
    flasher_z_m,
    focal_plane_height_m,
)
from simtools.model.mirrors import is_dual_mirror
from simtools.model.model_utils import (
    export_model_files,
    initialize_simulation_models,
    read_overwrite_model_parameter_dict,
)
from simtools.model_repository.asset_names import get_simtel_table_file_name
from simtools.model_repository.reader import resolve_model_reader
from simtools.runtime import software_catalog
from simtools.runtime.context import RunContext
from simtools.sim_events.file_info import validate_camera_output
from simtools.simtel import output_validation as simtel_output_validation
from simtools.simtel.photon_bunch_file import bypass_optics_level
from simtools.simtel.sim_telarray_metadata import get_ctao_simtel_metadata
from simtools.simtel.simtel_config_writer import get_simtel_site_parameters
from simtools.simtel.simtel_runner import OpticsBypass, sim_telarray_env_as_string
from simtools.simtel.simtel_seeds import split_simulation_seed
from simtools.simulation.configuration import (
    get_light_source_writer,
    get_model_writer,
)
from simtools.simulation.nsb import NsbSettings, site_nsb_factor
from simtools.utils import random, value_conversion
from simtools.utils.run_seeds import derive_seed

AXES_OFFSETS = "axes_offsets"
CORSIKA_OBSERVATION_LEVEL = "corsika_observation_level"
LIGHT_SOURCE_OUTPUT_TELESCOPE_ID = 1
FLASHER_PHOTONS = "flasher_photons"
FLASHER_POSITION = "flasher_position"
FLASHER_WAVELENGTH = "flasher_wavelength"
FLAT_FIELDING = "flat_fielding"
LIGHT_SOURCE_TYPE = "light_source_type"
LIGHT_SOURCE_POSITION = "light_source_position"
LIGHT_SOURCE_POINTING = "light_source_pointing"
NUMBER_OF_EVENTS = "number_of_events"
RUN_NUMBER = "run_number"
TELESCOPE_SPHERE_RADIUS = "telescope_sphere_radius"


def light_emission_seeds(args, run_number):
    """
    Return the (instrument seed, simulation seed) of one run of a light emission.

    The seeds of the run are derived from the base seeds (``instrument_seed`` and
    ``simulation_seed``; a two-value simulation seed sets both) and the run number. Base seeds
    that are not configured are drawn at random. The same base seeds and run number give the
    same seeds; different run numbers give different seeds.

    Parameters
    ----------
    args : dict
        Run arguments with the configured base seeds.
    run_number : int
        Run number.

    Returns
    -------
    tuple of int
        Instrument seed and simulation seed of the run.
    """
    instrument = args.get("instrument_seed")
    simulation = args.get("simulation_seed")
    if isinstance(simulation, list | tuple):
        fixed_instrument, simulation = split_simulation_seed(simulation)
        if fixed_instrument is not None:
            instrument = fixed_instrument
    instrument = instrument or random.seeds(max_seed=SIMTEL_MAX_SEED)
    simulation = simulation or random.seeds(max_seed=SIMTEL_MAX_SEED)
    return (
        derive_seed(instrument, "light_emission:instrument", run_number),
        derive_seed(simulation, "light_emission:simulation", run_number),
    )


def _validate_light_source_camera_output(output):
    """Validate EventIO integrity and the light-source telescope ID mapping."""
    validate_camera_output([output])
    with SimTelFile(output, skip_non_triggered=False) as camera_output:
        telescope_ids = {int(telescope_id) for telescope_id in camera_output.header["tel_id"]}
    if telescope_ids != {LIGHT_SOURCE_OUTPUT_TELESCOPE_ID}:
        raise ValueError(
            f"Invalid obdeect camera output {output}: telescope IDs "
            f"{sorted(telescope_ids)} do not match configured IDs "
            f"[{LIGHT_SOURCE_OUTPUT_TELESCOPE_ID}]"
        )


class SimulatorLightEmission(RunnerBase):
    """
    Run full-simulation chains for light sources such as illuminators and flashers.

    The default chain uses sim_telarray's LightEmission program followed by sim_telarray. A
    configured chain can use a light-source stage and other simulation stages. Flasher runs in
    direct-injection mode are orchestrated by :class:`simtools.runners.simulator.Simulator`.

    Parameters
    ----------
    light_emission_config : dict, optional
        Configuration for the light emission (e.g. number of events, model names)
    telescope : str, optional
        Telescope name.
    label : str, optional
        Label for the simulation
    """

    # CTAO metadata of the run, written into every telescope configuration (set on init)
    calibration_metadata = None

    @staticmethod
    def get_available_wavelengths_from_config(config, model_reader=None, context=None):
        """
        Get available wavelengths from model configuration without full initialization.

        This is a lightweight method that only initializes the calibration model
        to retrieve wavelengths, without telescope/site models or file I/O.

        Parameters
        ----------
        config : dict
            Configuration dictionary with site, light_source, and model_version

        Returns
        -------
        list of astropy.units.Quantity
            List of available wavelengths with units

        Raises
        ------
        ValueError
            If required configuration keys are missing
        """
        site = config.get("site")
        model_version = config.get("model_version")
        light_source = config.get("light_source")

        if site is None or model_version is None or light_source is None:
            raise ValueError(
                "Missing required configuration keys for wavelength query: "
                f"site={site}, model_version={model_version}, light_source={light_source}"
            )

        calibration_model = CalibrationModel(
            site=site,
            calibration_device_model_name=light_source,
            model_version=model_version,
            label=f"temp_wavelength_query_{light_source}",
            overwrite_model_parameter_dict=read_overwrite_model_parameter_dict(context=context),
            model_reader=model_reader,
            context=context,
        )

        wavelengths = calibration_model.get_parameter_value_with_unit(FLASHER_WAVELENGTH)
        return value_conversion.ensure_list(wavelengths)

    def __init__(
        self, light_emission_config, telescope=None, label=None, model_reader=None, context=None
    ):
        """Initialize SimulatorLightEmission."""
        light_emission_config = dict(light_emission_config)
        self._logger = logging.getLogger(__name__)
        self.configuration_writers = {}
        self._seed_pair = None
        self.context = context or RunContext.from_environment()
        self.model_reader = resolve_model_reader(model_reader, self.context)
        self.io_handler = self.context.paths
        telescope = telescope or light_emission_config.get("telescope")
        self.telescope = telescope
        label = f"{label}_{telescope}" if label else telescope

        wavelength = light_emission_config.get("wavelength")
        if wavelength is not None:  # always include in the label for consistency
            label = f"{label}_{wavelength.to(u.nm).value:.0f}nm"

        super().__init__(
            run_type="sim_telarray",
            label=label,
            config=light_emission_config,
            context=self.context,
        )
        self.submission_files = runner_services.RunnerServices(
            light_emission_config, run_type="sub", label=label, context=self.context
        )

        model_kwargs = {
            "label": label,
            "site": light_emission_config.get("site"),
            "telescope_name": telescope,
            "calibration_device_name": light_emission_config.get("light_source"),
            "calibration_device_type": light_emission_config.get(LIGHT_SOURCE_TYPE),
            "model_version": light_emission_config.get("model_version"),
            "model_reader": self.model_reader,
            "context": self.context,
        }
        if light_emission_config.get("model_directory") is not None:
            model_kwargs["model_directory"] = light_emission_config["model_directory"]
        self.telescope_model, self.site_model, self.calibration_model = (
            initialize_simulation_models(**model_kwargs)
        )
        export_model_files(self.telescope_model)
        export_model_files(self.site_model)
        chain = light_emission_config.get("simulation_software")
        chain = [chain] if isinstance(chain, str) else chain
        if not chain or any(
            item.partition(":")[0].strip() in {"light_emission", "sim_telarray"} for item in chain
        ):
            self.calibration_metadata = get_ctao_simtel_metadata(
                {
                    **self.context.args,
                    **light_emission_config,
                    "telescope": self.telescope_model.name,
                },
                self.site_model,
                calibration=True,
                context=self.context,
            )
            get_model_writer(self.telescope_model).write_sim_telarray_config_file(
                additional_models=self.site_model, global_metadata=self.calibration_metadata
            )

        self.light_emission_config = self._initialize_light_emission_configuration(
            light_emission_config
        )

    def _initialize_light_emission_configuration(self, config):
        """Initialize light emission configuration from the calibration model."""
        if self.calibration_model is None:
            raise ValueError(
                f"No calibration device for telescope {self.telescope!r}, "
                f"type {config.get(LIGHT_SOURCE_TYPE)!r}, model version "
                f"{config.get('model_version')!r}. Check calibration_devices in the selected "
                "simulation model source or select a light source explicitly."
            )
        flasher_type = self.calibration_model.get_parameter_value("flasher_type")
        if flasher_type:
            config[LIGHT_SOURCE_TYPE] = flasher_type.lower()
            if config.get("run_mode") is None:
                config["run_mode"] = config[LIGHT_SOURCE_TYPE]

        if config.get(FLASHER_PHOTONS) is None:
            config[FLASHER_PHOTONS] = self.calibration_model.get_parameter_value(FLASHER_PHOTONS)
        else:
            photons = value_conversion.parse_typed_sequence(config[FLASHER_PHOTONS], int)
            if len(photons) == 1:
                self.calibration_model.overwrite_model_parameter(FLASHER_PHOTONS, photons[0])
                photons = photons[0]
            config[FLASHER_PHOTONS] = photons

        if config.get("wavelength") is not None:
            requested = config["wavelength"].to(u.nm)
            allowed = [
                wl.to(u.nm)
                for wl in value_conversion.ensure_list(
                    self.calibration_model.get_parameter_value_with_unit(FLASHER_WAVELENGTH)
                )
            ]
            # Small tolerance for floating point comparison
            if not any(abs(requested - wl) < 0.5 * u.nm for wl in allowed):
                raise ValueError(
                    f"Wavelength {requested.value} nm is not supported by the "
                    f"illuminator. Allowed wavelengths are: {[wl.value for wl in allowed]} nm"
                )
            closest_wavelength = min(allowed, key=lambda wl: abs(wl - requested))
            self.calibration_model.overwrite_model_parameter(FLASHER_WAVELENGTH, closest_wavelength)
            config["wavelength"] = closest_wavelength
            self._logger.info(f"Using wavelength: {closest_wavelength.value} nm")

        if config.get(LIGHT_SOURCE_POSITION) is not None:
            config[LIGHT_SOURCE_POSITION] = (
                np.array(config[LIGHT_SOURCE_POSITION], dtype=float) * u.m
            )

        return config

    @staticmethod
    def _repeat_or_map_events(events, n_photon_levels):
        """Apply ff-1m event mapping rules to event counts."""
        if n_photon_levels == 1:
            return [events[0]]
        if len(events) == n_photon_levels:
            return events
        if len(events) == 1:
            return [events[0]] * n_photon_levels
        raise ValueError(
            "Invalid number_of_events list length. Use one value or one value per photon intensity."
        )

    def build_flasher_event_and_photon_sequences(self):
        """Build ff-1m-compatible events/photons sequences."""
        photons_int = value_conversion.parse_typed_sequence(
            self.light_emission_config.get(FLASHER_PHOTONS), int
        )

        events = value_conversion.parse_typed_sequence(
            self.light_emission_config.get(NUMBER_OF_EVENTS, 1), int
        )
        events_int = self._repeat_or_map_events(events, len(photons_int))

        return events_int, photons_int

    def simulate(self, script_writer=None):
        """
        Simulate light emission.

        Parameters
        ----------
        script_writer : callable, optional
            Writes the run script of a simulation chain other than the default one, called as
            ``script_writer(calibration, script_file)``. None writes the default chain.
        """
        run_script = self.prepare_run(script_writer=script_writer)
        self.execute_script(run_script)

    def execute_script(self, run_script):
        """Run a script of this simulation, logging to the submission output files."""
        execution.run_command(
            run_script,
            stdout=self.submission_files.get_file_name("sub_out"),
            stderr=self.submission_files.get_file_name("sub_err"),
        )

    def run_script_file(self):
        """
        Return the path of the run script, after checking that the output does not exist.

        Raises
        ------
        FileExistsError
            If the output file of the selected simulation chain exists.
        """
        stage, output_type = software_catalog.output_stage_and_type(
            self.light_emission_config.get("simulation_software")
        )
        output_file = self.runner_service.get_file_name(file_type=output_type)
        if output_file.exists():
            raise FileExistsError(
                f"{stage} output file exists, cancelling simulation: {output_file}"
            )
        return self.submission_files.get_file_name(file_type="sub_script")

    def prepare_run(self, script_writer=None):
        """
        Write the bash run script and return its path.

        Parameters
        ----------
        script_writer : callable, optional
            Writes the run script of a simulation chain other than the default one, called as
            ``script_writer(calibration, script_file)``. None writes the default chain.

        Returns
        -------
        Path
            Path of the run script.
        """
        script_file = self.run_script_file()
        if script_writer is None:
            script_file.write_text("".join(self.make_run_command()), encoding="utf-8")
        else:
            script_writer(self, script_file)
        return script_file

    def _seeds(self):
        """Return the (instrument seed, simulation seed) of this run."""
        if self._seed_pair is None:
            self._seed_pair = light_emission_seeds(
                self.context.args, self.light_emission_config.get(RUN_NUMBER, 1)
            )
        return self._seed_pair

    def simulation_seeds(self):
        """Return the (instrument seed, simulation seed) of this run."""
        return self._seeds()

    def _bypass_optics(self):
        """Return the optics bypass level for the default light-emission chain."""
        if self.light_emission_config[LIGHT_SOURCE_TYPE] == FLAT_FIELDING:
            return bypass_optics_level(is_dual_mirror(self.telescope_model))
        return 0

    def make_run_command(self, run_number=None, input_file=None):  # pylint: disable=unused-argument
        """Return the lines of the default run script: LightEmission program, then sim_telarray."""
        iact_output = self.runner_service.get_file_name(file_type="iact_output")
        return [
            "#!/usr/bin/env bash\n",
            "set -e -o pipefail\n",
            f"{self.light_emission_command(iact_output)}\n\n",
            f"{self.iact_file_check(iact_output)}\n\n",
            f"{self._make_simtel_script()}\n\n",
            f"rm -f '{iact_output}'\n\n",
        ]

    def light_emission_command(self, iact_output=None):
        """Return the LightEmission program command writing the IACT file of this run."""
        iact_output = iact_output or self.runner_service.get_file_name(file_type="iact_output")
        return get_light_source_writer(self).make_command(iact_output)

    @staticmethod
    def iact_file_check(iact_output):
        """Return the shell command that stops the script if the IACT file is missing or empty."""
        return (
            f"[ -s '{iact_output}' ] || "
            "{ echo 'LightEmission did not produce IACT file' >&2; exit 1; }"
        )

    def telescope_pointing(self):
        """Return (theta, phi) of the telescope pointing in degrees."""
        return self._get_telescope_pointing()

    def _get_telescope_pointing(self):
        """Return (theta, phi) telescope pointing for the light source type and position."""
        if self.light_emission_config[LIGHT_SOURCE_TYPE] == FLAT_FIELDING:
            return 0.0, 0.0
        if self.light_emission_config.get(LIGHT_SOURCE_POSITION) is not None:
            self._logger.info("Using fixed (vertical up) telescope pointing.")
            return 0.0, 0.0
        illuminator_position = self.get_illuminator_position()
        _, angles = self._calibration_pointing_direction(*illuminator_position)
        return angles[0], angles[1]

    def _calibration_pointing_direction(self, x_cal=None, y_cal=None, z_cal=None):
        """Return [pointing vector, telescope and beam angles] for an off-telescope device."""
        if x_cal is None or y_cal is None or z_cal is None:
            x_cal, y_cal, z_cal = self.calibration_model.get_parameter_value_with_unit(
                "array_element_position_ground"
            )
        x_cal, y_cal, z_cal = [coord.to(u.m).value for coord in (x_cal, y_cal, z_cal)]
        cal_vect = np.array([x_cal, y_cal, z_cal])
        x_tel, y_tel, z_tel = self._get_telescope_position_ground_with_axis_offset(
            x_cal=x_cal * u.m,
            y_cal=y_cal * u.m,
            z_cal=z_cal * u.m,
        )
        x_tel, y_tel, z_tel = [coord.to(u.m).value for coord in (x_tel, y_tel, z_tel)]
        tel_vect = np.array([x_tel, y_tel, z_tel])

        direction_vector = tel_vect - cal_vect
        # pointing vector from calibration device to telescope
        pointing_vector = np.round(direction_vector / np.linalg.norm(direction_vector), 6)

        # Calculate telescope theta and phi angles
        tel_theta = 180 - np.round(
            np.rad2deg(np.arccos(direction_vector[2] / np.linalg.norm(direction_vector))), 6
        )
        tel_phi = 180 - np.round(
            np.rad2deg(np.arctan2(direction_vector[1], direction_vector[0])), 6
        )
        # Calculate source beam theta and phi angles
        direction_vector_inv = direction_vector * -1
        source_theta = np.round(
            np.rad2deg(np.arccos(direction_vector_inv[2] / np.linalg.norm(direction_vector_inv))),
            6,
        )
        source_phi = np.round(
            np.rad2deg(np.arctan2(direction_vector_inv[1], direction_vector_inv[0])), 6
        )
        return pointing_vector.tolist(), [tel_theta, tel_phi, source_theta, source_phi]

    def _get_telescope_position_ground_with_axis_offset(self, x_cal=None, y_cal=None, z_cal=None):
        """Return the telescope ground position corrected for the illuminator-axis offsets."""
        if self.light_emission_config.get(LIGHT_SOURCE_POSITION) is not None and not (
            self.uses_telescope_position_file(self.light_emission_config.get(LIGHT_SOURCE_POINTING))
        ):
            return (0.0 * u.m,) * 3
        x_tel, y_tel, z_tel = self.telescope_model.get_parameter_value_with_unit(
            "array_element_position_ground"
        )

        axes_offsets = self.telescope_model.get_parameter_value_with_unit(AXES_OFFSETS)

        offset_1 = axes_offsets[0].to(u.m).value
        offset_2 = axes_offsets[1].to(u.m).value if len(axes_offsets) > 1 else 0.0
        if np.isclose(offset_1, 0.0) and np.isclose(offset_2, 0.0):
            return x_tel, y_tel, z_tel

        if x_cal is None or y_cal is None or z_cal is None:
            x_cal, y_cal, z_cal = self.calibration_model.get_parameter_value_with_unit(
                "array_element_position_ground"
            )

        x_tel_m = x_tel.to(u.m).value
        y_tel_m = y_tel.to(u.m).value
        z_tel_m = z_tel.to(u.m).value

        delta_x = x_cal.to(u.m).value - x_tel_m
        delta_y = y_cal.to(u.m).value - y_tel_m
        delta_z = z_cal.to(u.m).value - z_tel_m

        norm_horizontal = np.hypot(delta_x, delta_y)
        # Angle from North (y-axis) towards East (x-axis)
        phi = np.arctan2(delta_x, delta_y)
        el = np.arctan2(delta_z, norm_horizontal)

        # Unit vectors in telescope-pointing convention (phi, el).
        u_pointing = np.array(
            [
                np.cos(el) * np.sin(phi),
                np.cos(el) * np.cos(phi),
                np.sin(el),
            ],
            dtype=float,
        )
        u_xy = np.array([np.sin(phi), np.cos(phi), 0.0], dtype=float)
        altitude_axis = np.array([np.cos(phi), -np.sin(phi), 0.0], dtype=float)

        v_perpendicular = np.cross(altitude_axis, u_pointing)
        norm_v = np.linalg.norm(v_perpendicular)
        v_perpendicular /= norm_v

        corrected_position = np.array([x_tel_m, y_tel_m, z_tel_m], dtype=float)
        corrected_position += offset_1 * u_xy + offset_2 * v_perpendicular

        return (
            corrected_position[0] * u.m,
            corrected_position[1] * u.m,
            corrected_position[2] * u.m,
        )

    def write_telescope_position_file(self, illuminator_position=None):
        """
        Write the telescope positions to a telescope_position file.

        The file will contain lines in the format: x y z r in cm. The file name includes a
        digest of the content, so jobs with different positions write different files.

        Returns
        -------
        Path
            The path to the generated telescope_position file.
        """
        if illuminator_position is None:
            illuminator_position = self.get_illuminator_position()
        x_cal, y_cal, z_cal = illuminator_position
        x_tel, y_tel, z_tel = self._get_telescope_position_ground_with_axis_offset(
            x_cal=x_cal,
            y_cal=y_cal,
            z_cal=z_cal,
        )
        x_tel, y_tel, z_tel = [coord.to(u.cm).value for coord in (x_tel, y_tel, z_tel)]

        radius = self.telescope_model.get_parameter_value_with_unit(TELESCOPE_SPHERE_RADIUS)
        radius = radius.to(u.cm).value  # Convert radius to cm

        tel = self.get_file_name_token(self.light_emission_config.get("telescope") or "telescope")
        cal = self.get_file_name_token(
            self.light_emission_config.get("light_source") or "calibration"
        )
        content = f"{x_tel} {y_tel} {z_tel} {radius}\n"
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        telescope_position_file = (
            self.io_handler.get_output_directory("light_emission")
            / f"telescope_position_{tel}_{cal}_{self.get_wavelength_file_token()}_{digest}.dat"
        )
        telescope_position_file.write_text(content, encoding="utf-8")
        return telescope_position_file

    def get_illuminator_position(self):
        """Return the illuminator emission position in ground coordinates."""
        pos = self.light_emission_config.get(LIGHT_SOURCE_POSITION)
        if pos is not None:
            return pos

        x_pos, y_pos, z_pos = self.calibration_model.get_parameter_value_with_unit(
            "array_element_position_ground"
        )
        tower_height = self.calibration_model.get_parameter_value_with_unit(
            "illuminator_tower_height"
        )
        return x_pos, y_pos, z_pos + tower_height

    def get_illuminator_pointing_vector(self, pos=None):
        """Return illuminator pointing vector; prefer explicit config if available."""
        pointing_vector = self.light_emission_config.get(LIGHT_SOURCE_POINTING)
        if pointing_vector is not None:
            return pointing_vector
        if pos is None:
            pos = self.get_illuminator_position()
        x_cal, y_cal, z_cal = pos
        return self._calibration_pointing_direction(x_cal, y_cal, z_cal)[0]

    @staticmethod
    def uses_telescope_position_file(pointing_vector):
        """Return False for the downward beam used with an artificial telescope at the origin."""
        try:
            vec = np.asarray(pointing_vector, dtype=float)
        except TypeError, ValueError:
            return True
        if vec.size < 3 or not np.all(np.isfinite(vec[:3])):
            return True
        is_default_down = np.allclose(vec[:3], [0.0, 0.0, -1.0], atol=1e-6)
        return not is_default_down

    def get_wavelength_file_token(self):
        """Return a file-name token for the wavelength of this simulation job."""
        wavelength = self.light_emission_config.get("wavelength")
        if wavelength is None:
            return "nowavelength"
        return f"{wavelength.to_value(u.nm):g}nm"

    @staticmethod
    def get_file_name_token(value):
        """Return a filename token for a light source or telescope name."""
        return "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(value))

    def _make_simtel_script(self):
        """Return the command to run sim_telarray on the output of the previous step."""
        return self.make_sim_telarray_command()

    def make_sim_telarray_command(
        self,
        input_file=None,
        bypass=OpticsBypass(),
        atmospheric_transmission=None,
    ):
        """
        Return the command to run sim_telarray on a file of photons.

        Parameters
        ----------
        input_file : str or Path, optional
            Photon file (default: the IACT file of the LightEmission program of this run).
        bypass : OpticsBypass, optional
            Optics and camera transmission settings. The default level follows the light
            source and an explicit zero selects native optics.
        atmospheric_transmission : str or Path, optional
            Transmission table read by sim_telarray (default: the table of the site model), e.g.
            a zero-depth table when an upstream stage applies the extinction.

        Returns
        -------
        str
            Environment and command line, ending with a new line.
        """
        level = self._bypass_optics() if bypass.level is None else bypass.level
        theta, phi = (0.0, 0.0) if level else self._get_telescope_pointing()
        self._write_config_with_nsb_scaling(theta)
        simtel_bin = str(self.context.software.sim_telarray_exe)

        parts = [
            simtel_bin,
            f"-I{self.telescope_model.config_file_directory}",
            "-c",
            str(self.telescope_model.config_file_path),
            "-DNUM_TELESCOPES=1",
        ]

        altitude = (
            self.site_model.get_parameter_value_with_unit(CORSIKA_OBSERVATION_LEVEL).to(u.m).value
        )
        atmosphere = self.site_model.get_parameter_value("atmospheric_transmission")
        if str(atmosphere).lower().endswith(".ecsv"):  # generated sim_telarray table
            parameter_data = self.site_model.parameters.get("atmospheric_transmission", {})
            atmosphere = get_simtel_table_file_name(parameter_data) or (
                f"atmospheric_transmission-{Path(self.telescope_model.config_file_path).stem}.dat"
            )
        if atmospheric_transmission is not None:
            atmosphere = str(atmospheric_transmission)
        for key, value in (
            ("altitude", altitude),
            ("atmospheric_transmission", atmosphere),
            ("TRIGGER_TELESCOPES", "1"),
            ("TELTRIG_MIN_SIGSUM", "2"),
            ("PULSE_ANALYSIS", "-30"),
            ("MAXIMUM_TELESCOPES", 1),
            ("telescope_theta", theta),
            ("telescope_phi", phi),
        ):
            parts.extend(["-C", f"{key}={value}"])
        # Native light-emission runs omit Bypass_Optics.
        parts.extend(replace(bypass, level=level or None).arguments())

        input_file = input_file or self.runner_service.get_file_name(file_type="iact_output")
        output_file = self.runner_service.get_file_name(file_type="sim_telarray_output")

        histogram_file = "/dev/null"
        if self.context.args.get("write_hdata"):
            histogram_file = self.runner_service.get_file_name(file_type="sim_telarray_histogram")

        for key, value in (
            ("random_seed", ",".join(str(seed) for seed in self._seeds())),
            ("power_law", "2.68"),
            ("input_file", input_file),
            ("output_file", output_file),
            ("histogram_file", histogram_file),
        ):
            parts.extend(["-C", f"{key}={value}"])

        log_file = self.runner_service.get_file_name(file_type="sim_telarray_log")

        command = build_accounting_command(
            parts,
            self.runner_service.get_file_name(file_type="sim_telarray_resources"),
            "sim_telarray",
            self.light_emission_config.get(RUN_NUMBER, 1),
            log_file=log_file,
        )
        environment = sim_telarray_env_as_string()
        max_photoelectrons = self.light_emission_config.get("max_photoelectrons")
        if max_photoelectrons is not None:
            environment += f"MAX_PHOTOELECTRONS={shlex.quote(str(max_photoelectrons))} "
        return environment + shlex.join(command) + "\n"

    def _write_config_with_nsb_scaling(self, zenith_angle):
        """Write the telescope configuration with simtools NSB scaling for the zenith angle."""
        writer = get_model_writer(self.telescope_model)
        writer.nsb_settings = NsbSettings(
            zenith_angle=float(zenith_angle),
            manual_factor=self.light_emission_config.get("nsb_scaling_factor"),
            autoscale=not self.light_emission_config.get("disable_nsb_autoscaling", False),
        )
        writer.nsb_site_manual = site_nsb_factor(get_simtel_site_parameters(self.site_model))
        writer.write_sim_telarray_config_file(
            additional_models=self.site_model, global_metadata=self.calibration_metadata
        )

    def calculate_distance_focal_plane_calibration_device(self):
        """
        Return the distance between the focal plane and a flasher.

        The distance follows the light-emission run (see
        :func:`model.flasher_geometry.flasher_distance_m`).

        Returns
        -------
        astropy.units.Quantity
            Distance between calibration device and focal plane.
        """
        return flasher_distance_m(self.calibration_model, self.telescope_model) * u.m

    def flasher_above_focal_surface(self):
        """Return True if a dual-mirror telescope's flasher sits above the focal surface."""
        if not is_dual_mirror(self.telescope_model):
            return False
        flasher_z = flasher_z_m(self.calibration_model)
        return bool(focal_plane_height_m(self.telescope_model) < flasher_z)

    def validate_simulations(self, chain_items=None):
        """
        Validate that the simulations were successful.

        The default light-emission chain ends in sim_telarray, whose output and logs are checked.
        Other chains end in their own stage: its output file must exist and not be empty.

        Parameters
        ----------
        chain_items : list of str, optional
            Stages of the configured chain (None or the default chain: sim_telarray output).
        """
        items = tuple(chain_items or ())
        last_stage = next(iter(reversed(items)), "").partition(":")[0].strip()
        ends_in_sim_telarray = last_stage == "sim_telarray"
        if (
            not items
            or items == software_catalog.default_chain(software_catalog.LIGHT_SOURCE)
            or (ends_in_sim_telarray)
        ):
            simtel_output_validation.validate_sim_telarray(
                data_files=Path(self.runner_service.get_file_name(file_type="sim_telarray_output")),
                log_files=Path(self.runner_service.get_file_name(file_type="sim_telarray_log")),
                array_models=None,
            )
            return
        _, output_type = software_catalog.output_stage_and_type(items)
        output = Path(self.runner_service.get_file_name(file_type=output_type))
        if not output.is_file() or output.stat().st_size == 0:
            raise ValueError(f"Chain {list(items)} produced no output file {output}.")
        if last_stage == "obdeect_camera":
            _validate_light_source_camera_output(output)
