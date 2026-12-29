"""Light emission simulation (e.g. illuminators or flashers)."""

import hashlib
import logging

import astropy.units as u
import numpy as np

from simtools.constants import SIMTEL_MAX_SEED
from simtools.job_execution import runner_services
from simtools.job_execution.runner_services import RunnerBase
from simtools.model.calibration_model import CalibrationModel
from simtools.model.flasher_geometry import (
    flasher_distance_m,
    flasher_z_m,
    focal_plane_height_m,
)
from simtools.model.illuminator_geometry import (
    pointing_towards_telescope,
    telescope_position_m,
)
from simtools.model.mirrors import is_dual_mirror
from simtools.model.model_utils import (
    export_model_files,
    initialize_simulation_models,
    read_overwrite_model_parameter_dict,
)
from simtools.model_repository.reader import resolve_model_reader
from simtools.runtime.context import RunContext
from simtools.simtel.sim_telarray_metadata import get_ctao_simtel_metadata
from simtools.simtel.simtel_seeds import split_simulation_seed
from simtools.simulation.configuration import (
    get_model_writer,
)
from simtools.utils import random, value_conversion
from simtools.utils.run_seeds import derive_seed

FLASHER_PHOTONS = "flasher_photons"
FLASHER_POSITION = "flasher_position"
FLASHER_WAVELENGTH = "flasher_wavelength"
FLAT_FIELDING = "flat_fielding"
LIGHT_SOURCE_TYPE = "light_source_type"
LIGHT_SOURCE_POSITION = "light_source_position"
LIGHT_SOURCE_POINTING = "light_source_pointing"
NUMBER_OF_EVENTS = "number_of_events"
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


class SimulatorLightEmission(RunnerBase):
    """
    Run full-simulation chains for light sources such as illuminators and flashers.

    The default chain uses sim_telarray's LightEmission program followed by sim_telarray. A
    configured chain can use a light-source stage and other simulation stages. Flasher runs in
    direct-injection mode are orchestrated by :class:`simtools.chain.simulator.Simulator`.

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

    def _seeds(self):
        """Return the (instrument seed, simulation seed) of this run."""
        if self._seed_pair is None:
            self._seed_pair = light_emission_seeds(
                self.context.args, self.light_emission_config.get("run_number", 1)
            )
        return self._seed_pair

    def simulation_seeds(self):
        """Return the (instrument seed, simulation seed) of this run."""
        return self._seeds()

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
        position = self.get_illuminator_position()
        telescope = telescope_position_m(self.telescope_model, position, self.light_emission_config)
        _, angles = pointing_towards_telescope(position, telescope)
        return angles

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
        telescope = telescope_position_m(
            self.telescope_model, illuminator_position, self.light_emission_config
        )
        x_tel, y_tel, z_tel = (u.Quantity(coord, u.m).to(u.cm).value for coord in telescope)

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
        """Return the illuminator emission position in ground coordinates (quantities)."""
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
        position = self.get_illuminator_position() if pos is None else pos
        telescope = telescope_position_m(self.telescope_model, position, self.light_emission_config)
        return pointing_towards_telescope(position, telescope)[0].tolist()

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
