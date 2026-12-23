"""sim_telarray as a simulation stage (telescope and camera response)."""

import logging
import shlex
from pathlib import Path

import astropy.units as u

from simtools.job_execution.process_accounting import build_accounting_command
from simtools.job_execution.runner_services import RunnerServices
from simtools.model.mirrors import is_dual_mirror
from simtools.model_repository.asset_names import get_simtel_table_file_name
from simtools.runners.stage_types import STDIN
from simtools.runners.stages import CatalogStage, efficiency_envelope_enabled, stages_with
from simtools.runtime import dependencies
from simtools.runtime.context import RunContext
from simtools.simtel.photon_bunch_file import bypass_optics_level
from simtools.simtel.simtel_config_writer import get_simtel_site_parameters
from simtools.simtel.simtel_runner import SIM_TELARRAY_ENV, sim_telarray_env_as_string
from simtools.simulation.configuration import get_model_writer
from simtools.simulation.nsb import NsbSettings, site_nsb_factor
from simtools.simulation_software import efficiency
from simtools.simulation_software.atmosphere import export_atmosphere_files, write_zero_transmission
from simtools.simulation_software.obdeect import simtel as obdeect_streams

#: Chain option selecting the photons sim_telarray simulates (values: see the catalog).
BYPASS_OPTICS_OPTION = "bypass_optics"
#: Option values: sim_telarray optics on the photons of the source (default); photons at the
#: camera entrance (Bypass_Optics 1 or 2 from the mirror class); camera only (Bypass_Optics 3).
BYPASS_NONE = "none"
BYPASS_CAMERA_ENTRANCE = "camera_entrance"
BYPASS_CAMERA_ONLY = "camera_only"
#: sim_telarray Bypass_Optics value of the camera-only simulation.
CAMERA_ONLY_BYPASS_LEVEL = 3
#: sim_telarray min_photons when an upstream stage thins photons. sim_telarray skips a telescope
#: event below min_photons, counted on the thinned photons, so the cut is disabled (the
#: min_photoelectrons cut still applies after the QE).
THINNED_MIN_PHOTONS = 0
#: Output directory of the zero-depth transmission table (sim_telarray, bypass 1 or 2). Separate
#: from the atmosphere stage: exporting the site table here must not overwrite its table.
ZERO_TRANSMISSION_DIRECTORY = "atmosphere_zero"
_logger = logging.getLogger(__name__)
_MODE_3_INCOMPATIBLE_TAGS = frozenset({"v2025-11-30-rc"})
CORSIKA_OBSERVATION_LEVEL = "corsika_observation_level"
LIGHT_SOURCE_TYPE = "light_source_type"
FLAT_FIELDING = "flat_fielding"


def bypass_level(mode, telescope_models):
    """
    Return sim_telarray's Bypass_Optics value for a bypass mode (None: sim_telarray optics).

    Camera-entrance photons take their level from the mirror class of the telescopes, which
    must be the same for all telescopes (Bypass_Optics is one setting of a sim_telarray run).

    Parameters
    ----------
    mode : str
        Value of the chain option ``bypass_optics``.
    telescope_models : dict
        Telescope models by telescope name.

    Raises
    ------
    ValueError
        If the telescopes do not share one mirror class for camera-entrance photons.
    """
    if mode == BYPASS_NONE:
        return None
    if mode == BYPASS_CAMERA_ONLY:
        return CAMERA_ONLY_BYPASS_LEVEL
    dual_mirror = {is_dual_mirror(telescope) for telescope in telescope_models.values()}
    if len(dual_mirror) != 1:
        raise ValueError(
            "Bypass_Optics needs the telescopes of a run to share one mirror class "
            f"(single or dual); telescopes: {sorted(telescope_models)}."
        )
    return bypass_optics_level(dual_mirror.pop())


def _zero_transmission(site_model, context):
    """Write the zero-depth transmission table of a site model; return its file."""
    directory = context.paths.get_output_directory(ZERO_TRANSMISSION_DIRECTORY)
    _profile, transmission = export_atmosphere_files(site_model, directory)
    return write_zero_transmission(transmission, directory)


def _transmission_file(zero_extinction, site_model, context):
    """Return the zero-depth transmission table if sim_telarray reads one (else None)."""
    return _zero_transmission(site_model, context) if zero_extinction else None


def _check_camera_only_build(context):
    """Reject known sim_telarray builds incompatible with camera-only simulation."""
    try:
        tag = dependencies.get_build_options(run_time=context.run_time, context=context).get(
            "simtel_tag"
        )
    except FileNotFoundError:
        tag = None
    if not tag:
        _logger.warning(
            "Cannot check camera-only sim_telarray compatibility: build tag unavailable"
        )
    elif tag in _MODE_3_INCOMPATIBLE_TAGS:
        raise ValueError(
            f"Bypass_Optics=3 is incompatible with sim_telarray {tag}; use a compatible build."
        )


def traced_camera_transmission_unity(inputs, telescope_models, mode):
    """
    Return True if sim_telarray runs with camera_transmission = 1 (the obdeect trace applied it).

    The photons of a traced stream carry the constant camera transmission as applied (see
    ``simtools.simulation_software.obdeect.simtel.unity_factors``); the bypass modes read them.
    """
    if mode == BYPASS_NONE:
        return False
    return bool(
        obdeect_streams.unity_factors(telescope_models, traced=inputs.has_role("traces_optics"))
    )


def _array_instances(stage_class, inputs, label, mode, zero_extinction):
    """Return one sim_telarray stage per array model of a shower run."""
    envelope = efficiency_envelope_enabled(inputs)
    thinning = stages_with(inputs.chain.upstream_stages(stage_class.name), "thins_photons")
    if thinning:
        _logger.info(
            "Upstream %s thins photons: sim_telarray runs with min_photons=%s",
            ", ".join(thinning),
            THINNED_MIN_PHOTONS,
        )
    return [
        stage_class(
            simulation_parameters=parameters,
            array_model=array_model,
            label=label,
            context=inputs.context,
            bypass_optics=bypass_level(mode, array_model.telescope_models),
            atmospheric_transmission=_transmission_file(
                zero_extinction, array_model.site_model, inputs.context
            ),
            efficiency_envelope=envelope,
            photons_thinned=bool(thinning),
            camera_transmission_unity=traced_camera_transmission_unity(
                inputs, array_model.telescope_models, mode
            ),
        )
        for parameters, array_model in zip(inputs.simulation_parameters, inputs.array_models)
    ]


def _light_instances(stage_class, inputs, mode, zero_extinction):
    """Return the sim_telarray stage of a light-emission run (one telescope)."""
    calibration = inputs.calibration
    telescope_model = calibration.telescope_model
    return [
        LightSimTelArrayStage(
            stage_class,
            calibration,
            bypass_level(mode, {telescope_model.name: telescope_model}),
            atmospheric_transmission=_transmission_file(
                zero_extinction, calibration.site_model, inputs.context
            ),
            camera_transmission_unity=traced_camera_transmission_unity(
                inputs, {telescope_model.name: telescope_model}, mode
            ),
        )
    ]


class SimTelArrayStage(CatalogStage):
    """
    sim_telarray array simulation stage, one instance per array model.

    Parameters
    ----------
    simulation_parameters : SimulationParameters
        Physical run settings.
    array_model : ArrayModel
        Telescope and site models.
    label : str
        Instance label.
    bypass_optics : int or None
        Bypass_Optics value of the run (None: sim_telarray applies its optics to the photons).
    atmospheric_transmission : str or Path or None
        Zero-depth transmission table read by sim_telarray (None: sim_telarray applies the
        atmospheric extinction itself).
    efficiency_envelope : bool
        True if the photons are thinned by the quantum-efficiency envelope: sim_telarray then reads
        the QE table divided by the envelope (see ``simtools.simulation_software.efficiency``).
    photons_thinned : bool
        True if an upstream stage thins the photons (sim_telarray runs with min_photons disabled).
    camera_transmission_unity : bool
        True if the trace applied the camera transmission: sim_telarray runs with
        camera_transmission = 1.
    """

    streams = True

    def __init__(
        self,
        simulation_parameters,
        array_model,
        label=None,
        context=None,
        bypass_optics=None,
        atmospheric_transmission=None,
        efficiency_envelope=False,
        photons_thinned=False,
        camera_transmission_unity=False,
    ):
        """Initialize SimTelArrayStage."""
        self.context = context or getattr(simulation_parameters, "context", None)
        self.context = self.context or RunContext.from_environment()
        self.label = label
        self.simulation_parameters = simulation_parameters
        self.runner_service = RunnerServices(
            simulation_parameters,
            run_type="sim_telarray",
            label=label,
            array_model=array_model,
            context=self.context,
        )
        self.file_list = None
        # Directories searched before the model directory (e.g. scaled quantum-efficiency tables)
        self.include_directories = ()
        # min_photons override (e.g. 0 when an upstream stage thins photons); None: sim_telarray's
        # default. A telescope event with fewer photons than min_photons is skipped.
        self.min_photons = THINNED_MIN_PHOTONS if photons_thinned else None
        self.array_model = array_model
        self.bypass_optics = bypass_optics
        self.atmospheric_transmission = atmospheric_transmission
        self.efficiency_envelope = efficiency_envelope
        self.camera_transmission_unity = camera_transmission_unity

    @classmethod
    def instances(cls, inputs, label=None):
        """Return one sim_telarray stage per array model (one for a light-emission run)."""
        mode = inputs.options_of(cls.name)[BYPASS_OPTICS_OPTION]
        if mode == BYPASS_CAMERA_ONLY:
            _check_camera_only_build(inputs.context)
        zero_extinction = bool(inputs.chain.skipped_factors(cls.name))
        if inputs.calibration is not None:
            return _light_instances(cls, inputs, mode, zero_extinction)
        return _array_instances(cls, inputs, label, mode, zero_extinction)

    def prepare(self, run_number, input_file=None, output=None):
        """
        Write the sim_telarray configuration and return the run lines.

        Parameters
        ----------
        run_number : int
            Run number.
        input_file : str or Path
            CORSIKA output file, or ``STDIN`` when reading a stream.
        output : None
            sim_telarray writes its output file.

        Returns
        -------
        list[str]
            Shell line running sim_telarray.
        """
        if output is not None:
            raise ValueError("sim_telarray output can only be written to its file.")
        if self.efficiency_envelope:
            # read before the model directory: the scaled QE tables replace the model's QE tables
            self.include_directories = (self.write_scaled_tables(run_number),)
        command = self.make_run_command(
            run_number=run_number,
            input_file=input_file,
            bypass_optics=self.bypass_optics,
            atmospheric_transmission=self.atmospheric_transmission,
            camera_transmission_unity=self.camera_transmission_unity,
        )
        resources_file = self.runner_service.get_file_name(
            file_type="sim_telarray_resources", run_number=run_number
        )
        log_file = self.runner_service.get_file_name(
            file_type="sim_telarray_log", run_number=run_number
        )
        streamed = input_file == STDIN
        line = f"{sim_telarray_env_as_string()} " + shlex.join(
            build_accounting_command(
                command,
                resources_file,
                "sim_telarray",
                run_number,
                model_version=self.array_model.model_version,
                log_file=log_file,
                input_file=None if streamed else input_file,
            )
        )
        self.file_list["sim_telarray_resources"] = resources_file
        return [line]

    def make_run_command(
        self,
        run_number=None,
        input_file=None,
        bypass_optics=None,
        atmospheric_transmission=None,
        camera_transmission_unity=False,
    ):
        """
        Build and return the command to run sim_telarray.

        Parameters
        ----------
        input_file : str
            Full path of the input CORSIKA file (``-`` for a stream).
        run_number : int, optional
            Run number.
        bypass_optics : int, optional
            Value of sim_telarray's Bypass_Optics for photons given at the camera entrance;
            None (default) leaves the option out of the command.
        atmospheric_transmission : str or Path, optional
            Transmission table that sim_telarray reads instead of the model's table (e.g. a
            table with optical depth 0 when an upstream stage applies the extinction).
        camera_transmission_unity : bool, optional
            True if the photons carry the camera transmission as applied (the trace applied it):
            sim_telarray runs with camera_transmission = 1, so that it is not applied again.

        Returns
        -------
        list
            Command to run sim_telarray.
        """
        self.file_list = self.runner_service.load_files(run_number=run_number)
        if not self.context.args.get("write_hdata"):
            self.file_list.pop("sim_telarray_histogram", None)
        command = self._common_run_command(run_number)

        if self.simulation_parameters.is_calibration_run():
            command += self._calibration_run_options()
        else:
            command += self._shower_run_options()

        bypass = [] if bypass_optics is None else ["-C", f"Bypass_Optics={bypass_optics}"]
        if camera_transmission_unity:
            bypass += ["-C", "camera_transmission=1"]
        if self.min_photons is not None:
            bypass += ["-C", f"min_photons={self.min_photons}"]
        transmission = (
            []
            if atmospheric_transmission is None
            else ["-C", f"atmospheric_transmission={atmospheric_transmission}"]
        )
        # "-C show=all" should be the last option
        return [*command, *bypass, *transmission, "-C", "show=all", input_file]

    def _shower_run_options(self):
        """Return the sim_telarray options of shower simulations."""
        power_law = SimTelArrayStage.get_power_law_for_sim_telarray_histograms(
            self.simulation_parameters.primary_particle
        )
        return [
            "-C",
            f"power_law={power_law}",
        ]

    def _calibration_run_options(self):
        """Return the sim_telarray options of calibration simulations."""
        cfg = self.context.args
        altitude = self.array_model.site_model.get_parameter_value_with_unit(
            "corsika_observation_level"
        ).to_value("m")

        options = {"Altitude": altitude}
        for key in ("stars",):
            if key in cfg:
                options[key] = cfg[key]
                # stars cannot be 'None' (only 'none')
                if key == "stars" and options[key] is None:
                    options[key] = "none"

        run_mode = cfg.get("run_mode")
        if run_mode in ("pedestals", "pedestals_nsb_only", "pedestals_flasher_dc"):
            n_events = cfg.get("number_of_pedestal_events", cfg["number_of_events"])
            options["pedestal_events"] = n_events
        if run_mode == "pedestals_nsb_only":
            options.update(self._pedestals_nsb_only_options())
        if run_mode == "pedestals_dark":
            n_events = cfg.get("number_of_dark_events", cfg["number_of_events"])
            options["dark_events"] = n_events
        if run_mode == "direct_injection":
            n_events = cfg.get("number_of_flasher_events", cfg["number_of_events"])
            options["laser_events"] = n_events

        cmd = []
        for key, value in options.items():
            cmd.extend(["-C", f"{key}={value}"])
        return cmd

    def _common_run_command(self, run_number):
        """Build generic run command for sim_telarray."""
        weak_pointing = self._uses_weak_pointing()
        config_dir = self.array_model.get_config_directory()
        output_file = self.runner_service.get_file_name(
            file_type="sim_telarray_output", run_number=run_number
        )
        writer = get_model_writer(self.array_model, "sim_telarray")
        nsb_settings = NsbSettings(
            zenith_angle=self.simulation_parameters.zenith_angle,
            manual_factor=self.context.args.get("nsb_scaling_factor"),
            autoscale=not self.context.args.get("disable_nsb_autoscaling", False),
        )
        written = writer.telescope_model_files_exported or writer.array_model_file_exported
        if written and writer.nsb_settings != nsb_settings:
            raise ValueError(
                "NSB settings changed after configuration export; use a new array model."
            )
        writer.nsb_settings = nsb_settings
        writer.export_config_files()

        cmd = [
            str(self.context.software.sim_telarray_exe),
            "-c",
            str(self.array_model.config_file_path),
            *[f"-I{directory}" for directory in self.include_directories],
            f"-I{config_dir}",
        ]
        weak_options = {
            "telescope_theta": self.simulation_parameters.zenith_angle,
            "telescope_phi": self.simulation_parameters.azimuth_angle,
        }
        histogram_file = "/dev/null"
        if self.context.args.get("write_hdata"):
            histogram_file = self.runner_service.get_file_name(
                file_type="sim_telarray_histogram", run_number=run_number
            )
        options = {
            "histogram_file": histogram_file,
            "random_state": "none",
            "output_file": output_file,
        }

        try:
            options["random_seed"] = self.array_model.sim_telarray_seed.seed_string
        except AttributeError as exc:
            raise AttributeError("Error setting sim_telarray seed string") from exc

        for key, value in options.items():
            cmd.extend(["-C", f"{key}={value}"])
        for key, value in weak_options.items():
            cmd.extend([("-W" if weak_pointing else "-C"), f"{key}={value}"])
        return cmd

    def _uses_weak_pointing(self):
        """Return True if the label selects weak pointing (divergent or convergent pointing)."""
        if isinstance(self.label, str):
            return any(pointing in self.label for pointing in ["divergent", "convergent"])
        return False

    @staticmethod
    def _pedestals_nsb_only_options():
        """Return the sim_telarray options of nsb-only pedestal simulations."""
        options = {}

        null_values = [
            "fadc_noise",
            "fadc_lg_noise",
            "qe_variation",
            "gain_variation",
            "fadc_var_pedestal",
            "fadc_err_pedestal",
            "fadc_sysvar_pedestal",
            "fadc_dev_pedestal",
        ]
        for param in null_values:
            options[param] = 0.0

        one_values = [
            "fadc_lg_var_pedestal",
            "fadc_lg_err_pedestal",
            "fadc_lg_dev_pedestal",
            "fadc_lg_sysvar_pedestal",
        ]
        for param in one_values:
            options[param] = -1.0

        return options

    @staticmethod
    def get_power_law_for_sim_telarray_histograms(primary):
        """
        Get the power law index for sim_telarray.

        Events will be filled in histograms in sim_telarray with a weight according to
        the difference between this exponent and the one used for the shower simulations.

        Parameters
        ----------
        primary : str
            Primary particle.

        Returns
        -------
        float
            Power law index.
        """
        power_laws = {
            "gamma": 2.5,
            "electron": 3.3,
        }
        if primary.name in power_laws:
            return power_laws[primary.name]

        return 2.68

    def write_scaled_tables(self, run_number):
        """Write the QE / envelope table of each telescope type and return their directory."""
        directory = efficiency.envelope_directory(
            self.context, run_number, self.array_model.model_version
        )
        return efficiency.write_scaled_tables(
            directory / efficiency.SCALED_TABLE_DIRECTORY,
            efficiency.array_envelope(self.array_model),
        )

    def output_file(self, run_number):
        """Return the sim_telarray output file."""
        return self.runner_service.get_file_name("sim_telarray_output", run_number=run_number)

    def environment(self):
        """Return the sim_telarray environment variables."""
        environment = dict(SIM_TELARRAY_ENV)
        max_photoelectrons = self.context.args.get("max_photoelectrons")
        if max_photoelectrons is not None:
            environment["MAX_PHOTOELECTRONS"] = str(max_photoelectrons)
        return environment

    def get_resources(self, runtime=None):
        """Return computing resources used."""
        return self.runner_service.get_resources(runtime=runtime)


class LightSimTelArrayStage:
    """
    sim_telarray run on the photons of a calibration light source (one telescope).

    The photon file is handed over by the stage before it.

    Parameters
    ----------
    stage_class : type
        Stage class of the chain (name and products).
    calibration : SimulatorLightEmission
        Light-emission simulation of one telescope and one light source.
    bypass_optics : int or None
        Bypass_Optics value (None: derived from the light source: 1 or 2 for flat fielding by the
        mirror class, none for other sources).
    atmospheric_transmission : str or Path or None
        Zero-depth transmission table read by sim_telarray (None: none).
    camera_transmission_unity : bool
        True if the photons carry the camera transmission as applied: sim_telarray runs with
        camera_transmission = 1.
    """

    streams = False

    def __init__(
        self,
        stage_class,
        calibration,
        bypass_optics=None,
        atmospheric_transmission=None,
        camera_transmission_unity=False,
    ):
        """Initialize LightSimTelArrayStage."""
        self.name = stage_class.name
        self.consumes = stage_class.consumes
        self.produces = stage_class.produces
        self.calibration = calibration
        self.bypass_optics = bypass_optics
        self.atmospheric_transmission = atmospheric_transmission
        self.camera_transmission_unity = camera_transmission_unity
        self.file_list = {}

    def prepare(self, run_number, input_file=None, output=None):
        """
        Return the shell lines that run sim_telarray.

        Parameters
        ----------
        run_number : int
            Run number (the file names are those of the light-emission simulation).
        input_file : str or Path or None
            Photon file of the stage before (default: the IACT file of the LightEmission
            program).
        output : None
            sim_telarray writes its output file.

        Returns
        -------
        list of str
            Shell lines; the IACT file of the LightEmission program is removed afterwards.
        """
        del run_number
        if output is not None or input_file == STDIN:
            raise ValueError("sim_telarray of a light source reads a file and writes its file.")
        iact_output = self.calibration.runner_service.get_file_name(file_type="iact_output")
        command = self.make_run_command(input_file=input_file)
        lines = [command.rstrip("\n")]
        if input_file is None or str(input_file) == str(iact_output):
            lines.append(f"rm -f '{iact_output}'")
        return lines

    def _bypass_level(self):
        """Return the Bypass_Optics value of the run (0: none)."""
        if self.bypass_optics is not None:
            return self.bypass_optics
        if self.calibration.light_emission_config[LIGHT_SOURCE_TYPE] == FLAT_FIELDING:
            return bypass_optics_level(is_dual_mirror(self.calibration.telescope_model))
        return 0

    def make_run_command(self, input_file=None):
        """
        Return the command to run sim_telarray on a file of photons.

        Parameters
        ----------
        input_file : str or Path, optional
            Photon file (default: the IACT file of the LightEmission program of this run).

        Returns
        -------
        str
            Environment and command line, ending with a new line.
        """
        calibration = self.calibration
        config = calibration.light_emission_config
        service = calibration.runner_service
        bypass = self._bypass_level()
        theta, phi = (0.0, 0.0) if bypass else calibration.telescope_pointing()
        self._write_config_with_nsb_scaling(theta)
        parts = [
            str(calibration.context.software.sim_telarray_exe),
            f"-I{calibration.telescope_model.config_file_directory}",
            "-c",
            str(calibration.telescope_model.config_file_path),
            "-DNUM_TELESCOPES=1",
        ]

        altitude = (
            calibration.site_model.get_parameter_value_with_unit(CORSIKA_OBSERVATION_LEVEL)
            .to(u.m)
            .value
        )
        atmosphere = calibration.site_model.get_parameter_value("atmospheric_transmission")
        if str(atmosphere).lower().endswith(".ecsv"):  # generated sim_telarray table
            parameter_data = calibration.site_model.parameters.get("atmospheric_transmission", {})
            atmosphere = get_simtel_table_file_name(parameter_data) or (
                "atmospheric_transmission-"
                f"{Path(calibration.telescope_model.config_file_path).stem}.dat"
            )
        if self.atmospheric_transmission is not None:
            atmosphere = str(self.atmospheric_transmission)
        options = [
            ("altitude", altitude),
            ("atmospheric_transmission", atmosphere),
            ("TRIGGER_TELESCOPES", "1"),
            ("TELTRIG_MIN_SIGSUM", "2"),
            ("PULSE_ANALYSIS", "-30"),
            ("MAXIMUM_TELESCOPES", 1),
            ("telescope_theta", f"{theta}"),
            ("telescope_phi", f"{phi}"),
        ]
        if bypass:
            options.append(("Bypass_Optics", f"{bypass}"))
        if self.camera_transmission_unity:
            options.append(("camera_transmission", 1))
        options.append(
            ("random_seed", ",".join(str(seed) for seed in calibration.simulation_seeds()))
        )

        input_file = input_file or service.get_file_name(file_type="iact_output")
        output_file = service.get_file_name(file_type="sim_telarray_output")
        histogram_file = "/dev/null"
        if calibration.context.args.get("write_hdata"):
            histogram_file = service.get_file_name(file_type="sim_telarray_histogram")
        options += [
            ("power_law", "2.68"),
            ("input_file", f"{input_file}"),
            ("output_file", f"{output_file}"),
            ("histogram_file", f"{histogram_file}"),
        ]
        for key, value in options:
            parts.extend(["-C", f"{key}={value}"])

        command = build_accounting_command(
            parts,
            service.get_file_name(file_type="sim_telarray_resources"),
            "sim_telarray",
            config.get("run_number", 1),
            log_file=service.get_file_name(file_type="sim_telarray_log"),
        )
        environment = sim_telarray_env_as_string()
        max_photoelectrons = config.get("max_photoelectrons")
        if max_photoelectrons is not None:
            environment += f"MAX_PHOTOELECTRONS={shlex.quote(str(max_photoelectrons))} "
        return environment + shlex.join(command) + "\n"

    def _write_config_with_nsb_scaling(self, zenith_angle):
        """Write the telescope configuration with simtools NSB scaling for the zenith angle."""
        calibration = self.calibration
        config = calibration.light_emission_config
        writer = get_model_writer(calibration.telescope_model)
        writer.nsb_settings = NsbSettings(
            zenith_angle=float(zenith_angle),
            manual_factor=config.get("nsb_scaling_factor"),
            autoscale=not config.get("disable_nsb_autoscaling", False),
        )
        writer.nsb_site_manual = site_nsb_factor(get_simtel_site_parameters(calibration.site_model))
        writer.write_sim_telarray_config_file(
            additional_models=calibration.site_model,
            global_metadata=calibration.calibration_metadata,
        )

    def output_file(self, run_number=None):
        """Return the sim_telarray output file."""
        del run_number
        return self.calibration.runner_service.get_file_name(file_type="sim_telarray_output")

    def environment(self):
        """Return environment variables needed to run the stage (set in the command)."""
        return {}

    def get_resources(self, runtime=None):
        """Return the run time."""
        return {"runtime": runtime}
