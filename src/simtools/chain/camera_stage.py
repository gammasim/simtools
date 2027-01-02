"""Camera stage of the obdeect chain: response, trigger and readout (``obdeect camera run``)."""

import importlib
import importlib.metadata
import json
import shlex
from typing import NamedTuple

import astropy.units as u

from simtools.atmosphere.atmosphere import AtmosphereProfile
from simtools.camera.backends.interface import CameraModelRequest, get_backend
from simtools.chain.atmosphere_stage import site_tables_directory
from simtools.chain.optics_stage import guarded_command
from simtools.chain.stages import (
    STDIN,
    CatalogStage,
    files_of_run,
    stage_file,
)
from simtools.corsika.corsika_config import corsika_telescope_ids
from simtools.job_execution.process_accounting import build_accounting_command
from simtools.job_execution.runner_services import RunnerServices
from simtools.model.model_utils import export_model_files
from simtools.model.nsb import NsbSettings, scale_nsb_parameters, site_nsb_factor
from simtools.model.telescope_model import trigger_threshold_parameter
from simtools.runtime import provenance
from simtools.simtel.simtel_config_writer import get_simtel_site_parameters
from simtools.simulation_software.atmosphere import export_atmosphere_files
from simtools.simulation_software.obdeect.streams import SOFTWARE, STREAM_TELESCOPE_ID_OFFSET
from simtools.simulation_software.programs import STDIO, program_command
from simtools.utils.run_seeds import derive_seed, seed_of_run
from simtools.version import __version__ as simtools_version

COMMAND_PROGRAM = "obdeect"
#: Telescope id of a light-source stream (obdeect writes the telescope of a light source as 1).
LIGHT_SOURCE_TELESCOPE_ID = 1
#: Fields of the camera model that name the telescope and not the camera.
_TELESCOPE_FIELDS = ("name", "provenance")
#: Prefix of the parameters of the array element position, which the camera model does not use.
_POSITION_PARAMETER_PREFIX = "array_element_position"
#: Pedestal run modes of the camera-only chain: whether the night-sky background is simulated.
_PEDESTAL_RUN_MODES = {"pedestals": True, "pedestals_dark": False}
#: Pedestal run modes that obdeect cannot simulate.
_UNSUPPORTED_PEDESTAL_RUN_MODES = ("pedestals_nsb_only", "pedestals_flasher_dc")
#: Run type and file type of the pedestal events: the path of the sim_telarray chain, which
#: simtools-analyze-pedestals and the science tests read.
_PEDESTAL_RUN_TYPE = "sim_telarray"
_PEDESTAL_FILE_TYPE = "sim_telarray_output"


class _Pedestals(NamedTuple):
    """Pedestal events of a camera-only run and the file naming of their output."""

    events: int
    nsb: bool
    run_files: object


class ObdeectCameraStage(CatalogStage):
    """
    Cameras of the telescopes of one array model, simulated by one ``obdeect camera run``.

    Each telescope has its camera model (``--telescope-model``); telescopes with the same camera
    share one model file. The command writes the telescope events in EventIO (hessio layout), which
    is compressed with zstd. The stage takes photons in the camera frame and is the last stage of
    its chain.

    A chain of this stage alone simulates pedestal events (run modes ``pedestals``, with
    night-sky background, and ``pedestals_dark``, without it): it takes no input photons and
    writes the events where the sim_telarray chain writes its output.

    Parameters
    ----------
    run_files : RunnerServices
        File naming of the run.
    cameras : list of dict
        Distinct camera models of the array (obdeect camera configurations).
    telescope_cameras : dict
        Index into ``cameras`` of the camera of each stream telescope id.
    zenith_deg, azimuth_deg : float
        Telescope pointing (deg, simtools convention).
    seed : int
        Random seed of the camera simulation.
    model_version : str
        Simulation model version.
    in_run_directory : bool
        Whether the output files are in the run directory (not for light-source outputs).
    metadata : dict, optional
        Simulation metadata written to the EventIO output as sim_telarray history
        (``{"global": {...}, "telescopes": {telescope id: {...}}}``).
    """

    streams = True

    def __init__(
        self,
        run_files,
        cameras,
        telescope_cameras,
        zenith_deg,
        azimuth_deg,
        seed,
        model_version,
        in_run_directory=True,
        metadata=None,
    ):
        """Initialize ObdeectCameraStage."""
        self.run_files = run_files
        self.cameras = list(cameras)
        self.telescope_cameras = dict(telescope_cameras)
        self.zenith_deg = zenith_deg
        self.azimuth_deg = azimuth_deg
        self.seed = seed
        self.seed_file = None
        self.array_config = None
        self.model_version = model_version
        self.in_run_directory = in_run_directory
        self.metadata = metadata
        self.pedestals = None
        self.file_list = None

    @classmethod
    def instances(cls, inputs, label=None):
        """Return the camera stage of the array model (one camera per telescope)."""
        pedestal_run = _pedestal_run(inputs)
        options = inputs.options_of(cls.name)
        array_model = inputs.array_models[0]
        pointing = inputs.simulation_parameters[0]
        seeds = array_model.run_seeds
        tracing_seed = seeds.simulation
        nsb = (
            NsbSettings(
                zenith_angle=float(pointing.zenith_angle),
                manual_factor=inputs.args.get("nsb_scaling_factor"),
                autoscale=not inputs.args.get("disable_nsb_autoscaling", False),
            ),
            site_nsb_factor(get_simtel_site_parameters(array_model.site_model)),
        )
        light_source = inputs.calibration is not None
        telescope_ids = _stream_telescope_ids(array_model, light_source)
        exported = {}
        exports = {
            stream_id: _export_camera(
                array_model.telescope_models[name],
                array_model.model_version,
                analog_step_ns=float(options["analog_step_ns"]),
                trace_start_ns=float(options["trace_start_ns"]),
                nsb=nsb,
                exported=exported,
            )
            for name, stream_id in telescope_ids.items()
        }
        cameras, telescope_cameras = _camera_groups(exports)
        stage = cls(
            files_of_run(inputs, label),
            cameras,
            telescope_cameras,
            zenith_deg=float(pointing.zenith_angle),
            azimuth_deg=float(pointing.azimuth_angle),
            seed=tracing_seed,
            model_version=array_model.model_version,
            # light-source outputs are not in a run directory (as for sim_telarray)
            in_run_directory=not light_source,
            metadata=_simulation_metadata(
                array_model, telescope_ids, context=getattr(inputs, "context", None)
            ),
        )
        if pedestal_run is not None:
            run_files = RunnerServices(
                pointing,
                run_type=_PEDESTAL_RUN_TYPE,
                label=label,
                array_model=array_model,
                context=inputs.context,
            )
            stage.pedestals = _Pedestals(*pedestal_run, run_files)
        elif not light_source:
            stage.array_config = _export_array_trigger(array_model, inputs.context)
        stage.seed_file = seeds.run_file
        return [stage]

    def prepare(self, run_number, input_file=None, output=None):
        """
        Write the camera models and return the shell line that simulates the cameras.

        Parameters
        ----------
        run_number : int
            Run number.
        input_file : str or Path or None
            Photon stream file in the camera frame, or ``STDIN`` when reading a stream;
            None for pedestal events.
        output : StreamTo or None
            Must be None: the camera stage writes its files and ends the chain.

        Returns
        -------
        list[str]
            One shell line.
        """
        if input_file is None and self.pedestals is None:
            raise ValueError("The obdeect camera stage needs an input photon stream.")
        if input_file is not None and self.pedestals is not None:
            raise ValueError("Pedestal events of the obdeect camera take no input photons.")
        if output is not None:
            raise ValueError(
                f"Stage {self.name!r} writes its files and must end the chain; "
                f"it pipes into {len(output.commands)} downstream command(s)."
            )
        model_files = [
            self.camera_model_file(run_number, index) for index in range(len(self.cameras))
        ]
        for model, model_file in zip(self.cameras, model_files):
            _camera_module().write_camera_model(model, model_file)
        streamed = input_file == STDIN
        eventio_file = self.eventio_file(run_number)
        command = [
            *program_command(SOFTWARE, COMMAND_PROGRAM),
            "camera",
            "run",
            *self._source_arguments(run_number, input_file),
            "--pointing-zenith-deg",
            str(self.zenith_deg),
            "--pointing-azimuth-deg",
            str(self.azimuth_deg),
            "--eventio",
            str(eventio_file),
        ]
        if self.array_config is not None:
            array_file = self.camera_model_file(run_number, 0).with_name(
                self.camera_model_file(run_number, 0).name.replace(
                    ".camera0.camera.json", ".array.json"
                )
            )
            array_file.write_text(json.dumps(self.array_config, indent=2) + "\n", encoding="utf-8")
            command += ["--array-config", str(array_file)]
        if self.metadata is not None:
            metadata_file = self.camera_model_file(run_number, 0).with_name(
                self.camera_model_file(run_number, 0).name.replace(
                    ".camera0.camera.json", ".metadata.json"
                )
            )
            metadata_file.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")
            command += ["--metadata", str(metadata_file)]
        for telescope_id, index in sorted(self.telescope_cameras.items()):
            command += ["--telescope-model", f"{telescope_id}={model_files[index]}"]
        resources_file = stage_file(self, "resources", self._directory_run(run_number))
        log_file = stage_file(self, "log", self._directory_run(run_number))
        self.file_list = {
            f"{self.name}_output": [self.output_file(run_number)],
            f"{self.name}_resources": [resources_file],
            f"{self.name}_log": [log_file],
            f"{self.name}_camera_model": model_files,
        }
        accounted = build_accounting_command(
            command,
            resources_file,
            self.name,
            run_number,
            model_version=self.model_version,
            input_file=None if streamed else input_file,
        )
        simulation = guarded_command(shlex.join(accounted), log_file)
        compress = shlex.join(["zstd", "-q", "-f", "--rm", str(eventio_file)])
        return [f"{simulation} && {compress}"]

    def _source_arguments(self, run_number, input_file):
        """
        Return the command arguments of the event source: input photons or pedestal events.

        The NSB rates of the camera models are already scaled (see ``_export_camera``), so no
        ``--nsb-scale`` is given. Pedestal events have no positional argument: the camera models
        are given by ``--telescope-model``, and obdeect reads a positional as input photons.
        """
        seed = ["--seed", str(self._seed_for_run(run_number))]
        if self.pedestals is None:
            source = STDIO if input_file == STDIN else str(input_file)
            return [source, *seed, "--nsb"]
        arguments = [*seed, "--run-number", str(run_number)]
        for telescope_id in sorted(self.telescope_cameras):
            arguments += ["--telescope", str(telescope_id)]
        arguments += ["--pedestal-events", str(self.pedestals.events)]
        if self.pedestals.nsb:
            arguments.append("--nsb")
        return arguments

    def _seed_for_run(self, run_number):
        """Select the instrument seed and derive the camera seed for this run."""
        if self.seed_file is None:
            return derive_seed(self.seed, "camera", run_number)
        instrument = seed_of_run(self.seed_file, run_number)
        return derive_seed(self.seed, f"camera:{instrument}", run_number)

    def _directory_run(self, run_number):
        """Return the run number that names the run directory of the files (None: no directory)."""
        return run_number if self.in_run_directory else None

    def camera_model_file(self, run_number, index):
        """Return the camera model file of camera ``index`` of the run."""
        base = self.run_files.get_file_name(
            "obdeect_camera_model", run_number=self._directory_run(run_number)
        )
        stem = base.name.removesuffix(".camera.json")
        return base.with_name(f"{stem}.camera{index}.camera.json")

    def eventio_file(self, run_number):
        """Return the uncompressed EventIO file; zstd writes the output file from it."""
        return self.output_file(run_number).with_suffix("")

    def output_file(self, run_number):
        """Return the compressed EventIO file of the telescope events."""
        if self.pedestals is not None:
            return self.pedestals.run_files.get_file_name(
                _PEDESTAL_FILE_TYPE, run_number=run_number
            )
        return self.run_files.get_file_name(
            "obdeect_camera_events", run_number=self._directory_run(run_number)
        )


def _pedestal_run(inputs):
    """
    Return (number of events, with NSB) of a pedestal run, or None for a run with photons.

    Raises
    ------
    ValueError
        If the run mode and the chain do not fit, or a setting cannot be simulated.
    """
    run_mode = inputs.args.get("run_mode")
    camera_only = len(inputs.stages) == 1
    if run_mode in _UNSUPPORTED_PEDESTAL_RUN_MODES:
        raise ValueError(
            f"obdeect cannot simulate run mode {run_mode!r}; use one of "
            f"{list(_PEDESTAL_RUN_MODES)} or the sim_telarray chain."
        )
    if run_mode not in _PEDESTAL_RUN_MODES:
        if camera_only:
            raise ValueError(
                "The obdeect camera stage needs input photons; a chain of this stage alone "
                f"simulates the run modes {list(_PEDESTAL_RUN_MODES)} only."
            )
        return None
    if not camera_only:
        raise ValueError(
            f"Run mode {run_mode!r} with obdeect needs simulation_software 'obdeect_camera' "
            f"alone, not {list(inputs.stages)}."
        )
    if inputs.args.get("stars") not in (None, "none") or inputs.args.get("write_hdata"):
        raise ValueError(
            "obdeect pedestal events support neither 'stars' nor 'write_hdata'; "
            "remove them or use the sim_telarray chain."
        )
    events = inputs.args.get("number_of_events")
    if events is None or events < 1:
        raise ValueError(f"number_of_events must be a positive integer, got {events!r}.")
    return events, _PEDESTAL_RUN_MODES[run_mode]


def _camera_module():
    """Return the obdeect camera model module; it is imported only when a camera runs."""
    return importlib.import_module("simtools.camera.backends.obdeect.model")


def _stream_telescope_ids(array_model, light_source):
    """Telescope id of each telescope in the photon stream (by element name)."""
    if light_source:
        return dict.fromkeys(array_model.telescope_models, LIGHT_SOURCE_TELESCOPE_ID)
    ids = corsika_telescope_ids(array_model.telescope_models)
    return {name: ids[name] + STREAM_TELESCOPE_ID_OFFSET for name in array_model.telescope_models}


#: sim_telarray configuration parameters: the cuts below which a telescope event is not simulated,
#: and the photo-electron list selection (``store_photoelectrons``), which the camera model needs.
SKIP_CUT_PARAMETERS = ("min_photons", "min_photoelectrons", "store_photoelectrons")


def _with_skip_cuts(telescope_model, parameters):
    """
    Return the parameters with the skip cuts of the sim_telarray configuration of the telescope.

    The cuts (``min_photons``, ``min_photoelectrons``) are simulation configuration of the
    telescope, not instrument parameters; the camera model needs them so that the telescopes
    that sim_telarray does not simulate are skipped as well.
    """
    configuration = telescope_model.get_simulation_software_parameters("sim_telarray") or {}
    cuts = {name: configuration[name] for name in SKIP_CUT_PARAMETERS if name in configuration}
    return {**parameters, **cuts}


def _export_camera(
    telescope_model, model_version, analog_step_ns, trace_start_ns, nsb=None, exported=None
):
    """Return the camera model of one telescope (obdeect camera configuration).

    ``nsb`` is (NsbSettings, site factor): the NSB rates are scaled by simtools as for
    sim_telarray, so that the camera model carries the NSB rates to simulate.
    ``exported`` (optional dict) caches the models by their input parameters: telescopes with
    the same camera parameters are exported once, and the others get a copy with their own name
    (the provenance keeps the parameter sources of the first telescope).
    """
    export_model_files(telescope_model, update_if_necessary=True)
    parameters = _with_skip_cuts(telescope_model, telescope_model.parameters)
    if nsb is not None:
        parameters = scale_nsb_parameters(parameters, *nsb)
    if exported is None:
        return _camera_export(
            telescope_model, parameters, model_version, analog_step_ns, trace_start_ns
        )
    key = _camera_key(parameters, model_version, analog_step_ns, trace_start_ns)
    if key not in exported:
        exported[key] = _camera_export(
            telescope_model, parameters, model_version, analog_step_ns, trace_start_ns
        )
    model = exported[key]
    return {
        **model,
        "name": telescope_model.name,
        "provenance": {**model["provenance"], "telescope": telescope_model.name},
    }


def _camera_key(parameters, model_version, analog_step_ns, trace_start_ns):
    """Return the key of the camera model inputs, without the telescope identity.

    The instrument of a scalar parameter and the array element position name the telescope; they
    do not enter the camera model (apart from its provenance). The instrument of a file-valued
    parameter is kept: it selects the directory of the file, and so its content.
    """
    camera_parameters = {
        name: {
            field: value
            for field, value in entry.items()
            if field != "instrument" or entry.get("file")
        }
        for name, entry in parameters.items()
        if not name.startswith(_POSITION_PARAMETER_PREFIX)
    }
    return json.dumps(
        [camera_parameters, model_version, analog_step_ns, trace_start_ns],
        sort_keys=True,
        default=str,
    )


def _camera_export(telescope_model, parameters, model_version, analog_step_ns, trace_start_ns):
    """Return the camera model of one telescope from its (scaled) parameters."""
    request = CameraModelRequest(
        parameters=parameters,
        read_table=telescope_model.model_reader.get_parameter_table,
        telescope_name=telescope_model.name,
        model_version=model_version,
        settings={
            "analog_step_ns": analog_step_ns,
            "trace_start_ns": trace_start_ns,
            "trace_length_ns": _trace_length_ns(telescope_model.parameters),
        },
    )
    return get_backend("obdeect")().export(request)


def _camera_groups(exports):
    """
    Return the distinct camera models and the camera index of each telescope.

    Telescopes whose cameras agree (apart from the telescope name and provenance) share a model.
    """
    cameras = []
    index_by_camera = {}
    telescope_cameras = {}
    for telescope_id, model in sorted(exports.items()):
        key = json.dumps(_camera_fields(model), sort_keys=True)
        if key not in index_by_camera:
            index_by_camera[key] = len(cameras)
            cameras.append(model)
        telescope_cameras[telescope_id] = index_by_camera[key]
    if not telescope_cameras:
        raise ValueError("The obdeect camera stage needs at least one telescope.")
    return cameras, telescope_cameras


def _camera_fields(model):
    """Return the camera model without the telescope name and provenance."""
    return {key: value for key, value in model.items() if key not in _TELESCOPE_FIELDS}


def _trace_length_ns(parameters):
    """Return the camera trace length (ns): the readout bins divided by the sampling rate."""
    bins = parameters["fadc_bins"]["value"]
    sampling_rate = u.Quantity(parameters["fadc_mhz"]["value"], parameters["fadc_mhz"]["unit"])
    return float((bins / sampling_rate).to_value(u.ns))


def _simulation_metadata(array_model, telescope_ids, context=None):
    """
    Return the simulation metadata written to the obdeect EventIO output.

    The values are those sim_telarray records in its history for the same simulation (array
    and site, versions, NSB flux) and, per telescope id of the stream, the telescope name as
    optics and camera configuration variant. Telescope values are left out when the stream
    ids are not unique (light-source runs, where all telescopes share one id).

    Parameters
    ----------
    array_model : ArrayModel
        Array model of the simulation.
    telescope_ids : dict
        Stream telescope id of each telescope name.
    context : object, optional
        Software context for the dependency provenance (none: left out).

    Returns
    -------
    dict
        ``{"global": {...}, "telescopes": {telescope id: {...}}}``.
    """
    global_values = {
        # a light-source run (LightArray) has no array layout; null values are left out by obdeect
        "array_config_name": getattr(array_model, "layout_name", None),
        "array_config_version": array_model.model_version,
        "site_config_name": array_model.site_model.site,
        "simtools_version": simtools_version,
        "simtools_model_production_version": array_model.model_version,
        "nsb_integrated_flux": array_model.site_model.get_nsb_integrated_flux(),
        "simtools_obdeect_version": _installed_version("obdeect-camera"),
    }
    if context is not None:
        global_values.update(provenance.get_dependency_metadata(context=context))
    telescopes = {}
    if len(set(telescope_ids.values())) == len(telescope_ids):
        telescopes = {
            stream_id: {
                "optics_config_variant": name,
                "camera_config_variant": name,
                **_trigger_metadata(array_model.telescope_models[name].parameters),
            }
            for name, stream_id in telescope_ids.items()
        }
    return {"global": global_values, "telescopes": telescopes}


def _trigger_metadata(parameters):
    """
    Return the trigger type and its active threshold, as sim_telarray records them.

    Parameters
    ----------
    parameters : dict
        Model parameters of the telescope.

    Returns
    -------
    dict
        ``default_trigger`` and the threshold parameter of that trigger (empty if unknown).
    """
    trigger = parameters.get("default_trigger", {}).get("value")
    threshold = trigger_threshold_parameter(trigger) if trigger is not None else None
    if threshold is None or threshold not in parameters:
        return {}
    return {"default_trigger": trigger, threshold: parameters[threshold]["value"]}


def _installed_version(distribution):
    """Return the installed version of a distribution (None if not installed)."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _export_array_trigger(array_model, context):
    """Export the layout trigger with positions and fixed telescope delays."""
    exporter = importlib.import_module("simtools.camera.backends.obdeect.array_trigger")
    site = array_model.site_model
    profile_file, _ = export_atmosphere_files(site, site_tables_directory(context, site))
    telescopes = []
    for name, model in array_model.telescope_models.items():
        position = model.get_parameter_value_with_unit("array_element_position_ground").to_value(
            u.m
        )
        telescopes.append(
            {
                "name": name,
                "x_m": position[0],
                "y_m": position[1],
                "z_m": position[2],
                "focal_length_cm": model.get_parameter_value_with_unit("focal_length").to_value(
                    u.cm
                ),
                "focus_offset_cm": _focus_offset_cm(model),
                "mirror_offset_cm": model.get_parameter_value_with_unit("mirror_offset").to_value(
                    u.cm
                ),
            }
        )
    return exporter.export_obdeect_array_trigger(
        site.get_parameter_value("array_triggers"),
        telescopes,
        site.get_parameter_value_with_unit("corsika_observation_level").to_value(u.m),
        AtmosphereProfile(profile_file),
        name=array_model.layout_name,
    )


def _focus_offset_cm(model):
    """Return the focus offset, converting its first (length) component to cm."""
    values = model.get_parameter_value("focus_offset")
    quantities = model.get_parameter_value_with_unit("focus_offset")
    return [quantities[0].to_value(u.cm), *values[1:]]
