"""Camera stage of the obdeect chain: response, trigger and readout (``obdeect camera run``)."""

import hashlib
import importlib
import importlib.metadata
import json
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from simtools.camera.backends.interface import CameraModelRequest, get_backend
from simtools.corsika.corsika_config import corsika_telescope_ids
from simtools.job_execution.process_accounting import build_accounting_command
from simtools.model_repository.bundle import TABLE_KEY
from simtools.model_repository.obdeect_bundles import write_telescope_bundles
from simtools.runners.atmosphere_stage import run_seed
from simtools.runners.optics_stage import guarded_command
from simtools.runners.stages import (
    STDIN,
    CatalogStage,
    files_of_run,
    stage_file,
)
from simtools.runtime import dependencies
from simtools.simulation_software.obdeect.streams import SOFTWARE, STREAM_TELESCOPE_ID_OFFSET
from simtools.simulation_software.programs import STDIO, program_command
from simtools.version import __version__ as simtools_version

COMMAND_PROGRAM = "obdeect"
#: Telescope id of the light-source stream (the flasher stream writes its telescope as 1).
LIGHT_SOURCE_TELESCOPE_ID = 1
#: Fields of the camera model that name the telescope and not the camera.
_TELESCOPE_FIELDS = ("name", "provenance")
#: Parameter path of the telescope position, which the camera model does not use.
_POSITION_PATH = "telescope.position"


class ObdeectCameraStage(CatalogStage):
    """
    Cameras of the telescopes of one array model, simulated by one ``obdeect camera run``.

    Each telescope has its camera model (``--telescope-model``); telescopes with the same camera
    share one model file. The command writes the telescope events in EventIO (hessio layout), which
    is compressed with zstd. The stage takes photons in the camera frame and is the last stage of
    its chain.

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
        self.file_list = None

    @classmethod
    def instances(cls, inputs, label=None):
        """Return the camera stage of the array model (one camera per telescope)."""
        options = inputs.options_of(cls.name)
        array_model = inputs.array_models[0]
        pointing = inputs.simulation_parameters[0]
        seeds = array_model.run_seeds
        tracing_seed = seeds.simulation
        light_source = inputs.calibration is not None
        telescope_ids = _stream_telescope_ids(array_model, light_source)
        exported = {}
        exports = {
            stream_id: _export_camera(
                name,
                array_model.model_version,
                analog_step_ns=float(options["analog_step_ns"]),
                trace_start_ns=float(options["trace_start_ns"]),
                nsb_factor=inputs.args.get("nsb_scaling_factor"),
                nsb_autoscale=not inputs.args.get("disable_nsb_autoscaling", False),
                model=array_model.telescope_models.get(name),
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
        if not light_source:
            stage.array_config = _export_array_trigger(array_model)
        stage.seed_file = seeds.run_file
        return [stage]

    def prepare(self, run_number, input_file=None, output=None):
        """
        Write the camera models and return the shell line that simulates the cameras.

        Parameters
        ----------
        run_number : int
            Run number.
        input_file : str or Path
            Photon stream file in the camera frame, or ``STDIN`` when reading a stream.
        output : StreamTo or None
            Must be None: the camera stage writes its files and ends the chain.

        Returns
        -------
        list[str]
            One shell line.
        """
        if input_file is None:
            raise ValueError("The obdeect camera stage needs an input photon stream.")
        if output is not None:
            raise ValueError(
                f"Stage {self.name!r} writes its files and must end the chain; "
                f"it pipes into {len(output.commands)} downstream command(s)."
            )
        model_files = [
            self.camera_model_file(run_number, index) for index in range(len(self.cameras))
        ]
        for model, model_file in zip(self.cameras, model_files):
            model_file.write_text(
                json.dumps(model, sort_keys=True, indent=1) + "\n", encoding="utf-8"
            )
        streamed = input_file == STDIN
        eventio_file = self.eventio_file(run_number)
        command = [
            *program_command(SOFTWARE, COMMAND_PROGRAM),
            "camera",
            "run",
            STDIO if streamed else str(input_file),
            "--seed",
            str(self._seed_for_run(run_number)),
            "--nsb",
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

    def _seed_for_run(self, run_number):
        """Select the instrument seed and derive the camera seed for this run."""
        if self.seed_file is None:
            return self.seed
        if run_number is None or run_number < 1:
            raise ValueError("A positive run number is required for file-by-run camera seeds.")
        seeds = []
        for line in self.seed_file.read_text(encoding="utf-8").splitlines():
            value = line.split("#", 1)[0].strip().split()
            if value and value[0].isdigit() and int(value[0]) > 0:
                seeds.append(int(value[0]))
        if not seeds:
            raise ValueError(f"No usable random seeds in {self.seed_file}.")
        selected = seeds[(run_number - 1) % len(seeds)]
        return run_seed(run_seed(self.seed, selected), run_number)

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
        return self.run_files.get_file_name(
            "obdeect_camera_events", run_number=self._directory_run(run_number)
        )


def _stream_telescope_ids(array_model, light_source):
    """Telescope id of each telescope in the photon stream (by element name)."""
    if light_source:
        return dict.fromkeys(array_model.telescope_models, LIGHT_SOURCE_TELESCOPE_ID)
    ids = corsika_telescope_ids(array_model.telescope_models)
    return {name: ids[name] + STREAM_TELESCOPE_ID_OFFSET for name in array_model.telescope_models}


def _export_camera(
    telescope_name,
    model_version,
    analog_step_ns,
    trace_start_ns,
    nsb_factor=None,
    nsb_autoscale=True,
    model=None,
    exported=None,
):
    """Return the camera model of one telescope (obdeect camera configuration).

    The camera is built by obdeect from the canonical bundles of the telescope. ``nsb_factor``
    replaces the site night-sky rate factor (None: site value); ``nsb_autoscale`` enables the
    zenith airmass scaling of the night-sky rates. ``model`` is the telescope model of the run;
    its bundles (with overrides) are used when given. ``exported`` (optional dict) caches the
    camera models by their inputs: telescopes with the same camera parameters are exported once,
    and the others get a copy with their own name (the provenance keeps the parameter sources of
    the first telescope).
    """
    settings = {
        "analog_step_ns": analog_step_ns,
        "trace_start_ns": trace_start_ns,
        "nsb_factor": nsb_factor,
        "nsb_autoscale": nsb_autoscale,
    }
    if exported is None or model is None:
        return _camera_export(telescope_name, model_version, settings, model)
    key = _camera_key(model, model_version, settings)
    if key not in exported:
        exported[key] = _camera_export(telescope_name, model_version, settings, model)
    camera = exported[key]
    return {
        **camera,
        "name": telescope_name,
        "provenance": {**camera["provenance"], "telescope": telescope_name},
    }


def _camera_key(model, model_version, settings):
    """Return the key of the camera model inputs of a telescope, without its identity.

    The key holds the resolved record values (apart from the telescope position) and the
    content digest (SHA-256) of every referenced table, so that telescopes with equal camera
    inputs share one export.
    """
    records = {}
    for path in model.paths():
        if path == _POSITION_PATH or path.startswith(f"{_POSITION_PATH}."):
            continue
        value = model.value(path)
        tables = {
            field: hashlib.sha256(model.table_text(path, field).encode("utf-8")).hexdigest()
            for field in _table_fields(value)
        }
        records[path] = [value, tables]
    return json.dumps([model.site, records, model_version, settings], sort_keys=True, default=str)


def _table_fields(node, prefix=""):
    """Return the dotted fields of the table references of a record value."""
    fields = []
    if isinstance(node, dict):
        for key, item in node.items():
            dotted = f"{prefix}.{key}" if prefix else key
            if key == TABLE_KEY and isinstance(item, str):
                fields.append(dotted)
            else:
                fields.extend(_table_fields(item, dotted))
    elif isinstance(node, list):
        for item in node:
            fields.extend(_table_fields(item, prefix))
    return fields


def _camera_export(telescope_name, model_version, settings, model):
    """Return the camera model of one telescope built by the obdeect backend."""
    request = CameraModelRequest(
        parameters={},
        read_table=None,
        telescope_name=telescope_name,
        model_version=model_version,
        settings=settings,
        model=model,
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
        global_values.update(dependencies.get_dependency_metadata(context=context))
    telescopes = {}
    if len(set(telescope_ids.values())) == len(telescope_ids):
        telescopes = {
            stream_id: {"optics_config_variant": name, "camera_config_variant": name}
            for name, stream_id in telescope_ids.items()
        }
    return {"global": global_values, "telescopes": telescopes}


def _installed_version(distribution):
    """Return the installed version of a distribution (None if not installed)."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _export_array_trigger(array_model):
    """Export the layout trigger from the canonical bundles of the telescopes (layout order)."""
    # Imported here: the obdeect Python packages are loaded only when a camera runs.
    array_trigger = importlib.import_module("simtools.camera.backends.obdeect.array_trigger")
    with TemporaryDirectory(prefix="simtools-obdeect-array-") as directory:
        bundles = [
            write_telescope_bundles(
                array_model.model_version, name, Path(directory) / name, model=model
            )
            for name, model in array_model.telescope_models.items()
        ]
        return array_trigger.array_config_from_bundles(bundles, name=array_model.layout_name)
