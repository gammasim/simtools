"""Simulator class for managing simulations of showers and array of telescopes."""

import gzip
import json
import logging
import multiprocessing
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
from eventio import SimTelFile

from simtools.chain import chain_spec
from simtools.chain.camera_stage import ObdeectCameraStage
from simtools.chain.chain_runner import ChainRunner
from simtools.chain.corsika_stage import CorsikaStage
from simtools.chain.sim_telarray_stage import SimTelArrayStage
from simtools.chain.stages import StageInputs, stage_role
from simtools.corsika import output_validation as corsika_output_validation
from simtools.corsika.corsika_config import corsika_telescope_ids
from simtools.io import fits_stream_writer
from simtools.io.file_type import product_value
from simtools.job_execution import execution, runner_services
from simtools.job_execution.execution import execute_jobs, options_from_args, submit_jobs
from simtools.job_execution.job import JobSpec
from simtools.model.array_model import ArrayModel
from simtools.model.model_parameter import InvalidModelParameterError
from simtools.model.nsb import NsbSettings, nsb_rate_factor, site_nsb_factor
from simtools.model_repository.reader import with_resolved_model_reader
from simtools.runtime import software_catalog
from simtools.runtime.context import RunContext
from simtools.sim_events import file_info, writer
from simtools.sim_events.fits_output_validation import validate_sim_events
from simtools.sim_events.metadata import build_simulation_metadata, build_standard_metadata
from simtools.sim_events.simulation_parameters import SimulationParameters
from simtools.simtel import output_validation as simtel_output_validation
from simtools.simtel.model_writer import get_model_writer
from simtools.simtel.simtel_config_writer import get_simtel_site_parameters
from simtools.simulation_software.obdeect.streams import STREAM_TELESCOPE_ID_OFFSET
from simtools.utils import general, value_conversion
from simtools.utils.run_seeds import record_derived_seeds, run_seed_record

_REDUCED_EVENT_DATA_SUFFIX = product_value("sim_telarray_event_data", "default_suffix")
_COMPRESSION_SUFFIXES = {".gz", ".zst", ".bz2", ".xz"}
_PEDESTAL_CALIBRATION_TYPES = {"pedestals": 1, "pedestals_dark": 0}


def add_dc_flasher_rate(nsb_pixel_rate, dc_rate_ghz, relative_rate, nsb_factor=1.0):
    """
    Add the FlashCam DC flasher rate to the per-pixel NSB rate.

    Computes ``nsb_pixel_rate + dc_rate_ghz * relative_rate / nsb_factor`` pixel by pixel.
    sim_telarray multiplies the summed rate by ``nsb_factor`` before registration.

    Parameters
    ----------
    nsb_pixel_rate: float or list of float
        NSB rate per pixel (GHz). A scalar is broadcast to all pixels.
    dc_rate_ghz: float
        DC flasher pixel rate (GHz).
    relative_rate: list of float
        Relative DC rate per pixel (mean 1), ordered by pixel index.
    nsb_factor: float
        Factor sim_telarray applies to the NSB rate but not to the DC flasher light.

    Returns
    -------
    list of float
        New NSB rate per pixel (GHz).

    Raises
    ------
    ValueError
        If the NSB rate list and the relative rate map have different lengths.
    """
    relative = np.asarray(relative_rate, dtype=float)
    nsb = np.atleast_1d(np.asarray(nsb_pixel_rate, dtype=float))
    if relative.ndim != 1 or relative.size == 0:
        raise ValueError("DC relative pixel map must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(relative)) or np.any(relative < 0):
        raise ValueError("DC relative pixel rates must be finite and non-negative.")
    if not np.isfinite(dc_rate_ghz) or dc_rate_ghz < 0:
        raise ValueError("DC flasher rate must be finite and non-negative.")
    if not np.isfinite(nsb_factor) or nsb_factor <= 0:
        raise ValueError("NSB scale factor must be finite and greater than zero.")
    if not np.all(np.isfinite(nsb)) or np.any(nsb < 0):
        raise ValueError("NSB pixel rates must be finite and non-negative.")
    if nsb.size == 1:
        nsb = np.full(relative.size, nsb[0])
    if nsb.size != relative.size:
        raise ValueError(
            f"NSB pixel rate has {nsb.size} entries, but the DC relative pixel map has "
            f"{relative.size} entries."
        )
    return [float(value) for value in nsb + dc_rate_ghz * relative / nsb_factor]


def _write_reduced_event_list_batch(job_spec, context=None):
    """Write one reduced-event output file from one input-file batch."""
    input_files, output_file = job_spec[:2]
    metadata_args = job_spec[2] if len(job_spec) > 2 else {}
    model_exports = job_spec[3] if len(job_spec) > 3 else []
    write_batch = partial(
        _write_reduced_event_inputs,
        output_file=output_file,
        metadata_args=metadata_args,
        model_exports=model_exports,
        context=context,
    )
    if metadata_args.get("read_stall_timeout"):
        write_batch = partial(
            _run_with_stall_guard,
            write_batch,
            stall_timeout=metadata_args["read_stall_timeout"],
            attempts=metadata_args.get("read_stall_attempts") or 3,
        )
    _write_with_recovery(
        input_files, output_file, write_batch, skip_corrupt=metadata_args.get("skip_corrupt_files")
    )


def _process_progress(pid):
    """Return bytes read and CPU ticks of a process; unchanged values mean no progress."""
    with Path(f"/proc/{pid}/io").open(encoding="ascii") as file:
        read_bytes = next(int(line.split()[1]) for line in file if line.startswith("rchar:"))
    # Fields after the parenthesised command name; utime and stime are fields 14 and 15.
    fields = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
    return read_bytes, int(fields[11]) + int(fields[12])


def _stall_guard_child(function, files, connection):
    """Run one attempt in a child process and send back its outcome."""
    try:
        function(files)
        outcome = ("ok", None)
    except BaseException as exc:  # pylint: disable=broad-exception-caught
        try:
            pickle.dumps(exc)
            outcome = ("error", exc)
        except Exception:  # pylint: disable=broad-exception-caught
            outcome = ("error", RuntimeError(f"{type(exc).__name__}: {exc}"))
    connection.send(outcome)
    connection.close()


def _wait_for_child(child, receiver, stall_timeout, poll_interval):
    """Wait for a result; return True if the child made no progress for ``stall_timeout`` s."""
    last_progress, last_change = None, time.monotonic()
    while not receiver.poll(poll_interval):
        if not child.is_alive() and not receiver.poll():
            return False
        try:
            progress = _process_progress(child.pid)
        except OSError, StopIteration:
            continue
        if progress != last_progress:
            last_progress, last_change = progress, time.monotonic()
        elif time.monotonic() - last_change >= stall_timeout:
            return True
    return False


def _run_with_stall_guard(write_batch, files, *, stall_timeout, attempts, poll_interval=10.0):
    """
    Run one batch attempt in a child process and restart it when it stops making progress.

    A blocked read on a network file system cannot be interrupted from inside the process.
    The parent therefore kills the child when neither its bytes read nor its CPU time
    change for ``stall_timeout`` seconds and repeats the whole attempt.
    """
    logger = logging.getLogger(__name__)
    context = multiprocessing.get_context("fork")
    for attempt in range(1, attempts + 1):
        receiver, sender = context.Pipe(duplex=False)
        child = context.Process(target=_stall_guard_child, args=(write_batch, files, sender))
        child.start()
        sender.close()
        stalled = _wait_for_child(child, receiver, stall_timeout, poll_interval)
        if stalled:
            child.kill()
            child.join()
            receiver.close()
            logger.warning(
                "No read or CPU progress for %s s; killed attempt %d/%d",
                stall_timeout,
                attempt,
                attempts,
            )
            continue
        try:
            status, payload = receiver.recv()
        except EOFError:
            status, payload = "error", RuntimeError(f"Worker process died (exit {child.exitcode})")
        child.join()
        receiver.close()
        if status == "error":
            raise payload
        return
    raise TimeoutError(f"No progress for {stall_timeout} s in each of {attempts} attempts")


def _write_with_recovery(input_files, output_file, write_batch, *, skip_corrupt):
    """Retry from scratch with the original order of the surviving inputs."""
    report = Path(f"{output_file}.skipped.json")
    remaining = list(input_files)
    skipped = []
    pending = None
    while remaining:
        try:
            write_batch(remaining)
        except fits_stream_writer.CorruptInputError as exc:
            if not skip_corrupt or exc.file not in remaining:
                raise
            remaining = [file for file in remaining if file != exc.file]
            skipped.append({"file": str(exc.file), "reason": exc.reason})
            logging.getLogger(__name__).warning("Skipping %s for %s", exc, output_file)
            # Keep any existing product and its report paired until the retry succeeds.
            if pending is None:
                pending = Path(f"{report}.incomplete-{general.get_uuid()}")
            pending.write_text(json.dumps(skipped, indent=2) + "\n", encoding="utf-8")
        else:
            if pending is not None:
                pending.replace(report)
            elif report.exists():
                report.unlink()
            return
    if pending is not None and not Path(output_file).exists():
        pending = pending.replace(report)
    raise ValueError(f"No readable inputs for {output_file}. See {pending}.")


def _write_reduced_event_inputs(input_files, output_file, metadata_args, model_exports, context):
    """Create fresh event tables and metadata for one complete attempt."""
    writer_options = {}
    if metadata_args.get("file_info_overrides"):
        writer_options["file_info_overrides"] = metadata_args["file_info_overrides"]
    generator = writer.EventDataWriter(
        input_files,
        file_format=metadata_args.get("simulation_file_format", "eventio"),
        **writer_options,
    )
    fits_stream_writer.write_table_chunks(
        table_chunks=generator.iter_table_chunks(),
        output_file=Path(output_file),
        overwrite_existing=True,
        tmpdir=metadata_args.get("tmpdir"),
        metadata_documents=lambda: {
            "METADATA": build_standard_metadata(metadata_args, output_file, context=context),
            "SIMULATION_METADATA": build_simulation_metadata(
                generator.get_simulation_input_metadata(), array_models=model_exports
            ),
        },
        activity_id=metadata_args.get("activity_id") if metadata_args else None,
    )


def _simtools_log_file_path():
    """Return the file path of the first file log handler in the simtools logger hierarchy."""
    logger = logging.getLogger("simtools")
    while logger:
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler):
                return handler.baseFilename
        logger = logger.parent
    return None


def _gzip_file(source, destination):
    """Write a gzip-compressed copy of a file."""
    with Path(source).open("rb") as file_in, gzip.open(destination, "wb") as file_out:
        shutil.copyfileobj(file_in, file_out)


def _validate_pedestal_events(events, path, expected, calibration_type):
    """Check the calibration type and event count in one pedestal file."""
    count = 0
    for event in events:
        if event.get("type") != "calibration" or event.get("calibration_type") != calibration_type:
            raise ValueError(f"Expected pedestal calibration type {calibration_type} in {path}.")
        count += 1
    if count != expected:
        raise ValueError(f"Expected {expected} pedestal events in {path}, found {count}.")


def _validate_camera_output(files, array_models, args):
    """Check camera file structure, telescope mapping and requested pedestal events."""
    file_info.validate_camera_output(files)
    calibration_type = _PEDESTAL_CALIBRATION_TYPES.get(args.get("run_mode"))
    expected_mappings = [
        {
            telescope_id + STREAM_TELESCOPE_ID_OFFSET
            for telescope_id in corsika_telescope_ids(model.telescope_models).values()
        }
        for model in array_models
    ]
    if not expected_mappings:
        raise ValueError("No array model is configured for obdeect camera output validation.")

    for path in files:
        with SimTelFile(path, skip_non_triggered=False) as output:
            telescope_ids = {int(telescope_id) for telescope_id in output.header["tel_id"]}
            if calibration_type is not None:
                _validate_pedestal_events(output, path, args["number_of_events"], calibration_type)
        if telescope_ids not in expected_mappings:
            raise ValueError(
                f"Invalid obdeect camera output {path}: telescope IDs "
                f"{sorted(telescope_ids)} do not match configured array mappings "
                f"{[sorted(mapping) for mapping in expected_mappings]}"
            )


def _broadcast_to_runs(values, n_runs, name, hint):
    """Broadcast a single value to all runs or require one value per run."""
    if len(values) == 1:
        return values * n_runs
    if len(values) != n_runs:
        raise ValueError(
            f"Invalid {name} list length for direct_injection. Use one value or {hint}"
        )
    return values


def _simulate_direct_injection_run(simulator):
    """Simulate and validate one direct-injection intensity setting."""
    args = simulator.context.args
    run_number = simulator.run_number
    photons = args.get("flasher_photons", "unspecified")
    telescope_names = args.get("telescopes", [])
    telescope_label = ", ".join(telescope_names) if telescope_names else "configured array"
    simulator.logger.info(
        "Starting direct-injection run %06d for %s (%s photons, %s events)",
        run_number,
        telescope_label,
        photons,
        args.get("number_of_events", "unspecified"),
    )
    try:
        simulator.simulate()
        simulator.validate_simulations()
    except Exception:
        simulator.logger.exception(
            "Direct-injection run %06d failed for %s (%s photons)",
            run_number,
            telescope_label,
            photons,
        )
        raise
    simulator.logger.info(
        "Finished direct-injection run %06d for %s (%s photons)",
        run_number,
        telescope_label,
        photons,
    )


class Simulator:
    """
    Simulation of showers and of the array of telescopes.

    Interface with the simulation software packages (e.g., CORSIKA or sim_telarray).
    A single run is simulated per instance, possibly for multiple model versions.

    Parameters
    ----------
    label: str
        Instance label.
    extra_commands: str or list of str
        Extra commands to be added to the run script before the run command.
    """

    def __init__(self, label=None, extra_commands=None, model_reader=None, context=None):
        """Initialize Simulator class."""
        self.logger = logging.getLogger(__name__)
        self.label = label
        self.context = context or RunContext.from_environment()
        if model_reader is not None and model_reader is not self.context.model_reader:
            self.context = self.context.replace(model_reader=model_reader)
        self.context = with_resolved_model_reader(self.context)
        self.model_reader = self.context.model_reader

        self.site = self.context.args.get("site", None)
        self.model_version = self.context.args.get("model_version", None)
        self.run_mode = self.context.args.get("run_mode", None)
        self.chain = chain_spec.parse_chain(self._chain_software())
        self.logger.info("Simulation software: %s", " -> ".join(self.chain.stages))
        self.io_handler = self.context.paths

        self._extra_commands = extra_commands
        self._runtime = None
        self._derived_seeds = {}
        self.run_number = self._initialize_from_tool_configuration()

        self.array_models, self.corsika_configurations = self._initialize_array_models()
        self._overwrite_flasher_photons_for_direct_injection()
        self._apply_flasher_dc_pixel_rate()
        self._simulation_runner = self._initialize_simulation_runner()
        self.runner_service = runner_services.RunnerServices(
            self.simulation_parameters[0],
            "sub",
            label,
            array_model=self.array_models[0],
            context=self.context,
        )
        self.file_list = self.runner_service.load_files(self.run_number)

    def _chain_software(self):
        """Return the simulation chain; direct injection runs its own air-shower chain."""
        default_chain = software_catalog.default_chain(software_catalog.AIR_SHOWER_SOURCE)
        if self.run_mode == "direct_injection":
            return default_chain
        return self.context.args.get("simulation_software", default_chain)

    def _initialize_from_tool_configuration(self):
        """Initialize run number from the tool configuration."""
        if self.context.args.get("corsika_file"):
            run_number = file_info.get_corsika_run_number(
                self.context.args["corsika_file"],
                file_format=self.context.args.get("simulation_file_format", "eventio"),
            )
        else:
            run_number = self.context.args.get("run_number_offset", 0) + self.context.args.get(
                "run_number", 1
            )
        return runner_services.validate_corsika_run_number(run_number)

    def _shower_configuration_class(self):
        """Return the configuration class of the air-shower stage (the first of the chain)."""
        return software_catalog.load_object(
            stage_role(self.chain.stage_classes[0], "configuration")
        )

    def _initialize_array_models(self):
        """Initialize array models and CORSIKA configurations (one per model version)."""
        array_model = []
        corsika_configurations = []
        self.simulation_parameters = []
        model_subdir = f"run{self.run_number:06d}"

        for version in value_conversion.ensure_list(self.model_version):
            model = ArrayModel(
                label=self.label,
                site=self.site,
                layout_name=self.context.args.get("array_layout_name"),
                array_elements=value_conversion.ensure_list(
                    self.context.args.get("telescopes", [])
                ),
                model_version=version,
                calibration_device_types=self._get_calibration_device_types(self.run_mode),
                overwrite_model_parameters=self.context.args.get("overwrite_model_parameters"),
                model_directory_subdir=model_subdir,
                model_reader=self.model_reader,
                context=self.context,
            )
            if self.chain.generates_air_showers:
                cfg = self._shower_configuration_class()(
                    array_model=model,
                    label=self.label,
                    run_number=self.run_number,
                    context=self.context,
                )
                parameters = cfg.simulation_parameters
            else:
                cfg = None
                parameters = SimulationParameters.from_args(
                    self.context.args, self.run_number, model.site_model
                )
            self.simulation_parameters.append(parameters)
            get_model_writer(model, context=self.context).initialize_seeds(
                parameters.zenith_angle, parameters.azimuth_angle
            )

            array_model.append(model)
            corsika_configurations.append(cfg)

        # a single-stage chain of one model version keeps its one configuration (or None)
        if len(self.chain.stages) == 1 and len(corsika_configurations) == 1:
            corsika_configurations = corsika_configurations[0]
        return array_model, corsika_configurations

    def _initialize_simulation_runner(self):
        """Initialize the ChainRunner writing the run script of all chain stages."""
        inputs = StageInputs(
            array_models=tuple(self.array_models),
            simulation_parameters=tuple(self.simulation_parameters),
            # a single-stage chain without shower configuration has one empty entry
            shower_configurations=tuple(
                value_conversion.ensure_list(self.corsika_configurations) or [None]
            ),
            args=dict(self.context.args),
            context=self.context,
            chain=self.chain,
        )
        return ChainRunner(self.chain, inputs, label=self.label)

    def simulate(self):
        """Prepare and submit the run script as a job, then collect generated files."""
        with record_derived_seeds() as derived_seeds:
            self._simulation_runner.prepare_run(
                run_number=self.run_number,
                sub_script=self.runner_service.get_file_name("sub_script", self.run_number),
                input_file=self._get_corsika_file(),
                extra_commands=self._extra_commands,
            )
        self._derived_seeds = derived_seeds
        self.update_file_lists()
        self._remove_previous_sim_telarray_output()
        result = execution.run_command(
            command=self.runner_service.get_file_name("sub_script", self.run_number),
            stdout=self.runner_service.get_file_name("sub_out", self.run_number),
            stderr=self.runner_service.get_file_name("sub_err", self.run_number),
            env=self._simulation_runner.environment(),
        )
        self._runtime = result.runtime

    def _remove_previous_sim_telarray_output(self):
        """Remove output of an earlier execution of this run (sim_telarray appends to it)."""
        for output in map(Path, self._files("sim_telarray_output", "sim_telarray_histogram")):
            if output.is_file():
                self.logger.info(f"Removing output of an earlier run: {output}")
                output.unlink()

    @classmethod
    def simulate_direct_injection_sequence(cls, label=None, context=None):
        """Run direct-injection simulations for one or several intensity settings.

        This method supports filter-wheel-like sequences by allowing
        ``number_of_events`` and ``flasher_photons`` to be provided as either
        scalars or sequences. For multi-step runs, one value can be broadcast to
        all steps, or one value per step can be provided explicitly.

        Parameters
        ----------
        label : str or None, optional
            Simulation label passed to the simulator instance of each sequence step.
        """
        context = context or RunContext.from_environment()
        base_args = dict(context.args)
        base_run_number = int(base_args.get("run_number", 1))

        events = value_conversion.parse_typed_sequence(base_args.get("number_of_events", 1), int)
        photons = value_conversion.parse_typed_sequence(base_args.get("flasher_photons"), int)
        n_runs = max(len(events), len(photons), 1)
        events = _broadcast_to_runs(
            events or [1], n_runs, "number_of_events", "one value per photon intensity."
        )
        photons = _broadcast_to_runs(
            photons or [None], n_runs, "flasher_photons", "one value per event setting."
        )

        max_workers = base_args.get("max_workers", 1)
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer for direct_injection.")

        simulators = []
        for idx in range(n_runs):
            run_args = base_args.copy()
            run_args["run_number"] = base_run_number + idx
            run_args["number_of_events"] = int(events[idx])
            if photons[idx] is not None:
                run_args["flasher_photons"] = photons[idx]
            simulators.append(
                cls(label=label, context=context.replace(args=MappingProxyType(run_args)))
            )

        if max_workers == 1 or n_runs == 1:
            for simulator in simulators:
                _simulate_direct_injection_run(simulator)
            return

        cls_logger = logging.getLogger(__name__)
        cls_logger.info(
            "Running %d direct-injection runs with up to %d workers",
            n_runs,
            min(max_workers, n_runs),
        )
        with ThreadPoolExecutor(max_workers=min(max_workers, n_runs)) as executor:
            list(executor.map(_simulate_direct_injection_run, simulators))

    def _get_corsika_file(self):
        """Return the CORSIKA input file if the chain reads one, else None."""
        if self.chain.reads_input_file:
            return self.context.args.get("corsika_file", None)
        return None

    def get_files(self, file_type):
        """
        Get file(s) generated by simulations (empty list for an unknown file type).

        Parameters
        ----------
        file_type : str
            File type to be listed.

        Returns
        -------
        Path or list[Path]:
            Full path(s) of the output files of the given file type.
        """
        return self.file_list.get(file_type, [])

    def _files(self, *file_types):
        """Return the output files of all given file types as one flat list."""
        return [
            file
            for file_type in file_types
            for file in value_conversion.ensure_list(self.get_files(file_type=file_type))
        ]

    def _make_resources_report(self):
        """Return a summary string of the wall time and number of events per run."""
        resources = self._simulation_runner.get_resources(runtime=self._runtime)
        runtimes = [resources["runtime"]] if resources.get("runtime") is not None else []
        mean_runtime = np.mean(runtimes) if runtimes else np.nan

        resource_summary = f"Mean wall time/run [sec]: {mean_runtime}"
        if resources.get("n_events", 0) > 0:
            resource_summary += f", #events/run: {resources['n_events']}"
        return resource_summary

    def report(self):
        """Report on the simulations and the computing resources used."""
        parameters = self.simulation_parameters[0]
        self.logger.info(
            f"Production run complete for primary {parameters.primary_particle} showers "
            f"from {parameters.azimuth_angle} azimuth and "
            f"{parameters.zenith_angle} zenith "
            f"at {self.site} site, using {self.model_version} model."
        )
        self.logger.info(
            f"Computing for {'+'.join(self.chain.stages)} simulations: "
            f"{self._make_resources_report()}"
        )

    def save_file_lists(self):
        """Save file lists for output and log files."""
        outdir = self.io_handler.get_output_directory()

        for file_type, value in self.file_list.items():
            # Single files (e.g., from runner_services.load_files) are stored as Path objects.
            files = value_conversion.ensure_list(value)
            if not files or any(f is None for f in files):
                self.logger.debug(f"No files to save for {file_type} files.")
                continue

            path = outdir / f"{file_type}_files.txt"
            self.logger.info(f"Saving list of {file_type} files to {path}")
            path.write_text("\n".join(map(str, files)) + "\n", encoding="utf-8")

    def save_reduced_event_lists(self):
        """
        Save reduced event lists with event data on simulated and triggered events.

        The sim_telarray chain reads its sim_telarray output and writes the file-list entries
        of the reduced event data. A chain with a camera stage instead of sim_telarray reads the
        telescope events of that stage; the reduced event data is written next to each camera file
        and registered in the file list.
        """
        if self.chain.runs(SimTelArrayStage):
            input_files = self._files("sim_telarray_output")
            output_files = self._files("sim_telarray_event_data")
        elif self.chain.runs(ObdeectCameraStage):
            input_files = self._files("obdeect_camera_output")
            output_files = [
                Simulator._build_output_file_for_input_batch(None, [file]) for file in input_files
            ]
            self.file_list["sim_telarray_event_data"] = output_files
        else:
            self.logger.warning(
                "Reduced event lists can only be saved for sim_telarray or obdeect camera "
                "simulations."
            )
            return

        Simulator.write_reduced_event_lists(
            input_files=input_files,
            output_files=output_files,
            array_models=self.array_models,
            context=self._reduced_event_context(),
        )

    def _reduced_event_context(self):
        """Return the run context of the reduced event lists, with the FILE_INFO overrides."""
        overrides = None if self.chain.runs(SimTelArrayStage) else self._corsika_file_info()
        if not overrides:
            return self.context
        return self.context.replace(args={**self.context.args, "file_info_overrides": overrides})

    def _corsika_file_info(self):
        """
        Return the run-level FILE_INFO values from the CORSIKA configuration of the chain.

        The MC run header of the camera-stage output carries the number of showers and the range
        of the simulated energies only: the spectral index, the core-scatter and the viewcone
        ranges are zero, and the energy range is that of the stored events. The values are the
        ones CORSIKA was configured with (energies in TeV, core scatter radius in m). Chains
        without a CORSIKA configuration (light sources) keep the values of the file.
        """
        corsika_configs = [
            config
            for config in value_conversion.ensure_list(self.corsika_configurations)
            if config is not None
        ]
        if not corsika_configs:
            return None
        corsika_config = corsika_configs[0]
        energy_min, energy_max = corsika_config.get_config_parameter("ERANGE")
        viewcone_min, viewcone_max = corsika_config.get_config_parameter("VIEWCONE")
        return {
            "spectral_index": float(corsika_config.get_config_parameter("ESLOPE")),
            "energy_min": energy_min / 1.0e3,
            "energy_max": energy_max / 1.0e3,
            "viewcone_min": viewcone_min,
            "viewcone_max": viewcone_max,
            "core_scatter_min": 0.0,
            "core_scatter_max": corsika_config.get_config_parameter("CSCAT")[1] / 1.0e2,
        }

    @staticmethod
    def write_reduced_event_lists(
        input_files=None,
        output_path=None,
        output_files=None,
        input_file_list=None,
        files_per_reduced_event_file=1,
        max_workers=1,
        backend="local",
        backend_config=None,
        wait_for_completion=True,
        array_models=None,
        input_file_list_pattern=None,
        file_format="eventio",
        context=None,
    ):
        """
        Write reduced event lists using the selected simulation-file reader.

        Input files are passed directly or read from text files (one file per line),
        processed in batches with one output file written per batch.

        Parameters
        ----------
        input_files : list
            Simulation files in the selected input format.
        output_path : str or Path, optional
            Output directory (default: the directory of each input file).
        output_files : list, optional
            Explicit output files, zipped with the input file batches.
        input_file_list : str or Path, optional
            Text file containing one simulation file per line.
        files_per_reduced_event_file : int, optional
            Number of input files combined into each output file (default 1).
        max_workers : int, optional
            Output-file worker processes (None: 60% of CPUs, 0: all CPUs, 1: serial).
        array_models : list, optional
            ``ArrayModel`` instances exported into the simulation metadata.
        input_file_list_pattern : str, optional
            Glob pattern of text files with one simulation file per line; each list
            is processed independently, all jobs share one execution submission.
        backend : str, optional
            Execution backend (default ``"local"``).
        backend_config : dict, optional
            Backend-specific execution settings.
        wait_for_completion : bool, optional
            Wait for all backend jobs; submit-only mode suits asynchronous backends.
        context : RunContext, optional
            Run context; its arguments build the embedded standard metadata. The argument
            ``file_info_overrides`` (dict) replaces run-level FILE_INFO values (energy range,
            spectral index, core scatter, viewcone) read from the input files.

        Returns
        -------
        SubmissionHandle or None
            Handle for submit-only execution; blocking execution returns ``None``.

        Raises
        ------
        ValueError
            If the input parameters or number of explicit output files are invalid.
        """
        sources = (input_files, input_file_list, input_file_list_pattern)
        if sum(source is not None for source in sources) != 1:
            raise ValueError(
                "Provide exactly one of input_files, input_file_list, or input_file_list_pattern."
            )
        if files_per_reduced_event_file < 1:
            raise ValueError("files_per_reduced_event_file must be greater than zero.")

        input_file_batches = []
        derived_output_files = []
        for (
            resolved_input_files,
            input_file_list_path,
        ) in Simulator._resolve_reduced_event_input_groups(
            input_files=input_files,
            input_file_list=input_file_list,
            input_file_list_pattern=input_file_list_pattern,
        ):
            batches = [
                resolved_input_files[index : index + files_per_reduced_event_file]
                for index in range(0, len(resolved_input_files), files_per_reduced_event_file)
            ]
            input_file_batches.extend(batches)
            derived_output_files.extend(
                Simulator._build_output_files(output_path, batches, input_file_list_path)
            )

        resolved_output_files = output_files if output_files is not None else derived_output_files
        Simulator._validate_reduced_event_output_count(
            input_file_batches=input_file_batches,
            output_files=resolved_output_files,
        )
        for output_file in resolved_output_files:
            runner_services.warn_if_file_name_exceeds_dirac_limit(
                Path(output_file).name, "sim_telarray_event_data"
            )

        return Simulator._run_reduced_event_list_jobs(
            input_file_batches=input_file_batches,
            output_files=resolved_output_files,
            max_workers=max_workers,
            backend=backend,
            backend_config=backend_config,
            wait_for_completion=wait_for_completion,
            metadata_args={
                **(context.args if context is not None else {}),
                "simulation_file_format": file_format,
            },
            array_models=array_models,
            context=context,
        )

    @staticmethod
    def _resolve_reduced_event_input_groups(input_files, input_file_list, input_file_list_pattern):
        """Resolve direct input files or one or more input-file lists into (files, list path)."""
        if input_files is not None:
            return [(input_files, None)]

        if input_file_list_pattern is None:
            list_paths = [Path(input_file_list)]
        else:
            matches = sorted(
                path
                for path in general.resolve_file_patterns(input_file_list_pattern)
                if Path(path).is_file()
            )
            if not matches:
                raise FileNotFoundError(
                    f"No input file lists found for pattern: {input_file_list_pattern}"
                )
            list_paths = [Path(path) for path in matches]

        groups = []
        for list_path in list_paths:
            with open(list_path, encoding="utf-8") as file_list:
                resolved_input_files = [line.strip() for line in file_list if line.strip()]
            groups.append((resolved_input_files, list_path))
        return groups

    @staticmethod
    def _build_output_files(output_path, input_file_batches, input_file_list=None):
        """Build output names: one per input batch, or from the file-list stem and part index."""
        if input_file_list is None:
            return [
                Simulator._build_output_file_for_input_batch(output_path, batch)
                for batch in input_file_batches
            ]
        output_dir = Path(output_path) if output_path else input_file_list.parent
        return [
            output_dir / f"{input_file_list.stem}.part{index:04d}{_REDUCED_EVENT_DATA_SUFFIX}"
            for index in range(1, len(input_file_batches) + 1)
        ]

    @staticmethod
    def _build_output_file_for_input_batch(output_path, input_file_batch):
        """Build output filename for a single input batch."""
        input_file = Path(input_file_batch[0])
        output_dir = Path(output_path) if output_path else input_file.parent
        if input_file.suffix in _COMPRESSION_SUFFIXES:
            input_file = input_file.with_suffix("")
        return output_dir / f"{input_file.stem}{_REDUCED_EVENT_DATA_SUFFIX}"

    @staticmethod
    def _validate_reduced_event_output_count(input_file_batches, output_files):
        """Validate that output-file and batch counts match."""
        if len(output_files) != len(input_file_batches):
            raise ValueError(
                "Length mismatch between input_files and output_files: "
                f"{len(input_file_batches)} batch(es), {len(output_files)} output file(s)."
            )
        if len(set(map(Path, output_files))) != len(output_files):
            raise ValueError("Reduced-event output files must be unique.")

    @staticmethod
    def _run_reduced_event_list_jobs(
        input_file_batches,
        output_files,
        max_workers,
        backend="local",
        backend_config=None,
        wait_for_completion=True,
        metadata_args=None,
        array_models=None,
        context=None,
    ):
        """Run reduced event list jobs serially or in parallel."""
        context = context or RunContext.from_environment()
        model_exports = [model.to_simulation_metadata_dict() for model in (array_models or [])]
        execution_jobs = [
            JobSpec(
                job_id=f"job-{index:06d}",
                index=index,
                function=_write_reduced_event_list_batch,
                item=(input_files, output_file, metadata_args or {}, model_exports),
                context_spec=context.to_spec(),
                output_paths=(Path(output_file),),
            )
            for index, (input_files, output_file) in enumerate(
                zip(input_file_batches, output_files)
            )
        ]
        options = options_from_args(
            {"backend": backend, "backend_config": backend_config},
            max_workers=max_workers,
            work_dir=Path(output_files[0]).parent if output_files else None,
        )
        if not wait_for_completion:
            return submit_jobs(execution_jobs, options)
        execute_jobs(execution_jobs, options)
        return None

    def pack_for_register(self, directory_for_grid_upload=None):
        """
        Prepare simulation output files for registering on the grid.

        Parameters
        ----------
        directory_for_grid_upload : str or pathlib.Path or None, optional
            Output directory; defaults to the ``directory_for_grid_upload`` subdirectory.
        """
        self.logger.info(
            f"Packing output files for registering on the grid ({directory_for_grid_upload})"
        )
        simtools_log_file = _simtools_log_file_path()
        files_to_copy = self._files(*software_catalog.diagnostic_file_types())
        if self.context.args.get("write_hdata"):
            files_to_copy += self._files("sim_telarray_histogram")
        for model in self.array_models:
            files_to_copy += value_conversion.ensure_list(model.pack_model_files())

        last_output = f"{self.chain.stages[-1]}_output"
        files_to_move = self._files(*dict.fromkeys(["sim_telarray_output", last_output]))
        if self.context.args.get("reduced_event_lists"):
            files_to_move += self._files("sim_telarray_event_data")
        if self.context.args.get("save_corsika_output"):
            files_to_move += self._files("corsika_output")

        directory_for_grid_upload = (
            Path(directory_for_grid_upload)
            if directory_for_grid_upload
            else self.io_handler.get_output_directory().joinpath("directory_for_grid_upload")
        )
        directory_for_grid_upload.mkdir(parents=True, exist_ok=True)

        for file_to_copy in files_to_copy:
            self._place_file(
                file_to_copy, directory_for_grid_upload / Path(file_to_copy).name, shutil.copy2
            )

        if simtools_log_file and Path(simtools_log_file).exists():
            self._place_file(
                simtools_log_file,
                directory_for_grid_upload / f"{Path(simtools_log_file).name}.gz",
                _gzip_file,
            )

        for file_to_move in files_to_move:
            self._place_file(
                file_to_move, directory_for_grid_upload / Path(file_to_move).name, shutil.move
            )

        self.logger.info(f"Grid output files grid placed in {directory_for_grid_upload!s}")

    def _place_file(self, source, destination, operation):
        """Copy or move a file to its destination, warning about overwrites."""
        if destination.exists():
            self.logger.warning(f"Overwriting existing file: {destination}")
        operation(source, destination)

    @staticmethod
    def _get_calibration_device_types(run_mode):
        """Return the calibration device types for a run mode."""
        if run_mode == "direct_injection":
            return ["flat_fielding"]
        if run_mode == "pedestals_flasher_dc":
            return ["flat_fielding_dc"]
        return []

    def _overwrite_flasher_photons_for_direct_injection(self):
        """Overwrite direct-injection photons-per-pixel in calibration models."""
        flasher_photons = self.context.args.get("flasher_photons")
        if self.run_mode != "direct_injection" or flasher_photons is None:
            return

        for array_model in value_conversion.ensure_list(self.array_models):
            for calibration_models in array_model.calibration_models.values():
                for calibration_model in calibration_models.values():
                    calibration_model.overwrite_model_parameter(
                        "flasher_photons_at_pixel", flasher_photons
                    )

    def _apply_flasher_dc_pixel_rate(self):
        """Add the FlashCam DC flasher rate to the NSB pixel rate of each telescope model."""
        if self.run_mode != "pedestals_flasher_dc":
            return

        dc_rate_override = self.context.args.get("flasher_dc_pixel_rate")
        for array_model, parameters in zip(
            value_conversion.ensure_list(self.array_models), self.simulation_parameters
        ):
            for telescope_name, telescope_model in array_model.telescope_models.items():
                calibration_model = self._get_dc_calibration_model(
                    array_model, telescope_name, telescope_model
                )
                nsb_factor = self._nsb_factor_not_applying_to_dc_light(
                    array_model, telescope_model, parameters.zenith_angle
                )
                self._add_dc_rate_to_telescope(
                    telescope_name,
                    telescope_model,
                    calibration_model,
                    dc_rate_override,
                    nsb_factor,
                )

    def _nsb_factor_not_applying_to_dc_light(self, array_model, telescope_model, zenith_angle):
        """
        Return the sim_telarray NSB factors that do not apply to DC flasher light.

        Divide the DC contribution by sim_telarray's NSB scaling, mirror and camera
        degradation, and collection efficiency. Relative pixel detection efficiency is
        still applied by sim_telarray.
        """
        offaxis = telescope_model.get_parameter_value("nsb_offaxis")
        if offaxis and not np.isclose(offaxis[0], 0.0, rtol=0, atol=0):
            raise ValueError(
                "DC flasher simulation requires a constant 'nsb_offaxis' (function 0); "
                f"found function {offaxis[0]}."
            )
        site_model = array_model.site_model
        try:
            sky_map = site_model.get_parameter_value("nsb_sky_map")
        except InvalidModelParameterError:
            sky_map = None
        if sky_map not in (None, "", "none"):
            raise ValueError(
                "DC flasher simulation cannot compensate an active 'nsb_sky_map'; "
                "disable it for this run."
            )
        auto = telescope_model.get_parameter_value("nsb_autoscale_airmass")
        nsb_parameters = {"nsb_autoscale_airmass": {"value": auto}} if auto is not None else {}
        settings = NsbSettings(
            zenith_angle=zenith_angle,
            manual_factor=self.context.args.get("nsb_scaling_factor"),
            autoscale=not self.context.args.get("disable_nsb_autoscaling", False),
        )
        factor = nsb_rate_factor(
            nsb_parameters, settings, site_nsb_factor(get_simtel_site_parameters(site_model))
        )
        for parameter in ("mirror_degraded_reflection", "secondary_mirror_degraded_reflection"):
            try:
                factor *= telescope_model.get_parameter_value(parameter)
            except InvalidModelParameterError:
                continue
        for parameter in ("camera_degraded_efficiency", "pm_collection_efficiency"):
            try:
                factor *= telescope_model.get_parameter_value(parameter)
            except InvalidModelParameterError:
                continue
        return factor

    @staticmethod
    def _get_dc_calibration_model(array_model, telescope_name, telescope_model):
        """Return the flat_fielding_dc calibration model of a telescope (raise if missing)."""
        device_name = telescope_model.get_calibration_device_name("flat_fielding_dc")
        calibration_model = array_model.calibration_models.get(telescope_name, {}).get(device_name)
        if calibration_model is None:
            raise ValueError(
                f"Telescope {telescope_name} has no 'flat_fielding_dc' calibration device. "
                "Add it to the 'calibration_devices' parameter to simulate the DC flasher."
            )
        return calibration_model

    def _add_dc_rate_to_telescope(
        self, telescope_name, telescope_model, calibration_model, dc_rate_override, nsb_factor
    ):
        """Overwrite the telescope nsb_pixel_rate with the DC flasher rate added per pixel."""
        dc_rate_ghz = (
            dc_rate_override
            if dc_rate_override is not None
            else calibration_model.get_parameter_value("flasher_dc_pixel_rate")
        )
        relative_rate = np.asarray(
            calibration_model.get_parameter_value("flasher_dc_relative_photons_at_pixel"),
            dtype=float,
        )
        camera_pixels = int(telescope_model.get_parameter_value("camera_pixels"))
        if len(relative_rate) != camera_pixels:
            raise ValueError(
                f"DC relative photon map has {len(relative_rate)} pixels, but the camera has "
                f"{camera_pixels}."
            )
        if not np.all(np.isfinite(relative_rate)) or np.any(relative_rate < 0):
            raise ValueError("DC relative pixel rates must be finite and non-negative.")
        used = relative_rate > 0
        if not np.any(used) or not np.isclose(np.mean(relative_rate[used]), 1.0):
            raise ValueError(
                "DC relative pixel rates must have a mean of 1 over pixels with photons."
            )

        nsb_old = telescope_model.get_parameter_value("nsb_pixel_rate")
        nsb_new = add_dc_flasher_rate(nsb_old, dc_rate_ghz, relative_rate, nsb_factor)
        telescope_model.overwrite_model_parameter("nsb_pixel_rate", nsb_new)
        self.logger.info(
            f"Telescope {telescope_name}: DC flasher rate {dc_rate_ghz} GHz added to NSB pixel "
            f"rate (divided by sim_telarray NSB factor {nsb_factor:.4f})"
        )

    def seed_record(self):
        """Return the seeds of the completed run (derived stage seeds and sim_telarray seeds)."""
        return run_seed_record(
            self._derived_seeds,
            {model.model_version: model.run_seeds for model in self.array_models},
            self.run_number,
        )

    def _allowed_metadata_changes(self):
        """Model parameters that sim_telarray may read differently from the model (-C options)."""
        allowed = ["stars"]
        if any(self.chain.skipped_factors(name) for name in self.chain.stages):
            # the zero-depth table replaces the atmospheric transmission of the model
            allowed.append("atmospheric_transmission")
        return allowed

    def validate_simulations(self):
        """Validate data, log and metadata of CORSIKA, sim_telarray and reduced event lists."""
        parameters = self.simulation_parameters[0]
        expected_shower_events = parameters.shower_events
        expected_mc_events = parameters.mc_events
        self.logger.info(
            "Validating simulations "
            f"with {expected_mc_events} MC events and {expected_shower_events} shower events."
        )

        if self.chain.runs(SimTelArrayStage):
            simtel_output_validation.validate_sim_telarray(
                data_files=self.get_files(file_type="sim_telarray_output"),
                log_files=self.get_files(file_type="sim_telarray_log"),
                array_models=self.array_models,
                expected_mc_events=expected_mc_events,
                expected_shower_events=expected_shower_events,
                curved_atmo=parameters.use_curved_atmosphere,
                allow_for_changes=self._allowed_metadata_changes(),
            )
        if self.chain.runs(ObdeectCameraStage):
            camera_files = self.get_files(file_type="obdeect_camera_output")
            _validate_camera_output(camera_files, self.array_models, self.context.args)
        if self.chain.runs(CorsikaStage):
            corsika_output_validation.validate_corsika_output(
                data_files=self.get_files(file_type="corsika_output")
                if len(self.chain.stages) == 1 or self.context.args.get("save_corsika_output")
                else None,
                log_files=self.get_files(file_type="corsika_log"),
                expected_shower_events=expected_shower_events,
                curved_atmo=parameters.use_curved_atmosphere,
            )

        if self.context.args.get("reduced_event_lists"):
            validate_sim_events(
                data_files=self.get_files(file_type="sim_telarray_event_data"),
                expected_mc_events=expected_mc_events,
            )

    def update_file_lists(self):
        """Update file lists with the data, log and submission files."""
        if self.file_list is None:
            self.file_list = self._simulation_runner.file_list
        else:
            self.file_list.update(self._simulation_runner.file_list)
