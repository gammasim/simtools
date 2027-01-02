#!/usr/bin/python3

"""Generate simulation configuration and run simulations."""

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from simtools.application.definition import ApplicationDefinition
from simtools.chain.simulator import Simulator
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import bounded_int
from simtools.constants import CORSIKA_MAX_SEED
from simtools.corsika.build_options import get_corsika_build_report
from simtools.io.ascii_handler import write_data_to_file
from simtools.job_execution.backends.registry import backends_with, get_backend
from simtools.job_execution.execution import (
    execute_jobs,
    options_from_args,
    resumable_jobs,
    submit_jobs,
    wait_for_submission,
)
from simtools.production_configuration.compatibility import prepare_jobs
from simtools.production_configuration.jobs_io import (
    build_simulate_prod_job_specs,
    resolve_job_grid_arguments,
)
from simtools.production_configuration.production_file_selection import (
    ProductionManifest,
    check_manifest,
    validate_required_production_outputs,
)
from simtools.production_configuration.production_metadata import build_production_job_manifest

_JOB_METADATA_FILE = "simulate_prod_job_metadata.yml"
_DEFAULT_SUBMISSION_BURST_SIZE = 250
_DEFAULT_SUBMISSION_BURST_DELAY = 5.0

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "write_hdata",
        help="Write sim_telarray hdata histogram files.",
        action="store_true",
        default=False,
    ),
    cli.SIMULATION_FILE_FORMAT,
    cli.REDUCED_EVENT_TMPDIR,
    cli.ArgumentDefinition(
        "list_available_corsika_models",
        help="List interaction-model variants available in the CORSIKA installation and exit.",
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "corsika_file",
        help=(
            "Path to the CORSIKA input file (only relevant for simulation software 'sim_telarray')."
        ),
        type=str,
    ),
    cli.ArgumentDefinition(
        "grid_output_path",
        help="Directory for output files for registering on the grid.",
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        "production_id",
        help="Production identifier written to sim_telarray metadata and the job manifest.",
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        "save_file_lists",
        help="Save lists of output and log files.",
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "save_corsika_output",
        help=(
            "Save CORSIKA output when piping CORSIKA directly to sim_telarray "
            "(only relevant for the simulation chain 'corsika sim_telarray')."
        ),
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "reduced_event_lists",
        help=(
            "Save reduced event lists with event data on simulated and triggered events. "
            "Saved with the same name as the sim_telarray output file (different extension). "
        ),
        action=argparse.BooleanOptionalAction,
        default=True,
    ),
    cli.ArgumentDefinition(
        "corsika_seeds",
        help="Use fixed random seeds for CORSIKA for testing purposes.",
        nargs=4,
        type=bounded_int(1, CORSIKA_MAX_SEED),
        metavar=("S1", "S2", "S3", "S4"),
    ),
    cli.ArgumentDefinition(
        "sequential",
        help=(
            "Enables single-core mode (as far as possible); "
            "otherwise, CORSIKA and sim_telarray run in parallel."
        ),
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "job_grid_file",
        help=(
            "Path to an ECSV job grid file produced by simtools-production-generate-grid. "
            "When provided, the selected row defines production parameters and must not be "
            "combined with manual production arguments such as '--zenith_angle'."
        ),
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        "job_grid_row",
        help=(
            "1-based index of the row to read from the file given by '--job_grid_file'. "
            "When omitted with a backend that does not run jobs on the submitting host, "
            "all rows are submitted; otherwise row 1 is used."
        ),
        type=int,
        default=1,
    ),
    cli.ArgumentDefinition(
        "wait",
        action="store_true",
        default=False,
        help="Wait for submitted backend jobs to finish before exiting.",
    ),
    cli.ArgumentDefinition(
        "resume_submission",
        action="store_true",
        default=False,
        help=(
            "Record a resumable grid plan and submit only unrecorded jobs "
            "(requires a backend supporting resumption)."
        ),
    ),
    cli.ArgumentDefinition(
        "submission_burst_size",
        help="Maximum number of job-grid jobs submitted per burst.",
        type=bounded_int(1, 1000000),
        default=_DEFAULT_SUBMISSION_BURST_SIZE,
    ),
    cli.ArgumentDefinition(
        "submission_burst_delay_seconds",
        help="Delay between job-grid submission bursts in seconds (default 5).",
        type=float,
        default=_DEFAULT_SUBMISSION_BURST_DELAY,
    ),
)


def _list_available_corsika_models(args_dict, parser):
    """Print installed CORSIKA build variants and exit."""
    try:
        report = get_corsika_build_report(args_dict.get("corsika_path"))
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(report + "\n")
    parser.exit()


def _validate_single_interaction_models(args_dict, parser):
    """Reject interaction-model lists for a single simulation run."""
    for argument in ("corsika_he_interaction", "corsika_le_interaction"):
        if isinstance(args_dict.get(argument), list):
            parser.error(f"'--{argument}' accepts exactly one value for simulate_prod.")


def _post_parse(args_dict, config_sources, parser):
    """Apply simulate-prod validations after configuration sources are merged."""
    if args_dict["list_available_corsika_models"]:
        _list_available_corsika_models(args_dict, parser)
    resolve_job_grid_arguments(args_dict, config_sources, parser)
    backend = get_backend(args_dict.get("backend", "local"))
    if args_dict.get("resume_submission") and (
        not backend.supports_resume or not args_dict.get("_job_grid_rows") or args_dict.get("wait")
    ):
        names = ", ".join(backends_with("supports_resume"))
        parser.error(
            f"--resume_submission requires a job grid without --wait and a backend from: {names}."
        )
    _validate_single_interaction_models(args_dict, parser)
    args_dict["_defer_simulation_dependency_validation"] = bool(
        not backend.runs_on_submit_host and args_dict.get("_job_grid_rows")
    )


def _execute_job_grid(args_dict):
    """Execute all selected production-grid rows through the configured backend."""
    job_specs = build_simulate_prod_job_specs(
        args_dict,
        args_dict["_job_grid_rows"],
        APPLICATION.build_parser(),
        args_dict.get("_job_grid_metadata"),
    )
    options = options_from_args(
        args_dict,
        work_dir=Path(args_dict["output_path"]),
    )
    job_specs = prepare_jobs(job_specs, args_dict, options)
    burst_size = args_dict.get("submission_burst_size", _DEFAULT_SUBMISSION_BURST_SIZE)
    delay = args_dict.get("submission_burst_delay_seconds", _DEFAULT_SUBMISSION_BURST_DELAY)
    if burst_size < 1 or delay < 0:
        raise ValueError("Submission burst size must be positive and delay must be non-negative.")
    submission = (
        resumable_jobs(job_specs, options)
        if args_dict.get("resume_submission")
        else nullcontext(job_specs)
    )
    with submission as jobs:
        _submit_bursts(jobs, options, burst_size, delay, wait=args_dict.get("wait", False))


def _submit_bursts(job_specs, options, burst_size, delay, *, wait):
    """Submit jobs in paced bursts and optionally wait for scheduler completion."""
    bursts = [
        job_specs[index : index + burst_size] for index in range(0, len(job_specs), burst_size)
    ]
    scheduler = get_backend(options.backend).supports_submit_only
    submissions = []
    for index, burst in enumerate(bursts):
        if wait and not scheduler:
            execute_jobs(burst, options)
        else:
            submissions.append(submit_jobs(burst, options))
        if index + 1 < len(bursts) and delay:
            time.sleep(delay)
    if wait and scheduler:
        for submission in submissions:
            wait_for_submission(submission, options=options)


def _write_job_metadata(args_dict, simulator, output_directory):
    """Write and validate metadata for a completed simulation job."""
    output_directory = Path(output_directory)
    manifest_path = output_directory / _JOB_METADATA_FILE
    manifest = build_production_job_manifest(args_dict, simulator, output_directory)
    manifest["seeds"] = simulator.seed_record()
    validate_required_production_outputs(
        manifest["files"],
        manifest["configuration"]["simulation_software"],
        output_directory,
    )
    check_manifest(ProductionManifest(path=manifest_path, data=manifest))
    write_data_to_file(manifest, manifest_path)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        *cli.BACKEND_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        cli.ARRAY_LAYOUT_NAME(required=False),
        cli.SIMULATION_SOFTWARE,
        *cli.corsika_configuration_arguments(primary_required=False),
        *cli.SHOWER_ARGUMENTS,
        *cli.CORSIKA_INTERACTION_ARGUMENTS,
        *cli.SIM_TELARRAY_ARGUMENTS,
        cli.BASE_SEED,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.SIM_TELARRAY_PATH_ARGUMENTS,
        *cli.CORSIKA_PATH_ARGUMENTS,
    ),
    post_parse=_post_parse,
    defer_required_validation=True,
    needs=("model", "sim_telarray", "corsika"),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    # Check if we have a job grid file with parameter scan
    if app_context.args.get("job_grid_file") and app_context.args.get("_job_grid_rows") is not None:
        _execute_job_grid(app_context.args)
        return
    simulator = Simulator(label=app_context.args.get("label"), context=app_context)

    simulator.simulate()
    if app_context.args["reduced_event_lists"]:
        simulator.save_reduced_event_lists()

    simulator.validate_simulations()
    simulator.report()

    if app_context.args["save_file_lists"]:
        simulator.save_file_lists()

    metadata_output_path = Path(app_context.args["output_path"])
    if app_context.args.get("grid_output_path"):
        metadata_output_path = Path(app_context.args["grid_output_path"])
        simulator.pack_for_register(metadata_output_path)

    _write_job_metadata(app_context.args, simulator, metadata_output_path)


if __name__ == "__main__":
    main()
