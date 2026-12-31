#!/usr/bin/python3

"""Generate simulation configuration and run simulations."""

import argparse
import fcntl
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

from simtools.application.definition import ApplicationDefinition
from simtools.chain.simulator import Simulator
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import bounded_int
from simtools.constants import CORSIKA_MAX_SEED
from simtools.corsika.build_options import get_corsika_build_report
from simtools.io.ascii_handler import write_data_to_file
from simtools.io.file_type import product_filename
from simtools.job_execution.backends.registry import get_backend
from simtools.job_execution.execution import (
    execute_jobs,
    load_submission,
    options_from_args,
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

logger = logging.getLogger(__name__)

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
            "When omitted with '--backend htcondor', all rows are submitted; "
            "otherwise row 1 is used."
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
        help="Record a resumable HTCondor grid plan and submit only unrecorded jobs.",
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
    if args_dict.get("resume_submission") and (
        args_dict.get("backend") != "htcondor"
        or not args_dict.get("_job_grid_rows")
        or args_dict.get("wait")
    ):
        parser.error("--resume_submission requires an HTCondor grid without --wait.")
    _validate_single_interaction_models(args_dict, parser)
    args_dict["_defer_simulation_dependency_validation"] = bool(
        args_dict.get("backend", "local") != "local" and args_dict.get("_job_grid_rows")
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
    if args_dict.get("resume_submission"):
        _resume_grid(job_specs, options, burst_size, delay)
    else:
        _submit_bursts(job_specs, options, burst_size, delay, wait=args_dict.get("wait", False))


def _resume_grid(job_specs, options, burst_size, delay):
    """Serialize plan reconciliation and submission for each production directory."""
    options.work_dir.mkdir(parents=True, exist_ok=True)
    with (options.work_dir / "submission.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Submission already running in {options.work_dir}.") from exc
        remaining = _remaining_jobs(job_specs, options)
        _submit_bursts(remaining, options, burst_size, delay, wait=False)


def _recorded_jobs(directory):
    """Refuse ambiguous scheduler state, including interrupted manifest writes."""
    recorded = set()
    for path in directory.glob("htcondor-*"):
        manifest = path / product_filename("submission_manifest")
        if not manifest.is_file():
            raise ValueError(f"Check HTCondor before resuming. Missing manifest: {manifest}")
        submission = load_submission(manifest)
        jobs = set(submission.job_ids)
        if (
            submission.backend != "htcondor"
            or submission.work_dir.resolve() != path.resolve()
            or submission.scheduler_id is None
        ):
            raise ValueError(f"Unrecognized HTCondor submission: {manifest}")
        if (
            not jobs
            or len(jobs) != len(submission.job_ids)
            or jobs != submission.process_ids.keys()
            or len(set(submission.process_ids.values())) != len(jobs)
            or recorded.intersection(jobs)
        ):
            raise ValueError(f"Ambiguous HTCondor submission: {manifest}")
        recorded.update(jobs)
    return recorded


def _write_plan(plan, expected):
    """Write the submission plan atomically."""
    temporary = plan.with_suffix(".tmp")
    temporary.write_text(json.dumps(expected), encoding="utf-8")
    temporary.replace(plan)


def _sha256(data):
    """Return the SHA-256 hex digest of a JSON-serializable value."""
    return hashlib.sha256(json.dumps(data, default=str, sort_keys=True).encode()).hexdigest()


def _plan_identity(jobs, backend_config):
    """Return the job commands and the plan that identifies them.

    Commands and backend configuration are digested separately: a changed backend
    configuration (for example a new container image for retries) is allowed, whereas
    changed worker commands would mix results of different grids.
    """
    commands = {job.job_id: job.command for job in jobs}
    plan = {
        "job_ids": list(commands),
        "commands_sha256": _sha256(commands),
        "backend_config_sha256": _sha256(backend_config),
    }
    return commands, plan


def _reconcile_plan(plan, expected, legacy_digest, *, recorded):
    """Compare a stored submission plan with the current grid and rewrite it when allowed."""
    stored = json.loads(plan.read_text(encoding="utf-8"))
    if stored.get("job_ids") != expected["job_ids"]:
        raise ValueError(f"Submission plan changed. Check the grid and backend against {plan}.")
    if "sha256" in stored:  # legacy plan without separate digests
        if stored["sha256"] != legacy_digest:
            raise ValueError(
                f"Submission plan {plan} cannot verify that the worker commands are unchanged. "
                "Restore the original grid and backend configuration, or use a new output "
                "directory."
            )
        _write_plan(plan, expected)
        return
    if stored.get("commands_sha256") != expected["commands_sha256"]:
        raise ValueError(
            f"Submission plan changed: worker commands differ from {plan}"
            f"{' (jobs already recorded)' if recorded else ''}. Restore the original grid "
            "or use a new output directory."
        )
    if stored != expected:  # only the backend configuration changed, e.g. a new image
        logger.info("Backend configuration differs from %s; updating the plan.", plan)
        _write_plan(plan, expected)


def _remaining_jobs(jobs, options):
    """Persist the complete job identity before the first scheduler request."""
    directory = options.work_dir
    recorded = _recorded_jobs(directory)
    plan = directory / "submission-plan.json"
    commands, expected = _plan_identity(jobs, options.backend_config)
    if plan.exists():
        legacy_digest = _sha256([commands, options.backend_config])
        _reconcile_plan(plan, expected, legacy_digest, recorded=bool(recorded))
    elif recorded:
        raise ValueError(f"Existing submissions have no matching plan: {plan}")
    else:
        _write_plan(plan, expected)
    if recorded - commands.keys():
        raise ValueError(f"Unexpected jobs outside submission plan: {plan}")
    remaining = [job for job in jobs if job.job_id not in recorded]
    if any(path.exists() for job in remaining for path in job.output_paths):
        raise ValueError(f"Unrecorded job outputs in {directory}. Check HTCondor before resuming.")
    return remaining


def _submit_bursts(job_specs, options, burst_size, delay, *, wait):
    """Submit jobs in paced bursts and optionally wait for scheduler completion."""
    bursts = [
        job_specs[index : index + burst_size] for index in range(0, len(job_specs), burst_size)
    ]
    scheduler = getattr(get_backend(options.backend), "supports_submit_only", False)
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
