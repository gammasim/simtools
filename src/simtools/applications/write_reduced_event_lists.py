#!/usr/bin/python3

"""Write reduced event lists from simulation files."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.runners.simulator import Simulator

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "input_files",
        exclusive_group="input group",
        exclusive_group_required=True,
        nargs="+",
        help="Simulation file(s) to process (e.g., '*.simtel.zst').",
    ),
    cli.ArgumentDefinition(
        "input_file_list",
        exclusive_group="input group",
        exclusive_group_required=True,
        help="Text file containing one simulation file per line.",
    ),
    cli.ArgumentDefinition(
        "input_file_list_pattern",
        exclusive_group="input group",
        exclusive_group_required=True,
        help="Glob pattern matching text files containing sim_telarray output file lists.",
    ),
    cli.ArgumentDefinition(
        "files_per_reduced_event_file",
        type=int,
        default=1,
        help="Number of input files combined into each reduced event file (default: 1).",
    ),
    cli.ArgumentDefinition(
        "skip_corrupt_files",
        action="store_true",
        default=False,
        help="Retry batches without corrupt inputs and record exclusions in .skipped.json.",
    ),
    cli.ArgumentDefinition(
        "read_stall_timeout",
        type=int,
        default=1800,
        help="Seconds without read or CPU progress before a batch attempt is restarted "
        "(default: 1800; 0 disables).",
    ),
    cli.ArgumentDefinition(
        "read_stall_attempts",
        type=int,
        default=3,
        help="Maximum attempts per batch when reads stall (default: 3).",
    ),
    cli.REDUCED_EVENT_TMPDIR,
    cli.MAX_WORKERS,
    cli.ArgumentDefinition(
        "wait",
        action="store_true",
        default=False,
        help="Wait for HTCondor jobs and validate outputs before exiting.",
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        *_ARGUMENTS,
        cli.SIMULATION_FILE_FORMAT,
        *cli.BACKEND_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=(),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    Simulator.write_reduced_event_lists(
        input_files=app_context.args["input_files"],
        file_format=app_context.args["simulation_file_format"],
        input_file_list=app_context.args["input_file_list"],
        files_per_reduced_event_file=app_context.args["files_per_reduced_event_file"],
        max_workers=app_context.args["max_workers"],
        backend=app_context.args.get("backend", "local"),
        backend_config=app_context.args.get("backend_config"),
        wait_for_completion=app_context.args.get("wait", False),
        output_path=app_context.paths.get_output_directory(),
        input_file_list_pattern=app_context.args["input_file_list_pattern"],
        context=app_context,
    )


if __name__ == "__main__":
    main()
