#!/usr/bin/python3

"""Create trigger-histogram products from reduced event lists."""

import astropy.units as u

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import positive_quantity
from simtools.production_configuration.trigger_histograms import write_trigger_histograms

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "event_data_files",
        help=(
            "Reduced event-data file or glob pattern. Provide one or more patterns to build "
            "histograms for multiple productions."
        ),
        nargs="+",
        action="extend",
        exclusive_group="event_data_input",
        exclusive_group_required=True,
    ),
    cli.ArgumentDefinition(
        "event_data_directory",
        help=(
            "Directory containing reduced event-data files. Files with matching names after "
            "a '.part<digits>' suffix is removed are processed into one output product."
        ),
        type=str,
        exclusive_group="event_data_input",
        exclusive_group_required=True,
    ),
    cli.ArgumentDefinition(
        "production_path",
        help="Directory containing production job metadata manifests to select input files from.",
        type=str,
        exclusive_group="event_data_input",
        exclusive_group_required=True,
    ),
    cli.SELECT,
    cli.PRODUCTION_JOB_GRID_FILE,
    cli.REQUIRE_COMPLETE_RUNS,
    cli.ArgumentDefinition(
        "energy_bins_per_decade",
        help="Number of logarithmic energy bins per decade.",
        type=int,
        default=10,
    ),
    cli.ArgumentDefinition(
        "minimum_triggered_telescopes",
        help=(
            "Minimum number of triggered telescopes within each selected array layout "
            "required to fill trigger histograms."
        ),
        type=int,
        default=2,
    ),
    cli.ArgumentDefinition(
        "angular_distance_bin_width",
        help="Angular-distance bin width. The range is taken from broad-range viewcone limits.",
        type=positive_quantity("deg"),
        default=0.5 * u.deg,
    ),
    cli.ArgumentDefinition(
        "core_distance_bin_width",
        help=(
            "Core-distance bin width. The range remains flexible and is rounded to a common "
            "physical grid."
        ),
        type=positive_quantity("m"),
        default=20.0 * u.m,
    ),
    cli.ArgumentDefinition(
        "skip_invalid_event_data_files",
        help=(
            "Skip malformed or incomplete reduced event-data files inside each input "
            "pattern. By default, stop at the first invalid file."
        ),
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "files_per_job",
        help=(
            "With --event_data_directory, split each group into jobs reading this many files. "
            "Each job writes a partial result; combine them with --merge_partial_histograms."
        ),
        type=int,
    ),
    cli.ArgumentDefinition(
        "merge_partial_histograms",
        help=(
            "Merge the partial results into the trigger-histogram products. Use the same "
            "arguments, including --files_per_job, as for writing the partial results."
        ),
        action="store_true",
        default=False,
    ),
    cli.MAX_WORKERS(default=1),
)


def _reject_job_grid_options_without_production_path(args_dict, parser):
    """Reject job-grid options in modes that do not select files from a production."""
    if not args_dict.get("production_path"):
        for key in ("job_grid_file", "require_complete_runs"):
            if args_dict.get(key):
                parser.error(f"'--{key}' requires '--production_path'.")


def _post_parse(args_dict, config_sources, parser):
    """Validate output options selected for the event-data input mode."""
    if args_dict.get("minimum_triggered_telescopes", 2) < 1:
        parser.error("'--minimum_triggered_telescopes' must be at least 1.")

    files_per_job = args_dict.get("files_per_job")
    if files_per_job is not None:
        if files_per_job < 1:
            parser.error("'--files_per_job' must be at least 1.")
        if not args_dict.get("event_data_directory"):
            parser.error("'--files_per_job' requires '--event_data_directory'.")
    elif args_dict.get("merge_partial_histograms"):
        parser.error("'--merge_partial_histograms' requires '--files_per_job'.")

    _reject_job_grid_options_without_production_path(args_dict, parser)

    if args_dict.get("event_data_directory") or args_dict.get("production_path"):
        if config_sources.get("output_path") not in {"environment", "yaml", "cli"}:
            parser.error("'--output_path' is required with directory or production metadata input.")

        if args_dict.get("output_file") and not args_dict.get("output_file_from_default"):
            parser.error(
                "'--output_file' cannot be used with directory or production metadata input."
            )

    if not args_dict.get("production_path") and not (
        args_dict.get("array_layout_name") or args_dict.get("array_element_list")
    ):
        parser.error("Use one of --array_layout_name or --array_element_list.")


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        *cli.BACKEND_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        *cli.layout_selection_arguments(required=False),
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.OUTPUT_ARGUMENTS,
    ),
    post_parse=_post_parse,
    needs=("model", "corsika", "output"),
)


def main():
    """Run the trigger-histogram writer CLI application."""
    app_context = APPLICATION.start()
    write_trigger_histograms(app_context.args, context=app_context)


if __name__ == "__main__":
    main()
