#!/usr/bin/python3

"""Generate a reduced dataset of event data from output of telescope simulations."""

from pathlib import Path

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.io import fits_stream_writer
from simtools.sim_events.metadata import build_simulation_metadata, build_standard_metadata
from simtools.sim_events.writer import EventDataWriter

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "simtel_file",
        type=str,
        required=True,
        help="Input file path (wildcards allowed; e.g., '/path/to/gamma_*dark*.simtel.zst')",
    ),
    cli.ArgumentDefinition(
        "max_files",
        type=int,
        default=None,
        help="Maximum number of input files to process (default: all).",
    ),
    cli.ArgumentDefinition(
        "print_dataset_information",
        type=int,
        help="Print data set information for the given number of events.",
        default=0,
    ),
    cli.REDUCED_EVENT_TMPDIR,
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        *_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.OUTPUT_ARGUMENTS,
    ),
    needs=("corsika", "output"),
)


def _collect_table_samples(tables, tables_to_print, print_limit):
    """Retain the first rows needed for optional dataset information output."""
    if print_limit <= 0:
        return
    for table in tables:
        table_name = table.meta["EXTNAME"]
        if table_name not in tables_to_print and len(table) > 0:
            tables_to_print[table_name] = table[:print_limit]


def main():
    """See CLI description."""
    app_context = APPLICATION.start()
    app_context.logger.info(f"Loading input files from: {app_context.args['simtel_file']}")

    input_pattern = Path(app_context.args["simtel_file"])
    files = list(input_pattern.parent.glob(input_pattern.name))
    if not files:
        raise FileNotFoundError(f"No matching input files found for '{input_pattern}'.")

    output_filepath = app_context.paths.get_output_file(app_context.args["output_file"])
    if not output_filepath.name.lower().endswith(".reduced_event_data.fits.zst"):
        raise ValueError(
            f"Unsupported reduced event data format for '{output_filepath}'. "
            "Expected suffix '.reduced_event_data.fits.zst'."
        )
    generator = EventDataWriter(files, app_context.args["max_files"])

    tables_to_print = {}
    print_limit = app_context.args["print_dataset_information"]

    def iter_table_chunks():
        """Yield streaming output chunks and retain only bounded print samples."""
        for tables in generator.iter_table_chunks():
            _collect_table_samples(tables, tables_to_print, print_limit)
            yield tables

    fits_stream_writer.write_table_chunks(
        iter_table_chunks(),
        output_filepath,
        overwrite_existing=True,
        tmpdir=app_context.args.get("tmpdir"),
        metadata_documents=lambda: {
            "METADATA": build_standard_metadata(
                app_context.args, output_filepath, context=app_context
            ),
            "SIMULATION_METADATA": build_simulation_metadata(
                generator.get_simulation_input_metadata()
            ),
        },
    )

    if print_limit > 0:
        for table in tables_to_print.values():
            table.pprint(max_lines=app_context.args["print_dataset_information"], max_width=-1)


if __name__ == "__main__":
    main()
