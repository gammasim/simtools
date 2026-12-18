#!/usr/bin/python3

"""Get a model parameter record (by dotted parameter path) from the simulation model."""

from pprint import pprint

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.data_model import product_checksum
from simtools.data_model.metadata_collector import MetadataCollector
from simtools.io import ascii_handler

ARGUMENTS = (
    cli.ArgumentDefinition(
        "parameter",
        help="Dotted parameter path, for example telescope.optics.primary.segmented.mirror_panel",
        type=str,
        required=True,
    ),
    cli.ArgumentDefinition(
        "output_file",
        help=(
            "Output file name for the model record (JSON), or for the table with "
            "--export_model_file_as_table. If omitted, the record is printed."
        ),
        type=str,
    ),
    cli.ArgumentDefinition(
        "export_model_file_as_table",
        help=(
            "Write the ECSV table referenced by the 'table' field of the record to "
            "--output_file instead of the record."
        ),
        action="store_true",
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *ARGUMENTS,
        cli.MODEL_VERSION,
        cli.PARAMETER_VERSION,
        cli.SITE,
        cli.TELESCOPE,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("model", "corsika"),
)


def _production_table_name(args):
    """Return the production table (element, or site observatory) of the request."""
    if args.get("telescope"):
        return args["telescope"]
    return f"OBS-{args['site']}"


def _bundle(app_context):
    """Return the resolved bundle of the requested instrument."""
    args = app_context.args
    return app_context.model_reader.bundle(args["model_version"], _production_table_name(args))


def _record(app_context):
    """Return the model record of the requested parameter path."""
    args = app_context.args
    name = _production_table_name(args)
    bundle = _bundle(app_context)
    path = args["parameter"]
    if path not in bundle.parameters:
        raise ValueError(f"Parameter {path!r} is not defined for {name} ({args['model_version']}).")
    record = bundle.parameters[path]
    requested_version = args.get("parameter_version")
    if requested_version is not None and record["parameter_version"] != requested_version:
        raise ValueError(
            f"Parameter {path!r} of {name} has version {record['parameter_version']}, "
            f"not {requested_version}."
        )
    return {
        "parameter": path,
        "instrument": name,
        "parameter_version": record["parameter_version"],
        "schema_version": record["schema_version"],
        "value": record["value"],
    }


def _write_record_sidecar(output_file, app_context):
    metadata = MetadataCollector(
        args_dict={
            **app_context.args,
            "output_file": output_file.name,
            "output_file_format": output_file.suffix.lstrip("."),
        },
        model_parameter_name=app_context.args["parameter"],
        context=app_context,
    )
    metadata.set_product_checksum(product_checksum.sha256_of_file(output_file))
    metadata.write(output_file)


def _export_table(app_context):
    """Write the table referenced by the record as ECSV (unchanged ECSV text) to output_file."""
    _record(app_context)  # checks path and version
    if app_context.args["output_file"] is None:
        raise ValueError("--export_model_file_as_table requires --output_file.")
    text = _bundle(app_context).table_text(app_context.args["parameter"])
    output_file = app_context.paths.get_output_file(app_context.args["output_file"])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(text, encoding="utf-8")
    _write_record_sidecar(output_file, app_context)


def run(app_context):
    """Run the model-parameter retrieval using an initialized application context."""
    if app_context.args.get("export_model_file_as_table"):
        _export_table(app_context)
        return
    record = _record(app_context)
    if app_context.args["output_file"] is not None:
        output_file = app_context.paths.get_output_file(app_context.args["output_file"])
        ascii_handler.write_data_to_file(data=record, output_file=output_file)
        _write_record_sidecar(output_file, app_context)
    else:
        pprint(record)


def main():
    """See CLI description."""
    run(APPLICATION.start())


if __name__ == "__main__":
    main()
