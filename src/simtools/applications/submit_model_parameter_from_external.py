#!/usr/bin/python3
"""Submit a model parameter value and corresponding metadata through the command line."""

import json
from pathlib import Path

import simtools.data_model.model_data_writer as writer
from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import instrument
from simtools.data_model.json_validation import validate_finite_json_values

_VALUE_ARGUMENT = "value"

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "parameter", type=str, required=True, help="Parameter for simulation model"
    ),
    cli.ArgumentDefinition("instrument", type=instrument, required=True, help="Instrument name"),
    cli.SITES(required=True),
    cli.ArgumentDefinition("parameter_version", type=str, required=True, help="Parameter version"),
    cli.ArgumentDefinition(
        _VALUE_ARGUMENT,
        type=str,
        nargs="+",
        required=True,
        help=(
            "Record value as JSON, in the shape given by the parameter descriptor. "
            'Examples: --value=\'{"value": 5.0, "unit": "km"}\', --value=5'
        ),
    ),
    cli.ArgumentDefinition(
        "input_meta",
        help="meta data file(s) associated to input data (wildcards or list of files allowed)",
        type=str,
        nargs="+",
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.OUTPUT_ARGUMENTS,
    ),
    needs=("model", "corsika", "output"),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()
    value = json.loads(" ".join(app_context.args[_VALUE_ARGUMENT]))
    validate_finite_json_values(value)

    if app_context.args.get("output_path"):
        output_path = app_context.paths.get_output_directory(
            sub_dir=app_context.args.get("parameter")
        )
    else:
        output_path = None

    writer.ModelDataWriter.write_model_record(
        parameter=app_context.args["parameter"],
        value=value,
        instrument=app_context.args["instrument"],
        parameter_version=app_context.args["parameter_version"],
        output_file=Path(
            app_context.args["parameter"] + "-" + app_context.args["parameter_version"] + ".json"
        ),
        output_path=output_path,
        metadata_input_dict=app_context.args,
        context=app_context,
    )


if __name__ == "__main__":
    main()
