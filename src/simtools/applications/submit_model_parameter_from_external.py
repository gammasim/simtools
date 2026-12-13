#!/usr/bin/python3
"""Submit a model parameter value and corresponding metadata through the command line."""

import json
from pathlib import Path

import simtools.data_model.model_data_writer as writer
from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import instrument
from simtools.data_model.json_validation import validate_finite_json_values
from simtools.model import model_parameter
from simtools.model_repository import production_builder

_VALUE_ARGUMENT = "value"
_FIELD_ARGUMENT = "field"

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
    cli.ArgumentDefinition(
        _FIELD_ARGUMENT,
        type=str,
        default=None,
        help=(
            "Dotted field of the record value to replace. The record of the parameter at the "
            "base model version (--model_version) is read, the field is replaced by --value, "
            "and the complete record is written with --parameter_version."
        ),
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.MODEL_VERSION,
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
    parameter = app_context.args["parameter"]
    parameter_version = app_context.args["parameter_version"]
    tables = {}
    if app_context.args.get(_FIELD_ARGUMENT):
        value, tables = _value_with_field(app_context, value)

    directory = app_context.paths.get_output_directory(sub_dir=Path(*parameter.split(".")))
    writer.ModelDataWriter.write_model_record(
        parameter=parameter,
        value=value,
        instrument=app_context.args["instrument"],
        parameter_version=parameter_version,
        output_file=Path(f"{parameter.split('.')[-1]}-{parameter_version}.json"),
        output_path=directory,
        metadata_input_dict=app_context.args,
        context=app_context,
        provenance={"activity_id": app_context.args["activity_id"]},
    )
    for name, content in tables.items():
        (directory / name).write_bytes(content)


def _value_with_field(app_context, value):
    """Return the record value with one field replaced, and the table files it references.

    The record is read from the model repository at the base model version (``--model_version``).

    Raises
    ------
    ValueError
        If the base model version is missing or the parameter is not set in it.
    """
    args = app_context.args
    model_version = args.get("model_version")
    if isinstance(model_version, list):
        if len(model_version) != 1:
            raise ValueError("--field requires exactly one --model_version (the base version).")
        model_version = model_version[0]
    if model_version is None:
        raise ValueError("--field requires --model_version (the base model version).")
    bundle = app_context.model_reader.bundle(model_version, args["instrument"])
    parameter = args["parameter"]
    if not bundle.has(parameter):
        raise ValueError(
            f"{parameter} is not set for {args['instrument']} in model version {model_version}."
        )
    record_value = model_parameter.replace_record_field(
        bundle.value(parameter), args[_FIELD_ARGUMENT], value
    )
    production_builder.validate_record_tables(parameter, record_value, bundle.table_bytes)
    tables = {
        Path(reference).name: bundle.table_bytes(reference)
        for _field, reference in production_builder.table_references(record_value)
    }
    return production_builder.with_table_names(record_value), tables


if __name__ == "__main__":
    main()
