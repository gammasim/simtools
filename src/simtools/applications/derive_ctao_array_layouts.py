#!/usr/bin/python3

"""Derive CTAO array layouts definitions using CTAO common identifiers repository."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.constants import DEFAULT_COMPUTING_REPO
from simtools.layout.array_layout_utils import (
    merge_array_layouts,
    read_base_array_layouts,
    retrieve_ctao_array_layouts,
    write_array_layouts,
)

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "array_layouts",
        type=str,
        help=(
            "Array-layout parameter file to start from (default: array.layout of the model, "
            "selected by model_version and parameter_version)."
        ),
    ),
    cli.ArgumentDefinition(
        "repository_url",
        help="URL or path of the CTAO common identifiers repository.",
        type=str,
        default=f"{DEFAULT_COMPUTING_REPO}/common/identifiers/-/raw/",
    ),
    cli.ArgumentDefinition(
        "repository_branch",
        help="Repository branch to use for CTAO common identifiers.",
        type=str,
        default="main",
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.PARAMETER_VERSION,
        cli.UPDATED_PARAMETER_VERSION,
        cli.SITE,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.OUTPUT_ARGUMENTS,
    ),
    needs=("model", "corsika", "output"),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    ctao_array_layouts, associated_data = retrieve_ctao_array_layouts(
        site=app_context.args["site"],
        repository_url=app_context.args["repository_url"],
        branch_name=app_context.args["repository_branch"],
    )

    model_layouts = read_base_array_layouts(
        app_context.model_reader,
        app_context.args["site"],
        app_context.args["model_version"],
        parameter_version=app_context.args.get("parameter_version"),
        file_path=app_context.args.get("array_layouts"),
        context=app_context,
    )
    app_context.logger.info(f"Layouts from model parameter repository: {model_layouts}")

    write_array_layouts(
        array_layouts=merge_array_layouts(model_layouts, ctao_array_layouts),
        args_dict=app_context.args,
        associated_data=associated_data,
        context=app_context,
    )


if __name__ == "__main__":
    main()
