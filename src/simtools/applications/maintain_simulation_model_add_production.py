#!/usr/bin/python3
"""Build a simulation model production from its info.yml, or check it against info.yml."""

from pathlib import Path

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.model_repository import production_builder

_MODEL_VERSION_KEY = "model_version"
_INITIALIZE_FROM_KEY = "initialize_from"
_INITIALIZE_UPDATE_TYPE_KEY = "initialize_update_type"
_SETTING_REPOSITORY_PATH_KEY = "setting_repository_path"
_SETTING_WORKFLOWS_GIT_TAG_KEY = "setting_workflows_git_tag"
_CHECK_KEY = "check"

_ARGUMENTS = (
    cli.ArgumentDefinition(
        _SETTING_REPOSITORY_PATH_KEY,
        type=Path,
        default=None,
        help=(
            "Local checkout of the parameter-setting repository (its output/ directory). "
            "Default: the Git repository and tag of info.yml."
        ),
    ),
    cli.ArgumentDefinition(
        _SETTING_WORKFLOWS_GIT_TAG_KEY,
        help=(
            "Branch or tag of the parameter-setting Git repository. "
            "Overrides setting_workflows_git_tag from info.yml."
        ),
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        _INITIALIZE_FROM_KEY,
        help=(
            "Create the info.yml of --model_version based on this existing model version, "
            "then exit."
        ),
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        _INITIALIZE_UPDATE_TYPE_KEY,
        help="Update type written to the info.yml created by --initialize_from.",
        choices=production_builder.UPDATE_TYPES,
        default=production_builder.PATCH_UPDATE,
    ),
    cli.ArgumentDefinition(
        _CHECK_KEY,
        action="store_true",
        help=(
            "Check the stored production tables and model records against info.yml without "
            "writing anything. Fails on any difference."
        ),
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        *_ARGUMENTS,
        cli.SIMULATION_MODELS_PATH(required=True),
        cli.MODEL_VERSION,
        cli.IGNORE_EXISTING_PARAMETER_VERSION,
    ),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()
    args = app_context.args
    model_version = _single_model_version(args[_MODEL_VERSION_KEY])
    simulation_models_path = Path(args["simulation_models_path"])

    if args[_INITIALIZE_FROM_KEY] is not None:
        production_builder.initialize_production(
            simulation_models_path,
            model_version,
            args[_INITIALIZE_FROM_KEY],
            args[_INITIALIZE_UPDATE_TYPE_KEY],
        )
        return
    if args[_CHECK_KEY]:
        production_builder.check_production(simulation_models_path, model_version)
        return
    production_builder.build_production(
        simulation_models_path,
        model_version,
        setting_repository_path=args[_SETTING_REPOSITORY_PATH_KEY],
        setting_workflows_git_tag=args[_SETTING_WORKFLOWS_GIT_TAG_KEY],
        ignore_existing=args["ignore_existing_parameter_version"],
    )


def _single_model_version(model_version):
    """Return the single model version of the command line (exactly one is required).

    Raises
    ------
    ValueError
        If no or more than one model version is given.
    """
    if isinstance(model_version, list):
        if len(model_version) != 1:
            raise ValueError("Exactly one --model_version is required.")
        model_version = model_version[0]
    if model_version is None:
        raise ValueError("--model_version is required.")
    return model_version


if __name__ == "__main__":
    main()
