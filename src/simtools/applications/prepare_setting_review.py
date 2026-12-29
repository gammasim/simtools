#!/usr/bin/python3
"""Prepare the review summary and production-info snippet of executed setting workflows."""

from pathlib import Path

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.parameter_setting import setting_review

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(
            "setting_activity_id",
            nargs="+",
            required=True,
            help="Activity IDs of the executed setting workflows to summarize.",
        ),
        cli.ArgumentDefinition(
            "repository_path",
            type=Path,
            default=Path(),
            help="Root of the parameter-setting repository.",
        ),
        cli.ArgumentDefinition(
            "review_directory",
            type=Path,
            default=None,
            help="Directory for the combined REVIEW.md and production_changes.yml "
            "(default: <repository_path>/review/<first activity_id>).",
        ),
        cli.ArgumentDefinition(
            "simulation_models_path_for_review",
            type=Path,
            default=None,
            help="Simulation models repository used to look up the previous parameter values "
            "(default: derived from --info_file).",
        ),
        cli.ArgumentDefinition(
            "review_model_version",
            default=None,
            help="Model version of the production being prepared "
            "(default: derived from --info_file).",
        ),
        cli.ArgumentDefinition(
            "info_file",
            type=Path,
            default=None,
            help="Production info.yml to update directly with the production changes "
            "(e.g. simulation-models/productions/8.0.0/info.yml).",
        ),
    ),
)


def main():
    """Write the combined REVIEW.md and the production-info snippet; report where they are."""
    context = APPLICATION.start()
    args = context.args
    results = setting_review.collect_setting_results(
        args["repository_path"], args["setting_activity_id"]
    )
    _add_previous_values(context, results)
    review_directory = args["review_directory"] or (
        Path(args["repository_path"]) / "review" / args["setting_activity_id"][0]
    )
    written = setting_review.write_review(results, review_directory)
    if args["info_file"] is not None:
        actions = setting_review.update_production_info(
            args["info_file"], setting_review.production_changes(results)
        )
        context.logger.info("Updated %s:\n%s", args["info_file"], "\n".join(actions))
    context.logger.info(f"Review summary: {written['summary']}")
    context.logger.info(
        "Merge the following into 'changes:' of the production info.yml "
        f"(also in {written['changes']}):\n{setting_review.production_changes_yaml(results)}"
    )


def _add_previous_values(context, results):
    """Fill the previous values and model versions if the production can be determined."""
    args = context.args
    models_path = args["simulation_models_path_for_review"]
    model_version = args["review_model_version"]
    info_file = args["info_file"]
    if info_file is not None:
        info_file = Path(info_file).resolve()
        models_path = models_path or info_file.parents[3]
        model_version = model_version or info_file.parent.name
    if models_path is None or model_version is None:
        context.logger.info("No production given; previous values are left empty.")
        return
    setting_review.add_previous_values(results, models_path, model_version)


if __name__ == "__main__":
    main()
