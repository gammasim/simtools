#!/usr/bin/python3

"""Record the flat-fielding flasher properties of a telescope from its simulation model."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import scientific_int
from simtools.science_tests.calibration_devices import validate_calibration_device

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "number_of_photons",
        help="Flasher photons traced to find the fraction blocked by the telescope.",
        type=scientific_int,
        default=1_000_000,
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE(required=True),
        cli.TELESCOPE(required=True),
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("model",),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    validate_calibration_device(
        app_context.args,
        app_context.paths.get_output_directory(),
        label=app_context.args.get("label"),
        context=app_context,
    )


if __name__ == "__main__":
    main()
