#!/usr/bin/python3

"""Derive the camera-window transmittance from the camera filter and the refractive index."""

import tempfile
from pathlib import Path

from simtools.application.definition import ApplicationDefinition
from simtools.camera.window_transmittance import derive_and_write
from simtools.configuration import arguments as cli
from simtools.model.model_utils import initialize_simulation_models

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        cli.MODEL_VERSION,
        cli.PARAMETER_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        cli.TELESCOPE,
        cli.ArgumentDefinition(
            "refractive_index_file",
            help=(
                "ECSV file with the refractive index (columns wavelength and refractive_index) "
                "to use instead of the telescope.camera.window.traced.refractive_index model "
                "parameter."
            ),
            type=Path,
        ),
        *cli.OUTPUT_PATH_ARGUMENTS,
        cli.OUTPUT_FILE,
        cli.OUTPUT_FILE_FORMAT(choices=("ecsv", "ascii.ecsv")),
        cli.SKIP_OUTPUT_VALIDATION,
    ),
    needs=("model", "output"),
)


def main():
    """Derive and write the camera-window transmittance table."""
    app_context = APPLICATION.start()
    # The exported model files are only read here; keep them out of the output directory.
    with tempfile.TemporaryDirectory() as temporary_directory:
        model_directory = Path(temporary_directory).resolve()  # the exporter refuses symlinks
        telescope, _, _ = initialize_simulation_models(
            label="derive_camera_window_transmittance",
            site=app_context.args["site"],
            telescope_name=app_context.args["telescope"],
            model_version=app_context.args["model_version"],
            model_directory=model_directory,
            context=app_context,
        )
        derive_and_write(telescope, app_context.args, context=app_context)


if __name__ == "__main__":
    main()
