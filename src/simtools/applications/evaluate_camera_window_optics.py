#!/usr/bin/python3

"""Compare star images with transmission-only and refracting camera windows."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.ray_tracing.window_study import run_window_study

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        cli.MODEL_VERSION,
        cli.PARAMETER_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        cli.TELESCOPE,
        cli.RAY_TRACING_ZENITH_ANGLE,
        cli.NUMBER_OF_PHOTONS,
        cli.OFFSET_STEP,
        cli.ArgumentDefinition(
            "wavelength_nm", help="Monochromatic star wavelength in nm.", type=float, default=400.0
        ),
        cli.ArgumentDefinition(
            "camera_azimuth_deg",
            help="Radial scan direction in the camera plane, in degrees from +x.",
            type=float,
            default=0.0,
        ),
        cli.ArgumentDefinition("instrument_seed", help="Instrument seed.", type=int, default=1),
        cli.ArgumentDefinition("simulation_seed", help="Photon seed.", type=int, default=1),
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("model",),
)


def main():
    """Run the camera-window comparison."""
    run_window_study(APPLICATION.start())


if __name__ == "__main__":
    main()
