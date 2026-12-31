#!/usr/bin/python3

"""Validate the atmospheric and telescope transmission of one telescope.

Writes the atmospheric transmission to the telescope platform against wavelength, emission
altitude and zenith angle (flat and CURVED atmosphere) and the telescope transmission against
off-axis angle. With ``--transmission_backend sim_telarray`` the values follow the sim_telarray
expressions, evaluated by simtools (no sim_telarray run). With ``obdeect`` the photons pass the
atmosphere stage and the ray tracing of obdeect.
"""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.science_tests.transmission import BACKENDS, SIM_TELARRAY, validate_transmission

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        cli.ArgumentDefinition(
            "transmission_backend",
            help="Software computing the transmission.",
            type=str,
            choices=BACKENDS,
            default=SIM_TELARRAY,
        ),
        cli.MODEL_VERSION,
        cli.PARAMETER_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE(required=True),
        cli.TELESCOPE(required=True),
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("model", "corsika"),
)


def main():
    """See CLI description."""
    validate_transmission(APPLICATION.start())


if __name__ == "__main__":
    main()
