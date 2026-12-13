#!/usr/bin/python3
"""Analyze per-pixel DC flasher rates and pedestal waveforms."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.science_tests.flasher_dc import analyze

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(
            "simtel_files", nargs="+", required=True, help="Matched pedestal files."
        ),
        cli.ArgumentDefinition(
            "rates",
            type=float,
            nargs="+",
            required=True,
            help="Nominal DC rates in GHz, in file order; first rate must be zero.",
        ),
        cli.ArgumentDefinition(
            "photon_map",
            required=True,
            help="Relative photon table of the DC device (ECSV: pixel_id, relative_photons).",
        ),
        cli.TELESCOPE,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("output",),
)


def main():
    """Analyze the selected files."""
    context = APPLICATION.start()
    args = context.args
    analyze(
        args["simtel_files"],
        args["rates"],
        args["telescope"],
        args["photon_map"],
        context.paths.get_output_directory(),
    )


if __name__ == "__main__":
    main()
