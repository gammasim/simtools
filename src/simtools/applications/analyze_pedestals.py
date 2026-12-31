#!/usr/bin/python3
"""Summarize the pedestal level and noise of one telescope from simulated pedestal events.

Reads the sim_telarray files written by ``simtools-simulate-pedestals`` and writes
``pedestal_summary.ecsv`` with the mean and standard deviation of the ADC samples (ct)
per gain channel and pixel.
"""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.science_tests import pedestals

SIMTEL_FILES = "simtel_files"

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(
            SIMTEL_FILES, nargs="+", required=True, help="sim_telarray files with pedestals"
        ),
        cli.TELESCOPE,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
)


def main():
    """See CLI description."""
    context = APPLICATION.start()
    args = context.args
    pedestals.analyze(args[SIMTEL_FILES], args["telescope"], context.paths.get_output_directory())


if __name__ == "__main__":
    main()
