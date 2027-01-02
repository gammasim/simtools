#!/usr/bin/python3

"""Simulate pedestal events."""

from simtools.application.definition import ApplicationDefinition
from simtools.chain.chain_spec import parse_chain
from simtools.chain.simulator import Simulator
from simtools.configuration import arguments as cli

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "write_hdata",
        help="Write sim_telarray hdata histogram files.",
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "run_mode",
        help="Calibration run mode",
        type=str,
        required=True,
        choices=["pedestals", "pedestals_dark", "pedestals_nsb_only"],
    ),
    cli.ArgumentDefinition(
        "number_of_events", help="Number of pedestal events to simulate", type=int, required=True
    ),
    cli.ArgumentDefinition(
        "nsb_scaling_factor",
        help=(
            "Scaling factor for the NSB rate. Default is 1.0, corresponding to the nominal "
            "(dark sky) NSB rate."
        ),
        type=float,
        default=1.0,
    ),
    cli.ArgumentDefinition(
        "stars", help="List of stars (azimuth, zenith, weighting factor).", type=str, default=None
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        *cli.layout_selection_arguments(),
        cli.RUN_NUMBER,
        cli.AZIMUTH_ANGLE,
        cli.ZENITH_ANGLE,
        cli.SIMULATION_SOFTWARE(
            help=(
                "Stages of the simulation chain: corsika sim_telarray (default) or "
                "obdeect_camera (run modes pedestals and pedestals_dark)."
            ),
        ),
        *cli.SIM_TELARRAY_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.SIM_TELARRAY_PATH_ARGUMENTS,
    ),
    needs=("model", "sim_telarray", "corsika"),
)


def _validate_pedestal_chain(software):
    if parse_chain(software).stages not in (("corsika", "sim_telarray"), ("obdeect_camera",)):
        raise ValueError("Pedestal simulations require 'corsika sim_telarray' or 'obdeect_camera'.")


def main():
    """See CLI description."""
    app_context = APPLICATION.start()
    _validate_pedestal_chain(app_context.args["simulation_software"])

    simulator = Simulator(
        label=app_context.args.get("label"),
        model_reader=app_context.model_reader,
        context=app_context,
    )
    simulator.simulate()
    simulator.validate_simulations()


if __name__ == "__main__":
    main()
