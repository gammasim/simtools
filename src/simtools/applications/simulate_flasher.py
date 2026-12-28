#!/usr/bin/python3

"""Simulate flasher devices used e.g. for camera flat fielding."""

import argparse
import math

from simtools.application.definition import ApplicationDefinition
from simtools.chain.light_source_simulation import simulate_flasher
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import nonnegative_quantity, scientific_int
from simtools.runtime import software_catalog
from simtools.utils import value_conversion

_LIGHT_SOURCE_GROUP = "light source"
_TARGET_GROUP = "target"
_MAX_PHOTOELECTRONS_MIN = 1_000
_MAX_PHOTOELECTRONS_MAX = 500_000_000


def _validate_max_photoelectrons(args_dict, _config_sources, parser):
    """Validate the sim_telarray photoelectron buffer limit."""
    max_photoelectrons = args_dict.get("max_photoelectrons")
    if max_photoelectrons is not None and not (
        _MAX_PHOTOELECTRONS_MIN <= max_photoelectrons < _MAX_PHOTOELECTRONS_MAX
    ):
        parser.error("--max_photoelectrons must be at least 1000 and less than 500000000.")
    if args_dict.get("run_mode") in ("direct_injection", "full_simulation") and not (
        args_dict.get("light_source") or args_dict.get("light_source_type")
    ):
        parser.error("A light source is required for pulsed flasher runs.")
    if (
        args_dict.get("run_mode") == "dc"
        and len(value_conversion.ensure_list(args_dict.get("number_of_events"))) != 1
    ):
        parser.error("DC runs require one number of events.")
    if args_dict.get("run_mode") == "dc":
        for option in (
            "light_source",
            "light_source_type",
            "flasher_photons",
            "max_photoelectrons",
        ):
            if args_dict.get(option) is not None:
                parser.error(
                    f"--{option} is not used for DC runs; "
                    "the telescope model selects the DC device."
                )
    elif args_dict.get("flasher_dc_pixel_rate") is not None:
        parser.error("--flasher_dc_pixel_rate requires --run_mode dc.")


def _validate_simulation_software(args_dict, _config_sources, parser):
    """Allow a simulation chain other than the default only in full-simulation mode."""
    chain = args_dict.get("simulation_software")
    if (
        args_dict.get("run_mode") == "direct_injection"
        and chain
        and tuple(chain) != software_catalog.default_chain(software_catalog.LIGHT_SOURCE)
    ):
        parser.error(
            "--simulation_software is available in run mode full_simulation only; "
            "direct_injection runs its own chain."
        )


def _validate_dc_rate(args_dict, parser):
    """Convert the optional DC rate to a finite nonnegative value in GHz."""
    value = args_dict.get("flasher_dc_pixel_rate")
    if value is None:
        return
    tokens = value_conversion.ensure_list(value)
    if not 1 <= len(tokens) <= 2:
        parser.error("--flasher_dc_pixel_rate expects a value and optional frequency unit.")
    try:
        rate = nonnegative_quantity("GHz")(" ".join(str(token) for token in tokens)).value
    except argparse.ArgumentTypeError as exc:
        parser.error(f"Invalid --flasher_dc_pixel_rate: {exc}")
    if not math.isfinite(rate):
        parser.error("--flasher_dc_pixel_rate must be finite.")
    args_dict["flasher_dc_pixel_rate"] = float(rate)


def _validate(args_dict, config_sources, parser):
    """Validate the arguments of the application."""
    _validate_max_photoelectrons(args_dict, config_sources, parser)
    _validate_dc_rate(args_dict, parser)
    _validate_simulation_software(args_dict, config_sources, parser)


_ARGUMENTS = (
    cli.ArgumentDefinition(
        "write_hdata",
        help="Write sim_telarray hdata histogram files.",
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "run_mode",
        help="Flasher simulation run mode",
        type=str,
        choices=["direct_injection", "full_simulation", "dc"],
        required=True,
    ),
    cli.ArgumentDefinition(
        "light_source",
        exclusive_group=_LIGHT_SOURCE_GROUP,
        exclusive_group_required=False,
        help="Flasher device associated with a specific telescope, i.e. MSFx-FlashCam",
        type=str,
    ),
    cli.ArgumentDefinition(
        "light_source_type",
        exclusive_group=_LIGHT_SOURCE_GROUP,
        exclusive_group_required=False,
        help="Type of the light source (e.g. flat_fielding)",
        type=str,
    ),
    cli.TELESCOPES(exclusive_group=_TARGET_GROUP, exclusive_group_required=True),
    cli.ARRAY_LAYOUT_NAME(exclusive_group=_TARGET_GROUP, exclusive_group_required=True),
    cli.ArgumentDefinition(
        "number_of_events",
        help="Number of flasher events to simulate",
        type=int,
        default=1,
        nargs="+",
    ),
    cli.ArgumentDefinition(
        "flasher_photons",
        help=(
            "Override flasher photon yield (one value for all telescopes). Accepts integers "
            "including scientific notation, e.g. 1e6."
        ),
        type=scientific_int,
        nargs="+",
    ),
    cli.ArgumentDefinition(
        "flasher_dc_pixel_rate",
        help="Nominal DC photoelectron rate (e.g. 3 GHz); unitless values use GHz.",
        type=str,
        nargs="+",
        default=None,
    ),
    cli.ArgumentDefinition(
        "nsb_scaling_factor", type=float, default=None, help="NSB scaling factor."
    ),
    cli.ArgumentDefinition("stars", type=str, default=None, help="Stars contributing to NSB."),
    cli.ArgumentDefinition(
        "max_workers",
        group="execution",
        help="Maximum parallel intensity runs (default: 1).",
        type=int,
        default=1,
    ),
    cli.ArgumentDefinition(
        "max_photoelectrons",
        group="sim_telarray configuration",
        help=(
            "Override sim_telarray's maximum photoelectrons per telescope event (1000-499999999)."
        ),
        type=int,
        default=None,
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
        cli.RUN_NUMBER,
        cli.AZIMUTH_ANGLE,
        cli.ZENITH_ANGLE,
        *cli.SIM_TELARRAY_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.SIM_TELARRAY_PATH_ARGUMENTS,
        cli.SIMULATION_SOFTWARE(
            default=list(software_catalog.default_chain(software_catalog.LIGHT_SOURCE)),
            help=(
                "Stages of the full simulation in order, each as STAGE or STAGE:KEY=VALUE,... "
                "(e.g. obdeect_flasher obdeect_optics sim_telarray:bypass_optics=camera_entrance); "
                "converters between photon formats are inserted."
            ),
        ),
    ),
    post_parse=_validate,
    needs=("model", "sim_telarray", "corsika"),
)


def main():
    """See CLI description."""
    simulate_flasher(APPLICATION.start())


if __name__ == "__main__":
    main()
