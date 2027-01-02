#!/usr/bin/python3

"""Simulate illuminator (distant calibration light source)."""

from simtools.application.definition import ApplicationDefinition
from simtools.chain.light_source_simulation import simulate_illuminators
from simtools.configuration import arguments as cli
from simtools.configuration.argument_helpers import positive_quantity, scientific_int
from simtools.runtime import software_catalog
from simtools.science_tests import illuminator

_LIGHT_SOURCE_GEOMETRY_GROUP = (
    "Configurable light source position and pointing (override simulation model values)"
)

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "write_hdata",
        help="Write sim_telarray hdata histogram files.",
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "image_summary",
        help=(
            "Write photoelectrons, centroid, length and width of the camera images and the "
            "photoelectrons per pixel to the output path (single-pair mode, one wavelength)."
        ),
        action="store_true",
        default=False,
    ),
    cli.ArgumentDefinition(
        "light_source",
        help="Illuminator name, e.g. ILLN-01. Required for single-pair mode.",
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        "simulate_all",
        help="Simulate all valid illuminator-telescope pairs from the visibility table.",
        action="store_true",
        default=False,
    ),
    cli.MAX_WORKERS,
    cli.ArgumentDefinition(
        "light_source_position",
        group=_LIGHT_SOURCE_GEOMETRY_GROUP,
        help="Light source position (x,y,z) relative to the array center (ground coordinates) in m",
        metavar=("X", "Y", "Z"),
        type=float,
        nargs=3,
    ),
    cli.ArgumentDefinition(
        "light_source_pointing",
        group=_LIGHT_SOURCE_GEOMETRY_GROUP,
        help=(
            "Light source pointing direction "
            "(example pointing downwards: --light_source_pointing 0 0 -1)"
        ),
        metavar=("X", "Y", "Z"),
        type=float,
        nargs=3,
    ),
    cli.ArgumentDefinition(
        "number_of_events", help="Number of events to simulate", type=int, default=1
    ),
    cli.ArgumentDefinition(
        "flasher_photons",
        help=(
            "Override flasher photon yield. Accepts integers including scientific notation, "
            "e.g. 1e8."
        ),
        type=scientific_int,
    ),
    cli.ArgumentDefinition(
        "wavelength",
        help=(
            "Wavelength(s) in nanometers (unitless values are interpreted as nm). Values "
            "must be supported by the illuminator model (typically 266, 355, 473, or 532 "
            "nm). Specify multiple values space-separated on the command line or as a list "
            "in configuration. If omitted, simulate all model wavelengths."
        ),
        type=positive_quantity("nm"),
        nargs="+",
    ),
)


def _validate_pair_selection(args_dict, _config_sources, parser):
    """Require one illuminator and one telescope unless all pairs are simulated."""
    if args_dict.get("image_summary") and args_dict.get("simulate_all"):
        parser.error("--image_summary requires single-pair mode.")
    elif args_dict.get("image_summary") and len(args_dict.get("wavelength") or []) != 1:
        parser.error("--image_summary requires exactly one --wavelength.")
    if args_dict.get("simulate_all"):
        return
    if not args_dict.get("light_source") or not args_dict.get("telescope"):
        parser.error(
            "--light_source and --telescope are required for single-pair mode. "
            "Use --simulate_all for multi-pair mode."
        )


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        *cli.BACKEND_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        cli.TELESCOPE,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.SIM_TELARRAY_PATH_ARGUMENTS,
        cli.INSTRUMENT_SEED,
        cli.SIMULATION_SEED,
        cli.SIMULATION_SOFTWARE(
            default=list(software_catalog.default_chain(software_catalog.LIGHT_SOURCE)),
            help=(
                "Stages of the simulation in order, each as STAGE or STAGE:KEY=VALUE,... "
                "(e.g. obdeect_illuminator obdeect_atmosphere obdeect_optics "
                "sim_telarray:bypass_optics=camera_only); converters between photon formats are "
                "inserted."
            ),
        ),
    ),
    post_parse=_validate_pair_selection,
    needs=("model", "sim_telarray", "corsika"),
)


def main():
    """See CLI description."""
    context = APPLICATION.start()
    simulate_illuminators(context)
    if context.args.get("image_summary"):
        illuminator.write_image_summary(context)


if __name__ == "__main__":
    main()
