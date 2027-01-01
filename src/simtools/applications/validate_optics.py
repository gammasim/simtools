#!/usr/bin/python3

"""Validate the optical model through ray tracing simulations of the whole telescope.

Validation type ``optics`` (default) scans field angles and derives the PSF (D80), effective mirror
area and effective focal length; ``--optics_extras`` adds D68, photon arrival times and
incidence angles. Validation type ``cumulative_psf`` compares the simulated cumulative PSF with
measured PSF data (``--data``).
"""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.ray_tracing.optics_validation import validate_cumulative_psf, validate_optics
from simtools.ray_tracing.ray_tracing import DEFAULT_MAX_WORKERS

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "type",
        help=(
            "Validation type: optics (field-angle scan) "
            "or cumulative_psf (measured PSF comparison)."
        ),
        type=str,
        choices=["optics", "cumulative_psf"],
        default="optics",
    ),
    cli.DATA(
        help="Measured cumulative PSF data file (required for type cumulative_psf).",
        required=False,
    ),
    cli.DATA_SEARCH_PATH,
    cli.SOURCE_DISTANCE,
    cli.RAY_TRACING_ZENITH_ANGLE,
    cli.MAX_OFFSET,
    cli.OFFSET_STEP,
    cli.ArgumentDefinition(
        "number_of_photons",
        help="Total photons per offset; omitted values retain backend sampling defaults.",
        type=int,
        default=None,
    ),
    cli.ArgumentDefinition(
        "max_workers",
        help="Maximum concurrent ray-tracing simulations (positive integer).",
        type=int,
        default=DEFAULT_MAX_WORKERS,
    ),
    cli.ArgumentDefinition(
        "offset_file",
        help=(
            "Path to ECSV file with x, y offset columns (in degrees). If provided, "
            "overrides max_offset and offset_step."
        ),
        type=str,
        default=None,
    ),
    cli.ArgumentDefinition(
        "offset_directions",
        help=(
            "Cardinal directions for offset generation (comma-separated): N,S,E,W. "
            "Only used with max_offset. Default: all four directions."
        ),
        type=str,
        default="N,S,E,W",
    ),
    cli.ArgumentDefinition(
        "plot_images",
        help="Produce a multiple pages pdf file with the image plots.",
        action="store_true",
    ),
    cli.ArgumentDefinition(
        "plot_images_in_degrees",
        help=(
            "When plotting PSF images, convert X/Y positions from cm to degrees "
            "using the effective focal length. Requires --plot_images."
        ),
        action="store_true",
    ),
    cli.ArgumentDefinition(
        "optics_extras",
        help=(
            "Also write D68, photon arrival-time spread and delay, and incidence angles per "
            "offset (type optics). Dual-mirror telescopes need one additional ray-tracing run "
            "per offset for the mirror incidence angles."
        ),
        action="store_true",
    ),
    cli.ArgumentDefinition(
        "save_photons",
        help="Retain compressed photon list files after analysis.",
        action="store_true",
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_ARGUMENTS,
        cli.MODEL_VERSION,
        cli.PARAMETER_VERSION,
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE,
        cli.TELESCOPE,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.SIM_TELARRAY_PATH_ARGUMENTS,
        *cli.RAY_TRACING_ARGUMENTS,
    ),
    needs=("model", "corsika"),
)


def _run_validation(app_context):
    """Run the validation selected with the ``type`` argument."""
    if app_context.args["type"] == "cumulative_psf":
        validate_cumulative_psf(app_context)
    else:
        validate_optics(app_context)


def main():
    """See CLI description."""
    _run_validation(APPLICATION.start())


if __name__ == "__main__":
    main()
