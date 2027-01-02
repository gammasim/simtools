#!/usr/bin/python3

"""Generates a set of histograms with Cherenkov photon distributions from CORSIKA output."""

from astropy import units as u

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.corsika.corsika_histograms import CorsikaHistograms
from simtools.visualization import plot_corsika_histograms

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "input_files",
        help="Name(s) of the CORSIKA IACT file(s) to process",
        type=str,
        nargs="+",
        required=True,
    ),
    cli.ArgumentDefinition(
        "file_labels",
        help="Labels for the input files (in the same order as input_files)",
        type=str,
        nargs="+",
    ),
    cli.ArgumentDefinition(
        "normalization",
        help=(
            "Normalization of the photon densities: 'per-telescope' (mean density at the "
            "telescopes) or 'per-bin' (photons of all telescopes per bin area and event)."
        ),
        type=str,
        choices=["per-telescope", "per-bin"],
        default="per-telescope",
    ),
    cli.ArgumentDefinition(
        "axis_distance",
        help=(
            "Distance from x/y axes to consider when calculating lateral density profiles "
            "(in meters)."
        ),
        type=float,
        default=1000.0,
    ),
    cli.ArgumentDefinition(
        "output_file",
        aliases=("pdf_file_name",),
        help="Output PDF file with the histograms.",
        type=str,
        required=True,
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        *_ARGUMENTS,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("corsika",),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    all_histograms = []
    for input_file in app_context.args["input_files"]:
        corsika_histograms = CorsikaHistograms(
            input_file,
            normalization_method=app_context.args["normalization"],
            axis_distance=app_context.args["axis_distance"] * u.m,
        )
        corsika_histograms.fill()
        all_histograms.append(corsika_histograms)

    plot_corsika_histograms.export_all_photon_figures_pdf(
        all_histograms,
        app_context.paths.get_output_file(app_context.args["output_file"]),
        app_context.args.get("file_labels"),
    )


if __name__ == "__main__":
    main()
