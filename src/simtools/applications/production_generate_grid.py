#!/usr/bin/python3

"""Generate a simulation production grid for a wide range of simulation parameters."""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.configuration import defaults
from simtools.configuration.argument_helpers import scientific_int
from simtools.data_model.metadata_collector import MetadataCollector
from simtools.production_configuration.grid import (
    SHOWERS_PER_GRID_POINT_ROUNDING_WARNINGS_MAX_DEFAULT,
    generate_job_grid,
)

_GRID_ARGUMENTS = (
    cli.ArgumentDefinition(
        "axis",
        action="append",
        nargs="+",
        help=(
            "Grid axis as NAME MIN UNIT MAX UNIT POINTS [SCALING]. Repeat for each axis. "
            "Use azimuth/zenith or ha/dec, plus offset and optionally position_angle. "
            "SCALING is linear, log, or 1/cos."
        ),
        metavar="AXIS",
    ),
    cli.ArgumentDefinition(
        "direction_grid_density",
        nargs="+",
        default=None,
        help="Direction-point density in deg^-2. Overrides POINTS for both direction axes.",
        metavar="DENSITY",
    ),
    cli.ArgumentDefinition(
        "local_zenith_range",
        nargs="+",
        default=None,
        help="Accepted local zenith range for an HA/Dec density grid, e.g. 0 deg 70 deg.",
        metavar="RANGE",
    ),
    cli.ArgumentDefinition(
        "local_azimuth_range",
        nargs="+",
        default=None,
        help=(
            "Accepted local azimuth range for an HA/Dec density grid. Ranges may wrap through "
            "0 deg."
        ),
        metavar="RANGE",
    ),
    cli.ArgumentDefinition(
        "output_file",
        type=str,
        default="job_grid.ecsv",
        help="Output ECSV production job grid.",
    ),
    cli.ArgumentDefinition(
        "corsika_limits",
        type=str,
        metavar="FILE",
        help="ECSV lookup table of direction-dependent CORSIKA simulation limits.",
    ),
    cli.ArgumentDefinition(
        "allow_extrapolation",
        action="store_true",
        help=(
            "Use nearest-neighbour CORSIKA limits for grid points outside the lookup table "
            "(with a warning) instead of raising an error."
        ),
    ),
    cli.NUMBER_OF_RUNS(help="Runs generated per grid point."),
    cli.ArgumentDefinition(
        "showers_per_grid_point",
        help=(
            "Showers per grid point and energy interval, summed over all runs; "
            "incompatible with --number_of_runs."
        ),
        type=scientific_int,
        default=None,
    ),
    cli.ArgumentDefinition(
        "max_showers_per_run",
        help="Maximum equal shower count per run when the showers per grid point are set.",
        type=scientific_int,
        default=None,
    ),
    cli.ArgumentDefinition(
        "showers_per_grid_point_scaling",
        help=(
            "Zenith scaling of the showers per grid point. zenith_scaled applies "
            "N * exp(factor * (cos(zenith) - 1)); double_gaussian and sigmoid "
            "use absolute counts."
        ),
        type=str,
        choices=["fixed", "zenith_scaled", "double_gaussian", "sigmoid"],
        default="fixed",
    ),
    cli.ArgumentDefinition(
        "showers_per_grid_point_gaussians",
        help=(
            "Double-Gaussian parameters: amplitude, center in degrees, width in degrees, "
            "for each Gaussian. Amplitudes are absolute shower counts."
        ),
        nargs=6,
        type=float,
        default=None,
        metavar="PARAMETER",
    ),
    cli.ArgumentDefinition(
        "showers_per_grid_point_sigmoid",
        help=(
            "Sigmoid parameters: lower asymptote, amplitude, midpoint in degrees, "
            "and width in degrees. The first two values are shower counts."
        ),
        nargs=4,
        type=float,
        default=None,
        metavar="PARAMETER",
    ),
    cli.ArgumentDefinition(
        "zenith_angle_scaling_factor",
        help="Factor in the zenith_scaled showers-per-grid-point expression.",
        type=float,
        default=defaults.ZENITH_ANGLE_SCALING_FACTOR_DEFAULT,
    ),
    cli.ArgumentDefinition(
        "max_showers_per_grid_point_rounding_warnings",
        help="Maximum warnings emitted when showers_per_grid_point is rounded up to complete runs.",
        type=scientific_int,
        default=SHOWERS_PER_GRID_POINT_ROUNDING_WARNINGS_MAX_DEFAULT,
    ),
    cli.ArgumentDefinition(
        "showers_per_run_power_law",
        help=(
            "Scale showers per run by (E_mid / E_ref)^INDEX (mostly used for fixed energy grid). "
            "Provide three values: INDEX VALUE UNIT; "
            "E_mid is the logarithmic energy-interval midpoint."
        ),
        nargs="+",
        type=str,
        metavar="POWER_LAW_PARAMETER",
        default=None,
    ),
    cli.ArgumentDefinition(
        "showers_per_run_scaling",
        help="Showers-per-run zenith scaling. cosine_zenith applies ceil(N * cos(zenith)).",
        type=str,
        choices=["fixed", "cosine_zenith"],
        default="fixed",
    ),
    cli.ArgumentDefinition(
        "energy_max_scaling",
        help=(
            "Set the zenith-dependent maximum energy to VALUE * cos(zenith)^INDEX. "
            "Provide three values: INDEX VALUE UNIT; the configured energy-range maximum remains "
            "an upper bound."
        ),
        nargs="+",
        type=str,
        metavar="POWER_LAW_PARAMETER",
        default=None,
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    model_repository=True,
    arguments=(
        *_GRID_ARGUMENTS,
        cli.MODEL_VERSION(required=True),
        cli.OVERWRITE_MODEL_PARAMETERS,
        cli.SITE(required=True),
        cli.ARRAY_LAYOUT_NAME(required=True),
        cli.SIMULATION_SOFTWARE,
        cli.PRIMARY,
        cli.PRIMARY_ID_TYPE,
        cli.AZIMUTH_ANGLE,
        cli.ZENITH_ANGLE,
        cli.SHOWERS_PER_RUN(),
        cli.RUN_NUMBER_OFFSET,
        cli.RUN_NUMBER,
        cli.EVENT_NUMBER_FIRST_SHOWER,
        cli.CORRECT_FOR_B_FIELD_ALIGNMENT,
        cli.CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE,
        cli.ESLOPE,
        cli.ENERGY_RANGE,
        cli.VIEW_CONE,
        cli.CORE_SCATTER,
        cli.CORSIKA_HE_INTERACTION,
        cli.CORSIKA_LE_INTERACTION,
        cli.CORSIKA_HADRONIC_TRANSITION_ENERGY,
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    needs=("model",),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    generate_job_grid(
        app_context.args,
        app_context.paths.get_output_file(app_context.args["output_file"]),
        metadata=MetadataCollector(app_context.args, context=app_context).get_top_level_metadata(),
        context=app_context,
    )


if __name__ == "__main__":
    main()
