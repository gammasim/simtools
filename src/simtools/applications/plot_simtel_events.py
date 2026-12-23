#!/usr/bin/python3

"""Plot simulated events from sim_telarray files."""

from simtools.application.definition import ApplicationDefinition
from simtools.camera import event_images
from simtools.configuration import arguments as cli
from simtools.utils import value_conversion
from simtools.visualization.plot_simtel_events import (
    PEDESTAL_SOURCE_MONITORING,
    PEDESTAL_SOURCE_WAVEFORM,
    PLOT_CHOICES,
    generate_and_save_plots,
)

_ARGUMENTS = (
    cli.ArgumentDefinition(
        "simtel_file", help="Input sim_telarray file (.simtel.zst)", required=True
    ),
    cli.ArgumentDefinition(
        "plots",
        help=f"Plots to generate. Choices: {', '.join(sorted(PLOT_CHOICES))}",
        nargs="+",
        default=["all"],
        choices=sorted(PLOT_CHOICES),
    ),
    cli.ArgumentDefinition(
        "number_of_pixels",
        type=int,
        default=3,
        help="For time_traces: number of pixel traces",
    ),
    cli.ArgumentDefinition(
        "pixel_step",
        type=int,
        default=None,
        help="Step between pixel ids (default: every pixel for waveforms, 10 for step traces)",
    ),
    cli.ArgumentDefinition(
        "max_pixels", type=int, default=None, help="Cap number of pixels for step traces"
    ),
    cli.ArgumentDefinition("vmax", type=float, default=None, help="Color scale vmax"),
    cli.ArgumentDefinition(
        "half_width", type=int, default=8, help="Half window width for integrated images"
    ),
    cli.ArgumentDefinition(
        "offset",
        type=int,
        default=16,
        help="offset between pedestal and peak windows (integrated_pedestal_image)",
    ),
    cli.ArgumentDefinition(
        "sum_threshold",
        type=float,
        default=10.0,
        help="Minimum pixel sum to consider in peak timing",
    ),
    cli.ArgumentDefinition(
        "peak_width", type=int, default=8, help="Expected peak width in samples"
    ),
    cli.ArgumentDefinition(
        "examples", type=int, default=3, help="Number of example traces to draw"
    ),
    cli.ArgumentDefinition(
        "timing_bins",
        type=int,
        default=None,
        help="Number of bins for timing histogram (contiguous if not set)",
    ),
    cli.ArgumentDefinition(
        "distance",
        type=float,
        default=None,
        help="Optional distance annotation for event_image (same units as input expects)",
    ),
    cli.ArgumentDefinition(
        "event_id",
        type=int,
        nargs="+",
        default=None,
        help="Event ID(s) of the events to be plotted",
    ),
    cli.ArgumentDefinition(
        "max_events", type=int, default=1, help="Maximum number of events to process"
    ),
    cli.ArgumentDefinition(
        "average_events", action="store_true", help="Plot per-pixel averages over selected events"
    ),
    cli.ArgumentDefinition(
        "gain", choices=["high", "low"], default="high", help="Gain channel to plot"
    ),
    cli.ArgumentDefinition(
        "pedestal_source",
        choices=[PEDESTAL_SOURCE_WAVEFORM, PEDESTAL_SOURCE_MONITORING],
        default=PEDESTAL_SOURCE_WAVEFORM,
        help="Pedestal source: estimate from each waveform or use sim_telarray monitoring data",
    ),
    cli.ArgumentDefinition(
        "save_pngs", action="store_true", help="Also save individual PNG images per plot"
    ),
    cli.ArgumentDefinition(
        "flat_fielding",
        action="store_true",
        help="Include median-normalized charge plots when using --plots all",
    ),
)


APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        *_ARGUMENTS,
        cli.FIGURE_DPI(aliases=("dpi",)),
        cli.SITE,
        cli.TELESCOPE,
        *cli.OUTPUT_PATH_ARGUMENTS,
        *cli.OUTPUT_ARGUMENTS,
    ),
    excluded_standard_arguments=("figure_dpi",),
    needs=("corsika", "output"),
)


def main():
    """See CLI description."""
    app_context = APPLICATION.start()

    plots = value_conversion.ensure_list(app_context.args.get("plots"))
    gain = app_context.args.get("gain", "high")
    try:
        prepared_events = event_images.prepare_event_images(
            app_context.args.get("simtel_file"),
            app_context.args.get("telescope"),
            value_conversion.ensure_list(app_context.args.get("event_id")),
            max_events=app_context.args.get("max_events"),
            gain=gain,
        )
    except event_images.NoEventsError:
        if app_context.args.get("event_id"):
            raise
        app_context.logger.warning(
            "No events available for the selected telescope; no event plots will be produced."
        )
        return
    if (
        app_context.args.get("pedestal_source", PEDESTAL_SOURCE_WAVEFORM)
        == PEDESTAL_SOURCE_MONITORING
    ):
        event_images.apply_monitoring_pedestals(
            prepared_events,
            app_context.args.get("simtel_file"),
            app_context.args.get("telescope"),
            gain,
        )
    generate_and_save_plots(
        plots=plots,
        args=app_context.args,
        ioh=app_context.paths,
        prepared_events=prepared_events,
    )


if __name__ == "__main__":
    main()
