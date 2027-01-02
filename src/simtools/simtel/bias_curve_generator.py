"""Generate bias curves from NSB and proton trigger rates."""

import logging
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import Table

from simtools.data_model import model_data_writer
from simtools.io import table_handler
from simtools.io.file_type import product_value
from simtools.model.telescope_model import TelescopeModel, trigger_threshold_parameter
from simtools.runtime.context import RunContext
from simtools.simtel.nsb_trigger_calculator import (
    derive_nsb_triggers,
    extract_run_number,
    extract_threshold,
)
from simtools.simtel.telescope_trigger_rates import (
    NoTriggeredEventsError,
    telescope_trigger_rates_with_errors,
)
from simtools.visualization import visualize

_logger = logging.getLogger(__name__)

_REDUCED_EVENT_DATA_SUFFIX = product_value("sim_telarray_event_data", "default_suffix")


def generate_bias_curves(args, context=None):
    """Generate bias curves from NSB/proton reduced event-data FITS files."""
    time_window = _calculate_time_window(args, context)
    _logger.info(f"Calculated time window: {time_window * 1e9:.2f} ns")

    _logger.info("Extracting NSB trigger rates from FITS files...")
    nsb_stats = _extract_nsb_rates(args, time_window)
    if not nsb_stats:
        raise FileNotFoundError(f"No NSB input files found in {args['event_data_directory']}")

    _logger.info("Calculating proton trigger rates...")
    proton_stats = _extract_proton_rates(args, context)
    if not proton_stats:
        raise FileNotFoundError(f"No proton input files found in {args['event_data_directory']}")

    if args.get("proton_table_file"):
        _write_proton_ecsv(proton_stats, args["proton_table_file"])
        _logger.info(f"Proton table written to {args['proton_table_file']}")

    plot_output_path = _resolve_plot_output_path(args["figure_file"])
    bias_curve_table_output = plot_output_path.with_suffix(".ecsv")
    trigger_threshold = _calculate_trigger_threshold(args, nsb_stats, proton_stats)

    # Log the data points
    _logger.info("Trigger threshold calculation data:")
    thresholds = sorted(set(nsb_stats.keys()) | set(proton_stats.keys()))
    scaling_factor = args.get("scaling_factor", 1.35)
    intersection_fraction = args["proton_intersection_fraction"]
    for thresh in thresholds:
        nsb_rate = nsb_stats[thresh]["rate_hz"] if thresh in nsb_stats else None
        proton_rate = proton_stats[thresh]["rate_hz"] if thresh in proton_stats else None
        scaled_proton = (
            scaling_factor * intersection_fraction * proton_rate
            if proton_rate is not None
            else None
        )
        _logger.info(
            f"  Threshold {thresh}: NSB={nsb_rate} Hz, "
            f"Proton={proton_rate} Hz, Scaled={scaled_proton} Hz"
        )

    _logger.info("Plotting bias curves...")
    _plot_bias_curves(
        nsb_stats,
        proton_stats,
        args,
        plot_output_path,
        trigger_threshold,
        threshold_unit=_threshold_unit(args, context),
    )
    _write_bias_curve_ecsv(nsb_stats, proton_stats, bias_curve_table_output)
    _export_trigger_threshold_as_model_parameter(args, trigger_threshold, context=context)

    _logger.info(f"Bias curve plot written to {plot_output_path}")
    _logger.info(f"Bias curve table written to {bias_curve_table_output}")
    nsb_table_file = args.get("nsb_table_file")
    if nsb_table_file and Path(nsb_table_file).exists():
        _logger.info(f"NSB table written to {nsb_table_file}")


def _calculate_time_window(args, context):
    """
    Calculate time window from telescope parameters.

    Use the longer of the discriminator and FADC simulation windows, assuming
    the configured bin counts fit within the sim_telarray build limits.

    Parameters
    ----------
    args : dict
        Arguments with telescope configuration.

    Returns
    -------
    float
        Time window in seconds.

    Raises
    ------
    ValueError
        If telescope name cannot be determined or parameters cannot be retrieved.
    """
    telescope_name = args.get("telescope")
    if not telescope_name:
        raise ValueError("telescope must be provided for telescope configuration")

    telescope_model = TelescopeModel(
        site=args["site"],
        telescope_name=telescope_name,
        model_version=args["model_version"],
        context=context,
    )

    disc_bins = telescope_model.get_parameter_value("disc_bins")
    fadc_bins = telescope_model.get_parameter_value("fadc_bins")
    fadc_mhz = telescope_model.get_parameter_value("fadc_mhz")
    time_window = max(disc_bins, fadc_bins) / (fadc_mhz * u.MHz)

    _logger.info(
        f"Telescope {telescope_name}: disc_bins={disc_bins}, fadc_bins={fadc_bins}, "
        f"fadc_mhz={fadc_mhz} MHz, time_window={time_window.to_value(u.ns):.2f} ns"
    )

    return time_window.to_value(u.s)


def _extract_nsb_rates(args, time_window):
    """Extract NSB trigger rates from gamma reduced event-data FITS files."""
    data_dir = Path(args["event_data_directory"])
    gamma_fits_files = list(data_dir.rglob(f"gamma*{_REDUCED_EVENT_DATA_SUFFIX}"))
    if gamma_fits_files:
        _logger.info(f"Found {len(gamma_fits_files)} gamma FITS file(s)")
        return _run_nsb_trigger_derivation(data_dir, args, time_window)

    raise FileNotFoundError(f"No gamma*{_REDUCED_EVENT_DATA_SUFFIX} files found in {data_dir}")


def _run_nsb_trigger_derivation(root_dir, args, time_window):
    """Run NSB trigger derivation on gamma reduced event-data FITS files."""
    nsb_args = {
        "root_dir": root_dir,
        "pattern": f"gamma*{_REDUCED_EVENT_DATA_SUFFIX}",
        "output": args.get("nsb_table_file"),
        "time_window": time_window,
        "verbose": False,
    }
    return derive_nsb_triggers(nsb_args)


def _extract_proton_rates(args, context):
    """
    Extract proton trigger rates from FITS files.

    Thresholds and run numbers are extracted from file names.
    """
    data_dir = Path(args["event_data_directory"])
    proton_files = _group_fits_files_by_threshold_and_run(data_dir)

    if not proton_files:
        raise FileNotFoundError(f"No proton FITS files with threshold metadata found in {data_dir}")

    _logger.info(f"Found proton FITS files for {len(proton_files)} thresholds")

    proton_stats = {}
    for threshold, run_files in sorted(proton_files.items()):
        _logger.info(f"Processing threshold {threshold}: {len(run_files)} FITS file(s)")
        proton_stats[threshold] = _calculate_proton_statistics_for_threshold(
            run_files, args, context
        )

    return proton_stats


def _group_fits_files_by_threshold_and_run(proton_dir):
    """Group proton FITS files by metadata threshold and run number."""
    threshold_files = {}

    for fits_file in sorted(proton_dir.rglob(f"*{_REDUCED_EVENT_DATA_SUFFIX}")):
        if "proton" not in fits_file.name.lower():
            continue

        try:
            with table_handler.open_fits(fits_file) as hdus:
                threshold = extract_threshold(hdus)
                run = extract_run_number(hdus)
        except OSError, ValueError:
            _logger.exception(f"Skipping unreadable proton file {fits_file}")
            continue

        if threshold is None or run is None:
            _logger.warning(
                f"Skipping proton file with missing threshold or run: "
                f"{fits_file} (threshold={threshold}, run={run})"
            )
            continue

        run_files = threshold_files.setdefault(threshold, {})
        if run in run_files:
            raise ValueError(
                f"Duplicate proton input for threshold {threshold}, run {run}: "
                f"{run_files[run]} and {fits_file}"
            )
        run_files[run] = fits_file

    return threshold_files


def _calculate_proton_statistics_for_threshold(run_files, args, context):
    """
    Calculate mean proton trigger rate and error for one threshold.

    The error is the larger of the propagated statistical error of the run rates and
    the standard error of their scatter.
    """
    run_rates = {}
    run_errors = {}

    for run, fits_file in sorted(run_files.items()):
        result = _calculate_proton_rate_for_file(fits_file, args, context)
        if result is not None:
            run_rates[run], run_errors[run] = result

    lost_files = [str(run_files[run]) for run in sorted(run_files) if run not in run_rates]
    if lost_files:
        raise ValueError(f"Proton rate failed for {len(lost_files)} run file(s): {lost_files}")

    rates = list(run_rates.values())
    if not rates:
        return {
            "runs": {},
            "rate_hz": np.nan,
            "error_hz": np.nan,
            "num_runs": 0,
        }

    statistical_error = np.sqrt(np.sum(np.square(list(run_errors.values())))) / len(rates)
    scatter_error = 0.0
    if len(rates) > 1:
        scatter_error = np.std(rates, ddof=1) / np.sqrt(len(rates))

    return {
        "runs": run_rates,
        "rate_hz": float(np.mean(rates)),
        "error_hz": float(max(statistical_error, scatter_error)),
        "num_runs": len(rates),
    }


def _calculate_proton_rate_for_file(fits_file, args, context):
    """
    Calculate proton trigger rate for a single FITS file.

    Parameters
    ----------
    fits_file : Path
        Path to FITS file.
    args : dict
        Arguments with telescope configuration.

    Returns
    -------
    tuple of float or None
        Trigger rate and its statistical error in Hz, or None if the calculation fails.
    """
    if not args.get("telescope"):
        _logger.warning("No telescope configuration provided")
        return None

    trigger_args = {key: args[key] for key in ("telescope", "site", "model_version")}
    trigger_args.update({"event_data_file": str(fits_file), "plot_histograms": False})

    try:
        results = telescope_trigger_rates_with_errors(trigger_args, context=context)

        if results:
            rate, error = next(iter(results.values()))
            return rate.to_value(u.Hz), error.to_value(u.Hz)

        return None

    except NoTriggeredEventsError:
        _logger.info(f"No triggered event data found in {fits_file}; using 0 Hz")
        return 0.0, 0.0

    except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        _logger.warning(f"Error calculating proton rate for {fits_file}: {e}")
        return None


def _write_proton_ecsv(proton_stats, output_file):
    """Write runwise proton trigger rates to an ECSV table."""
    output_file = Path(output_file)
    error_hz_column = "Error (Hz)"
    rate_hz_column = "Rate (Hz)"

    if not proton_stats:
        raise ValueError("No proton statistics to write")

    all_runs = sorted(
        {run for threshold_stats in proton_stats.values() for run in threshold_stats["runs"].keys()}
    )

    threshold_col = []
    run_cols = {run: [] for run in all_runs}
    rate_hz_col = []
    error_hz_col = []
    num_runs_col = []

    for threshold in sorted(proton_stats.keys()):
        stats = proton_stats[threshold]
        threshold_col.append(threshold)

        for run in all_runs:
            run_cols[run].append(stats["runs"].get(run, np.nan))

        rate_hz_col.append(stats["rate_hz"])
        error_hz_col.append(stats["error_hz"])
        num_runs_col.append(stats["num_runs"])

    table_data = {"threshold": threshold_col}
    for run in all_runs:
        table_data[f"run{run}"] = run_cols[run]

    table_data[rate_hz_column] = rate_hz_col
    table_data[error_hz_column] = error_hz_col
    table_data["Num runs"] = num_runs_col

    table = Table(table_data)
    table.meta["comments"] = ["Run columns contain proton trigger rates in Hz."]

    table[rate_hz_column] = np.round(table[rate_hz_column], 2)
    table[error_hz_column] = np.round(table[error_hz_column], 2)
    table[rate_hz_column].format = ".2f"
    table[error_hz_column].format = ".2f"

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.write(output_file, format="ascii.ecsv", overwrite=True)


def _write_bias_curve_ecsv(nsb_stats, proton_stats, output_file):
    """Write final plotted bias-curve values to an ECSV table."""
    output_file = Path(output_file)
    thresholds = sorted(set(nsb_stats.keys()) | set(proton_stats.keys()))
    nsb_error_column = "NSB error (Hz)"
    nsb_rate_column = "NSB rate (Hz)"
    nsb_upper_limit_column = "NSB upper limit (Hz)"
    proton_error_column = "Proton error (Hz)"
    proton_rate_column = "Proton rate (Hz)"

    table = Table(
        {
            "threshold": thresholds,
            nsb_rate_column: [
                nsb_stats[threshold]["rate_hz"] if threshold in nsb_stats else np.nan
                for threshold in thresholds
            ],
            nsb_error_column: [
                nsb_stats[threshold]["error_hz"] if threshold in nsb_stats else np.nan
                for threshold in thresholds
            ],
            nsb_upper_limit_column: [
                nsb_stats[threshold]["upper_limit_hz"] if threshold in nsb_stats else np.nan
                for threshold in thresholds
            ],
            proton_rate_column: [
                proton_stats[threshold]["rate_hz"] if threshold in proton_stats else np.nan
                for threshold in thresholds
            ],
            proton_error_column: [
                proton_stats[threshold]["error_hz"] if threshold in proton_stats else np.nan
                for threshold in thresholds
            ],
        }
    )

    for column_name in (
        nsb_rate_column,
        nsb_error_column,
        nsb_upper_limit_column,
        proton_rate_column,
        proton_error_column,
    ):
        table[column_name] = np.round(table[column_name], 2)
        table[column_name].format = ".2f"

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.write(output_file, format="ascii.ecsv", overwrite=True)


def fit_bias_curve(thresholds, rates, errors=None):
    """
    Fit log10(rate) as a linear function of threshold.

    Parameters
    ----------
    thresholds : array-like
        Trigger thresholds.
    rates : array-like
        Trigger rates; only finite positive values are used.
    errors : array-like, optional
        Rate errors. If given, each point is weighted by the inverse of its error
        in log10(rate).

    Returns
    -------
    tuple or None
        Valid thresholds and fit coefficients (slope, intercept), or None if
        fewer than two distinct finite thresholds have corresponding finite,
        positive rates.

    Raises
    ------
    ValueError
        If errors are given and a fitted rate has no finite positive error.
    """
    fit = _fit_log_linear(thresholds, rates, errors)
    return None if fit is None else fit[:2]


def _fit_log_linear(thresholds, rates, errors=None):
    """
    Fit log10(rate) versus threshold, optionally weighted by the rate errors.

    Returns
    -------
    tuple or None
        Valid thresholds, coefficients (slope, intercept) and their covariance matrix
        (None for an unweighted fit), or None if fewer than two distinct valid thresholds.
    """
    thresholds = np.asarray(thresholds, dtype=float)
    rates = np.asarray(rates, dtype=float)
    finite = np.isfinite(thresholds)
    valid = finite & np.isfinite(rates) & (rates > 0)
    if np.any(finite & ~valid):
        _logger.info(
            "Thresholds without a positive rate are not fitted: "
            f"{thresholds[finite & ~valid].tolist()}"
        )
    fit_thresholds = thresholds[valid]
    if len(np.unique(fit_thresholds)) < 2:
        return None
    log_rates = np.log10(rates[valid])
    if errors is None:
        return fit_thresholds, np.polyfit(fit_thresholds, log_rates, 1), None
    log_errors = np.asarray(errors, dtype=float)[valid] / (rates[valid] * np.log(10.0))
    if not np.all(np.isfinite(log_errors) & (log_errors > 0)):
        raise ValueError(
            "Weighted bias-curve fit needs finite positive errors for all fitted rates; "
            f"thresholds {fit_thresholds.tolist()}, errors in log10(rate) {log_errors.tolist()}"
        )
    coefficients, covariance = np.polyfit(
        fit_thresholds, log_rates, 1, w=1.0 / log_errors, cov="unscaled"
    )
    return fit_thresholds, coefficients, covariance


def _calculate_trigger_threshold(args, nsb_stats, proton_stats):
    """
    Calculate trigger threshold from bias curve intersection.

    Trigger threshold is the intersection of log-linear fits to the NSB and
    proton rates, multiplied by the scaling factor and the configured proton
    intersection fraction.

    Parameters
    ----------
    args : dict
        Dictionary with configuration parameters.
    nsb_stats : dict
        NSB statistics by threshold.
    proton_stats : dict
        Proton statistics by threshold.

    Returns
    -------
    float
        The calculated trigger threshold.

    Raises
    ------
    ValueError
        If no valid threshold points exist or intersection cannot be found.
    """
    scaling_factor = args.get("scaling_factor", 1.35)
    intersection_fraction = args["proton_intersection_fraction"]
    fits = []
    for stats, scale in (
        (nsb_stats, 1.0),
        (proton_stats, scaling_factor * intersection_fraction),
    ):
        thresholds = sorted(stats)
        fit = _fit_log_linear(
            thresholds,
            [scale * stats[threshold]["rate_hz"] for threshold in thresholds],
            [scale * stats[threshold]["error_hz"] for threshold in thresholds],
        )
        if fit is None:
            raise ValueError("At least two finite positive rates per curve are required.")
        fits.append(fit)

    _, nsb_fit, nsb_covariance = fits[0]
    _, proton_fit, proton_covariance = fits[1]
    slope_difference = nsb_fit[0] - proton_fit[0]
    if np.isclose(slope_difference, 0):
        raise ValueError("Could not find intersection point between parallel fitted curves.")

    trigger_threshold = (proton_fit[1] - nsb_fit[1]) / slope_difference
    # Derivatives of the intersection with respect to (slope, intercept) of each fit.
    nsb_gradient = np.array([-trigger_threshold, -1.0]) / slope_difference
    proton_gradient = np.array([trigger_threshold, 1.0]) / slope_difference
    threshold_error = np.sqrt(
        nsb_gradient @ nsb_covariance @ nsb_gradient
        + proton_gradient @ proton_covariance @ proton_gradient
    )
    _logger.info(f"Calculated trigger threshold: {trigger_threshold} +- {threshold_error}")
    return float(trigger_threshold)


def _export_trigger_threshold_as_model_parameter(args, trigger_threshold, context=None):
    """
    Export trigger threshold as a model parameter.

    Determines whether to use asum_threshold, dsum_threshold, or discriminator_threshold
    based on the telescope's default_trigger parameter.

    Parameters
    ----------
    args : dict
        Dictionary with configuration parameters.
    trigger_threshold : float
        The calculated trigger threshold value.
    """
    try:
        # Get telescope name from args
        telescope_name = args.get("telescope")
        if not telescope_name:
            _logger.warning("No telescope name provided. Using 'unknown' as telescope name.")
            telescope_name = "unknown"
        parameter_version = args["parameter_version"]

        # Determine which threshold parameter to use based on default_trigger
        telescope_model = TelescopeModel(
            site=args["site"],
            telescope_name=telescope_name,
            model_version=args["model_version"],
            context=context,
        )
        default_trigger = telescope_model.get_parameter_value("default_trigger")

        parameter_name = trigger_threshold_parameter(default_trigger)
        if parameter_name is None:
            _logger.warning(
                f"Unknown default_trigger '{default_trigger}' for telescope {telescope_name}. "
                "Cannot export trigger threshold."
            )
            return

        if parameter_name == "dsum_threshold":
            value, unit = round(trigger_threshold), "count"
        else:
            value, unit = round(trigger_threshold, 2), "mV"

        context = context or RunContext.from_environment()
        output_path = context.paths.get_output_directory()
        output_file = f"{parameter_name}-{parameter_version}.json"
        model_data_writer.ModelDataWriter.write_model_parameter(
            parameter_name=parameter_name,
            value=value,
            instrument=telescope_name,
            parameter_version=parameter_version,
            output_file=output_file,
            output_path=output_path / telescope_name / parameter_name,
            metadata_input_dict={**args, "source": "bias_curve_analysis"},
            unit=unit,
            check_for_existing_parameter=False,
            context=context,
        )

        _logger.info(
            f"Exported trigger threshold as {parameter_name} for {telescope_name}: {value}"
        )

    except (OSError, ValueError, KeyError) as exc:
        _logger.warning(f"Failed to export trigger threshold as model parameter: {exc}")


def _resolve_plot_output_path(output):
    """Resolve an explicit figure file or the default bias-curve file in a directory."""
    output = Path(output)
    return output if output.suffix else output / "bias_curve.png"


def _threshold_unit(args, context):
    """Return the unit of the threshold selected by the telescope trigger."""
    model = TelescopeModel(
        site=args["site"],
        telescope_name=args["telescope"],
        model_version=args["model_version"],
        context=context,
    )
    parameter = trigger_threshold_parameter(model.get_parameter_value("default_trigger"))
    return {"asum_threshold": "mV", "discriminator_threshold": "mV", "dsum_threshold": "count"}.get(
        parameter
    )


def _plot_bias_curves(
    nsb_stats, proton_stats, config, output_path, trigger_threshold=None, threshold_unit=None
):
    """Render prepared bias-curve tables using the generic renderer."""
    data, plot_config = _prepare_bias_curve_plot(
        nsb_stats, proton_stats, config, trigger_threshold, threshold_unit
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visualize.save_figure(
        visualize.plot_1d(data, **plot_config),
        output_path.with_suffix(""),
        figure_format=[output_path.suffix[1:]],
        dpi=200,
        close=True,
    )


def _prepare_bias_curve_plot(
    nsb_stats, proton_stats, config, trigger_threshold=None, threshold_unit=None
):
    """Prepare rates, fitted curves and the threshold marker as x/y series."""
    scale = config.get("scaling_factor", 1.35)
    intersection_fraction = config["proton_intersection_fraction"]
    data, styles = {}, {}
    for stats, factor, label, marker, color in (
        (nsb_stats, 1, "NSB", "o", "tab:blue"),
        (proton_stats, 1, "Proton", "s", "tab:orange"),
        (proton_stats, scale, f"{scale} x Proton", "^", "tab:red"),
        (
            proton_stats,
            scale * intersection_fraction,
            f"{intersection_fraction} x {scale} x Proton",
            "v",
            "tab:green",
        ),
    ):
        if stats:
            _add_bias_curve_series(data, styles, stats, factor, label, marker, color)
    positive_rates = []
    for table in data.values():
        rates = table["rate"]
        errors = table["error"] if "error" in table.dtype.names else 0
        for values in (rates, rates - errors, rates + errors):
            positive_rates.extend(values[np.isfinite(values) & (values > 0)])
    ylim = (config.get("ymin", 1), config.get("ymax", 1e6))
    if positive_rates:
        ylim = (max(1, min(positive_rates) / 2), max(2, max(positive_rates) * 2))
    if not data:
        _logger.warning("No NSB or proton rates found; writing empty bias-curve plot")
        data["_empty"] = np.empty(0, dtype=[("threshold", float), ("rate", float)])
    if trigger_threshold is not None:
        label = f"Trigger Threshold: {trigger_threshold:.1f}"
        data[label] = np.array(
            [(trigger_threshold, ylim[0]), (trigger_threshold, ylim[1])],
            dtype=[("threshold", float), ("rate", float)],
        )
        styles[label] = {
            "color": "grey",
            "linestyle": "--",
            "linewidth": 1.5,
            "alpha": 0.5,
            "marker": "None",
        }
    return data, {
        "title": config["title"],
        "xtitle": f"Threshold [{threshold_unit}]" if threshold_unit else "Threshold",
        "ytitle": "Trigger Rate [Hz]",
        "yscale": "log",
        "xlim": _bias_curve_threshold_limits(nsb_stats, proton_stats),
        "ylim": ylim,
        "error_type": "errorbar",
        "legend_fontsize": 11,
        "no_legend": not nsb_stats and not proton_stats and trigger_threshold is None,
        "figsize": (10, 7),
        "series_options": styles,
    }


def _bias_curve_threshold_limits(nsb_stats, proton_stats):
    """Extend the simulated range by the adjacent threshold spacing at each end."""
    thresholds = sorted({value for value in (*nsb_stats, *proton_stats) if np.isfinite(value)})
    if len(thresholds) > 1:
        return (
            thresholds[0] - (thresholds[1] - thresholds[0]),
            thresholds[-1] + (thresholds[-1] - thresholds[-2]),
        )
    return None, None


def _add_bias_curve_series(data, styles, stats, scale, label, marker, color):
    """Add scaled measured rates, uncertainties and a sampled log-linear fit."""
    thresholds = sorted(stats)
    rates = [scale * stats[t]["rate_hz"] for t in thresholds]
    errors = [scale * stats[t]["error_hz"] for t in thresholds]
    data[label] = np.array(
        list(zip(thresholds, rates, errors)),
        dtype=[("threshold", float), ("rate", float), ("error", float)],
    )
    styles[label] = {"color": color, "marker": marker, "linestyle": "None"}
    fit = fit_bias_curve(thresholds, rates, errors)
    if fit is None:
        _logger.info(
            "Skipping log-linear fit: need at least two distinct thresholds with "
            "finite, positive rates."
        )
        return
    fit_thresholds, coefficients = fit
    x_fit = np.linspace(min(fit_thresholds), max(fit_thresholds), 100)
    y_fit = 10 ** (coefficients[0] * x_fit + coefficients[1])
    fit_label = f"_{label} fit"
    data[fit_label] = np.array(
        list(zip(x_fit, y_fit)), dtype=[("threshold", float), ("rate", float)]
    )
    styles[fit_label] = {
        "color": color,
        "linestyle": "--",
        "alpha": 0.5,
        "linewidth": 1,
        "marker": "None",
    }
