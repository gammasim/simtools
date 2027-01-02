"""Plot telescope-throughput science-result comparisons into PDF pages."""

import astropy.units as u
import numpy as np
from astropy.table import Table

from simtools.visualization.matplotlib_backend import pyplot as plt

_WAVELENGTH_COLUMN = "wl"
_EFFICIENCY_LABEL = "Efficiency"
_RELATIVE_CHANGE_LABEL = "Relative change (%)"
_ZERO_LINE = {"color": "black", "linewidth": 0.7}
_COMBINED_LABEL = "Combined throughput"
# Pulse-timing quantities of the flasher comparison, in the column order of its table.
_TIMING_COLUMNS = ("rise_time_ns", "fall_time_ns", "mean_time_ns", "fwhm_ns")
# Optical stages and the table columns whose product forms each plotted curve.
EFFICIENCY_COMPONENT_GROUPS = {
    "Mirrors": {
        "Reflectivity": ("ref",),
        "Shadowing": ("masts",),
        _COMBINED_LABEL: ("ref", "masts"),
    },
    "Camera": {
        "Filter": ("filt",),
        "Pixel and lightguide": ("pixel",),
        _COMBINED_LABEL: ("filt", "pixel"),
    },
    "Photodetector": {"Quantum efficiency": ("qe",)},
    "Atmosphere": {"Transmission": ("atm_trans",)},
    "Telescope total": {"Without atmosphere": ("eff",), "With atmosphere": ("eff_atm",)},
}


def plot_metric_changes(changes, title, pdf_pages):
    """Add a page with scalar values and their relative change.

    Parameters
    ----------
    changes : dict
        Metric changes as returned by ``telescope_throughput.compare_results``.
    title : str
        Page title.
    pdf_pages : PDF report object
        Open PDF report.
    """
    names = list(changes)
    positions = np.arange(len(names))
    labels = [
        f"{name} ({changes[name]['unit']})" if changes[name]["unit"] else name for name in names
    ]
    relative = [
        np.nan if changes[name]["relative"] is None else 100 * changes[name]["relative"]
        for name in names
    ]
    figure, (values_axis, change_axis) = plt.subplots(1, 2, figsize=(12, max(4, len(names) * 0.55)))
    values_axis.axis("off")
    values_axis.set_title("Scalar values")
    for position, name in zip(positions, names, strict=True):
        change = changes[name]
        values_axis.text(
            0,
            position,
            f"{labels[position]}: {change['baseline']:g} -> {change['candidate']:g}",
            va="center",
        )
    values_axis.set_ylim(len(names) - 0.5, -0.5)
    change_axis.barh(positions, relative)
    change_axis.axvline(0, **_ZERO_LINE)
    change_axis.set_yticks(positions, labels)
    change_axis.invert_yaxis()
    change_axis.set_xlabel(_RELATIVE_CHANGE_LABEL)
    figure.suptitle(title)
    figure.tight_layout()
    pdf_pages.add(figure)


def plot_offset_changes(curves, tolerances, title, pdf_pages):
    """Add a page with the relative change of each metric versus off-axis angle.

    Parameters
    ----------
    curves : dict
        List of (off-axis angle in deg, relative change in percent) by metric name.
    tolerances : dict
        Relative tolerance by metric name, drawn as dashed lines.
    title : str
        Page title.
    pdf_pages : PDF report object
        Open PDF report.
    """
    figure, axes = plt.subplots(len(curves), 1, sharex=True, figsize=(9, 3 * len(curves)))
    for axis, (metric, points) in zip(np.atleast_1d(axes), curves.items(), strict=True):
        if points:
            axis.plot(*zip(*points, strict=True), marker="o", linestyle="none")
        axis.axhline(0, **_ZERO_LINE)
        for limit in (-100 * tolerances[metric], 100 * tolerances[metric]):
            axis.axhline(limit, color="red", linestyle="--", linewidth=0.7)
        axis.set_title(metric)
        axis.set_ylabel(_RELATIVE_CHANGE_LABEL)
    np.atleast_1d(axes)[-1].set_xlabel("Off-axis angle (deg)")
    figure.suptitle(title)
    figure.tight_layout()
    pdf_pages.add(figure)


def plot_transmission_differences(comparisons, labels, pdf_pages):
    """Add a page listing the largest transmission differences of each telescope.

    Parameters
    ----------
    comparisons : dict
        Comparisons by telescope; each change holds ``value``, ``tolerance`` and ``advisory``.
    labels : tuple of str
        Baseline and candidate labels.
    pdf_pages : PDF report object
        Open PDF report.
    """
    rows = [
        [
            telescope,
            name,
            f"{change['value']:.2e}",
            "-" if change["tolerance"] is None else f"{change['tolerance']:.0e}",
            "review" if change["advisory"] else "",
        ]
        for telescope, comparison in comparisons.items()
        for name, change in comparison["changes"].items()
    ]
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(11, 1.0 + 0.25 * len(rows)))
    axis.axis("off")
    axis.set_title(f"Largest transmission differences: {labels[0]} vs {labels[1]}")
    axis.table(
        cellText=rows,
        colLabels=["Telescope", "Quantity", "Difference", "Tolerance", "Flag"],
        colWidths=[0.12, 0.46, 0.14, 0.14, 0.1],
        loc="center",
    )
    figure.tight_layout()
    pdf_pages.add(figure)


def plot_notice(message, pdf_pages):
    """Add a page holding only a message, for comparisons without any result to plot."""
    figure, axis = plt.subplots(figsize=(11, 3))
    axis.axis("off")
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    pdf_pages.add(figure)


def plot_spectra(baseline_tables, candidate_tables, title, labels, pdf_pages):
    """Add a page comparing the detected spectrum of each common channel.

    Parameters
    ----------
    baseline_tables, candidate_tables : dict
        Wavelength-table paths by channel.
    title : str
        Page title.
    labels : tuple of str
        Baseline and candidate legend labels.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    list of str
        Channels that could not be compared.
    """
    curves, diagnostics = {}, []
    for channel in sorted(set(baseline_tables) & set(candidate_tables)):
        try:
            wavelength, unit, before, after = _read_pair(
                baseline_tables[channel], candidate_tables[channel]
            )
            column = "nsb_detected" if channel == "nsb" else "cherenkov_detected"
            if column not in before.colnames and column not in after.colnames:
                column = "eff"
            curves[channel] = (wavelength, unit, _curve(before, column), _curve(after, column))
        except (KeyError, OSError, ValueError, u.UnitsError) as exc:
            diagnostics.append(f"Cannot compare {channel} spectrum: {exc}")
    if not curves:
        return diagnostics

    figure, axes = plt.subplots(2, len(curves), sharex="col", figsize=(5 * len(curves), 8))
    axes = np.asarray(axes).reshape(2, -1)
    for (channel, (wavelength, unit, before, after)), column in zip(
        curves.items(), axes.T, strict=True
    ):
        column[0].set_title(channel)
        column[0].plot(wavelength, before, label=labels[0])
        column[0].plot(wavelength, after, label=labels[1])
        column[0].set_ylabel("Detected spectrum")
        column[0].legend()
        column[1].plot(wavelength, _relative_percent(before, after))
        column[1].axhline(0, **_ZERO_LINE)
        column[1].set_ylabel(_RELATIVE_CHANGE_LABEL)
        for axis in column:
            _label_wavelength_axis(axis, unit)
    figure.suptitle(title)
    figure.tight_layout()
    pdf_pages.add(figure)
    return diagnostics


def plot_components(baseline_table, candidate_table, title, labels, pdf_pages):
    """Add absolute and relative pages for each optical efficiency component.

    Parameters
    ----------
    baseline_table, candidate_table : str or pathlib.Path
        Wavelength tables of one channel.
    title : str
        Page title prefix.
    labels : tuple of str
        Baseline and candidate legend labels.
    pdf_pages : PDF report object
        Open PDF report.

    Returns
    -------
    str or None
        Reason the components could not be compared.
    """
    try:
        wavelength, unit, baseline, candidate = _read_pair(baseline_table, candidate_table)
        groups = {
            group: {
                label: (_curve(baseline, *columns), _curve(candidate, *columns))
                for label, columns in components.items()
            }
            for group, components in EFFICIENCY_COMPONENT_GROUPS.items()
        }
    except (KeyError, OSError, ValueError, u.UnitsError) as exc:
        return f"Cannot compare efficiency components: {exc}"

    for relative, page in (
        (False, "efficiency components"),
        (True, "relative change by component"),
    ):
        figure = _component_page(wavelength, unit, groups, relative, labels)
        figure.suptitle(f"{title}: {page}")
        figure.tight_layout()
        pdf_pages.add(figure)
    return None


def _component_page(wavelength, unit, groups, relative, labels):
    """Return a figure with a panel per optical stage, absolute or relative to the baseline."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True)
    for axis, (group, curves) in zip(axes.flat, groups.items()):
        axis.set_title(group)
        for label, (before, after) in curves.items():
            if relative:
                axis.plot(wavelength, _relative_percent(before, after), label=label)
            else:
                axis.plot(wavelength, before, linestyle="--", label=f"{label} {labels[0]}")
                axis.plot(wavelength, after, label=f"{label} {labels[1]}")
        axis.set_ylabel(_RELATIVE_CHANGE_LABEL if relative else _EFFICIENCY_LABEL)
        if not relative:
            axis.set_ylim(top=1.0)
        axis.legend(fontsize="small")
        _label_wavelength_axis(axis, unit)
    axes.flat[-1].axis("off")
    return figure


def _read_pair(baseline_path, candidate_path):
    """Read two wavelength tables and require a common wavelength grid."""
    baseline, candidate = (
        Table.read(path, format="ascii") for path in (baseline_path, candidate_path)
    )
    unit = baseline[_WAVELENGTH_COLUMN].unit or u.nm
    wavelength = np.asarray(baseline[_WAVELENGTH_COLUMN], dtype=float)
    if wavelength.ndim != 1 or not wavelength.size or not np.all(np.isfinite(wavelength)):
        raise ValueError("wavelength grid must be a finite, non-empty list")
    if np.any(np.diff(wavelength) <= 0):
        raise ValueError("wavelength grid must be strictly increasing")
    other = u.Quantity(candidate[_WAVELENGTH_COLUMN], candidate[_WAVELENGTH_COLUMN].unit or u.nm)
    other = other.to_value(unit)
    if wavelength.shape != other.shape or not np.allclose(wavelength, other, rtol=1e-12, atol=0):
        raise ValueError("wavelength grids differ")
    return wavelength, unit, baseline, candidate


def _curve(table, *columns):
    """Return the product of finite numeric table columns."""
    arrays = [np.asarray(table[column], dtype=float) for column in columns]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError(f"column(s) {', '.join(columns)} must be one-dimensional")
    values = np.prod(arrays, axis=0)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite values in column(s) {', '.join(columns)}")
    return values


def _relative_percent(before, after):
    """Return the relative change in percent, NaN where the baseline is zero."""
    return 100 * np.divide(
        after - before, before, out=np.full_like(after, np.nan, dtype=float), where=before != 0
    )


def _label_wavelength_axis(axis, unit):
    axis.set_xlabel(f"Wavelength ({unit})")
    axis.tick_params(axis="x", labelbottom=True)


def _format_timing(entry):
    """Format one timing difference, marking values above the advisory limit."""
    if entry is None:
        return "n/a"
    flag = " (above limit)" if entry["exceeds_limit"] else ""
    return f"{entry['difference']:+.2f}{flag}"


def _flasher_timing_rows(comparison):
    """Return one row of formatted timing differences per telescope and gain."""
    rows = []
    for name, item in sorted(comparison["telescopes"].items()):
        for gain, channel in sorted(item["channels"].items()):
            timing = channel["timing"] or {}
            values = [_format_timing(timing.get(key)) for key in _TIMING_COLUMNS]
            rows.append([name, gain, *values])
    return rows


def plot_flasher_summary(comparison, labels, pdf_pages):
    """Add a table page with the flasher response maxima per telescope.

    Parameters
    ----------
    comparison : dict
        Output of ``flasher_compare.compare_flasher_response``.
    labels : tuple of str
        Baseline and candidate labels.
    pdf_pages : _PdfReport
        Report receiving the page.
    """
    summary = comparison["summary"]
    rows = [
        [
            name,
            _format_value(item["mean_charge_max_relative_difference"]),
            _format_value(item["charge_rms_max_relative_difference"]),
            _format_value(item["saturation_onset_relative_difference"]),
            str(len(item["skipped_channels"])),
            str(len(item["skipped_points"])),
            str(len(item["unpaired_intensities"])),
        ]
        for name, item in sorted(comparison["telescopes"].items())
    ]
    title = (
        f"Flasher response: {labels[0]} vs {labels[1]} "
        f"({summary['n_telescopes']} telescopes, {summary['n_skipped_channels']} skipped channels, "
        f"{summary['n_skipped_points']} skipped points)"
    )
    columns = [
        "Telescope",
        "Max mean charge difference",
        "Max charge RMS difference",
        "Saturation onset difference",
        "Skipped channels",
        "Skipped points",
        "Unpaired intensities",
    ]
    _add_table_page(title, columns, rows, pdf_pages)
    timing_rows = _flasher_timing_rows(comparison)
    if timing_rows:
        _add_table_page(
            "Flasher pulse timing: largest difference candidate - baseline in ns (advisory)",
            ["Telescope", "Gain", "Rise time", "Fall time", "Mean time", "FWHM"],
            timing_rows,
            pdf_pages,
        )
    skipped = [
        [
            name,
            point["gain"],
            str(point.get("pixel", "")),
            f"{point['illumination']:g}",
            point["reason"],
        ]
        for name, item in sorted(comparison["telescopes"].items())
        for point in item["skipped_points"]
    ]
    if skipped:
        _add_table_page(
            "Flasher intensities not compared",
            ["Telescope", "Gain", "Pixel", "Photons", "Reason"],
            skipped,
            pdf_pages,
        )
    unpaired = comparison.get("unpaired_telescopes", [])
    if unpaired:
        _add_table_page(
            "Unpaired telescopes",
            ["Telescope", "Present in"],
            [[item["telescope"], item["present_in"]] for item in unpaired],
            pdf_pages,
        )


def plot_verdict_table(comparison, labels, pdf_pages):
    """Add a table page with the equivalence verdict of each site and test.

    Parameters
    ----------
    comparison : dict
        Output of ``equivalence_report.build_equivalence_comparison``.
    labels : tuple of str
        Baseline (reference) and candidate labels.
    pdf_pages : _PdfReport
        Report receiving the page.
    """
    rows = [
        [
            site,
            test_name,
            _format_value(result["value"]),
            _format_value(result["se"]),
            _format_value(result["margin"]),
            _format_value(result["lower"]),
            _format_value(result["upper"]),
            result["verdict"],
        ]
        for site, tests in sorted(comparison["comparisons"].items())
        for test_name, result in sorted(tests.items())
    ]
    title = (
        f"Equivalence of {labels[1]} with {labels[0]} "
        f"(non-pass verdicts: {comparison['summary']['non_pass_count']})"
    )
    columns = ["Site", "Test", "Value", "Standard error", "Margin", "Lower", "Upper", "Verdict"]
    _add_table_page(title, columns, rows, pdf_pages)


def _format_value(value):
    """Return a compact text form of a number, or '-' for a missing value."""
    return "-" if value is None else f"{value:.4g}"


def _add_table_page(title, columns, rows, pdf_pages):
    """Add one page with a titled table; the page is sized to the number of rows."""
    figure, axis = plt.subplots(figsize=(11, max(3.0, 0.4 * (len(rows) + 3))))
    axis.axis("off")
    axis.set_title(title)
    if rows:
        axis.table(cellText=rows, colLabels=columns, loc="upper center")
    else:
        axis.text(0.5, 0.5, "No comparable entries.", ha="center", va="center")
    figure.tight_layout()
    pdf_pages.add(figure)


def plot_pedestal_summary(comparisons, labels, pdf_pages):
    """Add a table page with the pedestal changes per telescope and metric.

    Parameters
    ----------
    comparisons : dict
        Comparison per telescope as filled by ``pedestal_comparison.compare``.
    labels : tuple of str
        Baseline and candidate labels.
    pdf_pages : PDF report object
        Open PDF report.
    """
    rows = [
        [
            telescope,
            name,
            _format_value(change.get("baseline")),
            _format_value(change.get("candidate")),
            _format_value(change.get("relative", change.get("value"))),
            "yes" if change["advisory"] else "no",
        ]
        for telescope, comparison in sorted(comparisons.items())
        for name, change in comparison["changes"].items()
    ]
    columns = ["Telescope", "Metric", labels[0], labels[1], "Change / fraction", "Outside"]
    _add_table_page(f"Pedestals: {labels[0]} vs {labels[1]}", columns, rows, pdf_pages)


def plot_offset_differences(curves, title, pdf_pages):
    """Add a page with the difference of each quantity versus off-axis angle and its limits.

    Parameters
    ----------
    curves : dict
        Limit and list of (off-axis angle in deg, difference) by panel title.
    title : str
        Page title.
    pdf_pages : PDF report object
        Open PDF report.
    """
    figure, axes = plt.subplots(len(curves), 1, sharex=True, figsize=(9, 2.5 * len(curves)))
    for axis, (name, (limit, points)) in zip(np.atleast_1d(axes), curves.items(), strict=True):
        axis.plot(*zip(*points, strict=True), marker="o", linestyle="none")
        axis.axhline(0, **_ZERO_LINE)
        for value in (-limit, limit):
            axis.axhline(value, color="red", linestyle="--", linewidth=0.7)
        axis.set_title(name)
        axis.set_ylabel("candidate - baseline")
    np.atleast_1d(axes)[-1].set_xlabel("Off-axis angle (deg)")
    figure.suptitle(title)
    figure.tight_layout()
    pdf_pages.add(figure)
