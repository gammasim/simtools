"""Overlay the products of all sources of one science test in one figure.

Every function takes ``sources``, an ordered mapping of source label to product paths (a
missing source maps to an empty tuple), and the output PNG path. The first available source
is the reference of the ratio panels; its own ratio of one is not drawn. Ratio panels scale
to the ratios shown (at least +-1 %) and clip ratios outside 0.8-1.2 to the panel edge. Each
function returns the written figure (or ``None`` when no source has data) and a table of key
numbers, one row per source.
"""

import json
from pathlib import Path

import astropy.units as u
import numpy as np
import yaml
from astropy.table import Table

from simtools.io import science_products
from simtools.visualization.matplotlib_backend import pyplot as plt

_COLORS = ("#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c", "#9467bd")
_MEASURED_COLOR = "black"
_RATIO_LIMITS = (0.8, 1.2)
_MIN_RATIO_SPREAD = 0.01
_DPI = 110
_FLASHER_PHOTONS = "Flasher photons per pixel"
_PANEL_HEIGHTS = (3.0, 1.3)
# Pulse-timing columns of the flasher response summary and their axis labels.
_TIMING_LABELS = {
    "rise_time_ns": "Rise time",
    "fall_time_ns": "Fall time",
    "mean_time_ns": "Mean time",
    "fwhm_ns": "FWHM",
}
# Timing is shown only where the mean charge exceeds this many times the median pedestal noise of
# the charge (``adc_sum_noise``) of the channel; the flasher response comparison uses the same cut.
NOISE_SIGMA = 5.0


def _color(index):
    return _COLORS[index % len(_COLORS)]


def _first(paths, suffix=None, contains=None):
    """Return the first path with the given suffix and name fragment."""
    for path in paths:
        path = Path(path)
        if suffix and path.suffix != suffix:
            continue
        if contains and contains not in path.name:
            continue
        return path
    return None


def _figure(columns, ratio=True, *, groups=1, timing_rows=0):
    """Stack value and optional ratio panels above any timing rows."""
    heights = (_PANEL_HEIGHTS if ratio else (3.0,)) * groups + (2.0,) * timing_rows
    return plt.subplots(
        len(heights),
        columns,
        figsize=(5.2 * columns, sum(heights) + 0.6),
        squeeze=False,
        sharex="col" if groups == 1 else False,
        gridspec_kw={"height_ratios": heights},
    )


def _ratio_axis(axis, reference, label):
    """Label a ratio panel and scale it to its ratios: at least +-1 %, at most the clip limits."""
    values = [np.asarray(line.get_ydata(), float) for line in axis.get_lines()]
    values = np.concatenate(values) if values else np.ones(1)
    values = values[np.isfinite(values)]
    deviation = float(np.max(np.abs(values - 1.0))) if values.size else 0.0
    spread = min(max(1.2 * deviation, _MIN_RATIO_SPREAD), _RATIO_LIMITS[1] - 1.0)
    axis.set_ylim(1.0 - spread, 1.0 + spread)
    axis.axhline(1.0, color=_MEASURED_COLOR, linewidth=0.8)
    axis.set_ylabel(f"ratio to\n{reference}" if reference else "ratio")
    axis.set_xlabel(label)
    axis.grid(alpha=0.3)


def _save(figure, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=_DPI)
    plt.close(figure)
    return output


def _common_points(x_ref, y_ref, x, y):
    """Return the points of ``x`` that the reference also covers, with the reference there."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x_ref = np.asarray(x_ref, float)
    common = np.isin(x, x_ref)
    if not common.any():
        return x[common], y[common], y[common]
    return x[common], y[common], np.interp(x[common], x_ref, np.asarray(y_ref, float))


def _ratio(x_ref, y_ref, x, y):
    """Return ``y / y_ref`` at the points of ``x`` that the reference also covers."""
    x, y, reference = _common_points(x_ref, y_ref, x, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x, np.where(reference != 0, y / reference, np.nan)


def _clip(values):
    """Clip ratios to the panel so that large deviations stay visible at the edge."""
    return np.clip(values, *_RATIO_LIMITS)


def _read_tables(sources, contains=None, reader=Table.read):
    tables = {}
    for label, paths in sources.items():
        path = _first(paths, ".ecsv", contains)
        if path is not None:
            tables[label] = reader(path)
    return tables


def _finite(value, digits=4):
    value = float(value)
    return None if not np.isfinite(value) else float(f"{value:.{digits}g}")


_OPTICS_PANELS = (("d80", "D80 (cm)"), ("eff_area", "Effective area (m$^2$)"))


def plot_optics(sources, output):
    """Plot D80 and effective area against off-axis angle (east and north directions).

    Parameters
    ----------
    sources : dict
        Source label mapped to ray-tracing tables (``ray_tracing_*.ecsv``).
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources, reader=science_products.read_optics_file)
    if not tables:
        return None, []
    figure, axes = _figure(len(_OPTICS_PANELS))
    for column, (key, unit) in enumerate(_OPTICS_PANELS):
        _plot_offset_panel(axes[0][column], axes[1][column], tables, key, list(tables))
        axes[0][column].set_ylabel(unit)
        axes[0][column].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    rows = [_optics_numbers(label, table) for label, table in tables.items()]
    return _save(figure, output), rows


def _direction(table, direction, key):
    """Return finite measurements along the requested axis ordered by offset."""
    points = sorted(
        (offset[direction], row[key])
        for offset, row in table.items()
        if not offset[1 - direction] and np.isfinite(row[key])
    )
    return np.asarray(points, dtype=float).reshape(-1, 2).T


def _mean_at(table, key, angle):
    values = [
        row[key]
        for offset, row in table.items()
        if np.isclose(np.hypot(*offset), angle) and np.isfinite(row[key])
    ]
    return _finite(np.mean(values)) if values else None


def _optics_numbers(label, table):
    on_axis = table.get((0, 0), {})
    edge = max(np.hypot(*offset) for offset in table)
    return {
        "Source": label,
        "D80 on-axis (cm)": _finite(on_axis.get("d80", np.nan)),
        f"D80 at {edge:g} deg (cm)": _mean_at(table, "d80", edge),
        "Eff. area on-axis (m2)": _finite(on_axis.get("eff_area", np.nan)),
        "Eff. focal length at 1 deg (cm)": _mean_at(table, "eff_flen", 1.0),
    }


_EXTRAS_PREFIX = "optics_extras_"
_EXTRAS_PANELS = (
    ("d68", "D68 (cm)"),
    ("time_rms", "Arrival-time RMS (ns)"),
    ("time_delay", "Arrival-time delay to on-axis (ns)"),
    ("incidence_focal_mean", "Mean focal incidence angle (deg)"),
)


def plot_optics_with_extras(sources, output):
    """Plot the optics scan, with D68, arrival times and incidence angles if available.

    Parameters
    ----------
    sources : dict
        Source label mapped to ray-tracing and ``optics_extras_*.ecsv`` tables.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    scans = {
        label: [path for path in paths if not Path(path).name.startswith(_EXTRAS_PREFIX)]
        for label, paths in sources.items()
    }
    extras = _read_tables(
        sources, contains=_EXTRAS_PREFIX, reader=science_products.read_optics_extras_file
    )
    tables = _read_tables(scans, reader=science_products.read_optics_file)
    if not extras or not tables:
        return plot_optics(scans, output)

    panels = (*_OPTICS_PANELS, *_EXTRAS_PANELS)
    figure, axes = plt.subplots(
        4, 3, figsize=(16, 10), sharex="col", gridspec_kw={"height_ratios": (3, 1.3, 3, 1.3)}
    )
    labels = list(sources)
    for index, (key, title) in enumerate(panels):
        row, column = 2 * (index // 3), index % 3
        data = tables if index < len(_OPTICS_PANELS) else extras
        _plot_offset_panel(axes[row][column], axes[row + 1][column], data, key, labels)
        axes[row][column].set_ylabel(title)
        axes[row][column].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    rows = [_optics_numbers(label, table) for label, table in tables.items()]
    for row in rows:
        row.update(_extras_numbers(extras.get(row["Source"], {})))
    return _save(figure, output), rows


def _plot_offset_panel(values, comparison, tables, key, labels):
    """Plot one quantity per source and its ratio (delay: difference) to the first source."""
    tables = {
        label: table for label, table in tables.items() if all(key in row for row in table.values())
    }
    reference = next(iter(tables), None)
    difference = key == "time_delay"
    for label, table in tables.items():
        color = _color(labels.index(label))
        for direction, (name, style) in enumerate((("east", "-"), ("north", "--"))):
            x, y = _direction(table, direction, key)
            values.plot(x, y, style, marker="o", color=color, label=f"{label} ({name})")
            if label == reference:
                continue
            rx, ry = _direction(tables[reference], direction, key)
            if difference:
                _plot_delay_difference(comparison, rx, ry, x, y, style, color)
            else:
                xr, ratio = _ratio(rx, ry, x, y)
                comparison.plot(xr, _clip(ratio), style, marker="o", color=color)
    if difference:
        comparison.set_ylabel(f"minus\n{reference} (ns)")
        comparison.set_xlabel("Off-axis angle (deg)")
        comparison.grid(alpha=0.3)
    else:
        _ratio_axis(comparison, reference, "Off-axis angle (deg)")


def _plot_delay_difference(axis, rx, ry, x, y, style, color):
    offsets, delay, reference = _common_points(rx, ry, x, y)
    if offsets.size:
        axis.plot(offsets, delay - reference, style, color=color)


def _extras_numbers(table):
    on_axis = table.get((0, 0), {})
    edge = max((np.hypot(*offset) for offset in table), default=0.0)
    numbers = {
        "D68 on-axis (cm)": _finite(on_axis.get("d68", np.nan)),
        "Time RMS on-axis (ns)": _finite(on_axis.get("time_rms", np.nan)),
    }
    if table and all("time_delay" in row for row in table.values()):
        numbers[f"Delay at {edge:g} deg (ns)"] = _mean_at(table, "time_delay", edge)
    for surface in ("focal", "primary", "secondary"):
        for statistic, name in (("mean", "Incidence"), ("rms", "Incidence RMS")):
            key = f"incidence_{surface}_{statistic}"
            if key in on_axis:
                numbers[f"{name} on {surface} on-axis (deg)"] = _finite(on_axis[key])
    return numbers


def plot_throughput(sources, output):
    """Plot the total telescope efficiency against wavelength and list the summary values.

    Parameters
    ----------
    sources : dict
        Source label mapped to the throughput summary (``.yml``) and spectra (``.ecsv``).
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    rows = []
    for label, data in _summaries(sources):
        row = {"Source": label}
        for key, name in (
            ("tel_eff", "Telescope efficiency"),
            ("cam_eff", "Camera efficiency"),
            ("reflectivity", "Mirror reflectivity"),
            ("tot_sens", "Cherenkov/sqrt(NSB)"),
        ):
            row[name] = _finite(data.get(key, {}).get("value", np.nan))
        rows.append(row)
    tables = _read_tables(sources, contains="shower")
    if not tables:
        return None, rows
    axis = _draw_spectra(tables, "wl", [("eff", "-", "")], cutoff=0.01)
    ylabel = "Total efficiency, no atmosphere"
    return _save_spectra(axis, ylabel, output), rows


def _summaries(sources):
    for label, paths in sources.items():
        path = _first(paths, ".yml", "summary")
        if path is not None:
            yield label, yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def plot_mirror_structure(sources, output):
    """Plot the mirror reflectivity against wavelength and list the model values.

    Measured mean reflectivities are drawn as horizontal lines over their wavelength range.

    Parameters
    ----------
    sources : dict
        Source label mapped to the summary (``.yml``) and reflectivity table (``.ecsv``).
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    rows, measurements, limits = _mirror_numbers(sources)
    tables = _read_tables(sources, contains="reflectivity")
    if not tables:
        return None, rows
    components = [("reflectivity", "-", ""), ("secondary_reflectivity", "--", " (secondary)")]
    axis = _draw_spectra(tables, "wavelength", components, optional=True)
    for (name, value), style in zip(measurements.items(), ("-.", ":"), strict=False):
        axis.hlines(
            value,
            *limits,
            color=_MEASURED_COLOR,
            linestyle=style,
            label=f"measured {name} (mean)",
        )
    return _save_spectra(axis, "Mirror reflectivity", output), rows


def _mirror_numbers(sources):
    """Return model values and measurements with their wavelength range."""
    rows, measurements, limits = [], {}, None
    for label, data in _summaries(sources):
        row = {"Source": label}
        for name, metric in data.get("metrics", {}).items():
            unit = metric.get("unit")
            column = f"{name} ({unit})" if unit not in ("", "1", None) else name
            row[column] = _finite(metric["value"])
        rows.append(row)
        if data.get("measurements"):
            measurements, limits = data["measurements"], data["wavelength_range_nm"]
    return rows, measurements, limits


def _draw_spectra(tables, x, components, *, cutoff=None, optional=False):
    """Plot spectra and ratios above an optional fraction of each component's peak."""
    _, axes = _figure(1)
    axis, ratio_axis = axes[:, 0]
    reference_label, reference = next(iter(tables.items()))
    for index, (label, table) in enumerate(tables.items()):
        color = _color(index)
        wavelength = np.asarray(table[x], float)
        for name, style, suffix in components:
            if optional and name not in table.colnames:
                continue
            values = np.asarray(table[name], float)
            axis.plot(wavelength, values, style, color=color, label=f"{label}{suffix}")
            if index == 0 or name not in reference.colnames:
                continue
            selected = slice(None) if cutoff is None else values > cutoff * values.max()
            xr, ratio = _ratio(
                reference[x], reference[name], wavelength[selected], values[selected]
            )
            ratio_axis.plot(xr, _clip(ratio), style, color=color)
    _ratio_axis(ratio_axis, reference_label, "Wavelength (nm)")
    return axis


def _save_spectra(axis, ylabel, output):
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    return _save(axis.figure, output)


def _max_transmission_deviation(table):
    deviation = np.abs(
        np.asarray(table["transmission"], float) - np.asarray(table["reference"], float)
    )
    return _finite(np.max(deviation), 2)


def plot_telescope_transmission(sources, output):
    """Plot the telescope transmission against off-axis angle.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``telescope_transmission.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources, contains="telescope_transmission")
    if not tables:
        return None, []
    figure, axes = _figure(1)
    reference = next(iter(tables))
    rows = []
    for index, (label, table) in enumerate(tables.items()):
        x = np.asarray(table["off_axis_angle"], float)
        y = np.asarray(table["transmission"], float)
        axes[0][0].plot(x, y, marker="o", color=_color(index), label=label)
        if label != reference:
            xr, ratio = _ratio(
                tables[reference]["off_axis_angle"], tables[reference]["transmission"], x, y
            )
            axes[1][0].plot(xr, _clip(ratio), marker="o", color=_color(index))
        rows.append(
            {
                "Source": label,
                "On axis": _finite(y[0]),
                f"At {x[-1]:g} deg": _finite(y[-1]),
                "Max. deviation from expectation": _max_transmission_deviation(table),
            }
        )
    axes[0][0].set_ylabel("Telescope transmission")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], reference, "Off-axis angle (deg)")
    return _save(figure, output), rows


_ATMOSPHERE_PANELS = (
    ("flat", "wavelength", "Wavelength (nm)"),
    ("flat", "emission_altitude", "Emission altitude (m a.s.l.)"),
    ("flat", "zenith_angle", "Zenith (deg)"),
    ("curved", "zenith_angle", "Zenith (deg), CURVED"),
)
_LINE_STYLES = ("-", "--", ":", "-.")


def _atmosphere_slice(table, curvature, variable):
    """Vary one coordinate around the same reference point in every panel."""
    selected = np.asarray(table["curvature"], str) == curvature
    for column, value in (("wavelength", 400), ("emission_altitude", 10000), ("zenith_angle", 20)):
        if column != variable:
            selected &= np.isclose(np.asarray(table[column], float), value)
    return (
        np.asarray(table[variable], float)[selected],
        np.asarray(table["transmission"], float)[selected],
    )


def plot_atmospheric_transmission(sources, output):
    """Plot the atmospheric transmission to each telescope of a site.

    Parameters
    ----------
    sources : dict
        Source label mapped to the ``atmospheric_transmission.ecsv`` of each telescope (in a
        directory named after the telescope).
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = {
        label: {Path(path).parent.name: Table.read(path) for path in paths}
        for label, paths in sources.items()
        if paths
    }
    if not tables:
        return None, []
    figure, axes = _figure(len(_ATMOSPHERE_PANELS))
    reference = next(iter(tables))
    telescopes = sorted({name for by_name in tables.values() for name in by_name})
    rows = []
    for index, (label, by_name) in enumerate(tables.items()):
        for telescope, table in by_name.items():
            style = _LINE_STYLES[telescopes.index(telescope) % len(_LINE_STYLES)]
            for column, (curvature, variable, _) in enumerate(_ATMOSPHERE_PANELS):
                x, y = _atmosphere_slice(table, curvature, variable)
                axes[0][column].plot(
                    x, y, style, color=_color(index), label=f"{label}, {telescope}"
                )
                if label == reference or telescope not in tables[reference]:
                    continue
                rx, ry = _atmosphere_slice(tables[reference][telescope], curvature, variable)
                xr, ratio = _ratio(rx, ry, x, y)
                axes[1][column].plot(xr, _clip(ratio), style, color=_color(index))
            rows.append(_atmosphere_numbers_row(label, telescope, table))
    for column, (*_, axis_label) in enumerate(_ATMOSPHERE_PANELS):
        axes[0][column].grid(alpha=0.3)
        _ratio_axis(axes[1][column], reference, axis_label)
    axes[0][0].set_ylabel("Transmission")
    axes[0][0].legend(fontsize=7)
    return _save(figure, output), rows


def _atmosphere_numbers_row(label, telescope, table):
    row = {"Source": label, "Telescope": telescope}
    for curvature in ("flat", "curved"):
        zenith, values = _atmosphere_slice(table, curvature, "zenith_angle")
        value = values[np.isclose(zenith, 65)]
        row[f"400 nm, 10 km, 65 deg, {curvature}"] = _finite(value[0]) if value.size else None
    row["Max. deviation from expectation"] = _max_transmission_deviation(table)
    return row


def plot_pedestals(sources, output):
    """Plot the pixel distributions of the pedestal RMS for high and low gain.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``pedestal_summary.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources, reader=science_products.read_summary)
    if not tables:
        return None, []
    gains = sorted({gain for table in tables.values() for gain in table})
    figure, axes = _figure(len(gains), ratio=False)
    rows = []
    for index, (label, table) in enumerate(tables.items()):
        row = {"Source": label}
        for column, gain in enumerate(gains):
            if gain not in table:
                row[f"{gain} median pedestal"] = row[f"{gain} median RMS"] = None
                continue
            _, mean, rms = table[gain]
            axes[0][column].hist(
                rms, bins=50, histtype="step", color=_color(index), label=label, linewidth=1.4
            )
            axes[0][column].set_xlabel(f"Pedestal RMS per pixel, {gain} (counts)")
            row[f"{gain} median pedestal"] = _finite(np.median(mean))
            row[f"{gain} median RMS"] = _finite(np.median(rms))
        rows.append(row)
    for axis in axes[0]:
        axis.set_ylabel("Pixels")
        axis.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    return _save(figure, output), rows


def plot_flasher_response(sources, output):
    """Plot the mean pixel charge and pulse timing against flasher intensity per gain.

    The timing panels are drawn if a source has pulse-timing columns; sources without them
    are not shown there.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``flasher_response_summary.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources)
    if not tables:
        return None, []
    gains = ("HG", "LG")
    timing = any(set(_TIMING_LABELS) <= set(table.colnames) for table in tables.values())
    quantities = tuple(_TIMING_LABELS) if timing else ()
    figure, axes = _figure(len(gains), timing_rows=len(quantities))
    reference = next(iter(tables))
    rows = []
    for index, label in enumerate(tables):
        rows.append(_plot_charges(axes, tables, label, index, gains))
    for column, gain in enumerate(gains):
        axes[0][column].set_xscale("log")
        axes[0][column].set_yscale("log")
        axes[0][column].set_ylabel(f"Mean charge {gain} (counts)")
        axes[0][column].grid(alpha=0.3)
        _ratio_axis(axes[1][column], reference, _FLASHER_PHOTONS)
        _plot_timing(axes[2:, column], tables, gain, quantities)
    axes[0][0].legend(fontsize=7)
    return _save(figure, output), rows


def _plot_charges(axes, tables, label, index, gains):
    """Plot the charge and ratio of one source and return its row of key numbers."""
    table = tables[label]
    reference = next(iter(tables))
    row = {"Source": label}
    for column, gain in enumerate(gains):
        x, y, error = _charges(table, gain)
        if not x.size:
            continue
        axes[0][column].errorbar(
            x, y, yerr=error, marker="o", color=_color(index), label=label, capsize=2
        )
        rx, ry, _ = _charges(tables[reference], gain)
        xr, ratio = _ratio(rx, ry, x, y)
        if label != reference:
            axes[1][column].plot(xr, _clip(ratio), marker="o", color=_color(index))
        row[f"{gain} charge at {x[-1]:.0e} ph"] = _finite(y[-1])
        if label != reference and ratio.size:
            row[f"{gain} ratio at {xr[-1]:.0e} ph"] = _finite(ratio[-1], 3)
    return row


def _above_noise(table):
    """Return the rows of one channel whose mean charge passes the noise cut.

    The cut is NOISE_SIGMA times the median finite ``adc_sum_noise`` of the channel; without
    finite noise no row passes.
    """
    if "adc_sum_noise" not in table.colnames:
        return table
    charge = u.Quantity(table["adc_sum"], u.ct).value
    noise = u.Quantity(table["adc_sum_noise"], u.ct).value
    finite = noise[np.isfinite(noise)]
    if not finite.size:
        return table[:0]
    return table[charge > NOISE_SIGMA * np.median(finite)]


def _plot_timing(axes, tables, gain, quantities):
    """Plot the pulse timing of pixel 0 against intensity, one panel per quantity.

    Intensities with a mean charge below the noise cut (see ``NOISE_SIGMA``) are not shown.
    """
    for axis, name in zip(axes, quantities, strict=True):
        for index, (label, table) in enumerate(tables.items()):
            if name not in table.colnames:
                continue
            selected = _above_noise(_pixel_rows(table, gain))
            order = np.argsort(np.asarray(selected["illumination"], float))
            axis.plot(
                np.asarray(selected["illumination"], float)[order],
                u.Quantity(selected[name], u.ns).value[order],
                marker="o",
                color=_color(index),
                label=label,
            )
        axis.set_ylabel(f"{_TIMING_LABELS[name]} {gain} (ns)")
        axis.set_xlabel(_FLASHER_PHOTONS)
        axis.grid(alpha=0.3)


def _pixel_rows(table, gain):
    """Return the rows of pixel 0 (the lowest pixel ID) for one gain."""
    selected = (np.asarray(table["gain"]).astype(str) == gain) & (
        np.asarray(table["pixel"]) == np.min(table["pixel"])
    )
    return table[selected]


def _charges(table, gain):
    """Return intensities, mean charge and its error of pixel 0 for one gain."""
    selected = _pixel_rows(table, gain)
    x = np.asarray(selected["illumination"], float)
    y = np.asarray(selected["adc_sum"], float)
    counts = np.maximum(np.asarray(selected["event_count"], float), 1)
    error = np.asarray(selected["adc_sum_std"], float) / np.sqrt(counts)
    order = np.argsort(x)
    return x[order], y[order], error[order]


def plot_bias_curves(sources, output):
    """Plot NSB and proton trigger rates against the discriminator threshold.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``bias_curve.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources)
    if not tables:
        return None, []
    figure, axes = _figure(1)
    reference = next(iter(tables))
    rows = []
    for index, (label, table) in enumerate(tables.items()):
        threshold = np.asarray(table["threshold"], float)
        for column, style in (("NSB rate (Hz)", "-"), ("Proton rate (Hz)", "--")):
            axes[0][0].plot(
                threshold,
                table[column],
                style,
                marker="o",
                color=_color(index),
                label=f"{label}, {column.split()[0]}",
            )
            if label == reference:
                continue
            xr, ratio = _ratio(
                tables[reference]["threshold"], tables[reference][column], threshold, table[column]
            )
            axes[1][0].plot(xr, _clip(ratio), style, marker="o", color=_color(index))
        rows.append(
            {
                "Source": label,
                "Thresholds": len(table),
                f"NSB rate at {threshold.min():g} (Hz)": _finite(table["NSB rate (Hz)"][0]),
                f"Proton rate at {threshold.min():g} (Hz)": _finite(table["Proton rate (Hz)"][0]),
            }
        )
    axes[0][0].set_yscale("log")
    axes[0][0].set_ylabel("Trigger rate (Hz)")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], reference, "Discriminator threshold")
    return _save(figure, output), rows


def plot_cumulative_psf(sources, output):
    """Plot the simulated cumulative PSF of each source and the measured curve.

    Parameters
    ----------
    sources : dict
        Source label mapped to the cumulative PSF table (``*cumulative_psf.ecsv`` with
        columns ``radius``, ``measured`` and ``simulated``).
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources, contains="cumulative")
    if not tables:
        return None, []
    figure, axes = _figure(1)
    measured = next(iter(tables.values()))
    radius = np.asarray(measured["radius"], float)
    axes[0][0].plot(radius, measured["measured"], "o", color=_MEASURED_COLOR, label="measured")
    rows = [
        {
            "Source": "measured",
            "Radius of 80 % containment (cm)": _containment(radius, measured["measured"]),
        }
    ]
    for index, (label, table) in enumerate(tables.items()):
        x, y = np.asarray(table["radius"], float), np.asarray(table["simulated"], float)
        axes[0][0].plot(x, y, color=_color(index), label=label)
        xr, ratio = _ratio(radius, measured["measured"], x, y)
        axes[1][0].plot(xr, _clip(ratio), color=_color(index))
        rows.append({"Source": label, "Radius of 80 % containment (cm)": _containment(x, y)})
    axes[0][0].set_ylabel("Cumulative PSF")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], "measured", "Radius (cm)")
    return _save(figure, output), rows


def _containment(radius, cumulative, fraction=0.8):
    cumulative = np.asarray(cumulative, float)
    return _finite(np.interp(fraction * cumulative.max(), cumulative, np.asarray(radius, float)))


def atmosphere_numbers(sources, output=None):
    """Return the atmosphere comparison of each source and plot its synthetic variants.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``atmosphere_summary.json`` and, if written,
        ``atmosphere_variants.ecsv``.
    output : pathlib.Path or None
        Figure file of the synthetic variants.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers, one per compared atmosphere and
        synthetic variant.
    """
    rows = []
    for label, paths in sources.items():
        path = _first(paths, ".json")
        if path is None:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        for item in summary.get("atmospheres", []):
            difference = item.get("transmission_difference", {})
            rows.append(
                {
                    "Source": label,
                    "Atmosphere": item.get("label"),
                    "Profile version": item.get("profile_version"),
                    "Transmission version": item.get("transmission_version"),
                    "Observation level (km)": item.get("observation_level_km"),
                    "Max. transmission difference": difference.get("max_absolute_difference"),
                }
            )
        for name, values in summary.get("synthetic_tables", {}).items():
            rows.append(
                {
                    "Source": label,
                    "Atmosphere": name.replace("_", " and "),
                    "Max. transmission difference": _finite(values["max_transmission_difference"]),
                }
            )
    if output is None:
        return None, rows
    return _plot_atmosphere_variants(sources, output), rows


def _plot_atmosphere_variants(sources, output):
    """Plot the transmission of the synthetic variants and their ratio to the model table."""
    tables = _read_tables(sources, contains="atmosphere_variants")
    if not tables:
        return None
    figure, axes = _figure(1)
    reference_label, reference = next(iter(tables.items()))
    styles = {"reference": "-", "aerosol_volcanic": "--", "layer": ":"}
    for index, (label, table) in enumerate(tables.items()):
        wavelength = np.asarray(table["wavelength"], float)
        for name, style in styles.items():
            values = np.asarray(table[name], float)
            axes[0][0].plot(wavelength, values, style, color=_color(index), label=f"{label} {name}")
            if name != "reference" or index:
                x, ratio = _ratio(
                    reference["wavelength"], reference["reference"], wavelength, values
                )
                axes[1][0].plot(x, _clip(ratio), style, color=_color(index))
    axes[0][0].set_ylabel("Transmission to top of atmosphere")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], f"{reference_label} model", "Wavelength (nm)")
    return _save(figure, output)


def plot_site_checks(sources, output):
    """Return the recorded site checks and plot the extinction comparison with Patat et al.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``site_checks.json``.
    output : pathlib.Path
        Figure file (written only for sites with an extinction measurement).

    Returns
    -------
    tuple
        Figure path or ``None``, and one row per source and check.
    """
    rows, spectra = [], {}
    for label, paths in sources.items():
        path = _first(paths, ".json")
        if path is None:
            continue
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.get("extinction"):
            spectra[label] = content["extinction"]
        rows.extend(_site_check_row(label, check) for check in content["checks"])
    if not spectra:
        return None, rows
    return _save(_plot_extinction(spectra), output), rows


def _site_check_row(label, check):
    limit = None
    if check["tolerance"] is not None:
        limit = f"{check['expected']:g} +- {check['tolerance']:g}"
    return {
        "Source": label,
        "Check": check["check"].replace("_", " "),
        "Quantity": check["quantity"],
        "Value": f"{check['value']:.5g} {check['unit']}".strip(),
        "Limit": limit,
        "Within": {True: "yes", False: "no", None: None}[check["within"]],
    }


def _plot_extinction(spectra):
    """Plot the model extinction of each source against the Patat measurement."""
    figure, axes = _figure(1)
    for index, (label, spectrum) in enumerate(spectra.items()):
        x = [row["wavelength"] for row in spectrum]
        y = [row["model"] for row in spectrum]
        axes[0][0].plot(x, y, marker="o", color=_color(index), label=label)
        patat = [row["patat"] for row in spectrum]
        axes[0][0].plot(x, patat, "x", color=_color(index), label=f"Patat et al. 2011 ({label})")
        xr, ratio = _ratio(x, patat, x, y)
        axes[1][0].plot(xr, _clip(ratio), marker="o", color=_color(index))
    axes[0][0].set_ylabel("Vertical extinction (mag)")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], "Patat", "Wavelength (nm)")
    return figure


# Panel title, table column, gain (None: gain-switched if present, else high gain), y scale.
_CAMERA_PANELS = (
    ("Trigger fraction", "trigger_fraction", "HG", "linear"),
    ("Charge, gain-switched (counts)", "charge", None, "log"),
    ("Charge, high gain (counts)", "charge", "HG", "log"),
    ("Charge, low gain (counts)", "charge", "LG", "log"),
    ("Pixel-to-pixel charge spread", "pixel_spread", None, "log"),
    ("Saturated pixel fraction (HG)", "saturated_fraction", "HG", "linear"),
    ("Camera charge resolution", "resolution", None, "log"),
)
_CAMERA_COLUMNS = 3


def plot_flasher_camera(sources, output):
    """
    Plot the camera-wide response against flasher intensity.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``flasher_camera_summary.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = _read_tables(sources, contains=science_products.FLASHER_CAMERA_SUMMARY)
    if not tables:
        return None, []
    groups = (len(_CAMERA_PANELS) + _CAMERA_COLUMNS - 1) // _CAMERA_COLUMNS
    figure, axes = _figure(_CAMERA_COLUMNS, groups=groups)
    reference = next(iter(tables))
    for number, (title, column, gain, scale) in enumerate(_CAMERA_PANELS):
        line, position = divmod(number, _CAMERA_COLUMNS)
        value, ratio = axes[2 * line][position], axes[2 * line + 1][position]
        _plot_quantity(value, ratio, tables, column, gain)
        value.set_xscale("log")
        ratio.set_xscale("log")
        if any(np.any(np.asarray(item.get_ydata(), float) > 0) for item in value.get_lines()):
            value.set_yscale(scale)
        value.set_ylabel(title)
        value.grid(alpha=0.3)
        _ratio_axis(ratio, reference, _FLASHER_PHOTONS)
    for number in range(len(_CAMERA_PANELS), groups * _CAMERA_COLUMNS):
        line, position = divmod(number, _CAMERA_COLUMNS)
        axes[2 * line][position].axis("off")
        axes[2 * line + 1][position].axis("off")
    axes[0][0].legend(fontsize=7)
    rows = [_camera_numbers(label, table) for label, table in tables.items()]
    return _save(figure, output), rows


def _plot_quantity(value, ratio, tables, column, gain):
    """Plot one quantity of every source and its ratio to the first source."""
    reference = None
    for index, (label, table) in enumerate(tables.items()):
        x, y = _series(table, column, gain)
        value.plot(x, y, marker="o", color=_color(index), label=label)
        if reference is None:
            reference = (x, y)
            continue
        xr, values = _ratio(*reference, x, y)
        ratio.plot(xr, _clip(values), marker="o", color=_color(index))


def _series(table, column, gain):
    """Return intensities and finite values of one column and gain, ordered by intensity."""
    gains = np.asarray(table["gain"]).astype(str)
    if gain is None:
        gain = science_products.SWITCHED_GAIN if science_products.SWITCHED_GAIN in gains else "HG"
    selected = table[gains == gain]
    x = np.asarray(selected["illumination"], float)
    y = np.asarray(selected[column], float)
    keep = np.isfinite(y)
    order = np.argsort(x[keep])
    return x[keep][order], y[keep][order]


def _camera_numbers(label, table):
    """Return the key numbers of one source."""
    photons, fraction = _series(table, "trigger_fraction", "HG")
    triggering = photons[fraction >= 0.5]
    _, charge = _series(table, "charge", None)
    _, spread = _series(table, "pixel_spread", None)
    _, saturated = _series(table, "saturated_fraction", "HG")
    return {
        "Source": label,
        "Lowest intensity with >= 50 % triggers (ph)": (
            _finite(triggering[0]) if triggering.size else None
        ),
        "Charge at highest intensity (ct)": _finite(charge[-1]) if charge.size else None,
        "Pixel spread at highest intensity": _finite(spread[-1], 3) if spread.size else None,
        "Largest saturated fraction": _finite(saturated.max(), 3) if saturated.size else None,
    }


def plot_single_pe(sources, output):
    """
    Plot the pixel charge spectra at the single-pe intensity closest to 0.1 pe per pixel.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``flasher_camera_summary.ecsv`` and
        ``flasher_spe_spectrum.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    summaries = _read_tables(sources, contains=science_products.FLASHER_CAMERA_SUMMARY)
    spectra = _read_tables(sources, contains=science_products.FLASHER_SPE_SPECTRUM)
    selected = {}
    rows = []
    for label, table in summaries.items():
        row = _single_pe_row(table)
        if row is None or label not in spectra:
            continue
        spectrum = spectra[label]
        keep = (np.asarray(spectrum["illumination"], float) == row["illumination"]) & (
            np.asarray(spectrum["gain"]).astype(str) == "HG"
        )
        selected[label] = (
            np.asarray(spectrum["charge"], float)[keep],
            np.asarray(spectrum["density"], float)[keep],
        )
        rows.append(
            {
                "Source": label,
                _FLASHER_PHOTONS: _finite(row["illumination"]),
                "Photoelectrons per pixel": _finite(row["photoelectrons"], 3),
                "Charge per photoelectron (ct)": _finite(row["charge_per_pe"]),
                "Pedestal noise (ct)": _finite(row["charge_noise"], 3),
            }
        )
    if not selected:
        return None, []
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(7.0, 4.9),
        sharex=True,
        gridspec_kw={"height_ratios": (3.0, 1.3)},
    )
    reference = next(iter(selected))
    for index, (label, (charge, density)) in enumerate(selected.items()):
        axes[0].plot(charge, density, color=_color(index), label=label)
        if label != reference:
            base = np.interp(charge, *selected[reference], left=np.nan, right=np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                axes[1].plot(charge, _clip(density / base), color=_color(index))
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Pixel charge density (HG)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    _ratio_axis(axes[1], reference, "Pixel charge (counts)")
    return _save(figure, output), rows


def _single_pe_row(table):
    """Return the HG row closest to 0.1 pe per pixel that has a single-pe charge (or None)."""
    rows = [row for row in table if str(row["gain"]) == "HG" and np.isfinite(row["charge_per_pe"])]
    return min(rows, key=lambda row: abs(np.log(row["photoelectrons"] / 0.1)), default=None)
