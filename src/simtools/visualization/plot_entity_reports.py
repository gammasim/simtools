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


def _figure(rows, ratio=True):
    """Return a figure with value panels and, optionally, one ratio panel per column."""
    height = (3.0, 1.3) if ratio else (3.0,)
    figure, axes = plt.subplots(
        len(height),
        rows,
        figsize=(5.2 * rows, sum(height) + 0.6),
        squeeze=False,
        sharex="col",
        gridspec_kw={"height_ratios": height},
    )
    return figure, axes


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


def _ratio(x_ref, y_ref, x, y):
    """Return ``y / y_ref`` at the points of ``x`` that the reference also covers."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    common = np.isin(x, np.asarray(x_ref, float))
    if not common.any():
        return x[common], y[common]
    reference = np.interp(x[common], np.asarray(x_ref, float), np.asarray(y_ref, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return x[common], np.where(reference != 0, y[common] / reference, np.nan)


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
    panels = (("d80", "D80 (cm)"), ("eff_area", "Effective area (m$^2$)"))
    figure, axes = _figure(len(panels))
    reference = next(iter(tables))
    for index, (label, table) in enumerate(tables.items()):
        for column, (key, _) in enumerate(panels):
            for direction, (name, style) in enumerate((("east", "-"), ("north", "--"))):
                x, y = _direction(table, direction, key)
                axes[0][column].plot(
                    x,
                    y,
                    style,
                    marker="o",
                    color=_color(index),
                    label=f"{label} ({name})",
                )
                if label == reference:
                    continue
                rx, ry = _direction(tables[reference], direction, key)
                xr, ratio = _ratio(rx, ry, x, y)
                axes[1][column].plot(xr, _clip(ratio), style, marker="o", color=_color(index))
    for column, (_, unit) in enumerate(panels):
        axes[0][column].set_ylabel(unit)
        axes[0][column].grid(alpha=0.3)
        _ratio_axis(axes[1][column], reference, "Off-axis angle (deg)")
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
    for label, paths in sources.items():
        path = _first(paths, ".yml", "summary")
        if path is None:
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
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
    figure, axes = _figure(1)
    reference = next(iter(tables))
    for index, (label, table) in enumerate(tables.items()):
        wavelength, efficiency = np.asarray(table["wl"], float), np.asarray(table["eff"], float)
        axes[0][0].plot(wavelength, efficiency, color=_color(index), label=label)
        if label == reference:
            continue
        selected = efficiency > 0.01 * efficiency.max()
        xr, ratio = _ratio(
            tables[reference]["wl"],
            tables[reference]["eff"],
            wavelength[selected],
            efficiency[selected],
        )
        axes[1][0].plot(xr, _clip(ratio), color=_color(index))
    axes[0][0].set_ylabel("Total efficiency, no atmosphere")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], reference, "Wavelength (nm)")
    return _save(figure, output), rows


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
                "Max. deviation from expectation": _finite(
                    np.max(np.abs(y - np.asarray(table["reference"], float))), 2
                ),
            }
        )
    axes[0][0].set_ylabel("Telescope transmission")
    axes[0][0].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    _ratio_axis(axes[1][0], reference, "Off-axis angle (deg)")
    return _save(figure, output), rows


#: Panels of the atmospheric transmission figure: curvature, variable, fixed values, axis label.
_ATMOSPHERE_PANELS = (
    ("flat", "wavelength", {"emission_altitude": 10000, "zenith_angle": 20}, "Wavelength (nm)"),
    (
        "flat",
        "emission_altitude",
        {"wavelength": 400, "zenith_angle": 20},
        "Emission altitude (m a.s.l.)",
    ),
    ("flat", "zenith_angle", {"wavelength": 400, "emission_altitude": 10000}, "Zenith (deg)"),
    (
        "curved",
        "zenith_angle",
        {"wavelength": 400, "emission_altitude": 10000},
        "Zenith (deg), CURVED",
    ),
)
_LINE_STYLES = ("-", "--", ":", "-.")


def _atmosphere_slice(table, curvature, variable, fixed):
    """Return the transmission against one variable with the others fixed."""
    selected = np.asarray(table["curvature"]).astype(str) == curvature
    for column, value in fixed.items():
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
            for column, (curvature, variable, fixed, _) in enumerate(_ATMOSPHERE_PANELS):
                x, y = _atmosphere_slice(table, curvature, variable, fixed)
                axes[0][column].plot(
                    x, y, style, color=_color(index), label=f"{label}, {telescope}"
                )
                if label == reference or telescope not in tables[reference]:
                    continue
                rx, ry = _atmosphere_slice(tables[reference][telescope], curvature, variable, fixed)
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
        _, value = _atmosphere_slice(
            table,
            curvature,
            "zenith_angle",
            {"wavelength": 400, "emission_altitude": 10000, "zenith_angle": 65},
        )
        row[f"400 nm, 10 km, 65 deg, {curvature}"] = _finite(value[0]) if value.size else None
    deviation = np.abs(
        np.asarray(table["transmission"], float) - np.asarray(table["reference"], float)
    )
    row["Max. deviation from expectation"] = _finite(np.max(deviation), 2)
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
    figure, axes = _flasher_figure(len(gains), len(quantities))
    reference = next(iter(tables))
    rows = []
    for index, label in enumerate(tables):
        rows.append(_plot_charges(axes, tables, label, index, gains))
    for column, gain in enumerate(gains):
        axes[0][column].set_xscale("log")
        axes[0][column].set_yscale("log")
        axes[0][column].set_ylabel(f"Mean charge {gain} (counts)")
        axes[0][column].grid(alpha=0.3)
        _ratio_axis(axes[1][column], reference, "Flasher photons per pixel")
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


def _flasher_figure(columns, timing_rows):
    """Return a figure with charge, ratio and ``timing_rows`` panels per gain column."""
    if not timing_rows:
        return _figure(columns)
    height = (3.0, 1.3, *(2.0,) * timing_rows)
    return plt.subplots(
        len(height),
        columns,
        figsize=(5.2 * columns, sum(height) + 0.6),
        squeeze=False,
        sharex="col",
        gridspec_kw={"height_ratios": height},
    )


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
        axis.set_xlabel("Flasher photons per pixel")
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


def atmosphere_numbers(sources, _output=None):
    """Return the atmosphere comparison of each source as rows; no figure.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``atmosphere_summary.json``.

    Returns
    -------
    tuple
        ``None`` and rows of key numbers, one per compared atmosphere.
    """
    rows = []
    for label, paths in sources.items():
        path = _first(paths, ".json")
        if path is None:
            continue
        for item in json.loads(path.read_text(encoding="utf-8")).get("atmospheres", []):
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
    return None, rows
