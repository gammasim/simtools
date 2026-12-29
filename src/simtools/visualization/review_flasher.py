"""Render flasher response and event coverage for science-test review pages."""

import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.review_records import ReviewFigure, ReviewRenderResult, ReviewValue

_SUMMARY_NAME = "flasher_response_summary.ecsv"
_COMPARISON_NAME = "science-comparison.json"
_DC_PIXELS_NAME = "flasher_dc_pixels.ecsv"
_DC_SUMMARY_NAME = "flasher_dc_summary.json"
_GAINS = ("HG", "LG")


def render(section, destination):
    """Render charge, relative resolution, and event coverage for one review section."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    sides, dc_sides, comparisons = _inputs(section)
    coverage = _coverage_summary(sides) + _dc_coverage_summary(dc_sides)
    finding = _finding(sides, comparisons, dc_sides)
    figures = []
    if sides:
        output = destination / "flasher-response.png"
        panels = 4 if len(sides) == 2 else 3
        figure, axes = plt.subplots(panels, 1, figsize=(8, 2.8 * panels), sharex=True)
        try:
            _plot_sides(axes[:3], sides)
            if panels == 4:
                _plot_response_ratios(axes[3], sides)
            axes[-1].set_xlabel("Illumination [photons]")
            levels = sorted({float(x) for _, data in sides for x in data["illumination"]})
            if len(levels) <= 8:
                axes[-1].set_xticks(levels, [f"{n:,.0f}" for n in levels])
            figure.suptitle(f"Flasher response: {section.entity_name}")
            figure.tight_layout()
            figure.savefig(output, dpi=150)
        finally:
            plt.close(figure)
        figures.append(
            ReviewFigure(
                path=output,
                alt_text="Flasher charge, resolution and events by illumination.",
                caption="Error bars show charge dispersion. Counts shared by both gains "
                "are shown once per illumination.",
            ),
        )
    if any(isinstance(data, Table) for _, data in dc_sides):
        output = destination / "flasher-device-response.png"
        figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        try:
            _plot_dc_sides(axes, dc_sides)
            axes[-1].set_xlabel("Nominal DC illumination [GHz]")
            figure.suptitle(f"Calibration device response: {section.entity_name}")
            figure.tight_layout()
            figure.savefig(output, dpi=150)
        finally:
            plt.close(figure)
        figures.append(
            ReviewFigure(
                path=output,
                alt_text="Per-pixel DC-flasher baseline shifts and rate residuals by illumination.",
                caption=(
                    "Device response is shown only for explicitly associated DC-flasher products."
                ),
            )
        )
    return ReviewRenderResult(
        destination=destination,
        heading="Flasher response and event coverage",
        finding=finding,
        figures=tuple(figures),
        values=coverage,
        source_notes=tuple(
            f"{name} comparison: {data.get('status', 'status unavailable')}"
            for name, data in comparisons
        ),
    )


def _read_summary(path):
    table = Table.read(path, format="ascii.ecsv")
    required = {"illumination", "gain", "adc_sum", "adc_sum_std", "event_count"}
    missing = required - set(table.colnames)
    if missing:
        raise ValueError(f"Flasher summary {path} lacks columns: {', '.join(sorted(missing))}.")
    return table


def _read_dc_pixels(path):
    """Read documented per-pixel DC-flasher response measurements."""
    table = Table.read(path, format="ascii.ecsv")
    required = {"pixel_id", "nominal_rate_ghz", "baseline_shift_adc", "rate_residual_ghz"}
    missing = required - set(table.colnames)
    if missing:
        raise ValueError(f"DC flasher table {path} lacks columns: {', '.join(sorted(missing))}.")
    return table


def _read_dc_summary(path):
    """Read documented DC-flasher per-rate summary values."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("levels"), list):
        raise ValueError(f"DC flasher summary {path} must contain a levels list.")
    return data


def _read_comparison(path, entity_name):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Flasher comparison {path} must contain a JSON object.")
    return {"status": data.get("status"), "entity": data.get("comparisons", {}).get(entity_name)}


def _plot_sides(axes, sides):
    for side_name, table in sides:
        _plot_summary_side(axes, side_name, table)
    for axis, title, ylabel in zip(
        axes,
        ("Mean charge", "Relative charge resolution", "Recorded and expected events"),
        ("Charge [ADC samples]", "Standard deviation / |mean|", "Events"),
        strict=True,
    ):
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize="small")
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[2].set_xscale("log")


def _plot_summary_side(axes, side_name, table):
    pixel_values = sorted(set(map(int, table["pixel"]))) if "pixel" in table.colnames else [None]
    for gain in _GAINS:
        for pixel in pixel_values:
            rows = _select_rows(table, gain, pixel)
            if rows:
                _plot_gain_rows(axes, side_name, gain, pixel, rows)
    _plot_event_counts(axes[2], side_name, table)


def _plot_gain_rows(axes, side_name, gain, pixel, rows):
    label = f"{side_name} {gain}"
    if pixel is not None:
        label += f" pixel {pixel}"
    illumination = np.asarray([float(row["illumination"]) for row in rows])
    charge = np.asarray([float(row["adc_sum"]) for row in rows])
    charge_std = np.asarray([float(row["adc_sum_std"]) for row in rows])
    valid_charge = np.isfinite(charge) & (np.asarray([int(r["event_count"]) for r in rows]) > 0)
    axes[0].errorbar(
        illumination[valid_charge],
        charge[valid_charge],
        yerr=charge_std[valid_charge],
        marker="o",
        linestyle="-",
        label=label,
    )
    valid_resolution = valid_charge & np.isfinite(charge_std) & (charge != 0)
    resolution = np.full(charge.shape, np.nan)
    resolution[valid_resolution] = charge_std[valid_resolution] / np.abs(charge[valid_resolution])
    axes[1].plot(illumination[valid_resolution], resolution[valid_resolution], "o-", label=label)


def _plot_event_counts(axis, side_name, table):
    counts = sorted({(float(r["illumination"]), int(r["event_count"])) for r in table})
    if counts:
        axis.plot(*zip(*counts, strict=True), "o-", label=f"{side_name} recorded")
    if "expected_event_count" in table.colnames:
        expected = sorted(
            {(float(r["illumination"]), int(r["expected_event_count"])) for r in table}
        )
        axis.plot(*zip(*expected, strict=True), "x--", label=f"{side_name} expected")


def _plot_response_ratios(axis, sides):
    """Plot matched ratios without combining gain channels."""
    candidate_name, candidate = sides[0]
    reference_name, reference = sides[1]
    pixels = sorted(
        (set(map(int, candidate["pixel"])) if "pixel" in candidate.colnames else {0})
        & (set(map(int, reference["pixel"])) if "pixel" in reference.colnames else {0})
    )
    plotted = False
    for gain in _GAINS:
        for pixel in pixels:
            candidate_rows = _select_rows(candidate, gain, pixel)
            reference_rows = _select_rows(reference, gain, pixel)
            levels, ratios = _matched_charge_ratios(candidate_rows, reference_rows)
            if not levels:
                continue
            label = f"{candidate_name}/{reference_name} {gain}"
            if "pixel" in candidate.colnames or "pixel" in reference.colnames:
                label += f" pixel {pixel}"
            axis.plot(levels, ratios, "o-", label=label)
            plotted = True
    axis.set_title("Matched charge response ratio")
    axis.set_ylabel("Candidate / reference")
    axis.grid(alpha=0.25)
    if plotted:
        axis.axhline(1.0, color="black", linewidth=0.7)
        axis.legend(fontsize="small")
    else:
        axis.text(0.5, 0.5, "No matched positive reference charges", ha="center", va="center")


def _matched_charge_ratios(candidate_rows, reference_rows):
    candidate = _measured_charges(candidate_rows)
    reference = _measured_charges(reference_rows)
    levels = sorted(
        level
        for level in candidate.keys() & reference.keys()
        if np.isfinite(candidate[level])
        and np.isfinite(reference[level])
        and candidate[level] > 0
        and reference[level] > 0
    )
    return levels, [candidate[level] / reference[level] for level in levels]


def _measured_charges(rows):
    return {
        float(row["illumination"]): float(row["adc_sum"])
        for row in rows
        if int(row["event_count"]) > 0
    }


def _select_rows(table, gain, pixel):
    rows = []
    for row in table:
        if str(row["gain"]) != gain:
            continue
        if pixel is not None and int(row["pixel"]) != pixel:
            continue
        rows.append(row)
    return sorted(rows, key=lambda row: float(row["illumination"]))


def _coverage_summary(sides):
    values = []
    for side_name, table in sides:
        counts = []
        for row in table:
            expected = (
                row["expected_event_count"] if "expected_event_count" in table.colnames else None
            )
            recorded = int(row["event_count"])
            if expected is not None:
                pixel = f" pixel {row['pixel']}" if "pixel" in table.colnames else ""
                counts.append(
                    f"{row['gain']}{pixel}:{row['illumination']:g} {recorded}/{int(expected)}"
                )
        values.append((side_name, counts))
    return tuple(
        # One value per side keeps partial coverage visible in the generated page.
        ReviewValue(
            name=f"{name} partial event counts", value=", ".join(counts) if counts else "none"
        )
        for name, counts in values
    )


def _plot_dc_sides(axes, sides):
    """Plot per-level median DC response and 5th-95th percentile across pixels."""
    plotted = False
    for side_name, table in sides:
        if not isinstance(table, Table):
            continue
        rates = sorted(set(map(float, table["nominal_rate_ghz"])))
        for axis, column in zip(axes, ("baseline_shift_adc", "rate_residual_ghz"), strict=True):
            low, median, high = _dc_percentiles(table, rates, column)
            axis.plot(rates, median, marker="o", label=side_name)
            axis.fill_between(rates, low, high, alpha=0.2)
        plotted = True
    if not plotted:
        for axis in axes:
            axis.text(0.5, 0.5, "No per-pixel DC-flasher table available", ha="center", va="center")
            axis.set_axis_off()
        return
    for axis, title, label in zip(
        axes,
        ("Measured baseline shift", "Rate residual"),
        ("Baseline shift [ADC]", "Measured - expected rate [GHz]"),
        strict=True,
    ):
        axis.set_title(title)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")


def _dc_percentiles(table, rates, column):
    low, median, high = [], [], []
    for rate in rates:
        values = np.asarray(
            table[column][np.asarray(table["nominal_rate_ghz"], dtype=float) == rate], dtype=float
        )
        values = values[np.isfinite(values)]
        if values.size:
            percentiles = np.percentile(values, [5, 50, 95])
            low.append(float(percentiles[0]))
            median.append(float(percentiles[1]))
            high.append(float(percentiles[2]))
        else:
            low.append(np.nan)
            median.append(np.nan)
            high.append(np.nan)
    return low, median, high


def _dc_coverage_summary(dc_sides):
    values = []
    for name, summary in dc_sides:
        if isinstance(summary, Table):
            continue
        levels = summary["levels"]
        value = (
            ", ".join(
                f"{row.get('nominal_rate_ghz', 'unknown')} GHz: "
                f"{row.get('events', 'unknown')} events"
                for row in levels
            )
            or "none"
        )
        values.append(ReviewValue(name=f"{name} DC-flasher event counts", value=value))
    return tuple(values)


def _finding(sides, comparisons, dc_sides):
    if not sides and not dc_sides:
        return "No flasher response or associated DC-flasher product is available for this entity."
    has_expected = any("expected_event_count" in table.colnames for _, table in sides)
    gaps = {
        (float(row["illumination"]), int(row["event_count"]), int(row["expected_event_count"]))
        for _, table in sides
        if "expected_event_count" in table.colnames
        for row in table
        if int(row["event_count"]) != int(row["expected_event_count"])
    }
    if gaps:
        examples = ", ".join(
            f"{count}/{expected} at {level:,.0f} photons"
            for level, count, expected in sorted(gaps)[:3]
        )
        finding = f"Event coverage is incomplete ({examples})."
    elif sides:
        missing_expected = any("expected_event_count" not in table.colnames for _, table in sides)
        if has_expected and missing_expected:
            finding = "Some recorded-event counts have no expected-count values."
        elif has_expected:
            finding = "Recorded-event counts match the expected counts for the available summaries."
        else:
            finding = "Recorded-event counts are shown; expected counts are unavailable."
    else:
        finding = "An associated DC-flasher product is available for this entity."
    if comparisons:
        finding += " A saved cross-chain comparison is available in the source notes."
    return finding


def _inputs(section):
    sides, dc_sides, comparisons = [], [], []
    for side in (section.candidate, section.reference):
        for path in side.source_paths:
            if not path.is_file():
                continue
            if path.name == _SUMMARY_NAME:
                sides.append((side.name, _read_summary(path)))
            elif path.name == _DC_PIXELS_NAME:
                dc_sides.append((side.name, _read_dc_pixels(path)))
            elif path.name == _DC_SUMMARY_NAME:
                dc_sides.append((side.name, _read_dc_summary(path)))
            elif path.name == _COMPARISON_NAME:
                comparisons.append((side.name, _read_comparison(path, section.entity_name)))
    return sides, dc_sides, comparisons
