"""Render bias-curve products for offline science-test reviews."""

import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.review_records import ReviewFigure, ReviewRenderResult

_CURVE_FILE = "bias_curve.ecsv"
_RATES = (
    ("NSB rate (Hz)", "NSB error (Hz)", "NSB", "tab:blue"),
    ("Proton rate (Hz)", "Proton error (Hz)", "Proton", "tab:orange"),
)


def render(section, destination):
    """Plot one telescope's bias curves and return render metadata."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    sides = []
    for side, style in ((section.candidate, "-"), (section.reference, "--")):
        path = _find_file(side.source_paths, _CURVE_FILE)
        if path is not None:
            table = _read_curve(path)
            sides.append((side.name, table, style, path, _threshold_unit(table, side.source_paths)))
    if not sides:
        return ReviewRenderResult(
            destination=destination,
            heading=f"{section.entity_name} bias curves",
            finding="No bias-curve table is available.",
        )

    units = [unit for _, _, _, _, unit in sides]
    known_units = {value for value in units if value}
    if len(known_units) > 1:
        raise ValueError(
            f"Bias-curve threshold units do not match: {', '.join(sorted(known_units))}."
        )
    unit = next(iter(known_units), None)
    fig, axes = plt.subplots(
        2 if len(sides) > 1 else 1,
        1,
        figsize=(8, 7 if len(sides) > 1 else 4.8),
        squeeze=False,
        gridspec_kw={"height_ratios": [2, 1]} if len(sides) > 1 else None,
    )
    upper = axes[0, 0]
    reports = [_plot_side(upper, side) for side in sides]
    upper.set_ylabel("Rate (Hz)")
    upper.set_xlabel(
        f"Trigger threshold ({unit})" if unit else "Trigger threshold (unit not recorded)"
    )
    if reports and all(item["finite"] == item["positive"] for item in reports):
        upper.set_yscale("log")
    ticks = sorted({float(x) for _, t, *_ in sides for x in t["threshold"]})
    if len(ticks) <= 12:
        upper.set_xticks(ticks)
    upper.grid(True, alpha=0.25)
    upper.legend()

    _add_ratio_panel(axes, sides, units, unit)

    fig.suptitle(f"{section.entity_name}: bias curves")
    fig.tight_layout()
    output = destination / "bias-curves.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    notes = _source_notes(reports, unit)
    finding = _summary(sides, unit)
    return ReviewRenderResult(
        destination=destination,
        heading=f"{section.entity_name} bias curves",
        finding=finding,
        figures=(
            ReviewFigure(
                output,
                "NSB and proton bias rates by trigger threshold",
                "NSB denotes night-sky background. Bars show the reported rate errors.",
            ),
        ),
        source_notes=tuple(notes),
    )


def _add_ratio_panel(axes, sides, units, unit):
    """Add the ratio panel only when there are two sources."""
    if len(sides) < 2:
        return
    lower = axes[1, 0]
    ratio_count = _plot_ratios(lower, sides, units)
    lower.axhline(1.0, color="black", linestyle=":", linewidth=1)
    lower.set_ylabel("Candidate / reference")
    lower.set_xlabel(
        f"Trigger threshold ({unit})" if unit else "Trigger threshold (unit not recorded)"
    )
    lower.grid(True, alpha=0.25)
    if ratio_count:
        lower.legend()
        return
    lower.text(
        0.5,
        0.5,
        "No matching positive points",
        ha="center",
        va="center",
        transform=lower.transAxes,
    )


def _source_notes(reports, unit):
    """Describe unavailable data and source filenames without absolute paths."""
    notes = []
    if not unit:
        notes.append("Threshold unit was not recorded in the ECSV metadata or threshold parameter.")
    for key, title in (
        ("missing", "Unavailable rate series"),
        ("uncertainty_missing", "Uncertainty columns unavailable"),
        ("nonpositive", "Nonpositive rates are shown on a linear scale"),
    ):
        values = [value for report in reports for value in report[key]]
        if values:
            notes.append(f"{title}: {', '.join(values)}.")

    return notes


def _plot_side(axis, side):
    """Draw one side and summarize its missing and nonpositive values."""
    label, table, style = side[:3]
    thresholds = np.asarray(table["threshold"], dtype=float)
    report = {
        "missing": [],
        "nonpositive": [],
        "uncertainty_missing": [],
        "finite": 0,
        "positive": 0,
    }
    for column, error_column, component, color in _RATES:
        if column not in table.colnames:
            report["missing"].append(f"{label}: {component}")
            continue
        rates = np.asarray(table[column], dtype=float)
        finite = np.isfinite(thresholds) & np.isfinite(rates)
        if not np.any(finite):
            report["missing"].append(f"{label}: {component}")
            continue
        report["finite"] += int(np.count_nonzero(finite))
        report["positive"] += int(np.count_nonzero(finite & (rates > 0)))
        if np.any(finite & (rates <= 0)):
            report["nonpositive"].append(f"{label} {component}")
        errors = _curve_errors(table, error_column, finite)
        if errors is None:
            report["uncertainty_missing"].append(f"{label}: {component}")
        axis.errorbar(
            thresholds[finite],
            rates[finite],
            yerr=None if errors is None else errors[finite],
            color=color,
            linestyle=style,
            marker="o" if style == "-" else "s",
            label=f"{label} {component}",
            capsize=2,
        )
    return report


def _curve_errors(table, column, finite):
    """Return finite nonnegative uncertainties, or None when absent."""
    if column not in table.colnames:
        return None
    raw = np.asarray(table[column], dtype=float)
    valid = finite & np.isfinite(raw) & (raw >= 0)
    return np.where(valid, raw, np.nan)


def _plot_ratios(axis, sides, units):
    """Plot exact-threshold ratios when both sides use the same known unit."""
    if not units[0] or units[0] != units[1]:
        return 0
    candidate, reference = sides
    base_x = np.asarray(reference[1]["threshold"], dtype=float)
    candidate_x = np.asarray(candidate[1]["threshold"], dtype=float)
    count = 0
    for column, _, component, color in _RATES:
        if column not in reference[1].colnames or column not in candidate[1].colnames:
            continue
        base_y = np.asarray(reference[1][column], dtype=float)
        candidate_y = np.asarray(candidate[1][column], dtype=float)
        lookup = dict(zip(candidate_x, candidate_y, strict=True))
        matched = [
            (x, lookup[x] / y)
            for x, y in zip(base_x, base_y, strict=True)
            if x in lookup and np.isfinite(y) and y > 0 and np.isfinite(lookup[x]) and lookup[x] > 0
        ]
        if matched:
            x_values, ratios = zip(*matched, strict=True)
            axis.plot(x_values, ratios, marker="o", color=color, label=f"{component} ratio")
            count += len(matched)
    return count


def _threshold_coverage(sides):
    """Format the number of source thresholds."""
    return ", ".join(f"{side[0]}: {len(side[1])} thresholds" for side in sides)


def _find_file(paths, name):
    """Find one named file in a side's source paths."""
    return next(
        (Path(path) for path in paths if Path(path).name == name and Path(path).is_file()), None
    )


def _read_curve(path):
    """Read bias values, tolerating legacy tables without uncertainty columns."""
    table = Table.read(path, format="ascii.ecsv")
    required = {"threshold"}
    missing = required - set(table.colnames)
    if missing:
        raise ValueError(f"Bias-curve table is missing columns: {', '.join(sorted(missing))}.")
    if not {column for column, _, _, _ in _RATES}.intersection(table.colnames):
        raise ValueError("Bias-curve table has no NSB or proton rate columns.")
    if not np.all(np.isfinite(np.asarray(table["threshold"], dtype=float))):
        raise ValueError("Bias-curve thresholds must be finite.")
    if len(np.unique(np.asarray(table["threshold"], dtype=float))) != len(table):
        raise ValueError("Bias-curve thresholds must be unique.")
    table.sort("threshold")
    return table


def _threshold_unit(table, paths):
    """Return threshold units from ECSV metadata or a model-parameter file."""
    column_unit = getattr(table["threshold"], "unit", None)
    if column_unit:
        return str(column_unit)
    for path in paths:
        path = Path(path)
        if path.suffix == ".json" and path.parent.name.endswith("_threshold") and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("unit"):
                return str(data["unit"])
    return None


def _summary(sides, unit):
    """Describe an observed crossing without interpolating a fitted threshold."""
    if len(sides) > 1:
        return (
            f"Threshold coverage: {_threshold_coverage(sides)}. "
            "Only matched thresholds enter ratios. See the NSB test for the statistical verdict."
        )
    table = sides[0][1]
    if unit and all(column in table.colnames for column, *_ in _RATES):
        delta = np.asarray(table[_RATES[0][0]]) - np.asarray(table[_RATES[1][0]])
        crossings = np.flatnonzero((delta[:-1] >= 0) & (delta[1:] < 0))
        if crossings.size:
            first = crossings[0]
            low, high = table["threshold"][first : first + 2]
            return f"The NSB rate falls below the proton rate between {low:g} and {high:g} {unit}."
    return f"Threshold coverage: {_threshold_coverage(sides)}."
