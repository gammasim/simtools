"""Render scoped science-test comparison metrics for review pages."""

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

from simtools.utils.names import validate_site_name
from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.review_records import ReviewFigure, ReviewRenderResult, ReviewValue


def render(section, destination):
    """Render published equivalence and scalar comparison results for one scope."""
    destination = Path(destination)
    files = set(section.candidate.source_paths + section.reference.source_paths)
    figures, values, notes = [], [], []
    for path in sorted(files):
        path = Path(path)
        if path.name == "science-comparison.json":
            _equivalence(path, section, destination, figures, values, notes)
        elif path.name == "comparison_metrics.csv":
            _metrics(path, section, destination, figures, values, notes)
    if not figures and not values:
        notes.append("No matching comparison measurements are available for this scope.")
    finding = f"Runner status: {section.runner_status}."
    if section.runner_reason:
        finding += f" {section.runner_reason}"
    return ReviewRenderResult(
        destination=destination,
        heading=section.test_id,
        finding=finding,
        figures=tuple(figures),
        values=tuple(values),
        source_notes=tuple(notes),
    )


def _equivalence(path, section, destination, figures, values, notes):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        comparisons = data["comparisons"].get(validate_site_name(section.site), {})
        if not isinstance(comparisons, dict):
            raise ValueError("site comparisons are not a mapping")
    except OSError, ValueError, KeyError, TypeError:
        notes.append("Cannot read equivalence results.")
        return
    selected = [
        (name, item)
        for name, item in comparisons.items()
        if isinstance(item, dict) and _matches(name, section)
    ]
    for method in ("unpaired_ratio", "unpaired_difference"):
        rows = [(name, item) for name, item in selected if item.get("method") == method]
        if rows:
            _plot_intervals(rows, method, destination, figures)
    for name, item in selected:
        detail = item.get("verdict", "Unavailable")
        if all(
            isinstance(item.get(k), (int, float)) for k in ("value", "lower", "upper", "margin")
        ):
            detail = (
                f"{detail}: {item['value']:.4g} "
                f"[{item['lower']:.4g}, {item['upper']:.4g}], +/-{item['margin']:.4g}"
            )
        values.append(ReviewValue(name, detail))
        if item.get("value") is None:
            notes.append(f"{name}: comparison measurement is missing.")
    if data.get("diagnostics"):
        notes.append("The source comparison contains diagnostics; inspect the original report.")


def _matches(name, section):
    parts = name.split("/")
    if section.entity_kind == "telescope":
        return len(parts) >= 3 and parts[0] == "nsb_bias_rate" and parts[1] == section.entity_name
    return (
        section.entity_kind == "site"
        and section.layout is None
        and parts[0] in {"triggered_count_ratio", "trigger_probability"}
    )


def _plot_intervals(rows, method, destination, figures):
    finite = [
        (name, item)
        for name, item in rows
        if all(
            isinstance(item.get(key), (float, int)) and math.isfinite(item[key])
            for key in ("value", "lower", "upper", "margin")
        )
        and item["lower"] <= item["value"] <= item["upper"]
    ]
    if not finite:
        return
    if len(finite) > 24:
        finite = sorted(finite, key=lambda pair: abs(pair[1]["value"]), reverse=True)[:24]
    destination.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, max(3, len(finite) * 0.4)))
    for index, (name, item) in enumerate(finite):
        axis.plot([item["lower"], item["upper"]], [index, index], color="C0")
        axis.plot(item["value"], index, "o", color="C0")
        axis.plot([-item["margin"], item["margin"]], [index, index], "|", color="C3")
    axis.axvline(0, color="black", linewidth=0.7)
    labels = [name.partition("/")[2].replace("/", " / ") for name, _ in finite]
    axis.set_yticks(range(len(finite)), labels, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlabel(
        "Candidate / reference - 1" if method == "unpaired_ratio" else "Candidate - reference"
    )
    fig.tight_layout()
    path = destination / f"equivalence-{method}-{len(figures) + 1}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    figures.append(
        ReviewFigure(
            path,
            "Equivalence estimates and intervals",
            "Up to 24 largest absolute estimates with 90% intervals and margin ticks.",
        )
    )


def _metrics(path, section, destination, figures, values, notes):
    if section.entity_kind != "layout" or section.layout != section.entity_name:
        return
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except OSError:
        notes.append("Cannot read comparison metrics.")
        return
    pdf = path.with_name("trigger-report.pdf")
    if pdf in section.candidate.source_paths:
        _distribution_pages(pdf, rows, section.layout, destination, figures, notes)
    _scalar_groups(rows, section.layout, destination, figures, values, notes)


def _scalar_groups(rows, layout, destination, figures, values, notes):
    groups = {}
    for row in rows:
        if row.get("array_layout") != layout or row.get("scope") != "whole_array":
            continue
        label = "/".join(row.get(key, "") for key in ("pair", "plot", "population", "metric"))
        if row.get("valid", "").lower() != "true" or not row.get("value"):
            notes.append(f"{label}: {row.get('reason') or 'measurement unavailable'}.")
            continue
        try:
            value = float(row["value"])
        except ValueError:
            notes.append(f"{label}: measurement is not numeric.")
            continue
        if not math.isfinite(value):
            notes.append(f"{label}: measurement is not finite.")
            continue
        unit = _metric_unit(row)
        _add_normalized(row, label, groups, values)
        values.append(ReviewValue(label, value, unit))
        groups.setdefault((row.get("metric", ""), unit), []).append((label, value))
    for (metric, unit), group in groups.items():
        _plot_metrics(group, metric, unit, destination, figures)


def _metric_unit(row):
    """Return the physical unit of an unnormalized distance, when known."""
    if row.get("metric") != "wasserstein":
        return None
    plot = row.get("plot", "")
    for quantity, unit in (("energy", "TeV"), ("core_distance", "m"), ("angular_distance", "deg")):
        if quantity in plot:
            return unit
    return "unit unavailable"


def _plot_metrics(rows, metric, unit, destination, figures):
    destination.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda pair: abs(pair[1]), reverse=True)[:20]
    fig, axis = plt.subplots(figsize=(10, max(3, len(rows) * 0.4)))
    axis.barh(range(len(rows)), [value for _, value in rows])
    axis.set_yticks(range(len(rows)), [label for label, _ in rows])
    axis.invert_yaxis()
    axis.set_xlabel(f"{metric} ({unit})" if unit else f"{metric} (dimensionless)")
    fig.tight_layout()
    path = destination / f"comparison-metrics-{len(figures) + 1}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    figures.append(
        ReviewFigure(
            path,
            "Comparison metric values",
            "Up to 20 largest absolute values. Expand measurements for the complete table.",
        )
    )


def _distribution_pages(pdf, rows, layout, destination, figures, notes):
    """Reuse one labelled example per observable from simtools' compact PDF."""
    selected = {}
    for row in rows:
        if row.get("array_layout") != layout or row.get("scope") != "whole_array":
            continue
        page = row.get("report_page", "").split(",")[0].strip()
        if page.isdecimal() and int(page) > 0:
            selected.setdefault(row["plot"], (page, row["pair"]))
    for plot, (page, pair) in selected.items():
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"trigger-page-{page}"
        if not _pdf_page(pdf, page, target, notes):
            continue
        figures.append(
            ReviewFigure(
                target.with_suffix(".png"),
                plot.replace("_", " "),
                f"Example from pair {pair}, trigger report page {page}.",
            )
        )


def _pdf_page(pdf, page, target, notes):
    """Render a page selected by the original report index."""
    converter = shutil.which("pdftoppm")
    if not converter:
        notes.append("Poppler is required to include plots from the saved PDF.")
        return False
    try:
        subprocess.run(
            [
                converter,
                "-f",
                page,
                "-l",
                page,
                "-singlefile",
                "-scale-to",
                "1440",
                "-png",
                str(pdf.resolve()),
                str(target.resolve()),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except OSError, subprocess.SubprocessError:
        notes.append(f"Could not render {pdf.name} page {page}.")
        return False
    return True


def render_atmosphere(section, destination):
    """Include the original profile and transmission plots, keeping fallback provenance."""
    files = section.candidate.source_paths
    figures, notes = [], []
    destination.mkdir(parents=True, exist_ok=True)
    for path in files:
        if path.suffix == ".json":
            if json.loads(path.read_text(encoding="utf-8")).get("fallback_to_candidate"):
                notes.append(
                    "The reference atmosphere was unavailable. Only the candidate is shown."
                )
            continue
        target = destination / path.stem
        if _pdf_page(path, "1", target, notes):
            figures.append(
                ReviewFigure(
                    target.with_suffix(".png"), path.stem.replace("_", " "), f"Source: {path.name}."
                )
            )
    return ReviewRenderResult(
        destination,
        "Atmosphere",
        f"Atmosphere products for {section.site}.",
        tuple(figures),
        source_notes=tuple(notes),
    )


def _add_normalized(row, label, groups, values):
    """Keep the dimensionless statistic separate from the raw distance."""
    if not row.get("normalized_value") or row["metric"] != "wasserstein":
        return
    try:
        normalized = float(row["normalized_value"])
    except ValueError:
        return
    if math.isfinite(normalized):
        values.append(ReviewValue(f"{label} normalized", normalized))
        groups.setdefault(("Normalized Wasserstein", None), []).append((label, normalized))
