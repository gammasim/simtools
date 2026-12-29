"""Render resource summaries for offline science-test reviews."""

import json
import re
from pathlib import Path

import numpy as np

from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.review_records import ReviewFigure, ReviewRenderResult

_METRICS = (
    ("wall_time_seconds_per_event", "Wall time", "s/event"),
    ("cpu_time_seconds_per_event", "CPU time", "s/event"),
    ("peak_rss_bytes", "Peak memory", "bytes"),
    ("sim_telarray_storage_bytes_per_event", "sim_telarray storage", "bytes/event"),
)


def render(section, destination):
    """Plot median and 5th-95th percentile resources grouped by site and process."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    sides = _read_sides(section)
    if not sides:
        return ReviewRenderResult(
            destination, "Computing resources", "No resource summary is available."
        )
    finding, valid = _coverage_finding(sides)
    if valid == 0:
        finding += " No valid resource samples are available to plot."
        return ReviewRenderResult(destination, "Computing resources", finding)

    metrics = _available_metrics(sides)
    if not metrics:
        return ReviewRenderResult(destination, "Computing resources", "No measured metrics.")
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.5 * len(metrics), 5), squeeze=False)
    any_data = False
    for axis, (metric, label, unit) in zip(axes[0], metrics, strict=True):
        any_data |= _draw_metric(axis, sides, metric, label, unit)
    fig.suptitle(f"{section.site} / median and 5th-95th percentiles")
    fig.tight_layout()
    output = destination / "resources.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures = (
        (
            ReviewFigure(
                output,
                "Resource medians and 5th-95th percentile ranges by site and process",
                "Wall time and CPU time are process-specific; "
                "CORSIKA timings are not full-chain costs.",
            ),
        )
        if any_data
        else ()
    )
    return ReviewRenderResult(
        destination,
        "Computing resources",
        finding,
        figures=figures,
        source_notes=tuple(f"Source: {path.name}." for _, _, path in sides),
    )


def _read_sides(section):
    """Read available resource-summary inputs for both sides."""
    sides = []
    for side in (section.candidate, section.reference):
        path = _resource_file(side.source_paths)
        if path is not None:
            data = json.loads(path.read_text(encoding="utf-8"))
            for item in data.get("summary", []):
                item.setdefault("site", section.site)
            sides.append((side.name, data, path))
    return sides


def _coverage_finding(sides):
    """Summarize valid and skipped records without exposing per-job identifiers."""
    valid = sum(int(data.get("resource_row_count", 0)) for _, data, _ in sides)
    skipped = sum(
        int(data.get("diagnostic_count", len(data.get("diagnostics", [])))) for _, data, _ in sides
    )
    reasons, roles = {}, {}
    for _, data, _ in sides:
        for diagnostic in data.get("diagnostics", []):
            role = str(diagnostic.get("role", "unknown"))
            roles[role] = roles.get(role, 0) + 1
            reason = _safe_reason(str(diagnostic.get("message", "Unspecified skip reason")))
            reasons[reason] = reasons.get(reason, 0) + 1
    finding = f"Valid process records: {valid}; skipped process records: {skipped}."
    if reasons:
        reason = max(reasons, key=reasons.get)
        finding += f" Main skip reason: {reason} ({reasons[reason]})."
    if roles:
        counts = ", ".join(f"{role} {count}" for role, count in sorted(roles.items()))
        finding += f" Skipped by process: {counts}."
    return finding, valid


def _draw_metric(axis, sides, metric, label, unit):
    """Draw one metric's median and percentile interval samples."""
    samples = [
        sample
        for side_name, data, _ in sides
        for sample in _metric_samples(side_name, data, metric)
    ]
    if not samples:
        axis.text(
            0.5, 0.5, "No measured values", ha="center", va="center", transform=axis.transAxes
        )
        axis.set_title(label)
        return False
    positions = np.arange(len(samples))
    for position, sample in zip(positions, samples, strict=True):
        side_name, site, role, p05, median, p95 = sample
        axis.errorbar(
            position,
            median,
            yerr=[[median - p05], [p95 - median]],
            fmt="o",
            capsize=3,
            label=f"{side_name} / {site} / {role}",
        )
    labels = [f"{site}\n{role}" for _, site, role, _, _, _ in samples]
    axis.set_xticks(positions, labels, rotation=45, ha="right")
    axis.set_ylabel(f"{label} ({unit})")
    axis.set_title(label)
    axis.grid(axis="y", alpha=0.25)
    if len(samples) > 1:
        axis.legend(fontsize="x-small")
    return True


def _metric_samples(side_name, data, metric):
    """Return summary values that have complete median and percentile fields."""
    samples = []
    for item in data.get("summary", []):
        median = item.get(f"{metric}_median")
        p05, p95 = item.get(f"{metric}_p05"), item.get(f"{metric}_p95")
        if median is not None and p05 is not None and p95 is not None:
            samples.append(
                (
                    side_name,
                    item.get("site", "unknown"),
                    item.get("role", "unknown"),
                    float(p05),
                    float(median),
                    float(p95),
                )
            )
    return samples


def _available_metrics(sides):
    """Keep storage in the plot only when some process measured it."""
    return tuple(
        (metric, label, unit)
        for metric, label, unit in _METRICS
        if metric != "sim_telarray_storage_bytes_per_event"
        or any(_metric_samples(side_name, data, metric) for side_name, data, _ in sides)
    )


def _resource_file(paths):
    """Find the resource summary JSON in source paths."""
    return next(
        (
            Path(path)
            for path in paths
            if Path(path).name == "resource_requirements.json" and Path(path).is_file()
        ),
        None,
    )


def _safe_reason(message):
    """Remove paths and record identifiers before placing a skip reason in a page."""
    if "Expected one" in message and "resource record" in message:
        return "missing or duplicate process record"
    message = re.sub(r"(?:/[\w.\-]+)+", "<path>", message)
    message = re.sub(r"\b(?:job|run)[-_ ]?[A-Za-z0-9]+\b", "record", message, flags=re.IGNORECASE)
    return re.sub(r"\b\d+\b", "#", message)
