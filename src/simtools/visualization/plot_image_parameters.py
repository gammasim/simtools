"""Plots of image parameters for the science-test reports and comparisons."""

# The figures share the layout helpers of the entity-report plots.
# pylint: disable=protected-access

import numpy as np

from simtools.science_tests.gamma_images import read_image_parameters
from simtools.visualization import plot_entity_reports as entity_plots
from simtools.visualization.matplotlib_backend import pyplot as plt

_PANELS = (
    ("size", "Size (p.e.)"),
    ("width", "Width (deg)"),
    ("length", "Length (deg)"),
    ("multiplicity", "Triggered telescopes"),
)
_BINS = 40


def plot_image_parameters(sources, output):
    """Overlay the distributions of the image parameters of all sources.

    Parameters
    ----------
    sources : dict
        Source label mapped to the image-parameter tables (``image_parameters.hdf5``).
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    tables = {label: read_image_parameters(paths[0]) for label, paths in sources.items() if paths}
    if not tables:
        return None, []
    values = {
        label: {key: _finite_values(table[key]) for key, _ in _PANELS}
        for label, table in tables.items()
    }
    figure, axes = entity_plots._figure(len(_PANELS))
    reference = next(iter(tables))
    for column, (key, title) in enumerate(_PANELS):
        edges = _edges(key, [values[label][key] for label in tables])
        centres = 0.5 * (edges[1:] + edges[:-1])
        first = None
        for index, label in enumerate(tables):
            fraction = np.histogram(values[label][key], edges)[0] / max(values[label][key].size, 1)
            color = entity_plots._color(index)
            marker = "o" if key == "multiplicity" else None
            axes[0][column].step(
                centres, fraction, where="mid", marker=marker, color=color, label=label
            )
            if label == reference:
                first = fraction
                continue
            filled = first > 0
            ratio = fraction[filled] / first[filled]
            axes[1][column].plot(centres[filled], entity_plots._clip(ratio), ".", color=color)
        if key == "size":
            axes[0][column].set_xscale("log")
        if any(values[label][key].size for label in tables):
            axes[0][column].set_yscale("log")
        axes[0][column].set_ylabel("Fraction of images")
        axes[0][column].grid(alpha=0.3)
        entity_plots._ratio_axis(axes[1][column], reference, title)
    axes[0][0].legend(fontsize=7)
    rows = [_numbers(label, tables[label], values[label]) for label in tables]
    return entity_plots._save(figure, output), rows


def _finite_values(column):
    values = np.asarray(column, dtype=float)
    return values[np.isfinite(values)]


def _edges(key, samples):
    """Return common bin edges of all samples."""
    values = np.concatenate(samples)
    if not values.size:
        return np.array([0.5, 1.5]) if key == "multiplicity" else np.array([1.0, 2.0])
    low, high = float(values.min()), float(values.max())
    if key == "multiplicity":
        return np.arange(low - 0.5, high + 1.0)
    if key == "size":
        return np.geomspace(low, max(high, 1.01 * low), _BINS + 1)
    return np.linspace(0.0, float(np.quantile(values, 0.995)) or 1.0, _BINS + 1)


def _numbers(label, table, values):
    def rounded(key, function):
        return entity_plots._finite(function(values[key])) if values[key].size else None

    return {
        "Source": label,
        "Triggered images": len(table),
        "Cleaned images": int(values["size"].size),
        "Median size (p.e.)": rounded("size", np.median),
        "Median width (deg)": rounded("width", np.median),
        "Median length (deg)": rounded("length", np.median),
        "Mean multiplicity": rounded("multiplicity", np.mean),
    }


def plot_relative_changes(changes, tolerances, title, pdf_pages):
    """Add a page of the relative differences of the mean parameters against zenith angle.

    Parameters
    ----------
    changes : dict
        Changes of the image-parameter comparison of one telescope.
    tolerances : dict
        Relative margin by metric.
    title : str
        Page title.
    pdf_pages : PDF report object
        Open PDF report.
    """
    figure, axis = plt.subplots(figsize=(8, 5))
    for index, (metric, tolerance) in enumerate(tolerances.items()):
        points = sorted(
            (c["zenith_deg"], 100 * c["relative"], 100 * c["relative_standard_error"])
            for c in changes.values()
            if c["metric"] == metric and c.get("relative") is not None
        )
        if not points:
            continue
        x, y, error = np.asarray(points).T
        color = entity_plots._color(index)
        label = f"{metric} (margin {100 * tolerance:g} %)"
        axis.errorbar(x, y, yerr=error, marker="o", color=color, label=label, capsize=2)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Zenith angle (deg)")
    axis.set_ylabel("Relative difference of the mean (%)")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize=7)
    pdf_pages.add(figure)
