"""Plot illuminator camera images: entity-report figure and comparison page."""

import numpy as np
from astropy.table import QTable

from simtools.visualization.matplotlib_backend import pyplot as plt

_COLORS = ("#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c", "#9467bd")


def plot_report(sources, output):
    """Plot the ranked pixel p.e. and the image profile along camera x of all sources.

    Parameters
    ----------
    sources : dict
        Source label mapped to ``illuminator_summary.ecsv`` and ``illuminator_pixels.ecsv``.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    summaries = _read_tables(sources, "_summary.ecsv")
    pixels = _read_tables(sources, "_pixels.ecsv")
    rows = [_numbers(label, table) for label, table in summaries.items()]
    if not pixels:
        return None, rows

    figure, axes = plt.subplots(
        2, 2, figsize=(10.4, 4.9), sharex="col", gridspec_kw={"height_ratios": (3.0, 1.3)}
    )
    _plot_panel(axes[:, 0], _ranked_pe(pixels), "Pixel rank by p.e.", "Mean p.e. per pixel")
    _plot_panel(axes[:, 1], _profiles(pixels), "Camera x (cm)", "p.e. per event", steps=True)
    axes[0][0].set_yscale("log")
    axes[0][0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output, dpi=110)
    plt.close(figure)
    return output, rows


def _read_tables(sources, suffix):
    return {
        label: QTable.read(path, format="ascii.ecsv")
        for label, paths in sources.items()
        for path in paths
        if path.name.endswith(suffix)
    }


def _ranked_pe(pixels):
    """Return pixel p.e. sorted in decreasing order, to the last rank above one p.e."""
    ranked = {label: np.sort(np.asarray(table["pe"]))[::-1] for label, table in pixels.items()}
    length = max(max(int(np.sum(pe >= 1.0)) for pe in ranked.values()), 2)
    return {label: (np.arange(1, length + 1), pe[:length]) for label, pe in ranked.items()}


def _profiles(pixels):
    """Return the p.e. summed in bins of camera x over the range of the illuminated pixels."""
    selected = []
    for table in pixels.values():
        pe = np.asarray(table["pe"])
        selected.append(np.asarray(table["x"].to_value("cm"))[pe >= 0.01 * pe.max()])
    selected = np.concatenate(selected)
    # one bin per pixel pitch, to avoid aliasing with the pixel columns
    pitch = next(iter(pixels.values())).meta["pixel_pitch"].to_value("cm")
    edges = np.arange(selected.min() - 1.5 * pitch, selected.max() + 2.5 * pitch, pitch)
    return {
        label: (
            edges,
            np.histogram(
                np.asarray(table["x"].to_value("cm")),
                bins=edges,
                weights=np.asarray(table["pe"]),
            )[0],
        )
        for label, table in pixels.items()
    }


def _plot_panel(axes, curves, x_label, y_label, steps=False):
    """Plot the curves of all sources and their ratios to the first one."""
    reference = next(iter(curves))
    expected = curves[reference][1]
    for index, (label, (x, values)) in enumerate(curves.items()):
        color = _COLORS[index % len(_COLORS)]
        _draw(axes[0], x, values, steps, color=color, label=label)
        if label != reference and values.shape == expected.shape:
            ratio = np.divide(
                values, expected, out=np.full(values.shape, np.nan), where=expected > 0
            )
            _draw(axes[1], x, np.clip(ratio, 0.8, 1.2), steps, color=color)
    axes[0].set_ylabel(y_label)
    axes[1].set_ylim(0.79, 1.21)
    axes[1].axhline(1.0, color="black", linewidth=0.8)
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel(f"ratio to\n{reference}")
    for axis in axes:
        axis.grid(alpha=0.3)


def _draw(axis, x, y, steps, **kwargs):
    """Draw values at points ``x``, or between bin edges ``x`` if ``steps``."""
    if steps:
        axis.stairs(y, x, baseline=None, **kwargs)
    else:
        axis.plot(x, y, **kwargs)


def _numbers(label, summary):
    row = {
        "Source": label,
        "Illuminator": summary.meta.get("light_source"),
        "Events": summary.meta.get("events"),
    }
    for item in summary:
        row[f"{item['quantity']} ({item['unit']})"] = f"{float(item['mean']):.5g}"
    return row


def plot_comparison(comparisons, pdf_pages):
    """Add one page with each difference relative to its advisory limit.

    Parameters
    ----------
    comparisons : dict
        Per-telescope comparison results with their ``changes``.
    pdf_pages : PDF report object
        Open PDF report.
    """
    figure, axis = plt.subplots(figsize=(8.3, 5.0))
    names = []
    for index, (telescope, comparison) in enumerate(comparisons.items()):
        changes = {
            key: change
            for key, change in comparison["changes"].items()
            if "limit_fraction" in change
        }
        names.extend(key for key in changes if key not in names)
        color = _COLORS[index % len(_COLORS)]
        for key, change in changes.items():
            if change["limit_fraction"] is None:
                axis.text(
                    names.index(key),
                    0.95 - index * 0.05,
                    "Zero limit exceeded",
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    color=color,
                    fontsize=7,
                )
        axis.plot(
            [names.index(key) for key in changes],
            [change["limit_fraction"] for change in changes.values()],
            "o",
            color=color,
            label=telescope,
        )
    axis.axhline(1.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(names)), names)
    axis.set_ylabel("|difference| / advisory limit")
    axis.set_title("Illuminator images")
    if names:
        axis.legend(fontsize=7)
    axis.grid(alpha=0.3)
    pdf_pages.add(figure)
