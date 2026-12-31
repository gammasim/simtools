"""Overlay the flasher properties of all sources, one column per telescope.

The functions follow the plot functions of ``plot_entity_reports``; ``sources`` maps a
source label to the calibration-device products of its telescopes.
"""

from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

# Same figure layout as the other entity-report figures.
from simtools.visualization.plot_entity_reports import (
    _clip,  # noqa: PLC2701
    _color,  # noqa: PLC2701
    _figure,  # noqa: PLC2701
    _finite,  # noqa: PLC2701
    _ratio,  # noqa: PLC2701
    _ratio_axis,  # noqa: PLC2701
    _save,  # noqa: PLC2701
)

NO_REFERENCE = "no_reference"


def _by_telescope(sources, name):
    """Return {source label: {telescope: path}} of the products with a file name."""
    result = {}
    for label, paths in sources.items():
        found = {Path(path).parent.name: Path(path) for path in paths if Path(path).name == name}
        if found:
            result[label] = found
    return result


def _overlay(sources, output, file_name, x_name, y_name, labels):
    tables = _by_telescope(sources, file_name)
    telescopes = sorted({telescope for found in tables.values() for telescope in found})
    if not telescopes:
        return None
    figure, axes = _figure(len(telescopes))
    references = {}
    for index, (label, found) in enumerate(tables.items()):
        for column, telescope in enumerate(telescopes):
            if telescope not in found:
                continue
            table = Table.read(found[telescope])
            x, y = np.asarray(table[x_name], float), np.asarray(table[y_name], float)
            axes[0][column].plot(x, y, color=_color(index), label=label)
            if telescope not in references:
                references[telescope] = (label, x, y)
                continue
            selected = y > 0.01 * y.max()
            xr, ratio = _ratio(
                references[telescope][1], references[telescope][2], x[selected], y[selected]
            )
            axes[1][column].plot(xr, _clip(ratio), color=_color(index))
    for column, telescope in enumerate(telescopes):
        axes[0][column].set_title(telescope)
        axes[0][column].set_ylabel(labels[1])
        axes[0][column].grid(alpha=0.3)
        axes[0][column].legend(fontsize=7)
        _ratio_axis(axes[1][column], references[telescope][0], labels[0])
    return _save(figure, output)


def _summaries(sources):
    found = _by_telescope(sources, "calibration_device.yml")
    return {
        label: {
            telescope: yaml.safe_load(path.read_text(encoding="utf-8"))
            for telescope, path in sorted(paths.items())
        }
        for label, paths in found.items()
    }


def _value(summary, key, scale=1.0):
    result = summary["results"].get(key)
    return None if result is None else _finite(scale * result["value"])


def _rows(sources, columns):
    """Return one row per source and telescope; a source without products is no_reference."""
    summaries = _summaries(sources)
    rows = []
    for label in sources:
        if label not in summaries:
            rows.append(
                {"Source": label, "Telescope": NO_REFERENCE}
                | dict.fromkeys((name for name, _ in columns), NO_REFERENCE)
            )
            continue
        for telescope, summary in summaries[label].items():
            rows.append(
                {"Source": label, "Telescope": telescope}
                | {name: function(summary) for name, function in columns}
            )
    return rows


def plot_flasher_illumination(sources, output):
    """Plot the camera illumination against radius and list uniformity and obscuration.

    Parameters
    ----------
    sources : dict
        Source label mapped to the calibration-device products.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    figure = _overlay(
        sources,
        output,
        "flasher_illumination.ecsv",
        "radius",
        "relative_illumination",
        ("Camera radius (m)", "Illumination / centre"),
    )
    columns = (
        ("Device", lambda s: s["device"]),
        ("Angular distribution", lambda s: s["angular_distribution"]),
        ("Width (deg)", lambda s: s["angular_width"]["value"]),
        ("Beam sigma (rad)", lambda s: _value(s, "beam_sigma")),
        ("Uniformity RMS/mean (%)", lambda s: _value(s, "uniformity_rms_over_mean", 100.0)),
        ("Blocked (%)", lambda s: _value(s, "blocked_fraction", 100.0)),
        (
            "Uniformity requirement / measurement",
            lambda s: s["requirements"].get("uniformity_rms_over_mean"),
        ),
        ("Beam measurement", lambda s: s["requirements"].get("beam_sigma")),
    )
    return figure, _rows(sources, columns) if figure else []


def plot_flasher_pulse(sources, output):
    """Plot the flasher pulse shapes and list their widths.

    Parameters
    ----------
    sources : dict
        Source label mapped to the calibration-device products.
    output : pathlib.Path
        Figure file.

    Returns
    -------
    tuple
        Figure path or ``None``, and rows of key numbers.
    """
    figure = _overlay(
        sources,
        output,
        "flasher_pulse_shape.ecsv",
        "time",
        "relative_rate",
        ("Time (ns)", "Emission rate / peak"),
    )
    columns = (
        ("Device", lambda s: s["device"]),
        ("Pulse shape", lambda s: s["pulse_shape"]),
        ("FWHM (ns)", lambda s: _value(s, "pulse_fwhm")),
        ("Rise 10-90 % (ns)", lambda s: _value(s, "pulse_rise")),
        ("Fall 90-10 % (ns)", lambda s: _value(s, "pulse_fall")),
        ("Measurement", lambda s: s["requirements"].get("pulse_fwhm")),
    )
    return figure, _rows(sources, columns) if figure else []
