"""Plot DC-flasher science-test results."""

import astropy.units as u
import numpy as np

from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.plot_pixels import display_pixel_positions

_MARKER_SIZE = 14
_EXTENT_MARGIN = 0.05  # m, beyond the outermost pixel centre


def plot_response(responses, pixel_x, pixel_y, active, telescope, output_file):
    """Plot relative DC response from (rate, relative response) pairs."""
    expanded_responses = [
        (rate, relative, np.zeros(len(relative), dtype=bool)) for rate, relative in responses
    ]
    plot_camera_response(expanded_responses, pixel_x, pixel_y, active, telescope, output_file)


def plot_camera_response(
    responses, pixel_x, pixel_y, active, telescope, output_file, *, rotate_angle=0 * u.deg
):
    """
    Plot the relative DC response per pixel and rate, in the camera display orientation.

    Pixels without illumination are grey; disabled pixels are outlined in black.

    Parameters
    ----------
    responses : list of tuple
        Entries ``(rate, relative, disabled)``: nominal DC rate (GHz), relative response per
        pixel (baseline on minus off, mean 1 over active pixels) and boolean disabled flag per
        pixel.
    pixel_x, pixel_y : array-like
        Raw pixel positions (m).
    active : array-like of bool
        Pixels illuminated by the DC flasher.
    telescope : str
        Telescope name.
    output_file : str or pathlib.Path
        Output PDF file.
    rotate_angle : astropy.units.Quantity, optional
        Additional camera rotation (default 0 degrees).
    """
    figure = _response_figure(responses, pixel_x, pixel_y, active, telescope, rotate_angle)
    try:
        figure.savefig(output_file)
    finally:
        plt.close(figure)


def _response_figure(responses, pixel_x, pixel_y, active, telescope, rotate_angle):
    """Build the camera map and histogram rows."""
    display_x, display_y = display_pixel_positions(
        pixel_x, pixel_y, telescope, rotate_angle=rotate_angle
    )
    active = np.asarray(active, dtype=bool)
    limit = float(np.max(np.abs(np.concatenate([display_x, display_y])))) + _EXTENT_MARGIN

    figure, axes = plt.subplots(
        len(responses), 2, figsize=(11, 4.8 * len(responses)), squeeze=False
    )
    for (rate, relative, disabled), (map_axis, hist_axis) in zip(responses, axes):
        values = np.asarray(relative, dtype=float)[active]
        disabled = np.asarray(disabled, dtype=bool)
        half_range = max(0.05, 4 * float(np.std(values)))
        map_axis.scatter(
            display_x[~active],
            display_y[~active],
            c="lightgrey",
            s=_MARKER_SIZE,
            marker="h",
        )
        image = map_axis.scatter(
            display_x[active],
            display_y[active],
            c=values,
            s=_MARKER_SIZE,
            marker="h",
            cmap="coolwarm",
            vmin=1 - half_range,
            vmax=1 + half_range,
        )
        if np.any(disabled):
            map_axis.scatter(
                display_x[disabled],
                display_y[disabled],
                s=_MARKER_SIZE,
                marker="h",
                facecolors="none",
                edgecolors="black",
                linewidths=1.0,
                label=f"disabled ({np.count_nonzero(disabled)})",
            )
            map_axis.legend(loc="upper right", fontsize=8)
        map_axis.set_xlim(-limit, limit)
        map_axis.set_ylim(-limit, limit)
        map_axis.set_aspect("equal")
        map_axis.set_xlabel("Horizontal [m]")
        map_axis.set_ylabel("Vertical [m]")
        map_axis.set_title(f"{telescope}, {rate:g} GHz: baseline (on - off) / mean")
        figure.colorbar(image, ax=map_axis, label="Relative response")
        hist_axis.hist(values, bins=50)
        hist_axis.set_xlabel("Relative response")
        hist_axis.set_ylabel("Pixels")
        hist_axis.set_title(f"RMS {np.std(values):.4f}, {values.size} active pixels")
    figure.tight_layout()
    return figure
