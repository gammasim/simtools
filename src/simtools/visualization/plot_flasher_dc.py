"""Plot DC-flasher science-test results."""

import numpy as np

from simtools.visualization.matplotlib_backend import pyplot as plt


def plot_response(responses, pixel_x, pixel_y, active, telescope, output_file):
    """Plot the relative DC response (baseline on minus off, mean 1) per pixel and rate."""
    figure, axes = plt.subplots(
        len(responses), 2, figsize=(11, 4.5 * len(responses)), squeeze=False
    )
    for (rate, relative), (map_axis, hist_axis) in zip(responses, axes):
        values = relative[active]
        half_range = max(0.05, 4 * float(np.std(values)))
        image = map_axis.scatter(
            pixel_x[active],
            pixel_y[active],
            c=values,
            s=14,
            marker="h",
            cmap="coolwarm",
            vmin=1 - half_range,
            vmax=1 + half_range,
        )
        map_axis.set_aspect("equal")
        map_axis.set_xlabel("Camera x [m]")
        map_axis.set_ylabel("Camera y [m]")
        map_axis.set_title(f"{telescope}, {rate:g} GHz: baseline (on - off) / mean")
        figure.colorbar(image, ax=map_axis, label="Relative response")
        hist_axis.hist(values, bins=50)
        hist_axis.set_xlabel("Relative response")
        hist_axis.set_ylabel("Pixels")
        hist_axis.set_title(f"RMS {np.std(values):.4f}, {values.size} active pixels")
    figure.tight_layout()
    figure.savefig(output_file)
    plt.close(figure)
