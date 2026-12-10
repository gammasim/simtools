"""Weighted measurements and summary plots for camera-window comparisons."""

import numpy as np

from simtools.visualization.matplotlib_backend import pyplot as plt


def measure_image(position_m, weights, sampling_area_m2, sampled_photons, effective_focal_length_m):
    """Measure weighted centroid, D80 and effective area.

    Parameters
    ----------
    position_m : array_like
        Detected focal-plane positions, shape (n, 2) or (n, 3), in metres.
    weights : array_like
        Optical weights of the detected photons.
    sampling_area_m2 : float
        Area on which the incident photons were sampled.
    sampled_photons : int
        Number of incident photons.
    effective_focal_length_m : float
        Effective focal length used to convert focal-plane positions to sky angles.

    Returns
    -------
    dict
        Centroid in metres and degrees, D80 in degrees, effective area in m2, and photon counts.
    """
    positions = np.asarray(position_m, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if positions.size == 0 and weight.size == 0:
        positions = np.empty((0, 2), dtype=float)
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError("position_m must have shape (n, 2) or (n, 3)")
    if len(positions) != len(weight):
        raise ValueError("positions and weights must have the same length")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(weight)):
        raise ValueError("positions and weights must be finite")
    if np.any(weight < 0):
        raise ValueError("weights must be non-negative")
    if sampled_photons < len(weight) or sampled_photons < 1:
        raise ValueError("sampled_photons must be positive and at least the detected count")
    if sampling_area_m2 <= 0 or effective_focal_length_m <= 0:
        raise ValueError("sampling area and effective focal length must be positive")
    total_weight = float(weight.sum())
    if total_weight <= 0 or len(weight) == 0:
        return {
            "centroid_x_m": np.nan,
            "centroid_y_m": np.nan,
            "centroid_x_deg": np.nan,
            "centroid_y_deg": np.nan,
            "d80_deg": np.nan,
            "effective_area_m2": 0.0,
            "detected_photons": len(weight),
            "sampled_photons": sampled_photons,
        }
    centroid_x = float(np.dot(weight, positions[:, 0]) / total_weight)
    centroid_y = float(np.dot(weight, positions[:, 1]) / total_weight)
    radius = np.hypot(positions[:, 0] - centroid_x, positions[:, 1] - centroid_y)
    order = np.argsort(radius)
    index = min(int(np.searchsorted(np.cumsum(weight[order]), 0.8 * total_weight)), len(radius) - 1)
    radians_to_degrees = 180.0 / np.pi
    scale = radians_to_degrees / effective_focal_length_m
    return {
        "centroid_x_m": centroid_x,
        "centroid_y_m": centroid_y,
        "centroid_x_deg": centroid_x * scale,
        "centroid_y_deg": centroid_y * scale,
        "d80_deg": 2.0 * radius[order][index] * scale,
        "effective_area_m2": sampling_area_m2 * total_weight / sampled_photons,
        "detected_photons": len(weight),
        "sampled_photons": sampled_photons,
    }


def plot_comparison(offset_deg, cases, output_path):
    """Write centroid, D80 and transmission comparisons against camera offset.

    ``cases`` maps case names ("reference", "flat", "spherical") to column dictionaries.
    The first panel shows centroid shifts of the spherical relative to the flat window.
    """
    offset = np.asarray(offset_deg, dtype=float)
    labels = {
        "reference": "No window traced (camera_filter)",
        "flat": "Flat window",
        "spherical": "Spherical window",
    }
    fig, axes = plt.subplots(3, 1, sharex=True, constrained_layout=True, figsize=(8, 9))
    for key, label in (("centroid_x_deg", "x"), ("centroid_y_deg", "y")):
        axes[0].plot(
            offset,
            np.asarray(cases["spherical"][key]) - np.asarray(cases["flat"][key]),
            label=label,
        )
    axes[0].set_ylabel("Centroid shift, spherical - flat [deg]")
    axes[0].legend()
    for name, columns in cases.items():
        axes[1].plot(offset, columns["d80_deg"], label=labels[name])
        axes[2].plot(offset, columns["window_transmission"], label=labels[name])
    axes[1].set_ylabel("D80 [deg]")
    axes[1].legend()
    axes[2].set_ylabel("Window transmission")
    axes[2].set_xlabel("Camera offset [deg]")
    axes[2].legend()
    fig.savefig(output_path)
    plt.close(fig)


def plot_image_pairs(samples, output_path):
    """Plot paired weighted focal-plane images with row-specific angular bins.

    Each sample is ``(offset_deg, flat_positions_m, flat_weights,
    curved_positions_m, curved_weights, effective_focal_length_m)``. Positions may have two or
    three columns; the first two are focal-plane x and y in metres.
    """
    if not samples:
        raise ValueError("at least one paired image sample is required")
    prepared = [_prepare_image_pair(sample) for sample in samples]
    fig, axes = plt.subplots(
        len(prepared), 2, squeeze=False, constrained_layout=True, figsize=(9, 4 * len(prepared))
    )
    for row, pair in enumerate(prepared):
        _draw_image_pair(fig, axes[row], pair)
    fig.savefig(output_path)
    plt.close(fig)


def _prepare_image_pair(sample, bins=80):
    offset, reference_pos, reference_weight, curved_pos, curved_weight, focal_length = sample
    if focal_length <= 0:
        raise ValueError("effective focal length must be positive")
    panels = [
        _prepare_image(positions, weights, focal_length)
        for positions, weights in ((reference_pos, reference_weight), (curved_pos, curved_weight))
    ]
    centroids = [
        np.average(xy, axis=0, weights=weights)
        for xy, weights in panels
        if len(xy) and np.sum(weights) > 0
    ]
    center = np.mean(centroids, axis=0) if centroids else np.zeros(2)
    relative = [xy - center for xy, _ in panels if len(xy)]
    max_abs = max((float(np.max(np.abs(xy))) for xy in relative), default=0.0)
    limit = max_abs * 1.05 if max_abs > 0 else 0.01
    edges = np.linspace(-limit, limit, bins + 1)
    histograms = [
        np.histogram2d(
            xy[:, 0] - center[0], xy[:, 1] - center[1], bins=(edges, edges), weights=weights
        )[0]
        for xy, weights in panels
    ]
    vmax = max((float(hist.max(initial=0.0)) for hist in histograms), default=0.0) or 1.0
    return offset, center, limit, edges, histograms, vmax


def _prepare_image(positions, weights, focal_length):
    positions = np.asarray(positions, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError("positions must have shape (n, 2) or (n, 3)")
    if len(positions) != len(weights) or np.any(weights < 0):
        raise ValueError("each image needs matching positions and non-negative weights")
    xy_deg = positions[:, :2] * (180.0 / np.pi / focal_length)
    return xy_deg, weights


def _draw_image_pair(fig, axes, pair):
    offset, center, limit, edges, histograms, vmax = pair
    images = []
    titles = ("Flat window", "Spherical window")
    for axis, histogram, title in zip(axes, histograms, titles, strict=True):
        image = axis.pcolormesh(
            edges,
            edges,
            histogram.T,
            vmin=0.0,
            vmax=vmax,
            shading="auto",
            cmap="viridis",
        )
        images.append(image)
        axis.set_title(
            f"{title}; offset {offset:g} deg; field +/-{limit:g} deg\n"
            f"center ({center[0]:g}, {center[1]:g}) deg"
        )
        axis.set_xlabel("Sky x relative to pair centre [deg]")
        axis.set_ylabel("Sky y relative to pair centre [deg]")
        axis.set_aspect("equal")
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
    fig.colorbar(images[-1], ax=axes, label="Weighted photons per angular bin")
