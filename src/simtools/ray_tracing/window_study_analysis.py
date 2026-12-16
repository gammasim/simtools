"""Weighted image measurements for camera-window comparisons."""

import numpy as np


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
