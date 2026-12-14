"""Relative photon map of the FlashCam DC flasher from obdeect ray tracing.

The Lambertian light of the DC flasher is traced with obdeect pulse by pulse to the
camera plane (the entrance plane of the light cones). Each photon is counted with its
obdeect weight in [0, 1], so the summed weight per pixel estimates the mean number of
photons reaching it. Photons are counted per pixel without storing all photons. The
relative map is ``w_i = S_i / mean(S_j)``, where ``S_i`` is the sum of weights in pixel
``i`` and the mean runs over the existing pixels with a positive sum. The error of
``w_i`` is ``sqrt(Q_i) / mean(S_j)`` with ``Q_i`` the sum of squared weights in pixel ``i``
(for unit weights ``sqrt(N_i) / mean``).

Geometry
--------
- Photon positions are the focal-surface crossings at the camera plane [cm], in the
  frame of the camera pixel positions of :class:`model.camera.Camera`.
- A photon belongs to the pixel with the nearest centre, if it lies inside that pixel's
  shape. The pixel diameter is the flat-to-flat distance of hexagons (shapes 1 and 3,
  orientation from the camera model) and the side of squares (shape 2), as in the
  camera plots. Light in the gaps between pixels is not counted.
- Existing pixels are the enabled pixels of the camera model; HV-disabled and
  nonexistent slots are set to zero.

Not included: shadowing by the camera body, masts or other structures, quantum
efficiency, light-cone angular acceptance, and electronics.
"""

import collections
import logging
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from simtools.visualization.matplotlib_backend import pyplot as plt
from simtools.visualization.plot_camera import plot_pixel_layout_with_image
from simtools.visualization.visualize import save_figure

_logger = logging.getLogger(__name__)

_CM_PER_M = 100.0
_HEXAGON_NORMAL_STEP_DEG = 60.0
_HEXAGON_SHAPES = (1, 3)
_SQUARE_SHAPE = 2
# Per-pixel sums: ``weighted`` is the sum of photon weights (float64, the photons per pixel
# estimate) and ``weight_squared`` the sum of squared weights (float64, for the error).
PhotonCounts = collections.namedtuple("PhotonCounts", ["weighted", "weight_squared"])


def _hexagon_inside(dx, dy, diameter, orientation_deg):
    """Return whether offsets from hexagon centres lie inside flat-to-flat ``diameter``."""
    inside = np.ones(dx.shape, dtype=bool)
    orientation = np.deg2rad(orientation_deg)
    for step in range(3):
        angle = orientation + np.deg2rad(_HEXAGON_NORMAL_STEP_DEG * step)
        projection = np.abs(dx * np.cos(angle) + dy * np.sin(angle))
        inside &= projection <= diameter / 2.0
    return inside


def _square_inside(dx, dy, diameter):
    """Return whether offsets from square centres lie inside the square of side ``diameter``."""
    return np.maximum(np.abs(dx), np.abs(dy)) <= diameter / 2.0


class PixelAssigner:
    """
    Assign points in the camera plane to pixels of a camera model.

    Parameters
    ----------
    pixels : dict
        Pixel dictionary of :class:`model.camera.Camera` (``x``, ``y`` [cm],
        ``pixel_shape``, ``pixel_diameter`` [cm], ``orientation`` [deg]).

    Raises
    ------
    ValueError
        If the pixel shape is not supported.
    """

    def __init__(self, pixels):
        self.centres = np.column_stack(
            [np.asarray(pixels["x"], dtype=float), np.asarray(pixels["y"], dtype=float)]
        )
        self.shape = pixels["pixel_shape"]
        if self.shape not in (*_HEXAGON_SHAPES, _SQUARE_SHAPE):
            raise ValueError(f"Unsupported pixel shape {self.shape} for photon assignment.")
        self.diameter = float(pixels["pixel_diameter"])
        self.orientation = float(pixels.get("orientation", 0.0))
        self._tree = cKDTree(self.centres)

    @property
    def number_of_pixels(self):
        """Number of pixels of the camera."""
        return len(self.centres)

    def __call__(self, points_cm):
        """
        Return the pixel index of each point, -1 for points outside all pixels.

        Parameters
        ----------
        points_cm : numpy.ndarray
            Positions (n, 2) in the camera plane [cm].
        """
        points = np.asarray(points_cm, dtype=float).reshape(-1, 2)
        if len(points) == 0:
            return np.empty(0, dtype=np.int64)
        _, nearest = self._tree.query(points)
        dx = points[:, 0] - self.centres[nearest, 0]
        dy = points[:, 1] - self.centres[nearest, 1]
        if self.shape == _SQUARE_SHAPE:
            inside = _square_inside(dx, dy, self.diameter)
        else:
            inside = _hexagon_inside(dx, dy, self.diameter, self.orientation)
        return np.where(inside, nearest, -1).astype(np.int64)


def _block_weights(block):
    """Return the obdeect weights of a block of photons (float64)."""
    if "weight" not in block:
        raise ValueError(
            "Photon block has no 'weight'; obdeect weights are required to count photons."
        )
    return np.asarray(block["weight"], dtype=np.float64)


def count_pulses_with_total(pulses, camera_pixels):
    """Return the weighted counts per pixel and the number of traced photons of all pulses."""
    assigner = PixelAssigner(camera_pixels)
    size = assigner.number_of_pixels
    weighted = np.zeros(size, dtype=np.float64)
    weight_squared = np.zeros(size, dtype=np.float64)
    number_of_photons = 0
    for pulse in pulses:
        for block in pulse:
            positions_cm = np.asarray(block["position_m"], dtype=float)[:, :2] * _CM_PER_M
            weights = _block_weights(block)
            index = assigner(positions_cm)
            inside = index >= 0
            index, weights = index[inside], weights[inside]
            weighted += np.bincount(index, weights=weights, minlength=size)
            weight_squared += np.bincount(index, weights=weights**2, minlength=size)
            number_of_photons += len(positions_cm)
    return PhotonCounts(weighted, weight_squared), number_of_photons


def count_photons_per_pixel(pulses, camera_pixels):
    """
    Count the photons per pixel over all pulses, weighted by their obdeect weights.

    Blocks of photons are binned as they are produced; photons are not kept.

    Parameters
    ----------
    pulses : iterable
        Pulses, each an iterable of blocks with ``position_m`` (camera plane, metres) and
        ``weight`` (obdeect weights in [0, 1]).
    camera_pixels : dict
        Pixel dictionary of the camera model.

    Returns
    -------
    PhotonCounts
        Per pixel (float64, indexed by pixel ID): ``weighted`` is the sum of weights and
        ``weight_squared`` the sum of squared weights. Photons outside pixels are not counted.

    Raises
    ------
    ValueError
        If a block has no ``weight``.
    """
    counts, number_of_photons = count_pulses_with_total(pulses, camera_pixels)
    _logger.info(
        f"Traced {number_of_photons} photons; total weight inside pixels "
        f"{counts.weighted.sum():.6g}."
    )
    return counts


def relative_photons(counts, existing):
    """
    Return the relative photons per pixel and their errors.

    With ``S_i`` the weighted count and ``Q_i`` the weight-squared sum of pixel ``i``,
    the relative photons are ``S_i / mean`` and their errors ``sqrt(Q_i) / mean``, where
    ``mean`` is the mean of ``S_j`` over existing pixels with ``S_j > 0``. For unit weights
    the error reduces to ``sqrt(N_i) / mean``. Other pixels (nonexistent, disabled or
    without photons) are set to zero.

    Parameters
    ----------
    counts : PhotonCounts
        Weighted counts and weight-squared sums per pixel (see
        :func:`simtools.runners.flasher_dc_photons.count_flasher_photons`).
    existing : array-like of bool
        Existing (enabled) pixels.

    Returns
    -------
    tuple of numpy.ndarray
        Relative photons (mean 1 over the used pixels) and their errors, both float64 with
        one entry per pixel.

    Raises
    ------
    ValueError
        If no existing pixel has photons, or the shapes differ.
    """
    weighted = np.asarray(counts.weighted, dtype=np.float64)
    weight_squared = np.asarray(counts.weight_squared, dtype=np.float64)
    existing = np.asarray(existing, dtype=bool)
    if not weighted.shape == weight_squared.shape == existing.shape:
        raise ValueError("The existing-pixel mask must match the photon counts.")
    used = existing & (weighted > 0)
    if not np.any(used):
        raise ValueError("No existing pixel has photons; cannot form a relative map.")
    mean = weighted[used].mean()
    relative = np.zeros_like(weighted)
    error = np.zeros_like(weighted)
    relative[used] = weighted[used] / mean
    error[used] = np.sqrt(weight_squared[used]) / mean
    return relative, error


def plot_pixel_map(relative, camera, output_file):
    """
    Plot the relative photons on the camera.

    Parameters
    ----------
    relative : numpy.ndarray
        Relative photons per pixel (see :func:`relative_photons`).
    camera : simtools.model.camera.Camera
        Camera model.
    output_file : str or Path
        Output figure file.
    """
    existing = np.asarray(camera.pixels["pix_on"], dtype=bool)
    fig = plot_pixel_layout_with_image(
        camera,
        image=np.ma.array(relative, mask=~existing),
        color_bar_label="Relative photon illumination from DC flasher",
    )
    save_figure(fig, output_file, log_title="flasher DC relative photons")


def plot_radial_map(relative, camera, output_file):
    """
    Plot the relative photons of existing pixels against distance from the camera centre.

    Parameters
    ----------
    relative : numpy.ndarray
        Relative photons per pixel.
    camera : simtools.model.camera.Camera
        Camera model.
    output_file : str or Path
        Output figure file (suffix ``_radial`` is added to the name).
    """
    existing = np.asarray(camera.pixels["pix_on"], dtype=bool)
    radius_m = np.hypot(camera.pixels["x"], camera.pixels["y"]) / _CM_PER_M
    fig, ax = plt.subplots(dpi=300)
    ax.scatter(radius_m[existing], np.asarray(relative)[existing], s=6, alpha=0.5, linewidths=0)
    ax.set_xlabel("distance from camera centre [m]")
    ax.set_ylabel("relative photon illumination from DC flasher")
    fig.tight_layout()
    output_file = Path(output_file)
    save_figure(fig, output_file.with_name(f"{output_file.name}_radial"), close=True)
