"""Tail-cut cleaning and Hillas parameters of camera images (numpy only).

Inputs are per-pixel photo-electrons, per-pixel mean photo-electron arrival times and pixel
positions. Positions may be in any unit (angles in degrees for the science tests); the time
gradient is in time units per position unit.

Ported from ``adapters/shower_images.py`` of obdeect-validation.
"""

import math

import numpy as np

#: Pixels closer than this factor times the median nearest-neighbour spacing are neighbours.
NEIGHBOUR_FACTOR = 1.5
#: Minimum number of cleaned pixels of a Hillas parameterisation.
MIN_PIXELS = 3
#: Default tail-cut thresholds (photo-electrons) of picture and boundary pixels.
PICTURE_THRESHOLD = 8.0
BOUNDARY_THRESHOLD = 4.0
#: Parameters of one image.
PARAMETERS = ("size", "width", "length", "distance", "skewness", "time_gradient")


def neighbour_indices(x, y, factor=NEIGHBOUR_FACTOR):
    """Return the neighbours of each pixel as an index array.

    Parameters
    ----------
    x, y : array-like
        Pixel positions.
    factor : float
        Pixels closer than this factor times the median nearest-neighbour spacing are neighbours.

    Returns
    -------
    numpy.ndarray
        Integer array (pixels, maximum number of neighbours), padded with the number of pixels.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2:
        return np.full((x.size, 0), x.size)
    distance = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(distance, np.inf)
    adjacent = distance < factor * float(np.median(distance.min(axis=1)))
    width = int(adjacent.sum(axis=1).max())
    order = np.argsort(~adjacent, axis=1, kind="stable")[:, :width]
    return np.where(np.take_along_axis(adjacent, order, axis=1), order, x.size)


def tailcut(pe, neighbours, picture=PICTURE_THRESHOLD, boundary=BOUNDARY_THRESHOLD):
    """Return the tail-cut mask of one image.

    Core pixels have at least ``picture`` photo-electrons; boundary pixels have at least
    ``boundary`` photo-electrons and touch a core pixel. One pass, no iteration.

    Parameters
    ----------
    pe : array-like
        Photo-electrons per pixel.
    neighbours : numpy.ndarray
        Neighbour indices from :func:`neighbour_indices`.
    picture, boundary : float
        Thresholds in photo-electrons.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the selected pixels.
    """
    pe = np.asarray(pe, dtype=float)
    core = pe >= picture
    touches_core = np.append(core, False)[neighbours].any(axis=1)
    return core | ((pe >= boundary) & touches_core)


def hillas(x, y, weights, times=None):
    """Return the Hillas parameters of one image.

    Parameters
    ----------
    x, y : array-like
        Pixel positions, with the camera centre at the origin.
    weights : array-like
        Photo-electrons per pixel.
    times : array-like, optional
        Arrival time per pixel; non-finite values are ignored.

    Returns
    -------
    dict or None
        ``size`` (sum of weights), ``distance`` of the centre of gravity from the origin,
        ``width``, ``length``, ``skewness`` (standardized third moment along the major axis, which
        points away from the origin; dimensionless), ``time_gradient`` (weighted least-squares slope
        of the time along the major axis, nan without two timed positions) and ``n_pixels``.
        None for fewer than ``MIN_PIXELS`` pixels or an image without spread.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    keep = weights > 0
    if np.count_nonzero(keep) < MIN_PIXELS:
        return None
    x, y, weights = x[keep], y[keep], weights[keep]
    size = float(weights.sum())
    cog_x, cog_y = float(weights @ x) / size, float(weights @ y) / size
    dx, dy = x - cog_x, y - cog_y
    covariance = np.array(
        [[weights @ (dx * dx), weights @ (dx * dy)], [weights @ (dx * dy), weights @ (dy * dy)]]
    )
    values, vectors = np.linalg.eigh(covariance / size)
    if values[1] <= 0:
        return None
    length, width = math.sqrt(values[1]), math.sqrt(max(values[0], 0.0))
    axis_x, axis_y = vectors[0, 1], vectors[1, 1]
    if cog_x * axis_x + cog_y * axis_y < 0:
        axis_x, axis_y = -axis_x, -axis_y
    along = dx * axis_x + dy * axis_y
    return {
        "size": size,
        "width": width,
        "length": length,
        "distance": math.hypot(cog_x, cog_y),
        "skewness": float(weights @ along**3) / size / length**3,
        "time_gradient": (
            math.nan if times is None else _slope(along, np.asarray(times)[keep], weights)
        ),
        "n_pixels": int(keep.sum()),
    }


def _slope(position, times, weights):
    """Return the weighted least-squares slope of times against position."""
    finite = np.isfinite(times)
    position, times, weights = position[finite], times[finite], weights[finite]
    if position.size < 2 or np.ptp(position) <= 0:
        return math.nan
    centred = position - weights @ position / weights.sum()
    return float(weights @ (centred * times) / (weights @ centred**2))


def image_parameters(
    pe, times, x, y, neighbours, picture=PICTURE_THRESHOLD, boundary=BOUNDARY_THRESHOLD
):
    """Clean one image and return the Hillas parameters of the surviving pixels.

    Parameters
    ----------
    pe, times : array-like
        Photo-electrons and arrival time per pixel.
    x, y : numpy.ndarray
        Pixel positions.
    neighbours : numpy.ndarray
        Neighbour indices from :func:`neighbour_indices`.
    picture, boundary : float
        Tail-cut thresholds in photo-electrons.

    Returns
    -------
    dict or None
        Parameters of :func:`hillas`; None if the cleaned image has too few pixels.
    """
    pe = np.asarray(pe, dtype=float)
    selected = np.flatnonzero(tailcut(pe, neighbours, picture, boundary))
    if selected.size < MIN_PIXELS:
        return None
    return hillas(x[selected], y[selected], pe[selected], np.asarray(times)[selected])
