import math

import numpy as np
import pytest

from simtools.camera import image_parameters as ip


def _grid(n=11):
    """Square grid of pixels with unit spacing, centred on the origin."""
    axis = np.arange(n) - n // 2
    x, y = np.meshgrid(axis, axis)
    return x.ravel().astype(float), y.ravel().astype(float)


def test_neighbour_indices():
    x, y = _grid(3)
    neighbours = ip.neighbour_indices(x, y)

    assert neighbours.shape == (9, 8)  # diagonal pixels are within 1.5 spacings
    assert sorted(n for n in neighbours[4] if n < 9) == [0, 1, 2, 3, 5, 6, 7, 8]
    assert sorted(n for n in neighbours[0] if n < 9) == [1, 3, 4]
    assert ip.neighbour_indices([0.0], [0.0]).shape == (1, 0)


def test_tailcut_keeps_core_and_touching_boundary_pixels():
    x, y = _grid(7)
    neighbours = ip.neighbour_indices(x, y)
    pe = np.zeros(x.size)
    centre = 24
    pe[centre], pe[centre + 1], pe[centre + 3], pe[centre - 1] = 8, 4, 7, 3

    mask = ip.tailcut(pe, neighbours)

    assert np.flatnonzero(mask).tolist() == [centre, centre + 1]


def test_hillas_of_an_elongated_image():
    x = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    y = np.array([0.1, 0.1, 0.1, -0.1, -0.1, -0.1])
    weights = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])

    result = ip.hillas(x, y, weights, times=2.0 * x)

    assert result["size"] == pytest.approx(60)
    assert result["distance"] == pytest.approx(2.0)
    assert result["length"] == pytest.approx(math.sqrt(2 / 3))
    assert result["width"] == pytest.approx(0.1)
    assert result["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert result["time_gradient"] == pytest.approx(2.0)
    assert result["n_pixels"] == 6
    # the major axis points away from the origin on either side
    assert ip.hillas(-x, y, weights, times=2.0 * x)["time_gradient"] == pytest.approx(2.0)


def test_hillas_degenerate_images():
    assert ip.hillas([0, 1, 2], [0, 0, 0], [1, 1, 0]) is None
    assert ip.hillas([1, 1, 1], [0, 0, 0], [1, 1, 1]) is None
    line = ip.hillas([0, 1, 2], [0, 0, 0], [1, 1, 1])
    assert line["width"] == 0
    assert math.isnan(line["time_gradient"])
    untimed = ip.hillas([0, 1, 2], [0, 0, 0], [1, 1, 1], times=[1.0, np.nan, np.nan])
    assert math.isnan(untimed["time_gradient"])


def test_image_parameters_cleans_before_parameterising():
    x, y = _grid()
    neighbours = ip.neighbour_indices(x, y)
    pe = np.zeros(x.size)
    pe[60:63] = 20
    pe[0] = 6  # isolated boundary-level pixel
    times = np.where(pe > 0, x, np.nan)

    result = ip.image_parameters(pe, times, x, y, neighbours)

    assert result["size"] == 60
    assert result["n_pixels"] == 3
    assert result["time_gradient"] == pytest.approx(1.0)
    assert ip.image_parameters(np.zeros(x.size), times, x, y, neighbours) is None
