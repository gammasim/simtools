"""Tests for the relative photon map of the FlashCam DC flasher."""

import numpy as np
import pytest

from simtools.camera import flasher_dc_pixel_map as photons


def _pixels(x, y, shape=1, diameter=2.0, orientation=0.0, enabled=None):
    """Pixel dictionary as in the camera model (positions and diameter in cm)."""
    return {
        "x": list(x),
        "y": list(y),
        "pixel_shape": shape,
        "pixel_diameter": diameter,
        "orientation": orientation,
        "pix_on": [True] * len(x) if enabled is None else list(enabled),
    }


def _block(points_cm, weights=None):
    """Block of photons with camera-plane positions in cm and obdeect weights (default 1)."""
    positions = np.zeros((len(points_cm), 3))
    positions[:, :2] = np.asarray(points_cm, dtype=float) / 100.0
    if weights is None:
        weights = np.ones(len(points_cm))
    return {"position_m": positions, "weight": np.asarray(weights, dtype=float)}


def test_hexagon_inside_flat_to_flat():
    # Flat-to-flat diameter 2 cm: flats at 1 cm from the centre, normals at 0, 60 and 120 deg.
    # Orientation 0 puts vertices on the y axis, at the circumradius 2 / sqrt(3) = 1.155 cm.
    dx = np.array([0.0, 0.9, 1.1, 0.0, 0.0, 0.0])
    dy = np.array([0.0, 0.0, 0.0, 1.1, 1.2, 0.5])
    inside = photons._hexagon_inside(dx, dy, 2.0, 0.0)
    np.testing.assert_array_equal(inside, [True, True, False, True, False, True])


def test_hexagon_inside_respects_orientation():
    # Orientation 30 deg puts vertices on the x axis: normals at 30, 90 and 150 deg.
    dx = np.array([1.1, 1.2, 0.0, 0.0])
    dy = np.array([0.0, 0.0, 0.9, 1.1])
    np.testing.assert_array_equal(
        photons._hexagon_inside(dx, dy, 2.0, 30.0), [True, False, True, False]
    )


def test_square_inside():
    dx = np.array([0.9, 1.1, 0.0, 0.0])
    dy = np.array([0.0, 0.0, 0.9, -1.1])
    np.testing.assert_array_equal(photons._square_inside(dx, dy, 2.0), [True, False, True, False])


def test_pixel_assigner_nearest_pixel_inside_shape():
    assigner = photons.PixelAssigner(_pixels([0.0, 10.0], [0.0, 0.0], shape=2, diameter=2.0))
    index = assigner(np.array([[0.5, 0.5], [9.2, -0.4], [5.0, 0.0], [1.5, 0.0]]))
    np.testing.assert_array_equal(index, [0, 1, -1, -1])
    assert index.dtype == np.int64


def test_pixel_assigner_hexagon_gap_is_outside():
    assigner = photons.PixelAssigner(_pixels([0.0], [0.0], shape=3, diameter=2.0, orientation=30))
    np.testing.assert_array_equal(assigner(np.array([[0.0, 0.5], [0.0, 1.5]])), [0, -1])


def test_pixel_assigner_empty_points():
    assigner = photons.PixelAssigner(_pixels([0.0], [0.0]))
    assert assigner(np.empty((0, 2))).size == 0


def test_pixel_assigner_rejects_unknown_shape():
    with pytest.raises(ValueError, match="Unsupported pixel shape 9"):
        photons.PixelAssigner(_pixels([0.0], [0.0], shape=9))


def test_count_photons_per_pixel_over_blocks_and_pulses():
    pixels = _pixels([0.0, 10.0, 20.0], [0.0, 0.0, 0.0], shape=2, diameter=2.0)
    pulses = [
        [_block([[0.0, 0.0], [0.1, 0.1]]), _block([[10.0, 0.0]])],
        [_block([[10.0, 0.5], [30.0, 0.0]])],
    ]
    counts = photons.count_photons_per_pixel((iter(pulse) for pulse in pulses), pixels)
    np.testing.assert_array_equal(counts.weighted, [2, 2, 0])
    np.testing.assert_array_equal(counts.weight_squared, [2, 2, 0])
    assert counts.weighted.dtype == np.float64
    assert counts.weight_squared.dtype == np.float64


def test_count_photons_per_pixel_consumes_blocks_lazily():
    pixels = _pixels([0.0], [0.0], shape=2, diameter=2.0)
    consumed = []

    def blocks():
        for index in range(3):
            consumed.append(index)
            yield _block([[0.0, 0.0]])

    counts = photons.count_photons_per_pixel([blocks()], pixels)
    np.testing.assert_array_equal(counts.weighted, [3])
    assert consumed == [0, 1, 2]


def test_count_photons_per_pixel_sums_obdeect_weights():
    # Two photons in pixel 0 with weights 0.5 and 0.25 count 0.75, not 2; the photon of
    # weight 0.5 outside all pixels does not count.
    pixels = _pixels([0.0, 10.0], [0.0, 0.0], shape=2, diameter=2.0)
    block = _block([[0.0, 0.0], [0.1, 0.1], [10.0, 0.0], [5.0, 0.0]], [0.5, 0.25, 0.75, 0.5])
    counts = photons.count_photons_per_pixel([[block]], pixels)

    np.testing.assert_allclose(counts.weighted, [0.75, 0.75])
    np.testing.assert_allclose(counts.weight_squared, [0.5**2 + 0.25**2, 0.75**2])


def test_count_photons_per_pixel_requires_weight():
    pixels = _pixels([0.0], [0.0], shape=2, diameter=2.0)
    block = {"position_m": np.zeros((1, 3))}
    with pytest.raises(ValueError, match="no 'weight'"):
        photons.count_photons_per_pixel([[block]], pixels)


def test_relative_photons_mean_over_existing_pixels_with_photons():
    counts = photons.PhotonCounts(
        weighted=np.array([2.0, 4.0, 6.0, 100.0, 0.0]),
        weight_squared=np.array([2.0, 4.0, 6.0, 100.0, 0.0]),
    )
    existing = np.array([True, True, True, False, True])
    relative, error = photons.relative_photons(counts, existing)

    # Mean over existing pixels with photons: (2 + 4 + 6) / 3 = 4.
    np.testing.assert_allclose(relative, [0.5, 1.0, 1.5, 0.0, 0.0])
    np.testing.assert_allclose(error, [np.sqrt(2) / 4, 0.5, np.sqrt(6) / 4, 0.0, 0.0])
    assert relative.dtype == np.float64
    assert np.mean(relative[existing & (counts.weighted > 0)]) == pytest.approx(1.0)


def test_relative_photons_uses_weighted_sums_not_counts():
    # Pixel 0: weights 0.5 and 0.25 (S = 0.75, Q = 0.3125); pixel 1: one photon of weight 1.
    # Unit-weight counting would give 2 and 1 (relative 4/3 and 2/3 instead of 6/7 and 8/7).
    counts = photons.PhotonCounts(
        weighted=np.array([0.75, 1.0]), weight_squared=np.array([0.3125, 1.0])
    )
    relative, _ = photons.relative_photons(counts, [True, True])

    np.testing.assert_allclose(relative, [0.75 / 0.875, 1.0 / 0.875])
    assert not np.allclose(relative, [4 / 3, 2 / 3])


def test_relative_photons_error_is_sqrt_sum_of_squared_weights_over_mean():
    weights_pixel_0 = np.array([0.5, 0.25])
    weights_pixel_1 = np.array([0.8])
    weighted = np.array([weights_pixel_0.sum(), weights_pixel_1.sum()])
    weight_squared = np.array([np.sum(weights_pixel_0**2), np.sum(weights_pixel_1**2)])
    relative, error = photons.relative_photons(
        photons.PhotonCounts(weighted, weight_squared), [True, True]
    )

    mean = weighted.mean()
    assert mean == pytest.approx(0.775)
    np.testing.assert_allclose(error, np.sqrt(weight_squared) / mean)
    assert error[0] == pytest.approx(np.sqrt(0.3125) / mean)
    assert error[1] == pytest.approx(np.sqrt(0.64) / mean)
    np.testing.assert_allclose(relative, weighted / mean)


def test_relative_photons_unit_weights_error_is_sqrt_n_over_mean():
    counts = photons.PhotonCounts(np.array([4.0, 16.0]), np.array([4.0, 16.0]))
    _, error = photons.relative_photons(counts, [True, True])

    np.testing.assert_allclose(error, [np.sqrt(4) / 10, np.sqrt(16) / 10])


def test_relative_photons_rejects_no_photons():
    counts = photons.PhotonCounts(np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="No existing pixel has photons"):
        photons.relative_photons(counts, [True, True, True])


def test_relative_photons_rejects_shape_mismatch():
    counts = photons.PhotonCounts(np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="must match the photon counts"):
        photons.relative_photons(counts, [True, True])


def test_plot_pixel_map_masks_disabled_pixels(mocker, tmp_test_directory):
    camera = mocker.Mock(pixels={"pix_on": [True, False]})
    plot = mocker.patch.object(photons, "plot_pixel_layout_with_image", return_value="fig")
    save = mocker.patch.object(photons, "save_figure")

    photons.plot_pixel_map(np.array([1.0, 0.0]), camera, tmp_test_directory / "map")

    image = plot.call_args.kwargs["image"]
    np.testing.assert_array_equal(image.mask, [False, True])
    assert (
        plot.call_args.kwargs["color_bar_label"] == "Relative photon illumination from DC flasher"
    )
    save.assert_called_once()
    assert save.call_args.args[0] == "fig"


def test_plot_radial_map_uses_existing_pixels_and_metres(mocker, tmp_test_directory):
    camera = mocker.Mock(
        pixels={"x": [0.0, 30.0, 60.0], "y": [0.0, 40.0, 80.0], "pix_on": [True, True, False]}
    )
    fig, ax = mocker.Mock(), mocker.Mock()
    mocker.patch.object(photons.plt, "subplots", return_value=(fig, ax))
    save = mocker.patch.object(photons, "save_figure")

    photons.plot_radial_map(np.array([0.5, 1.5, 0.0]), camera, tmp_test_directory / "map")

    x, y = ax.scatter.call_args.args[:2]
    np.testing.assert_allclose(x, [0.0, 0.5])
    np.testing.assert_allclose(y, [0.5, 1.5])
    assert save.call_args.args[1].name == "map_radial"
