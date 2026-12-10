import numpy as np
import pytest

from simtools.ray_tracing.window_study_analysis import (
    _prepare_image_pair,
    measure_image,
    plot_image_pairs,
)


def test_measure_image_weighted_metrics():
    positions = np.array([[0.0, 0.0, 1.0], [0.01, 0.0, 1.0], [0.02, 0.0, 1.0]])
    result = measure_image(positions, [1.0, 2.0, 1.0], 10.0, 8, 1.0)
    assert result["centroid_x_deg"] == pytest.approx(0.01 * 180 / np.pi)
    assert result["centroid_y_deg"] == pytest.approx(0.0)
    assert result["d80_deg"] == pytest.approx(0.02 * 180 / np.pi)
    assert result["centroid_x_m"] == pytest.approx(0.01)
    assert result["effective_area_m2"] == pytest.approx(5.0)


@pytest.mark.parametrize(("positions", "weights"), [([], []), ([[0, 0]], [0])])
def test_measure_image_reports_undefined_psf_for_no_weight(positions, weights):
    result = measure_image(positions, weights, 1.0, 10, 1.0)
    assert np.isnan(result["centroid_x_deg"])
    assert np.isnan(result["d80_deg"])
    assert result["effective_area_m2"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("positions", "weights", "area", "sampled", "focal", "message"),
    [
        ([[0, 0]], [1, 1], 1, 1, 1, "same length"),
        ([[0, 0]], [-1], 1, 1, 1, "non-negative"),
        ([[0, 0]], [1], 0, 1, 1, "positive"),
    ],
)
def test_measure_image_rejects_invalid_input(positions, weights, area, sampled, focal, message):
    with pytest.raises(ValueError, match=message):
        measure_image(positions, weights, area, sampled, focal)


def test_plot_image_pairs_writes_figure(tmp_path):
    positions = np.array([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]])
    output = tmp_path / "paired-images.png"
    plot_image_pairs([(1.0, positions, [1.0, 0.5], positions * 1.1, [0.8, 0.4], 10.0)], output)
    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_image_pairs_uses_tight_row_ranges_and_paired_normalization(tmp_path, monkeypatch):
    import matplotlib.axes

    calls = []
    original = matplotlib.axes.Axes.pcolormesh

    def record_mesh(self, x, y, values, *args, **kwargs):
        if np.shape(values) == (80, 80):
            calls.append((np.asarray(x), np.asarray(y), kwargs["vmin"], kwargs["vmax"]))
        return original(self, x, y, values, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "pcolormesh", record_mesh)
    compact = np.array([[0.99, 0.0], [1.01, 0.0]])
    broad = np.array([[9.0, 0.0], [11.0, 0.0]])
    output = tmp_path / "paired-ranges.png"
    plot_image_pairs(
        [
            (1.0, compact, [1.0, 0.5], compact * 1.1, [0.8, 0.4], 10.0),
            (2.0, broad, [2.0, 1.0], broad * 1.1, [1.6, 0.8], 10.0),
        ],
        output,
    )
    assert len(calls) == 4
    assert np.array_equal(calls[0][0], calls[1][0])
    assert np.array_equal(calls[2][0], calls[3][0])
    assert calls[0][3] == calls[1][3]
    assert calls[2][3] == calls[3][3]
    assert (calls[0][0][-1] - calls[0][0][0]) < (calls[2][0][-1] - calls[2][0][0])
    assert output.is_file()


def test_offset_image_histograms_keep_the_photon_weights():
    positions = np.array([[1.0, 0.1], [1.01, 0.1]])
    _, _, _, _, histograms, _ = _prepare_image_pair(
        (2.0, positions, [1.0, 0.5], positions + 0.001, [0.8, 0.4], 10.0)
    )
    assert histograms[0].sum() == pytest.approx(1.5)
    assert histograms[1].sum() == pytest.approx(1.2)
