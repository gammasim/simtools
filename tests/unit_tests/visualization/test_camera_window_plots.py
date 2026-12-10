from pathlib import Path

import numpy as np
import pytest

from simtools.visualization.camera_window_plots import _prepare_image_pair, plot_image_pairs


def test_plot_image_pairs_writes_figure(tmp_test_directory):
    positions = np.array([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]])
    output = Path(tmp_test_directory) / "paired-images.png"
    plot_image_pairs([(1.0, positions, [1.0, 0.5], positions * 1.1, [0.8, 0.4], 10.0)], output)
    assert output.is_file()
    assert output.stat().st_size > 0


def test_paired_rows_use_independent_ranges_and_shared_normalization():
    compact = np.array([[0.99, 0.0], [1.01, 0.0]])
    broad = np.array([[9.0, 0.0], [11.0, 0.0]])
    _, _, compact_limit, edges, histograms, vmax = _prepare_image_pair(
        (1.0, compact, [1.0, 0.5], compact * 1.1, [0.8, 0.4], 10.0)
    )
    _, _, broad_limit, *_ = _prepare_image_pair(
        (2.0, broad, [2.0, 1.0], broad * 1.1, [1.6, 0.8], 10.0)
    )
    assert compact_limit < broad_limit
    assert all(hist.shape == (len(edges) - 1, len(edges) - 1) for hist in histograms)
    assert np.isclose(vmax, 1.0)


def test_offset_image_histograms_keep_the_photon_weights():
    positions = np.array([[1.0, 0.1], [1.01, 0.1]])
    _, _, _, _, histograms, _ = _prepare_image_pair(
        (2.0, positions, [1.0, 0.5], positions + 0.001, [0.8, 0.4], 10.0)
    )
    assert histograms[0].sum() == pytest.approx(1.5)
    assert histograms[1].sum() == pytest.approx(1.2)
