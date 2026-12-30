#!/usr/bin/python3

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy import units as u

from simtools.visualization import plot_corsika_histograms
from simtools.visualization.plot_corsika_histograms import (
    _build_all_photon_figures,
    export_all_photon_figures_pdf,
)


@pytest.fixture
def hist_1d_factory():
    def factory(**overrides):
        base = {
            "is_1d": True,
            "hist_values": [np.array([1, 2, 3])],
            "x_bin_edges": [np.array([0, 1, 2, 3])],
            "x_axis_title": "X",
            "x_axis_unit": u.m,
            "y_axis_title": "Y",
            "y_axis_unit": u.dimensionless_unscaled,
            "x_bins": ["", "", "", ""],
            "log_y": False,
            "title": "1D Histogram",
            "input_file_name": "file1",
        }
        base.update(overrides)
        return base

    return factory


@pytest.fixture
def hist_2d_factory():
    def factory(**overrides):
        base = {
            "is_1d": False,
            "hist_values": [np.array([[1, 2], [3, 4]])],
            "x_bin_edges": [np.array([0, 1, 2])],
            "y_bin_edges": [np.array([0, 1, 2])],
            "x_axis_title": "X",
            "x_axis_unit": u.m,
            "y_axis_title": "Y",
            "y_axis_unit": u.m,
            "z_axis_title": "Z",
            "z_axis_unit": u.dimensionless_unscaled,
            "log_z": False,
            "title": "2D Histogram",
            "input_file_name": "file1",
        }
        base.update(overrides)
        return base

    return factory


def test_export_all_photon_figures_pdf(tmp_path, mocker, hist_1d_factory):
    mock_hist = mocker.Mock()
    mock_hist.hist = {
        "test_hist": hist_1d_factory(
            title="Test Histogram",
            input_file_name="test_file",
        )
    }

    pdf_path = tmp_path / "output.pdf"
    export_all_photon_figures_pdf(mock_hist, pdf_path)

    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 0


def test_build_all_photon_figures_1d_and_2d(mocker, hist_1d_factory, hist_2d_factory):
    mock_hist_1d = mocker.Mock()
    mock_hist_1d.hist = {"hist_1d": hist_1d_factory(title="1D Histogram")}
    mock_hist_2d = mocker.Mock()
    mock_hist_2d.hist = {"hist_2d": hist_2d_factory(title="2D Histogram", input_file_name="file2")}

    figs_1d = _build_all_photon_figures([mock_hist_1d])
    figs_2d = _build_all_photon_figures([mock_hist_2d])

    assert len(figs_1d) == 1
    assert hasattr(figs_1d[0], "savefig")
    assert len(figs_2d) == 1
    assert hasattr(figs_2d[0], "savefig")


def test_plot_1d_with_labels(mocker, hist_1d_factory):
    hist_dict1 = hist_1d_factory(title="Test 1D", input_file_name="file1")
    hist_dict2 = hist_1d_factory(hist_values=[np.array([2, 3, 4])], input_file_name="file2")
    labels = ["First", "Second"]
    figs = plot_corsika_histograms._plot_1d([hist_dict1, hist_dict2], labels=labels)
    assert len(figs) == 1
    assert [item.get_text() for item in figs[0].axes[0].get_legend().get_texts()] == labels


def test_plot_1d_log_scale(hist_1d_factory):
    hist_dict = hist_1d_factory(
        hist_values=[np.array([1, 10, 100])],
        x_bin_edges=[np.array([1, 10, 100, 1000])],
        x_bins=["", "", "", "log"],
        log_y=True,
        title="Log 1D",
    )
    figs = plot_corsika_histograms._plot_1d([hist_dict])
    assert len(figs) == 1
    assert figs[0].axes[0].get_xscale() == "log"
    assert figs[0].axes[0].get_yscale() == "log"


def test_plot_1d_empty_list():
    figs = plot_corsika_histograms._plot_1d([])
    assert figs == []


def test_plot_2d_with_labels(mocker, hist_2d_factory):
    hist_dict1 = hist_2d_factory(input_file_name="file1")
    hist_dict2 = hist_2d_factory(hist_values=[np.array([[2, 3], [4, 5]])], input_file_name="file2")
    labels = ["First", "Second"]
    figs = plot_corsika_histograms._plot_2d([hist_dict1, hist_dict2], labels=labels)
    assert len(figs) == 2
    for fig in figs:
        assert hasattr(fig, "savefig")
        assert fig.axes[0].collections[0].get_rasterized()


def test_plot_2d_log_scale(mocker, hist_2d_factory):
    hist_dict = hist_2d_factory(
        hist_values=[np.array([[1, 10], [100, 1000]])],
        x_bin_edges=[np.array([1, 10, 100])],
        y_bin_edges=[np.array([1, 10, 100])],
        log_z=True,
        title="Log 2D",
    )
    figs = plot_corsika_histograms._plot_2d([hist_dict])
    assert len(figs) == 1
    from matplotlib.colors import LogNorm

    assert isinstance(figs[0].axes[0].collections[0].norm, LogNorm)


@pytest.mark.parametrize(
    ("values", "limits"),
    [
        ([[0, 10], [100, 1000]], (1, 1000)),
        ([[0, 0.01], [0.1, 0.5]], (0.01, 0.5)),
        ([[0, 0]], (1, 2)),
    ],
)
def test_plot_2d_log_scale_covers_all_positive_values(hist_2d_factory, values, limits):
    hist_dict = hist_2d_factory(
        hist_values=[np.array(values)],
        x_bin_edges=[np.array([1, 10, 100])],
        y_bin_edges=[np.arange(len(values) + 1)],
        log_z=True,
    )
    (figure,) = plot_corsika_histograms._plot_2d([hist_dict])
    norm = figure.axes[0].collections[0].norm
    np.testing.assert_allclose((norm.vmin, norm.vmax), limits)


def test_plot_2d_empty_list():
    figs = plot_corsika_histograms._plot_2d([])
    assert figs == []


def test_plot_histogram_curve_with_uncertainties(mocker):
    fig, ax = plt.subplots()
    bin_centers = np.array([1, 2, 3])
    hist_values = np.array([10, 20, 30])
    uncertainties = np.array([1, 2, 3])
    color = "blue"
    label = "Test"
    errorbar_mock = mocker.patch.object(ax, "errorbar")
    plot_corsika_histograms._plot_histogram_curve(
        ax, bin_centers, hist_values, uncertainties, color, label
    )
    errorbar_mock.assert_called_once()
    plt.close(fig)
