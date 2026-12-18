import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.histogram.fits import (
    HISTOGRAM_EDGE,
    HISTOGRAM_VALUES,
    histogram_hdus,
    read_histograms,
)
from simtools.histogram.histogram import Histogram


def test_histograms_round_trip_1d_and_3d():
    expected = {
        "one_dimensional": Histogram.from_edges(
            [np.array([0.0, 1.0, 3.0])],
            values=np.array([2, 4]),
            axis_names=["energy"],
            axis_units=["TeV"],
        ),
        "three_dimensional": Histogram.from_edges(
            [np.array([0.0, 2.0]), np.array([1.0, 3.0, 4.0]), np.array([-1.0, 0.0])],
            values=np.arange(2).reshape(1, 2, 1),
            axis_names=["x", "y", "z"],
            axis_units=["m", None, "deg"],
        ),
    }
    hdus = fits.HDUList([fits.PrimaryHDU(), *histogram_hdus({"ref": expected})])
    actual = read_histograms(hdus)["ref"]
    for name, histogram in expected.items():
        np.testing.assert_array_equal(actual[name].values, histogram.values)
        assert actual[name].axis_names == histogram.axis_names
        assert actual[name].axis_units == histogram.axis_units
        for actual_edges, expected_edges in zip(actual[name].edges, histogram.edges, strict=True):
            np.testing.assert_array_equal(actual_edges, expected_edges)


def test_read_histograms_without_index_returns_empty():
    assert read_histograms(fits.HDUList([fits.PrimaryHDU()])) == {}


def test_histogram_images_preserve_asymmetric_shape_and_missing_axes(tmp_test_directory):
    from simtools.io import fits_stream_writer, table_handler

    edges = [np.arange(3), np.array([0.0, 0.1, 0.7, 2.0]), np.arange(5)]
    values = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    expected = Histogram.from_edges(edges, values=values)
    path = tmp_test_directory / "test.trigger_histograms.fits.zst"
    fits_stream_writer.write_table_chunks(
        [[Table({"reference_id": ["ref"]}, meta={"EXTNAME": "TRIGGER_REFERENCE_METADATA"})]],
        path,
        extra_hdus=histogram_hdus({"ref": {"test": expected}}),
    )
    with table_handler.open_fits(path) as hdus:
        actual = read_histograms(hdus)["ref"]["test"]
    np.testing.assert_array_equal(actual.values, values)
    for result, original in zip(actual.edges, edges, strict=True):
        np.testing.assert_array_equal(result, original)
    assert actual.axis_names is None
    assert actual.axis_units is None


def _single_histogram_hdus(values):
    histogram = Histogram.from_edges([np.array([0.0, 1.0, 2.0])], values=values)
    return fits.HDUList([fits.PrimaryHDU(), *histogram_hdus({"ref": {"h": histogram}})])


def test_read_histograms_rejects_missing_edge_image():
    hdus = _single_histogram_hdus(np.array([1, 2]))
    del hdus[HISTOGRAM_EDGE]
    with pytest.raises(ValueError, match="references a missing image HISTOGRAM_EDGE 2"):
        read_histograms(hdus)


def test_read_histograms_rejects_non_image_values():
    hdus = _single_histogram_hdus(np.array([1, 2]))
    hdus[HISTOGRAM_VALUES] = fits.BinTableHDU(Table({"a": [1]}), name=HISTOGRAM_VALUES, ver=1)
    with pytest.raises(
        ValueError, match="Expected a numeric histogram image at HISTOGRAM_VALUES 1"
    ):
        read_histograms(hdus)


def test_read_histograms_rejects_duplicate_index_keys():
    hdus = _single_histogram_hdus(np.array([1, 2]))
    index = hdus["HISTOGRAM_INDEX"]
    index.data = np.concatenate([index.data, index.data])
    with pytest.raises(ValueError, match="Duplicate histogram index key"):
        read_histograms(hdus)


def test_histogram_hdus_rejects_keys_colliding_after_fits_padding():
    histogram = Histogram.from_edges([np.arange(3)], values=np.array([1, 2]))
    with pytest.raises(ValueError, match="Duplicate histogram index key"):
        histogram_hdus({"ref": {"h": histogram, "h ": histogram}})
