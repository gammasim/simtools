"""Tests of the illuminator plots."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from simtools.science_tests import illuminator
from simtools.visualization import plot_illuminator


def _products(directory, scale):
    directory.mkdir()
    x = np.array([-0.05, 0.0, 0.05, 0.0])
    y = np.array([0.0, 0.0, 0.0, 0.05])
    images = scale * np.array([[10.0, 30.0, 10.0, 0.0], [12.0, 28.0, 12.0, 0.0]])
    summary, pixels = illuminator.image_tables(x, y, images, {"light_source": "ILLN-02"})
    paths = (directory / illuminator.SUMMARY_FILE, directory / illuminator.PIXEL_FILE)
    summary.write(paths[0], format="ascii.ecsv")
    pixels.write(paths[1], format="ascii.ecsv")
    return paths


def test_plot_report(tmp_test_directory):
    sources = {
        "sim_telarray": _products(Path(tmp_test_directory) / "a", 1.0),
        "obdeect": _products(Path(tmp_test_directory) / "b", 1.1),
        "baseline": (),
    }
    figure, rows = plot_illuminator.plot_report(sources, Path(tmp_test_directory) / "figure.png")
    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["sim_telarray", "obdeect"]
    assert rows[0]["Illuminator"] == "ILLN-02"
    assert rows[0]["Events"] == 2
    assert rows[0]["pe_total (pe)"] == "51"


def test_plot_report_without_products(tmp_test_directory):
    assert plot_illuminator.plot_report({"a": ()}, Path(tmp_test_directory) / "f.png") == (None, [])


def test_plot_comparison():
    pdf_pages = MagicMock()
    plot_illuminator.plot_comparison(
        {"LSTN-01": {"changes": {"pe_total": {"limit_fraction": 0.5}, "other": {}}}}, pdf_pages
    )
    plot_illuminator.plot_comparison({"LSTN-01": {"changes": {}}}, pdf_pages)
    assert pdf_pages.add.call_count == 2
