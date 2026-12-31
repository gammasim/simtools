from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from simtools.io import science_products
from simtools.visualization import plot_image_parameters as plots
from simtools.visualization.visualize import pdf_report


def _write(path, events=20, size=100.0):
    table = Table()
    table["multiplicity"] = np.arange(events) % 3 + 1
    for name in ("size", "width", "length"):
        table[name] = np.linspace(1.0, 2.0, events) * size
    table.write(path, format="hdf5", path=science_products.IMAGE_PARAMETERS_PATH)
    return [path]


def test_plot_image_parameters(tmp_test_directory):
    root = Path(tmp_test_directory)
    sources = {
        "one": _write(root / "one.hdf5"),
        "two": _write(root / "two.hdf5", size=110.0),
        "none": (),
    }

    figure, rows = plots.plot_image_parameters(sources, root / "figure.png")

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["one", "two"]
    assert rows[0]["Cleaned images"] == 20
    assert rows[0]["Mean multiplicity"] == pytest.approx(1.95)


def test_plot_image_parameters_without_images(tmp_test_directory):
    root = Path(tmp_test_directory)

    assert plots.plot_image_parameters({"none": ()}, root / "a.png") == (None, [])
    figure, rows = plots.plot_image_parameters(
        {"empty": _write(root / "empty.hdf5", events=0)}, root / "b.png"
    )
    assert figure.is_file()
    assert rows[0]["Median size (p.e.)"] is None


def test_plot_relative_changes(tmp_test_directory):
    changes = {
        "size (20)": {
            "metric": "size",
            "zenith_deg": 20.0,
            "relative": 0.02,
            "relative_standard_error": 0.001,
        }
    }
    with pdf_report(Path(tmp_test_directory) / "report.pdf") as pdf_pages:
        plots.plot_relative_changes(changes, {"size": 0.01, "width": 0.01}, "title", pdf_pages)
        plots.plot_relative_changes({}, {"size": 0.01}, "empty", pdf_pages)
        assert len(pdf_pages) == 2
