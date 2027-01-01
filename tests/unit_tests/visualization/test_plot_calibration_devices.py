"""Tests for the calibration-device overlay figures."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.table import Table

from simtools.visualization import plot_calibration_devices as plots


def _products(directory, telescope, scale=1.0):
    path = Path(directory) / telescope
    path.mkdir(parents=True)
    summary = path / "calibration_device.yml"
    summary.write_text(
        yaml.safe_dump(
            {
                "device": "LSFN-design",
                "angular_distribution": "FilledCone",
                "angular_width": {"value": 2.5, "unit": "deg"},
                "pulse_shape": "Gauss",
                "results": {
                    "uniformity_rms_over_mean": {"value": 0.01 * scale, "unit": ""},
                    "blocked_fraction": {"value": 0.0, "unit": ""},
                    "pulse_fwhm": {"value": 3.0, "unit": "ns"},
                },
                "requirements": {"pulse_fwhm": "measured 2.8 ns"},
            }
        ),
        encoding="utf-8",
    )
    x = np.linspace(0.0, 1.0, 11)
    paths = [summary]
    for name, x_name, y_name in (
        ("flasher_illumination.ecsv", "radius", "relative_illumination"),
        ("flasher_pulse_shape.ecsv", "time", "relative_rate"),
    ):
        Table({x_name: x, y_name: scale * (1.0 - 0.1 * x)}).write(path / name)
        paths.append(path / name)
    return tuple(paths)


@pytest.mark.parametrize("function", [plots.plot_flasher_illumination, plots.plot_flasher_pulse])
def test_plots_overlay_sources_and_report_missing_ones(tmp_test_directory, function):
    directory = Path(tmp_test_directory) / function.__name__
    sources = {
        "new": _products(directory / "new", "LSTN-01") + _products(directory / "new", "LSTN-02"),
        "other": _products(directory / "other", "LSTN-01", 1.01),
        "old": (),
    }
    figure, rows = function(sources, directory / "figure.png")
    assert figure.is_file()
    assert [(row["Source"], row["Telescope"]) for row in rows] == [
        ("new", "LSTN-01"),
        ("new", "LSTN-02"),
        ("other", "LSTN-01"),
        ("old", plots.NO_REFERENCE),
    ]
    assert rows[0]["Device"] == "LSFN-design"


def test_plots_without_products(tmp_test_directory):
    figure, rows = plots.plot_flasher_pulse({"new": ()}, Path(tmp_test_directory) / "x.png")
    assert figure is None
    assert [(row["Source"], row["Telescope"]) for row in rows] == [("new", plots.NO_REFERENCE)]


def test_pulse_summaries_without_pulse_figure(tmp_test_directory):
    """Instantaneous pulses leave no pulse table; the summaries are still reported."""
    directory = Path(tmp_test_directory) / "instantaneous"
    paths = _products(directory, "LSTN-01")
    sources = {"new": tuple(path for path in paths if path.suffix == ".yml")}
    figure, rows = plots.plot_flasher_pulse(sources, directory / "figure.png")
    assert figure is None
    assert len(rows) == 1
    assert rows[0]["Device"] == "LSFN-design"
    assert rows[0]["Pulse shape"] == "Gauss"
    assert rows[0]["FWHM (ns)"] == pytest.approx(3.0)
    assert rows[0]["Measurement"] == "measured 2.8 ns"
