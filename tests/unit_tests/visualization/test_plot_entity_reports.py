"""Tests for the entity-report plots: figures, key numbers and missing inputs."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.table import Table

from simtools.visualization import plot_entity_reports as plots


def _write_optics(path, offsets, scale=1.0):
    """Write a ray-tracing table with the on-axis point and points along x and y."""
    points = [(0.0, 0.0)] + [(offset, 0.0) for offset in offsets]
    points += [(0.0, offset) for offset in offsets]
    off_x = np.array([point[0] for point in points])
    off_y = np.array([point[1] for point in points])
    angle = np.hypot(off_x, off_y)
    table = Table(
        {
            "off_x": off_x,
            "off_y": off_y,
            "off axis angle": angle,
            "psf_cm": scale * (10.0 + 2.0 * angle),
            "eff_area": 100.0 - 10.0 * angle,
            "eff_flen": 1000.0 + angle,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(path, format="ascii.ecsv", overwrite=True)
    return path


def _write_throughput(directory, name, summary, wavelength, efficiency):
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / f"{name}_summary.yml"
    values = {key: {"value": value} for key, value in summary.items()}
    summary_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    spectrum = directory / f"{name}_shower.ecsv"
    Table({"wl": wavelength, "eff": efficiency}).write(
        spectrum, format="ascii.ecsv", overwrite=True
    )
    return summary_path, spectrum


def _write_table(path, names, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    Table(rows=rows, names=names).write(path, format="ascii.ecsv", overwrite=True)
    return path


def test_plot_optics_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    sources = {
        "release": (_write_optics(tmp / "a" / "ray_tracing_a.ecsv", [1.0, 2.0]),),
        # Different x-grid and twice the D80: ratios are far outside the panel limits.
        "baseline": (
            _write_optics(tmp / "b" / "ray_tracing_b.ecsv", [0.5, 1.0, 1.5, 2.0], scale=2.0),
        ),
    }
    figure, rows = plots.plot_optics(sources, tmp / "optics.png")

    assert figure == tmp / "optics.png"
    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["release", "baseline"]
    release, baseline = rows
    assert release["D80 on-axis (cm)"] == pytest.approx(10.0)
    assert release["D80 at 2 deg (cm)"] == pytest.approx(14.0)
    assert release["Eff. area on-axis (m2)"] == pytest.approx(100.0)
    assert release["Eff. focal length at 1 deg (cm)"] == pytest.approx(1001.0)
    assert baseline["D80 on-axis (cm)"] == pytest.approx(20.0)
    assert baseline["D80 at 2 deg (cm)"] == pytest.approx(28.0)


def test_plot_optics_without_data(tmp_test_directory):
    output = Path(tmp_test_directory) / "optics.png"
    assert plots.plot_optics({"release": (), "baseline": ()}, output) == (None, [])
    assert not output.exists()


def test_plot_throughput_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    wavelength = [300.0, 400.0, 500.0, 600.0]
    release = _write_throughput(
        tmp / "a",
        "release",
        {"tel_eff": 0.25, "cam_eff": 0.8, "reflectivity": 0.9, "tot_sens": 12.5},
        wavelength,
        [0.0, 0.1, 0.2, 0.1],
    )
    baseline = _write_throughput(
        tmp / "b",
        "baseline",
        {"tel_eff": 0.5, "cam_eff": 0.7, "reflectivity": 0.85, "tot_sens": 10.0},
        wavelength,
        [0.0, 0.2, 0.4, 0.2],
    )
    figure, rows = plots.plot_throughput(
        {"release": release, "baseline": baseline}, tmp / "throughput.png"
    )

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["release", "baseline"]
    assert rows[0]["Telescope efficiency"] == pytest.approx(0.25)
    assert rows[0]["Cherenkov/sqrt(NSB)"] == pytest.approx(12.5)
    assert rows[1]["Telescope efficiency"] == pytest.approx(0.5)
    assert rows[1]["Mirror reflectivity"] == pytest.approx(0.85)


def test_plot_throughput_summary_without_spectra(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    summary = _write_throughput(
        tmp / "a",
        "release",
        {"tel_eff": 0.25, "cam_eff": 0.8, "reflectivity": 0.9, "tot_sens": 12.5},
        [300.0],
        [0.1],
    )[0]
    figure, rows = plots.plot_throughput(
        {"release": (summary,), "baseline": ()}, tmp / "throughput.png"
    )

    assert figure is None
    assert len(rows) == 1
    assert rows[0]["Source"] == "release"
    assert rows[0]["Camera efficiency"] == pytest.approx(0.8)


def test_plot_throughput_without_data(tmp_test_directory):
    output = Path(tmp_test_directory) / "throughput.png"
    assert plots.plot_throughput({"release": (), "baseline": ()}, output) == (None, [])


def test_plot_pedestals_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    names = ("gain", "pixel", "pedestal_mean", "pedestal_std")
    release = _write_table(
        tmp / "a" / "pedestal_summary.ecsv",
        names,
        [
            ("HG", 0, 5.0, 1.0),
            ("HG", 1, 7.0, 3.0),
            ("LG", 0, 50.0, 2.0),
            ("LG", 1, 60.0, 4.0),
        ],
    )
    baseline = _write_table(
        tmp / "b" / "pedestal_summary.ecsv",
        names,
        [("HG", 0, 10.0, 1.0), ("HG", 1, 20.0, 2.0), ("HG", 2, 30.0, 3.0), ("LG", 0, 100.0, 5.0)],
    )
    figure, rows = plots.plot_pedestals(
        {"release": (release,), "baseline": (baseline,)}, tmp / "pedestals.png"
    )

    assert figure.is_file()
    assert rows[0]["HG median pedestal"] == pytest.approx(6.0)
    assert rows[0]["HG median RMS"] == pytest.approx(2.0)
    assert rows[0]["LG median pedestal"] == pytest.approx(55.0)
    assert rows[0]["LG median RMS"] == pytest.approx(3.0)
    assert rows[1]["HG median pedestal"] == pytest.approx(20.0)
    assert rows[1]["LG median RMS"] == pytest.approx(5.0)


def test_plot_pedestals_without_data(tmp_test_directory):
    output = Path(tmp_test_directory) / "pedestals.png"
    assert plots.plot_pedestals({"release": ()}, output) == (None, [])


def _flasher_table(path, hg_scale, lg_scale):
    rows = []
    for gain, scale in (("HG", hg_scale), ("LG", lg_scale)):
        for illumination in (10.0, 100.0, 1000.0):
            rows.append((illumination, gain, 0, scale * illumination, 1.0, 4))
        # Pixel 1 must not enter the pixel-0 response.
        rows.append((1000.0, gain, 1, 999999.0, 1.0, 4))
    names = ("illumination", "gain", "pixel", "adc_sum", "adc_sum_std", "event_count")
    return _write_table(path, names, rows)


def test_plot_flasher_response_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    release = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 0.5, 0.1)
    baseline = _flasher_table(tmp / "b" / "flasher_response_summary.ecsv", 1.0, 0.1)
    figure, rows = plots.plot_flasher_response(
        {"release": (release,), "baseline": (baseline,)}, tmp / "flasher.png"
    )

    assert figure.is_file()
    assert rows[0]["HG charge at 1e+03 ph"] == pytest.approx(500.0)
    assert rows[0]["LG charge at 1e+03 ph"] == pytest.approx(100.0)
    assert "HG ratio at 1e+03 ph" not in rows[0]
    assert rows[1]["HG charge at 1e+03 ph"] == pytest.approx(1000.0)
    # Ratio of 2 is outside the panel limits: it is clipped in the figure, not in the table.
    assert rows[1]["HG ratio at 1e+03 ph"] == pytest.approx(2.0)
    assert rows[1]["LG ratio at 1e+03 ph"] == pytest.approx(1.0)


def test_plot_flasher_response_without_data(tmp_test_directory):
    output = Path(tmp_test_directory) / "flasher.png"
    assert plots.plot_flasher_response({"release": ()}, output) == (None, [])


def test_plot_bias_curves_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    names = ("threshold", "NSB rate (Hz)", "Proton rate (Hz)")
    release = _write_table(
        tmp / "a" / "bias_curve.ecsv",
        names,
        [(1.0, 100.0, 10.0), (2.0, 50.0, 5.0), (3.0, 25.0, 2.5)],
    )
    baseline = _write_table(
        tmp / "b" / "bias_curve.ecsv",
        names,
        [
            (1.0, 110.0, 11.0),
            (1.5, 75.0, 7.0),
            (2.0, 55.0, 5.5),
            (2.5, 40.0, 3.0),
            (3.0, 30.0, 2.5),
        ],
    )
    figure, rows = plots.plot_bias_curves(
        {"release": (release,), "baseline": (baseline,)}, tmp / "bias.png"
    )

    assert figure.is_file()
    assert rows[0]["Thresholds"] == 3
    assert rows[0]["NSB rate at 1 (Hz)"] == pytest.approx(100.0)
    assert rows[0]["Proton rate at 1 (Hz)"] == pytest.approx(10.0)
    assert rows[1]["Thresholds"] == 5
    assert rows[1]["NSB rate at 1 (Hz)"] == pytest.approx(110.0)
    assert rows[1]["Proton rate at 1 (Hz)"] == pytest.approx(11.0)


def test_plot_bias_curves_without_data(tmp_test_directory):
    output = Path(tmp_test_directory) / "bias.png"
    assert plots.plot_bias_curves({"release": ()}, output) == (None, [])


def test_plot_cumulative_psf_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    radius = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    release = Table({"radius": radius, "measured": radius / 4.0, "simulated": radius / 4.0})
    release_path = tmp / "a" / "release_cumulative_psf.ecsv"
    release_path.parent.mkdir(parents=True)
    release.write(release_path, format="ascii.ecsv")

    # Different x-grid; the baseline cumulative curve is (r / 4)**2, so 80 % is reached at ~3.57.
    grid = np.linspace(0.0, 4.0, 9)
    baseline = Table({"radius": grid, "measured": grid / 4.0, "simulated": (grid / 4.0) ** 2})
    baseline_path = tmp / "b" / "baseline_cumulative_psf.ecsv"
    baseline_path.parent.mkdir(parents=True)
    baseline.write(baseline_path, format="ascii.ecsv")

    figure, rows = plots.plot_cumulative_psf(
        {"release": (release_path,), "baseline": (baseline_path,)}, tmp / "psf.png"
    )

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["measured", "release", "baseline"]
    key = "Radius of 80 % containment (cm)"
    assert rows[0][key] == pytest.approx(3.2)
    assert rows[1][key] == pytest.approx(3.2)
    assert rows[2][key] == pytest.approx(3.573, abs=0.01)


def test_plot_cumulative_psf_without_data(tmp_test_directory):
    output = Path(tmp_test_directory) / "psf.png"
    assert plots.plot_cumulative_psf({"release": ()}, output) == (None, [])


def _write_atmosphere(path, difference):
    payload = {
        "atmospheres": [
            {
                "label": "north-20",
                "profile_version": "1.0.0",
                "transmission_version": "2.0.0",
                "observation_level_km": 2.15,
                "transmission_difference": {"max_absolute_difference": difference},
            }
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_atmosphere_numbers_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    release = _write_atmosphere(tmp / "a" / "atmosphere_summary.json", 0.012)
    baseline = _write_atmosphere(tmp / "b" / "atmosphere_summary.json", 0.02)
    figure, rows = plots.atmosphere_numbers({"release": (release,), "baseline": (baseline,)})

    assert figure is None
    assert [row["Source"] for row in rows] == ["release", "baseline"]
    assert rows[0]["Atmosphere"] == "north-20"
    assert rows[0]["Profile version"] == "1.0.0"
    assert rows[0]["Transmission version"] == "2.0.0"
    assert rows[0]["Observation level (km)"] == pytest.approx(2.15)
    assert rows[0]["Max. transmission difference"] == pytest.approx(0.012)
    assert rows[1]["Max. transmission difference"] == pytest.approx(0.02)


def test_atmosphere_numbers_without_data():
    assert plots.atmosphere_numbers({"release": (), "baseline": ()}) == (None, [])


@pytest.mark.parametrize(
    ("ratios", "limits"),
    [((1.0, 1.001), (0.99, 1.01)), ((0.95, 1.0), (0.94, 1.06)), ((0.8, 1.2), (0.8, 1.2))],
)
def test_ratio_axis_scales_to_ratios(ratios, limits):
    figure, axes = plots._figure(1)
    axes[1][0].plot([1, 2], ratios)
    plots._ratio_axis(axes[1][0], "ref", "x")
    assert axes[1][0].get_ylim() == pytest.approx(limits)
    plots.plt.close(figure)
