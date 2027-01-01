"""Tests for the entity-report plots: figures, key numbers and missing inputs."""

import json
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.table import QTable, Table

from simtools.camera.waveform_metrics import TIMING_QUANTITIES
from simtools.science_tests import flasher_compare
from simtools.visualization import plot_entity_reports as plots
from simtools.visualization.matplotlib_backend import pyplot as plt


def _write_throughput(directory, name, summary, efficiency):
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / f"{name}_summary.yml"
    values = {key: {"value": value} for key, value in summary.items()}
    summary_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    spectrum = directory / f"{name}_shower.ecsv"
    Table({"wl": [300, 400, 500, 600], "eff": efficiency}).write(
        spectrum, format="ascii.ecsv", overwrite=True
    )
    return summary_path, spectrum


def _write_table(path, names, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    Table(rows=rows, names=names).write(path, format="ascii.ecsv", overwrite=True)
    return path


@pytest.mark.parametrize(
    "plot",
    [
        plots.plot_optics,
        plots.plot_throughput,
        plots.plot_mirror_structure,
        plots.plot_pedestals,
        plots.plot_flasher_response,
        plots.plot_bias_curves,
        plots.plot_cumulative_psf,
        plots.atmosphere_numbers,
        plots.plot_site_checks,
    ],
)
def test_without_data(tmp_test_directory, plot):
    output = Path(tmp_test_directory) / "report.png"
    assert plot({"release": (), "baseline": ()}, output) == (None, [])
    assert not output.exists()


def test_plot_optics_two_sources(tmp_test_directory, write_optics):
    tmp = Path(tmp_test_directory)
    sources = {
        "release": (write_optics(tmp / "a" / "ray_tracing_a.ecsv", [1.0, 2.0]),),
        # Different x-grid and twice the D80: ratios are far outside the panel limits.
        "baseline": (
            write_optics(tmp / "b" / "ray_tracing_b.ecsv", [0.5, 1.0, 1.5, 2.0], scale=2.0),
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


def test_plot_optics_without_standard_offsets(tmp_test_directory, write_optics):
    tmp = Path(tmp_test_directory)
    table = write_optics(tmp / "ray_tracing_x.ecsv", [2.0], on_axis=False)
    figure, (row,) = plots.plot_optics({"release": (table,)}, tmp / "optics.png")

    assert figure.is_file()
    assert row["D80 on-axis (cm)"] is None
    assert row["Eff. area on-axis (m2)"] is None
    assert row["Eff. focal length at 1 deg (cm)"] is None
    assert row["D80 at 2 deg (cm)"] == pytest.approx(14.0)


@pytest.fixture
def release_throughput(tmp_test_directory):
    return _write_throughput(
        Path(tmp_test_directory) / "a",
        "release",
        {"tel_eff": 0.25, "cam_eff": 0.8, "reflectivity": 0.9, "tot_sens": 12.5},
        [0.0, 0.1, 0.2, 0.1],
    )


def test_plot_throughput_two_sources(tmp_test_directory, release_throughput):
    tmp = Path(tmp_test_directory)
    baseline = _write_throughput(
        tmp / "b",
        "baseline",
        {"tel_eff": 0.5, "cam_eff": 0.7, "reflectivity": 0.85, "tot_sens": 10.0},
        [0.0, 0.2, 0.4, 0.2],
    )
    figure, rows = plots.plot_throughput(
        {"release": release_throughput, "baseline": baseline}, tmp / "throughput.png"
    )

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["release", "baseline"]
    assert rows[0]["Telescope efficiency"] == pytest.approx(0.25)
    assert rows[0]["Cherenkov/sqrt(NSB)"] == pytest.approx(12.5)
    assert rows[1]["Telescope efficiency"] == pytest.approx(0.5)
    assert rows[1]["Mirror reflectivity"] == pytest.approx(0.85)


def test_plot_throughput_summary_without_spectra(tmp_test_directory, release_throughput):
    tmp = Path(tmp_test_directory)
    summary, _ = release_throughput
    figure, rows = plots.plot_throughput(
        {"release": (summary,), "baseline": ()}, tmp / "throughput.png"
    )

    assert figure is None
    assert len(rows) == 1
    assert rows[0]["Source"] == "release"
    assert rows[0]["Camera efficiency"] == pytest.approx(0.8)


def _write_mirrors(directory, reflectivity, measurements, secondary=False):
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "wavelength_range_nm": [300, 550],
        "measurements": measurements,
        "metrics": {
            "reflectivity_mean": {"value": reflectivity, "unit": ""},
            "mirror_area": {"value": 100.0, "unit": "m2"},
        },
    }
    summary = directory / "mirror_structure_summary_x.yml"
    summary.write_text(yaml.safe_dump(data), encoding="utf-8")
    columns = {"wavelength": [300, 550], "reflectivity": [reflectivity] * 2}
    if secondary:
        columns["secondary_reflectivity"] = [reflectivity] * 2
    curve = directory / "mirror_reflectivity_x.ecsv"
    Table(columns).write(curve, format="ascii.ecsv", overwrite=True)
    return summary, curve


@pytest.mark.parametrize("secondary", [True, False])
def test_plot_mirror_structure_two_sources(tmp_test_directory, secondary):
    tmp = Path(tmp_test_directory)
    measured = {} if secondary else {"MLT": 0.886, "KPS1": 0.914}
    sources = {
        "release": _write_mirrors(tmp / "a", 0.9, measured, secondary),
        "baseline": _write_mirrors(tmp / "b", 0.8, measured, secondary),
    }
    figure, rows = plots.plot_mirror_structure(sources, tmp / "mirrors.png")

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["release", "baseline"]
    assert rows[1]["reflectivity_mean"] == pytest.approx(0.8)
    assert rows[0]["mirror_area (m2)"] == pytest.approx(100.0)


def test_plot_mirror_structure_without_curve(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    summary, _ = _write_mirrors(tmp / "a", 0.9, {})
    figure, rows = plots.plot_mirror_structure({"release": (summary,)}, tmp / "mirrors.png")

    assert figure is None
    assert len(rows) == 1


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


def test_plot_cumulative_psf_two_sources(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    names = ("radius", "measured", "simulated")
    release = _write_table(
        tmp / "release_cumulative_psf.ecsv", names, [(r, r / 4, r / 4) for r in range(5)]
    )
    baseline = _write_table(
        tmp / "baseline_cumulative_psf.ecsv",
        names,
        [(r, r / 4, (r / 4) ** 2) for r in np.linspace(0, 4, 9)],
    )
    figure, rows = plots.plot_cumulative_psf(
        {"release": (release,), "baseline": (baseline,)}, tmp / "psf.png"
    )

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["measured", "release", "baseline"]
    key = "Radius of 80 % containment (cm)"
    assert rows[0][key] == pytest.approx(3.2)
    assert rows[1][key] == pytest.approx(3.2)
    assert rows[2][key] == pytest.approx(3.573, abs=0.01)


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


def test_plot_optics_with_extras(tmp_test_directory, write_optics):
    tmp = Path(tmp_test_directory)
    sources = {}
    for label, delay in (("release", 0.1), ("baseline", 0.2)):
        scan = write_optics(tmp / label / "ray_tracing_x.ecsv", [1.0, 2.0])
        rows = [
            (0.0, 0.0, 2.0, 0.5, 0.0, 16.0, 1.5, 9.0, 0.5),
            (1.0, 0.0, 3.0, 0.6, delay, 17.0, 1.5, 10.0, 0.5),
            (0.0, 1.0, 3.0, 0.6, delay, 17.0, 1.5, 10.0, 0.5),
        ]
        names = ["off_x", "off_y", "d68", "time_rms", "time_delay"]
        names += ["incidence_focal_mean", "incidence_focal_rms"]
        names += ["incidence_primary_mean", "incidence_primary_rms"]
        units = [u.deg, u.deg, u.cm, u.ns, u.ns, u.deg, u.deg, u.deg, u.deg]
        table = QTable(rows=rows, names=names, units=units)
        extras = scan.with_name("optics_extras_x.ecsv")
        table.write(extras, format="ascii.ecsv", overwrite=True)
        sources[label] = (scan, extras)

    figure, rows = plots.plot_optics_with_extras(sources, tmp / "optics.png")

    assert figure.is_file()
    release = rows[0]
    assert np.isclose(release["D68 on-axis (cm)"], 2.0)
    assert np.isclose(release["Delay at 1 deg (ns)"], 0.1)
    assert np.isclose(release["Incidence on primary on-axis (deg)"], 9.0)
    assert np.isclose(release["Incidence RMS on focal on-axis (deg)"], 1.5)
    assert np.isclose(release["Incidence RMS on primary on-axis (deg)"], 0.5)
    assert "Incidence on secondary on-axis (deg)" not in release


def test_plot_optics_with_extras_reference_without_delays(tmp_test_directory, write_optics):
    """A reference scan without on-axis image has no delays; the report is still made."""
    tmp = Path(tmp_test_directory)
    sources = {}
    for label, delay in (("release", np.nan), ("baseline", 0.2)):
        scan = write_optics(tmp / label / "ray_tracing_x.ecsv", [1.0])
        rows = [(1.0, 0.0, 3.0, 0.6, delay), (0.0, 1.0, 3.0, 0.6, delay)]
        names = ["off_x", "off_y", "d68", "time_rms", "time_delay"]
        units = [u.deg, u.deg, u.cm, u.ns, u.ns]
        extras = scan.with_name("optics_extras_x.ecsv")
        QTable(rows=rows, names=names, units=units).write(extras, format="ascii.ecsv")
        sources[label] = (scan, extras)

    figure, rows = plots.plot_optics_with_extras(sources, tmp / "optics.png")

    assert figure.is_file()
    assert len(rows) == 2


def test_plot_optics_with_extras_partly_missing(tmp_test_directory, write_optics):
    tmp = Path(tmp_test_directory)
    scan = write_optics(tmp / "a" / "ray_tracing_a.ecsv", [1.0])
    extras = scan.with_name("optics_extras_a.ecsv")
    table = QTable({"off_x": [0.0] * u.deg, "off_y": [0.0] * u.deg, "d68": [2.0] * u.cm})
    table.write(extras, format="ascii.ecsv")
    other = write_optics(tmp / "b" / "ray_tracing_b.ecsv", [1.0])

    figure, rows = plots.plot_optics_with_extras(
        {"release": (scan, extras), "baseline": (other,)}, tmp / "optics.png"
    )
    assert figure.is_file()
    assert "D68 on-axis (cm)" not in rows[1] or rows[1]["D68 on-axis (cm)"] is None

    figure, rows = plots.plot_optics_with_extras({"baseline": (other,)}, tmp / "plain.png")
    assert figure.is_file()
    assert "D68 on-axis (cm)" not in rows[0]
    assert plots.plot_optics_with_extras({"release": ()}, tmp / "none.png") == (None, [])


def test_atmosphere_synthetic_variants(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    summary = tmp / "atmosphere_summary.json"
    summary.write_text(
        json.dumps(
            {"synthetic_tables": {"aerosol_volcanic": {"max_transmission_difference": 0.1}}}
        ),
        encoding="utf-8",
    )
    variants = _write_table(
        tmp / "atmosphere_variants.ecsv",
        ("wavelength", "reference", "aerosol_volcanic", "layer"),
        [(300.0, 0.5, 0.4, 0.3), (500.0, 0.8, 0.7, 0.6)],
    )

    figure, rows = plots.atmosphere_numbers(
        {"release": (summary, variants), "baseline": (summary, variants)}, tmp / "atm.png"
    )

    assert figure.is_file()
    assert [row["Atmosphere"] for row in rows] == ["aerosol and volcanic"] * 2
    assert plots.atmosphere_numbers({"release": (summary, variants)}) == (None, rows[:1])


def test_extinction_source_references(tmp_test_directory):
    figure = plots._plot_extinction(
        {
            "first": [{"wavelength": 350, "model": 0.55, "patat": 0.5}],
            "second": [{"wavelength": 350, "model": 0.54, "patat": 0.6}],
        }
    )
    upper, lower = figure.axes
    assert "Patat et al. 2011 (second)" in upper.get_legend_handles_labels()[1]
    np.testing.assert_allclose(lower.lines[0].get_ydata(), [1.1])
    np.testing.assert_allclose(lower.lines[1].get_ydata(), [0.9])
    plots._save(figure, Path(tmp_test_directory) / "ratios.png")


@pytest.mark.parametrize("with_extinction", [True, False])
def test_site_checks(tmp_test_directory, with_extinction):
    tmp = Path(tmp_test_directory)
    check = {
        "check": "reference_point",
        "quantity": "distance",
        "value": 2.5,
        "unit": "m",
        "expected": 0.0,
        "tolerance": 10.0,
        "within": True,
    }
    record = check | {"expected": None, "tolerance": None, "within": None, "unit": ""}
    extinction = [
        {"wavelength": 350.0, "model": 0.55, "patat": 0.5},
        {"wavelength": 500.0, "model": 0.2, "patat": 0.18},
    ]
    path = tmp / "site_checks.json"
    path.write_text(
        json.dumps(
            {"checks": [check, record], "extinction": extinction if with_extinction else []}
        ),
        encoding="utf-8",
    )

    figure, rows = plots.plot_site_checks({"release": (path,), "baseline": ()}, tmp / "s.png")

    assert (figure is not None) == with_extinction
    assert rows[0] == {
        "Source": "release",
        "Check": "reference point",
        "Quantity": "distance",
        "Value": "2.5 m",
        "Limit": "0 +- 10",
        "Within": "yes",
    }
    assert rows[1]["Limit"] is None
    assert rows[1]["Value"] == "2.5"


def test_plot_flasher_timing_omits_sources_without_timing(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    old = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 0.5, 0.1)
    new = _flasher_table(tmp / "b" / "flasher_response_summary.ecsv", 1.0, 0.1)
    table = Table.read(new)
    for name in TIMING_QUANTITIES:
        table[name] = np.arange(len(table), dtype=float)
    table.write(new, overwrite=True)
    saved = []
    with plt.rc_context({"figure.hooks": [f"{__name__}:_capture_figure"]}):
        _CAPTURED_FIGURES.clear()
        figure, rows = plots.plot_flasher_response(
            {"release": (old,), "new": (new,)}, tmp / "flasher.png"
        )
        saved.extend(_CAPTURED_FIGURES)
        _CAPTURED_FIGURES.clear()

    assert figure.is_file()
    assert len(rows) == 2
    axes = saved[0].axes
    assert len(axes) == 12
    fwhm = axes[10]
    assert fwhm.get_ylabel() == "FWHM HG (ns)"
    assert [line.get_label() for line in fwhm.get_lines()] == ["new"]
    assert fwhm.get_lines()[0].get_xdata().tolist() == [10.0, 100.0, 1000.0]


def test_plot_flasher_response_single_gain(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    path = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 0.5, 0.1)
    table = Table.read(path)
    table[table["gain"] == "HG"].write(path, overwrite=True)

    _, rows = plots.plot_flasher_response({"release": (path,)}, tmp / "flasher.png")

    assert "HG charge at 1e+03 ph" in rows[0]
    assert "LG charge at 1e+03 ph" not in rows[0]


_CAPTURED_FIGURES = []


def _capture_figure(figure):
    _CAPTURED_FIGURES.append(figure)


def test_plot_flasher_timing_hides_points_below_noise_cut(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    path = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 1.0, 0.1)
    table = Table.read(path)
    for name in TIMING_QUANTITIES:
        table[name] = np.ones(len(table))
    # Cut at 5 x 3 ct = 15 ct: HG keeps 100 and 1000 photons (100, 1000 ct), LG only 1000.
    table["adc_sum_noise"] = np.full(len(table), 3.0)
    table.write(path, overwrite=True)
    with plt.rc_context({"figure.hooks": [f"{__name__}:_capture_figure"]}):
        _CAPTURED_FIGURES.clear()
        plots.plot_flasher_response({"release": (path,)}, tmp / "flasher.png")
        axes = _CAPTURED_FIGURES[0].axes
        _CAPTURED_FIGURES.clear()

    assert axes[10].get_ylabel() == "FWHM HG (ns)"
    assert axes[10].get_lines()[0].get_xdata().tolist() == [100.0, 1000.0]
    assert axes[11].get_ylabel() == "FWHM LG (ns)"
    assert axes[11].get_lines()[0].get_xdata().tolist() == [1000.0]


def test_timing_noise_cut_matches_flasher_comparison():
    assert plots.NOISE_SIGMA == flasher_compare.NOISE_SIGMA


def _timing_axes(path, tmp):
    """Return the axes of the flasher figure of one source."""
    with plt.rc_context({"figure.hooks": [f"{__name__}:_capture_figure"]}):
        _CAPTURED_FIGURES.clear()
        plots.plot_flasher_response({"release": (path,)}, tmp / "flasher.png")
        axes = _CAPTURED_FIGURES[0].axes
        _CAPTURED_FIGURES.clear()
    return axes


def test_plot_flasher_timing_noise_cut_uses_channel_median_noise(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    path = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 0.02, 0.1)
    table = Table.read(path)
    for name in TIMING_QUANTITIES:
        table[name] = np.ones(len(table))
    # HG pixel 0: charges 0.2, 2 and 20 ct with noise 1, 1 and 10 ct. The channel median noise
    # is 1 ct, so the cut is 5 ct and the 20 ct point is shown although its own noise is 10 ct.
    table["adc_sum_noise"] = np.where(table["illumination"] > 500.0, 10.0, 1.0)
    table.write(path, overwrite=True)

    axes = _timing_axes(path, tmp)
    assert axes[10].get_ylabel() == "FWHM HG (ns)"
    assert axes[10].get_lines()[0].get_xdata().tolist() == [1000.0]


def test_plot_flasher_timing_without_finite_noise_shows_no_points(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    path = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 1.0, 1.0)
    table = Table.read(path)
    for name in TIMING_QUANTITIES:
        table[name] = np.ones(len(table))
    table["adc_sum_noise"] = np.full(len(table), np.nan)
    table.write(path, overwrite=True)

    axes = _timing_axes(path, tmp)
    assert axes[10].get_lines()[0].get_xdata().tolist() == []


def test_plot_flasher_timing_converts_units_to_ns(tmp_test_directory):
    tmp = Path(tmp_test_directory)
    path = _flasher_table(tmp / "a" / "flasher_response_summary.ecsv", 1.0, 1.0)
    table = Table.read(path)
    for name in TIMING_QUANTITIES:
        table[name] = np.full(len(table), 0.004) * u.us
    table.write(path, overwrite=True)

    axes = _timing_axes(path, tmp)
    assert axes[10].get_ylabel() == "FWHM HG (ns)"
    assert axes[10].get_lines()[0].get_ydata() == pytest.approx([4.0, 4.0, 4.0])


def test_plot_telescope_transmission_two_sources(tmp_test_directory):
    sources = {}
    for label, scale in (("sim_telarray", 1.0), ("obdeect", 1.01)):
        path = Path(tmp_test_directory) / label / "telescope_transmission.ecsv"
        _write_table(
            path,
            ("off_axis_angle", "transmission", "reference"),
            [(0.0, 0.9 * scale, 0.9), (5.0, 0.8 * scale, 0.8)],
        )
        sources[label] = (path,)

    figure, rows = plots.plot_telescope_transmission(
        sources, Path(tmp_test_directory) / "transmission.png"
    )

    assert figure.is_file()
    assert rows[0]["On axis"] == pytest.approx(0.9)
    assert rows[1]["At 5 deg"] == pytest.approx(0.808)
    assert rows[1]["Max. deviation from expectation"] == pytest.approx(0.009)


def test_plot_atmospheric_transmission_two_sources(tmp_test_directory):
    names = (
        "curvature",
        "wavelength",
        "emission_altitude",
        "zenith_angle",
        "transmission",
        "reference",
    )
    rows = [
        (curvature, wavelength, altitude, zenith, 0.5, 0.5)
        for curvature in ("flat", "curved")
        for wavelength in (400, 500)
        for altitude in (8000.0, 10000.0)
        for zenith in (20.0, 65.0)
    ]
    sources = {"missing": ()}
    for label, telescopes in (("sim_telarray", ("LSTN-01",)), ("obdeect", ("LSTN-01", "MSTN-01"))):
        paths = []
        for telescope in telescopes:
            path = Path(tmp_test_directory) / label / telescope / "atmospheric_transmission.ecsv"
            _write_table(path, names, rows)
            paths.append(path)
        sources[label] = tuple(paths)

    figure, numbers = plots.plot_atmospheric_transmission(
        sources, Path(tmp_test_directory) / "atmosphere.png"
    )

    assert figure.is_file()
    assert [(row["Source"], row["Telescope"]) for row in numbers] == [
        ("sim_telarray", "LSTN-01"),
        ("obdeect", "LSTN-01"),
        ("obdeect", "MSTN-01"),
    ]
    assert numbers[0]["400 nm, 10 km, 65 deg, curved"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "plot", [plots.plot_telescope_transmission, plots.plot_atmospheric_transmission]
)
def test_transmission_plots_without_products(tmp_test_directory, plot):
    assert plot({"v1": ()}, Path(tmp_test_directory) / "none.png") == (None, [])
