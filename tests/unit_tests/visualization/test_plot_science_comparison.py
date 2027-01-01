import math
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.visualization import plot_science_comparison as plots
from simtools.visualization.visualize import pdf_report

EMPTY_ECSV = "empty.ecsv"

ASCII_ECSV = "ascii.ecsv"
B_ECSV = "b.ecsv"
BASELINE = "baseline"
C_ECSV = "c.ecsv"
CANDIDATE = "candidate"
D_ECSV = "d.ecsv"
MISSING_ECSV = "missing.ecsv"
RELATIVE = "relative"
REPORT_PDF = "report.pdf"
SHOWER = "shower"
TITLE = "title"

LABELS = ("v1", "v2")
COMPONENT_COLUMNS = ("ref", "masts", "filt", "pixel", "qe", "atm_trans", "eff", "eff_atm")


def write_table(path, scale=1.0, wavelength=(300.0, 400.0, 500.0), ecsv=True):
    table = Table({"wl": np.array(wavelength) * u.nm})
    for column in COMPONENT_COLUMNS:
        table[column] = np.full(len(wavelength), 0.5 * scale)
    table["cherenkov_detected"] = np.array([1.0, 2.0, 0.0]) * scale
    table["nsb_detected"] = np.array([1.0, 1.0, 1.0]) * scale
    table.write(path, format=ASCII_ECSV if ecsv else "ascii.basic", overwrite=True)
    return path


def test_plot_metric_changes_writes_one_page(tmp_test_directory):
    output = Path(tmp_test_directory) / REPORT_PDF
    changes = {
        "cam_eff": {BASELINE: 0.5, CANDIDATE: 0.6, "unit": "", RELATIVE: 0.2},
        "nsb_rate": {BASELINE: 0.0, CANDIDATE: 0.1, "unit": "GHz", RELATIVE: None},
    }
    with pdf_report(output) as pdf:
        plots.plot_metric_changes(changes, TITLE, pdf)
        assert len(pdf) == 1
    assert output.stat().st_size > 0


def test_plot_spectra_compares_common_channels(tmp_test_directory):
    root = Path(tmp_test_directory)
    baseline = {
        SHOWER: write_table(root / "b_shower.ecsv", ecsv=False),
        "nsb": write_table(root / "b_nsb.ecsv"),
        "muon": write_table(root / "b_muon.ecsv", wavelength=(1, 2, 3)),
    }
    candidate = {
        SHOWER: write_table(root / "c_shower.ecsv", scale=1.1),
        "nsb": write_table(root / "c_nsb.ecsv", scale=0.9),
        "muon": write_table(root / "c_muon.ecsv"),
        "extra": write_table(root / "c_extra.ecsv"),
    }
    with pdf_report(root / REPORT_PDF) as pdf:
        diagnostics = plots.plot_spectra(baseline, candidate, TITLE, LABELS, pdf)
        assert len(pdf) == 1
    assert diagnostics == ["Cannot compare muon spectrum: wavelength grids differ"]
    assert (root / REPORT_PDF).stat().st_size > 0


def test_plot_spectra_without_comparable_tables_writes_nothing(tmp_test_directory):
    root = Path(tmp_test_directory)
    with pdf_report(root / REPORT_PDF) as pdf:
        assert plots.plot_spectra({}, {}, TITLE, LABELS, pdf) == []
        diagnostics = plots.plot_spectra(
            {"nsb": root / MISSING_ECSV}, {"nsb": root / MISSING_ECSV}, TITLE, LABELS, pdf
        )
    assert diagnostics[0].startswith("Cannot compare nsb spectrum")


def test_plot_components_writes_absolute_and_relative_pages(tmp_test_directory):
    root = Path(tmp_test_directory)
    baseline = write_table(root / B_ECSV)
    candidate = write_table(root / C_ECSV, scale=1.2)
    with pdf_report(root / REPORT_PDF) as pdf:
        assert plots.plot_components(baseline, candidate, TITLE, LABELS, pdf) is None
        assert len(pdf) == 2


def test_component_page_limits_absolute_efficiency_to_one():
    wavelength = np.array([300.0, 400.0])
    groups = {"Mirrors": {"Reflectivity": (np.array([0.2, 0.5]), np.array([0.3, 0.6]))}}
    absolute = plots._component_page(wavelength, u.nm, groups, False, LABELS)
    relative = plots._component_page(wavelength, u.nm, groups, True, LABELS)
    assert math.isclose(absolute.axes[0].get_ylim()[1], 1.0)
    assert relative.axes[0].get_ylim()[1] > 1.0


def test_plot_components_reports_missing_or_invalid_columns(tmp_test_directory):
    root = Path(tmp_test_directory)
    baseline = write_table(root / B_ECSV)
    table = Table.read(baseline)
    table.remove_column("qe")
    table.write(root / C_ECSV, format=ASCII_ECSV)
    table["qe"] = [np.nan, 1.0, 1.0]
    table.write(root / D_ECSV, format=ASCII_ECSV)
    with pdf_report(root / REPORT_PDF) as pdf:
        missing = plots.plot_components(baseline, root / C_ECSV, TITLE, LABELS, pdf)
        invalid = plots.plot_components(baseline, root / D_ECSV, TITLE, LABELS, pdf)
    assert "qe" in missing
    assert "non-finite values" in invalid


def test_plot_spectra_falls_back_to_optical_throughput(tmp_test_directory):
    root = Path(tmp_test_directory) / "throughput-only"
    root.mkdir()
    tables = {}
    for name, scale in (("b", 1.0), ("c", 1.1)):
        table = Table({"wl": [300.0, 400.0] * u.nm, "eff": [0.2 * scale, 0.3 * scale]})
        path = root / f"{name}.ecsv"
        table.write(path, format=ASCII_ECSV)
        tables[name] = {SHOWER: path}
    with pdf_report(root / REPORT_PDF) as pdf:
        assert plots.plot_spectra(tables["b"], tables["c"], TITLE, LABELS, pdf) == []
        assert len(pdf) == 1


def test_read_pair_rejects_invalid_grids_and_columns(tmp_test_directory):
    root = Path(tmp_test_directory) / "grids"
    root.mkdir()
    baseline = write_table(root / B_ECSV)
    descending = write_table(root / C_ECSV, wavelength=(500.0, 400.0, 300.0))
    shifted = write_table(root / D_ECSV, wavelength=(300.0, 400.0, 500.000001))
    with pytest.raises(ValueError, match="strictly increasing"):
        plots._read_pair(descending, baseline)
    with pytest.raises(ValueError, match="grids differ"):
        plots._read_pair(baseline, shifted)
    table = Table({"wl": [300.0, 400.0], "qe": [[0.1, 0.2], [0.3, 0.4]]})
    with pytest.raises(ValueError, match="one-dimensional"):
        plots._curve(table, "qe")
    empty = Table({"wl": np.array([], dtype=float)})
    empty.write(root / EMPTY_ECSV, format=ASCII_ECSV)
    with pytest.raises(ValueError, match="non-empty"):
        plots._read_pair(root / EMPTY_ECSV, baseline)


def test_flasher_report_includes_unpaired_telescopes():
    class Report:
        def __init__(self):
            self.figures = []

        def add(self, figure):
            self.figures.append(figure)

    report = Report()
    comparison = {
        "summary": {"n_telescopes": 0, "n_skipped_channels": 0, "n_skipped_points": 0},
        "telescopes": {},
        "unpaired_telescopes": [{"telescope": "LSTN-01", "present_in": "baseline"}],
    }
    plots.plot_flasher_summary(comparison, ("v1", "v2"), report)
    assert len(report.figures) == 2
    table = report.figures[1].axes[0].tables[0]
    assert table[(1, 0)].get_text().get_text() == "LSTN-01"
    assert table[(1, 1)].get_text().get_text() == "baseline"


def test_flasher_report_lists_skipped_points():
    class Report:
        def __init__(self):
            self.figures = []

        def add(self, figure):
            self.figures.append(figure)

    report = Report()
    reason = "clipped peak (saturated) in baseline"
    comparison = {
        "summary": {"n_telescopes": 1, "n_skipped_channels": 0, "n_skipped_points": 1},
        "telescopes": {
            "LSTN-01": {
                "mean_charge_max_relative_difference": 0.05,
                "charge_rms_max_relative_difference": 0.1,
                "saturation_onset_relative_difference": None,
                "skipped_channels": [],
                "skipped_points": [{"gain": "HG", "illumination": 3.0e6, "reason": reason}],
                "unpaired_intensities": [],
                "channels": {
                    "HG": {
                        "timing": {
                            "rise_time_ns": {"difference": 0.3, "exceeds_limit": False},
                            "fall_time_ns": {"difference": -2.5, "exceeds_limit": True},
                            "mean_time_ns": None,
                            "fwhm_ns": {"difference": 0.0, "exceeds_limit": False},
                        }
                    },
                    "LG": {"timing": None},
                },
            }
        },
    }
    plots.plot_flasher_summary(comparison, ("v1", "v2"), report)
    assert len(report.figures) == 3
    timing = report.figures[1].axes[0].tables[0]
    assert [timing[(1, column)].get_text().get_text() for column in range(6)] == [
        "LSTN-01",
        "HG",
        "+0.30",
        "-2.50 (above limit)",
        "n/a",
        "+0.00",
    ]
    assert timing[(2, 2)].get_text().get_text() == "n/a"
    summary = report.figures[0].axes[0].tables[0]
    assert summary[(1, 4)].get_text().get_text() == "0"
    assert summary[(1, 5)].get_text().get_text() == "1"
    table = report.figures[2].axes[0].tables[0]
    assert [table[(1, column)].get_text().get_text() for column in range(5)] == [
        "LSTN-01",
        "HG",
        "",
        "3e+06",
        reason,
    ]
