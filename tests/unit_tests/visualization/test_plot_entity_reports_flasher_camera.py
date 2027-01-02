from pathlib import Path

import pytest
from astropy.table import Table

from simtools.visualization import plot_entity_reports

NAN = float("nan")


def _row(illumination, gain, charge, **kwargs):
    row = {
        "illumination": illumination,
        "gain": gain,
        "trigger_fraction": 1.0,
        "charge": charge,
        "charge_noise": 10.0,
        "resolution": 0.02,
        "pixel_spread": 0.1,
        "saturated_fraction": 0.0,
        "photoelectrons": 0.1,
        "charge_per_pe": NAN,
    }
    row.update(kwargs)
    return row


def _source(directory, scale, gains=("HG", "LG", "switched")):
    directory.mkdir()
    summary = directory / "flasher_camera_summary.ecsv"
    Table(
        rows=[
            _row(level, gain, scale * level / 100, charge_per_pe=per_pe)
            for level, per_pe in ((1e3, 100.0 * scale), (1e4, NAN))
            for gain in gains
        ]
    ).write(summary)
    spectrum = directory / "flasher_spe_spectrum.ecsv"
    Table(
        rows=[(1e3, "HG", float(x), 1.0 / (1 + x)) for x in range(10)],
        names=("illumination", "gain", "charge", "density"),
    ).write(spectrum)
    return (spectrum, summary)


def test_plot_flasher_camera(tmp_test_directory):
    root = Path(tmp_test_directory)
    sources = {
        "sim_telarray": _source(root / "a", 1.0),
        "obdeect": _source(root / "b", 1.1, gains=("HG",)),
        "missing": (),
    }

    figure, rows = plot_entity_reports.plot_flasher_camera(sources, root / "camera.png")

    assert figure.is_file()
    assert [row["Source"] for row in rows] == ["sim_telarray", "obdeect"]
    assert rows[0]["Lowest intensity with >= 50 % triggers (ph)"] == pytest.approx(1e3)
    assert rows[0]["Charge at highest intensity (ct)"] == pytest.approx(100)


def test_plot_single_pe(tmp_test_directory):
    root = Path(tmp_test_directory)
    sources = {"sim_telarray": _source(root / "a", 1.0), "previous": _source(root / "b", 1.1)}

    figure, rows = plot_entity_reports.plot_single_pe(sources, root / "spe.png")

    assert figure.is_file()
    assert rows[1]["Charge per photoelectron (ct)"] == pytest.approx(110)
    assert rows[0]["Flasher photons per pixel"] == pytest.approx(1e3)


def test_plots_without_data(tmp_test_directory):
    root = Path(tmp_test_directory)
    (root / "a").mkdir()
    no_spe = root / "a" / "flasher_camera_summary.ecsv"
    Table(rows=[_row(1e4, "HG", 100.0)]).write(no_spe)

    assert plot_entity_reports.plot_flasher_camera({"x": ()}, root / "a.png") == (None, [])
    assert plot_entity_reports.plot_single_pe({"x": (no_spe,)}, root / "b.png") == (None, [])
