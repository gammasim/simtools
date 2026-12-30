from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable

from simtools.science_tests import optics_comparison

TELESCOPE = "LSTN-01"
OTHER = "MSTN-01"
AXIS = "off_x=0 deg, off_y=0 deg"
OFF_AXIS = "off_x=0 deg, off_y=1 deg"


def write_table(directory, d80=3.0, area=360.0, flen=2930.0, offsets=(0.0, 1.0), units=None):
    d80_unit, area_unit = units or (u.cm, u.m**2)
    results = directory / "results"
    results.mkdir(parents=True, exist_ok=True)
    table = QTable()
    table["off_x"] = np.zeros(len(offsets)) * u.deg
    table["off_y"] = np.array(offsets) * u.deg
    table["psf_cm"] = (np.full(len(offsets), d80) * u.cm).to(d80_unit)
    table["eff_area"] = (np.full(len(offsets), area) * u.m**2).to(area_unit)
    table["eff_flen"] = [np.nan if offset == 0 else flen for offset in offsets]
    table.write(results / "ray_tracing_x.ecsv", format="ascii.ecsv", overwrite=True)


@pytest.fixture
def paths(tmp_test_directory):
    root = Path(tmp_test_directory) / "optics_comparison"
    return root / "baseline", root / "candidate"


def run(mocker, paths, tolerances=None):
    plot = mocker.patch.object(optics_comparison.plots, "plot_offset_changes")
    mocker.patch.object(optics_comparison.plots, "plot_notice")
    args = {
        "baseline_path": paths[0],
        "candidate_path": paths[1],
        "baseline_label": "v1",
        "candidate_label": "v2",
        "telescopes": [],
    }
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": []}
    complete = optics_comparison.compare(args, tolerances or {}, result, mocker.Mock())
    return complete, result, plot


def test_pass(mocker, paths):
    for path in paths:
        write_table(path / TELESCOPE)

    complete, result, plot = run(mocker, paths)

    assert complete
    changes = result["comparisons"][TELESCOPE]["changes"]
    assert not any(change["advisory"] for change in changes.values())
    # The effective focal length is undefined on axis.
    assert f"eff_flen ({AXIS})" not in changes
    assert changes[f"eff_flen ({OFF_AXIS})"]["unit"] == "cm"
    assert len(changes) == 5
    plot.assert_called_once()


@pytest.mark.parametrize(
    ("change", "metric"),
    [({"d80": 3.1}, "d80"), ({"area": 363.0}, "eff_area"), ({"flen": 2933.0}, "eff_flen")],
)
def test_out_of_tolerance(mocker, paths, change, metric):
    write_table(paths[0] / TELESCOPE)
    write_table(paths[1] / TELESCOPE, **change)

    complete, result, _ = run(mocker, paths)

    assert complete
    changes = result["comparisons"][TELESCOPE]["changes"]
    assert {item["metric"] for item in changes.values() if item["advisory"]} == {metric}


def test_tolerance_argument(mocker, paths):
    write_table(paths[0] / TELESCOPE)
    write_table(paths[1] / TELESCOPE, d80=3.1)

    _, result, _ = run(mocker, paths, {"d80": 0.1})

    changes = result["comparisons"][TELESCOPE]["changes"]
    assert not any(change["advisory"] for change in changes.values())
    with pytest.raises(ValueError, match="unknown metric"):
        run(mocker, paths, {"psf": 0.1})


def test_missing_telescope_and_angle(mocker, paths):
    write_table(paths[0] / TELESCOPE)
    write_table(paths[1] / TELESCOPE, offsets=(0.0,))
    write_table(paths[0] / OTHER)

    complete, result, _ = run(mocker, paths)

    assert not complete
    assert result["comparisons"][TELESCOPE]["status"] == "incomplete"
    assert len(result["comparisons"][TELESCOPE]["changes"]) == 2
    assert f"Off-axis angle ({OFF_AXIS}) missing in candidate." in str(result["diagnostics"])
    assert result["comparisons"][OTHER]["changes"] == {}
    assert "Cannot read candidate results" in result["comparisons"][OTHER]["diagnostics"][0]


def test_missing_baseline(mocker, paths):
    write_table(paths[1] / TELESCOPE)

    complete, result, _ = run(mocker, paths)

    assert not complete
    assert result["status"] == "no_reference"
    assert result["comparisons"] == {}


def test_unit_conversion(mocker, paths):
    write_table(paths[0] / TELESCOPE)
    write_table(paths[1] / TELESCOPE, units=(u.mm, u.cm**2))

    complete, result, _ = run(mocker, paths)

    assert complete
    for change in result["comparisons"][TELESCOPE]["changes"].values():
        assert change["relative"] == pytest.approx(0.0, abs=1e-12)


def test_incompatible_unit(mocker, paths):
    write_table(paths[0] / TELESCOPE)
    write_table(paths[1] / TELESCOPE)
    table_file = paths[1] / TELESCOPE / "results" / "ray_tracing_x.ecsv"
    table = QTable.read(table_file, format="ascii.ecsv")
    table["psf_cm"] = table["psf_cm"].value * u.s
    table.write(table_file, format="ascii.ecsv", overwrite=True)

    complete, result, _ = run(mocker, paths)

    assert not complete
    assert "psf_cm" in result["diagnostics"][0]
