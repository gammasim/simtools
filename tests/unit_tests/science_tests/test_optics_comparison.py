import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable

from simtools.science_tests import optics_comparison

TELESCOPE = "LSTN-01"
OTHER = "MSTN-01"
AXIS = "off_x=0 deg, off_y=0 deg"
OFF_AXIS = "off_x=0 deg, off_y=1 deg"


def write_table(
    directory, d80=3.0, area=360.0, flen=2930.0, offsets=(0.0, 1.0), units=None, axis_flen=np.nan
):
    d80_unit, area_unit = units or (u.cm, u.m**2)
    results = directory / "results"
    results.mkdir(parents=True, exist_ok=True)
    table = QTable()
    table["off_x"] = np.zeros(len(offsets)) * u.deg
    table["off_y"] = np.array(offsets) * u.deg
    table["psf_cm"] = (np.full(len(offsets), d80) * u.cm).to(d80_unit)
    table["eff_area"] = (np.full(len(offsets), area) * u.m**2).to(area_unit)
    table["eff_flen"] = [axis_flen if offset == 0 else flen for offset in offsets]
    table.write(results / "ray_tracing_x.ecsv", format="ascii.ecsv", overwrite=True)


def test_pass(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_table(path / TELESCOPE)

    write_table(comparison_paths[0] / OTHER)
    complete, result, pages = run_comparison(optics_comparison.compare, telescopes=[TELESCOPE])

    assert complete
    changes = result["comparisons"][TELESCOPE]["changes"]
    assert not any(change["advisory"] for change in changes.values())
    # The effective focal length is undefined on axis.
    assert f"eff_flen ({AXIS})" not in changes
    assert changes[f"eff_flen ({OFF_AXIS})"]["unit"] == "cm"
    assert len(changes) == 5
    assert pages == 1


@pytest.mark.parametrize(
    ("change", "metric"),
    [({"d80": 3.1}, "d80"), ({"area": 363.0}, "eff_area"), ({"flen": 2933.0}, "eff_flen")],
)
def test_out_of_tolerance(run_comparison, comparison_paths, change, metric):
    write_table(comparison_paths[0] / TELESCOPE)
    write_table(comparison_paths[1] / TELESCOPE, **change)

    complete, result, _ = run_comparison(optics_comparison.compare)

    assert complete
    changes = result["comparisons"][TELESCOPE]["changes"]
    assert {item["metric"] for item in changes.values() if item["advisory"]} == {metric}


def test_tolerance_argument(run_comparison, comparison_paths):
    write_table(comparison_paths[0] / TELESCOPE)
    write_table(comparison_paths[1] / TELESCOPE, d80=3.1)

    _, result, _ = run_comparison(optics_comparison.compare, {"d80": 0.1})

    changes = result["comparisons"][TELESCOPE]["changes"]
    assert not any(change["advisory"] for change in changes.values())


def test_missing_telescope_and_angle(run_comparison, comparison_paths):
    write_table(comparison_paths[0] / TELESCOPE)
    write_table(comparison_paths[1] / TELESCOPE, offsets=(0.0,))
    write_table(comparison_paths[0] / OTHER)

    complete, result, _ = run_comparison(optics_comparison.compare)

    assert not complete
    assert result["comparisons"][TELESCOPE]["status"] == "incomplete"
    assert len(result["comparisons"][TELESCOPE]["changes"]) == 2
    assert f"Off-axis angle ({OFF_AXIS}) missing in candidate." in str(result["diagnostics"])
    assert result["comparisons"][OTHER]["changes"] == {}
    assert "Cannot read candidate results" in result["comparisons"][OTHER]["diagnostics"][0]


def test_unit_conversion(run_comparison, comparison_paths):
    write_table(comparison_paths[0] / TELESCOPE)
    write_table(comparison_paths[1] / TELESCOPE, units=(u.mm, u.cm**2))

    complete, result, _ = run_comparison(optics_comparison.compare)

    assert complete
    for change in result["comparisons"][TELESCOPE]["changes"].values():
        assert np.isclose(change["relative"], 0.0, rtol=0.0, atol=1e-12)


def test_incompatible_unit(run_comparison, comparison_paths):
    write_table(comparison_paths[0] / TELESCOPE)
    write_table(comparison_paths[1] / TELESCOPE)
    table_file = comparison_paths[1] / TELESCOPE / "results" / "ray_tracing_x.ecsv"
    table = QTable.read(table_file, format="ascii.ecsv")
    table["psf_cm"] = table["psf_cm"].value * u.s
    table.write(table_file, format="ascii.ecsv", overwrite=True)

    complete, result, _ = run_comparison(optics_comparison.compare)

    assert not complete
    assert "psf_cm" in result["diagnostics"][0]


@pytest.mark.parametrize(
    ("invalid", "metric", "name"),
    [({"d80": np.nan}, "d80", AXIS), ({"area": np.nan}, "eff_area", OFF_AXIS)],
)
def test_undefined_measurement_on_both_sides_is_incomplete(
    run_comparison, comparison_paths, invalid, metric, name
):
    """Only the on-axis focal length may be undefined; other NaN values are not dropped."""
    for path in comparison_paths:
        write_table(path / TELESCOPE, **invalid)

    complete, result, _ = run_comparison(optics_comparison.compare)

    comparison = result["comparisons"][TELESCOPE]
    assert not complete
    assert comparison["status"] == "incomplete"
    assert f"{metric} ({name}): change is not finite." in comparison["diagnostics"]


@pytest.mark.parametrize(("before", "after"), [(2900.0, 3000.0), (np.nan, 3000.0), (0.0, np.nan)])
def test_on_axis_focal_length_is_skipped(run_comparison, comparison_paths, before, after):
    for path, value in zip(comparison_paths, (before, after), strict=True):
        write_table(path / TELESCOPE, axis_flen=value)

    complete, result, _ = run_comparison(optics_comparison.compare)

    assert complete
    assert f"eff_flen ({AXIS})" not in result["comparisons"][TELESCOPE]["changes"]


def test_undefined_focal_length_off_axis_is_incomplete(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_table(path / TELESCOPE, flen=np.nan)

    complete, result, _ = run_comparison(optics_comparison.compare)

    assert not complete
    assert result["comparisons"][TELESCOPE]["diagnostics"] == [
        f"eff_flen ({OFF_AXIS}): change is not finite."
    ]
