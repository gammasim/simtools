import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import transmission, transmission_comparison

TELESCOPE = "LSTN-01"


def write_tables(directory, value=0.5, curved=None, model="plane_parallel", scale=1.0, grid=0):
    directory.mkdir(parents=True, exist_ok=True)
    curved = value if curved is None else curved
    atmosphere = Table(
        {
            "curvature": ["flat", "curved"],
            "wavelength": [300 + grid, 300],
            "emission_altitude": [8000.0, 8000.0],
            "zenith_angle": [20.0, 20.0],
            "transmission": [value, curved],
            "reference": [value, curved],
        },
        meta={"curved_model": model},
    )
    telescope = Table({"off_axis_angle": [0.0], "transmission": [0.9 * scale], "reference": [0.9]})
    for table, name in (
        (atmosphere, transmission.ATMOSPHERE_FILE),
        (telescope, transmission.TELESCOPE_FILE),
    ):
        table.write(directory / name, format="ascii.ecsv", overwrite=True)


def compare(run_comparison, comparison_paths):
    complete, result, pages = run_comparison(transmission_comparison.compare)
    return complete, result, result["comparisons"].get(TELESCOPE, {}).get("changes", {}), pages


def test_agreement(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_tables(path / TELESCOPE)
    complete, _, changes, pages = compare(run_comparison, comparison_paths)
    assert complete
    assert pages == 1
    assert len(changes) == 6
    assert not any(change["advisory"] for change in changes.values())


def test_different_curved_models_are_recorded(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE)
    write_tables(comparison_paths[1] / TELESCOPE, curved=0.51, model="slant")
    complete, _, changes, _ = compare(run_comparison, comparison_paths)
    assert complete
    difference = changes["atmosphere_model_difference (curved)"]
    assert difference["value"] == pytest.approx(0.01)
    assert difference["tolerance"] is None
    assert not any(change["advisory"] for change in changes.values())


def test_out_of_tolerance(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE)
    write_tables(comparison_paths[1] / TELESCOPE, value=0.51, scale=1.05)
    complete, _, changes, _ = compare(run_comparison, comparison_paths)
    assert complete
    assert {name for name, change in changes.items() if change["advisory"]} == {
        "atmosphere (flat)",
        "atmosphere (curved)",
        "telescope_transmission",
        "telescope_transmission_reference",
    }


def test_grid_mismatch_and_non_finite(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE)
    write_tables(comparison_paths[1] / TELESCOPE, grid=1, scale=np.nan)
    complete, result, _, _ = compare(run_comparison, comparison_paths)
    assert not complete
    assert any("grids differ" in text for text in result["diagnostics"])
    assert any("Non-finite telescope" in text for text in result["diagnostics"])


def test_empty_grids_are_diagnosed_and_do_not_stop_other_telescopes(
    run_comparison, comparison_paths
):
    other = "LSTN-02"
    for path in comparison_paths:
        write_tables(path / other)
        write_tables(path / TELESCOPE)
        for name in (transmission.ATMOSPHERE_FILE, transmission.TELESCOPE_FILE):
            table = Table.read(path / TELESCOPE / name)
            table[:0].write(path / TELESCOPE / name, format="ascii.ecsv", overwrite=True)
    complete, result, _, _ = compare(run_comparison, comparison_paths)
    assert not complete
    assert any("grids are empty" in text for text in result["diagnostics"])
    assert result["comparisons"][other]["changes"]


def test_missing_curvature_rows_are_diagnosed(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_tables(path / TELESCOPE)
        file = path / TELESCOPE / transmission.ATMOSPHERE_FILE
        table = Table.read(file)
        table[table["curvature"] == "flat"].write(file, format="ascii.ecsv", overwrite=True)
    complete, result, _, _ = compare(run_comparison, comparison_paths)
    assert not complete
    assert any("no curved rows" in text for text in result["diagnostics"])


def test_missing_column(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_tables(path / TELESCOPE)
    Table({"off_axis_angle": [0.0]}).write(
        comparison_paths[1] / TELESCOPE / transmission.TELESCOPE_FILE,
        format="ascii.ecsv",
        overwrite=True,
    )
    complete, result, _, _ = compare(run_comparison, comparison_paths)
    assert not complete
    assert any("Missing column(s)" in text for text in result["diagnostics"])


def test_no_reference(run_comparison, comparison_paths):
    write_tables(comparison_paths[1] / TELESCOPE)
    complete, result, _, pages = compare(run_comparison, comparison_paths)
    assert not complete
    assert result["status"] == "no_reference"
    assert pages == 1
