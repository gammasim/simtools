import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable

from simtools.science_tests import optics_comparison, optics_extras_comparison

TELESCOPE = "LSTN-01"
OFF_AXIS = "off_x=0 deg, off_y=1 deg"
UNITS = {"d68": u.cm, "time_rms": u.ns, "time_delay": u.ns}
VALUES = {
    "d68": 2.0,
    "time_rms": 0.5,
    "time_delay": 0.1,
    "incidence_focal_mean": 16.0,
    "incidence_focal_rms": 5.0,
    "incidence_primary_mean": 7.9,
    "incidence_primary_rms": 2.5,
}


def write_tables(directory, offsets=(0.0, 1.0), **changes):
    results = directory / "results"
    results.mkdir(parents=True, exist_ok=True)
    optics = QTable()
    optics["off_x"] = [0.0] * len(offsets) * u.deg
    optics["off_y"] = list(offsets) * u.deg
    optics["psf_cm"] = [3.0] * len(offsets) * u.cm
    optics["eff_area"] = [360.0] * len(offsets) * u.m**2
    optics["eff_flen"] = [2930.0] * len(offsets)
    optics.write(results / "ray_tracing_x.ecsv", format="ascii.ecsv", overwrite=True)
    extras = QTable()
    extras["off_x"], extras["off_y"] = optics["off_x"], optics["off_y"]
    for name, value in (VALUES | changes).items():
        extras[name] = [value] * len(offsets) * UNITS.get(name, u.deg)
    extras.write(results / "optics_extras_x.ecsv", format="ascii.ecsv", overwrite=True)
    return results / "optics_extras_x.ecsv"


def compare(run_comparison, tolerances=None):
    complete, result, pages = run_comparison(optics_comparison.compare, tolerances)
    return complete, result, result["comparisons"][TELESCOPE], pages


def extras_changes(comparison):
    return {
        key: change for key, change in comparison["changes"].items() if change["metric"] in VALUES
    }


def test_identical(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_tables(path / TELESCOPE)

    complete, _, comparison, pages = compare(run_comparison)

    assert complete
    assert comparison["extras_status"] == "complete"
    changes = extras_changes(comparison)
    # Delay on axis is zero by construction.
    assert len(changes) == 2 * len(VALUES) - 1
    assert not any(change["advisory"] for change in changes.values())
    assert changes[f"d68 ({OFF_AXIS})"]["tolerance"] is None
    assert changes[f"time_rms ({OFF_AXIS})"]["unit"] == "ns"
    assert changes[f"d68 ({OFF_AXIS})"]["unit"] == "cm"
    assert pages == 2


@pytest.mark.parametrize(
    ("change", "flagged"),
    [
        ({"time_rms": 0.52}, "time_rms"),
        ({"time_delay": 0.16}, "time_delay"),
        ({"incidence_focal_mean": 16.06}, "incidence_focal_mean"),
        ({"incidence_primary_mean": 7.96}, "incidence_primary_mean"),
        ({"d68": 3.0}, None),
    ],
)
def test_limits(run_comparison, comparison_paths, change, flagged):
    write_tables(comparison_paths[0] / TELESCOPE)
    write_tables(comparison_paths[1] / TELESCOPE, **change)

    _, _, comparison, _ = compare(run_comparison)

    metrics = {item["metric"] for item in comparison["changes"].values() if item["advisory"]}
    assert metrics == ({flagged} if flagged else set())


def test_tolerance_override(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE)
    write_tables(comparison_paths[1] / TELESCOPE, incidence_focal_mean=16.06)

    complete, _, comparison, _ = compare(run_comparison, {"incidence_mean": 0.1, "d80": 0.1})

    assert complete
    assert not any(change["advisory"] for change in comparison["changes"].values())


@pytest.mark.parametrize("side", [0, 1])
def test_no_reference(run_comparison, comparison_paths, side):
    paths = [write_tables(path / TELESCOPE) for path in comparison_paths]
    paths[side].unlink()

    complete, _, comparison, _ = compare(run_comparison)

    assert complete
    assert comparison["extras_status"] == "no_reference"
    assert not extras_changes(comparison)


def test_unreadable_table(run_comparison, comparison_paths):
    paths = [write_tables(path / TELESCOPE) for path in comparison_paths]
    paths[1].write_text("not a table", encoding="utf-8")

    complete, result, comparison, _ = compare(run_comparison)

    assert not complete
    assert comparison["status"] == "incomplete"
    assert any("Cannot read optics extras" in text for text in result["diagnostics"])


def test_two_tables(run_comparison, comparison_paths):
    paths = [write_tables(path / TELESCOPE) for path in comparison_paths]
    paths[0].with_name("optics_extras_y.ecsv").write_bytes(paths[0].read_bytes())

    complete, _, comparison, _ = compare(run_comparison)

    assert not complete
    assert "Expected one table" in comparison["diagnostics"][0]


def test_missing_offset_and_value(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE, offsets=(0.0, 1.0, 2.0))
    write_tables(comparison_paths[1] / TELESCOPE, d68=float("nan"))

    complete, _, comparison, _ = compare(run_comparison)

    assert not complete
    messages = " ".join(comparison["diagnostics"])
    assert "missing in candidate" in messages
    assert "not finite" in messages


def test_zero_baseline_and_recorded_only():
    baseline = {(0.0, 1.0): VALUES | {"time_rms": 0.0}}

    changes, missing = optics_extras_comparison._changes(
        baseline, baseline, optics_extras_comparison.DEFAULT_TOLERANCES
    )

    assert not missing
    assert changes[f"time_rms ({OFF_AXIS})"]["relative"] is None
    assert not changes[f"time_rms ({OFF_AXIS})"]["advisory"]
    pages = []
    relative_only = {key: change for key, change in changes.items() if "time_rms" in key}
    optics_extras_comparison._plot(relative_only, "title", pages)
    assert pages == []


def test_units_are_converted(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE)
    path = write_tables(comparison_paths[1] / TELESCOPE)
    table = QTable.read(path, format="ascii.ecsv")
    table["time_rms"] = table["time_rms"].to(u.ps)
    table["d68"] = table["d68"].to(u.mm)
    table.write(path, format="ascii.ecsv", overwrite=True)

    complete, _, comparison, _ = compare(run_comparison)

    assert complete
    assert not any(change["advisory"] for change in comparison["changes"].values())
    assert np.isclose(comparison["changes"][f"time_rms ({OFF_AXIS})"]["candidate"], 0.5)


@pytest.mark.parametrize(
    ("dropped", "sides"),
    [
        ("time_rms", ("candidate",)),
        ("time_rms", ("baseline",)),
        ("time_rms", ("baseline", "candidate")),
        ("incidence_focal_rms", ("baseline", "candidate")),
        ("incidence_primary_mean", ("baseline", "candidate")),
    ],
)
def test_missing_metric_is_incomplete(run_comparison, comparison_paths, dropped, sides):
    for side, path in zip(("baseline", "candidate"), comparison_paths, strict=True):
        path = write_tables(path / TELESCOPE)
        if side in sides:
            table = QTable.read(path, format="ascii.ecsv")
            table.remove_column(dropped)
            table.write(path, format="ascii.ecsv", overwrite=True)

    complete, _, comparison, _ = compare(run_comparison)

    assert not complete
    assert comparison["extras_status"] == "incomplete"
    assert f"column {dropped} missing in {' and '.join(sides)}" in " ".join(
        comparison["diagnostics"]
    )


def test_mirror_metric_on_one_side_only(run_comparison, comparison_paths):
    write_tables(comparison_paths[0] / TELESCOPE)
    write_tables(comparison_paths[1] / TELESCOPE, incidence_secondary_mean=33.0)

    complete, _, comparison, _ = compare(run_comparison)

    assert not complete
    assert "column incidence_secondary_mean missing in baseline" in comparison["diagnostics"][0]


def test_duplicate_offsets_are_reported(run_comparison, comparison_paths):
    for path in comparison_paths:
        write_tables(path / TELESCOPE, offsets=(1.0, 1.0))

    complete, result, _, _ = compare(run_comparison)

    assert not complete
    assert any("Duplicate off-axis angle" in text for text in result["diagnostics"])
