import pytest
import yaml

from simtools.science_tests import mirror_structure_comparison

TELESCOPE = "MSTN-01"


def write_summary(directory, reflectivity=0.9, facets=86, elements=0, unit="", extra=None):
    directory.mkdir(parents=True, exist_ok=True)
    values = {
        "reflectivity_mean": reflectivity,
        "reflectivity_minus_mlt": 100 * (reflectivity - 0.886),
        "n_facets": facets,
        "n_structure_elements": elements,
        **(extra or {}),
    }
    metrics = {name: {"value": value, "unit": unit} for name, value in values.items()}
    (directory / f"mirror_structure_summary_{TELESCOPE}.yml").write_text(
        yaml.safe_dump({"metrics": metrics}), encoding="utf-8"
    )


def run(run_comparison, comparison_paths, candidate, baseline=None):
    write_summary(comparison_paths[0] / TELESCOPE, **(baseline or {}))
    write_summary(comparison_paths[1] / TELESCOPE, **candidate)
    return run_comparison(mirror_structure_comparison.compare)


def test_unchanged(run_comparison, comparison_paths):
    complete, result, pages = run(run_comparison, comparison_paths, {"reflectivity": 0.92})

    assert complete
    changes = result["comparisons"][TELESCOPE]["changes"]
    assert set(changes) == {"reflectivity_mean", "n_facets", "n_structure_elements"}
    assert not any(change["advisory"] for change in changes.values())
    assert changes["n_structure_elements"]["relative"] is None
    assert pages == 1


@pytest.mark.parametrize(
    ("candidate", "metric"),
    [
        ({"reflectivity": 0.8}, "reflectivity_mean"),
        ({"facets": 87}, "n_facets"),
        ({"elements": 2}, "n_structure_elements"),
    ],
)
def test_changed(run_comparison, comparison_paths, candidate, metric):
    complete, result, _ = run(run_comparison, comparison_paths, candidate)

    assert complete
    changes = result["comparisons"][TELESCOPE]["changes"]
    assert [name for name, change in changes.items() if change["advisory"]] == [metric]


@pytest.mark.parametrize(
    ("candidate", "match"),
    [
        ({"extra": {"mirror_area": 1.0}}, "mirror_area missing in baseline"),
        ({"unit": "m"}, "units differ"),
    ],
)
def test_incomplete(run_comparison, comparison_paths, candidate, match):
    complete, result, _ = run(run_comparison, comparison_paths, candidate)

    assert not complete
    assert match in " ".join(result["diagnostics"])


@pytest.mark.parametrize(
    ("baseline", "candidate"),
    [({"reflectivity": float("nan")}, {}), ({}, {"reflectivity": float("inf")})],
)
def test_nonfinite_metric(run_comparison, comparison_paths, baseline, candidate):
    complete, result, _ = run(run_comparison, comparison_paths, candidate, baseline)

    assert not complete
    assert "reflectivity_mean: value is not finite" in " ".join(result["diagnostics"])
    assert "reflectivity_mean" not in result["comparisons"][TELESCOPE]["changes"]


def test_no_reference(run_comparison, comparison_paths):
    write_summary(comparison_paths[1] / TELESCOPE)

    complete, result, pages = run_comparison(mirror_structure_comparison.compare)

    assert not complete
    assert result["status"] == "no_reference"
    assert pages == 1


def test_read_summary_errors(tmp_test_directory, comparison_paths):
    directory = comparison_paths[0] / "empty"
    directory.mkdir(parents=True)
    with pytest.raises(ValueError, match="Expected one file"):
        mirror_structure_comparison.read_summary(directory)
    (directory / "mirror_structure_summary_x.yml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No metrics"):
        mirror_structure_comparison.read_summary(directory)
