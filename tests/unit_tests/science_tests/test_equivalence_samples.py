"""Test independent samples from per-run gamma and NSB products."""

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy.table import Table

from simtools.io.ascii_handler import write_data_to_file
from simtools.science_tests import equivalence_comparison_report
from simtools.science_tests import equivalence_samples as samples


def _write_rates(directory, duration=2, threshold=22):
    path = directory / "bias_curves" / "MSTN-01"
    path.mkdir(parents=True)
    table = Table(
        {
            "threshold": [threshold, 24],
            "run1": [95, 10],
            "run2": [105, 12],
            "Out of": [1000, 1000],
            "Time (s)": [duration, duration],
            "Rate (Hz)": [100, 11],
            "Error (Hz)": [50**0.5, 5.5**0.5],
        }
    )
    table.write(path / "nsb_rates.ecsv", format="ascii.ecsv")


def _write_run(directory, run=1):
    job = directory.parent / "gamma" / f"job-{run:06d}"
    job.mkdir(parents=True)
    path = job / f"gamma_run{run:06d}.reduced_event_data.hdf5"
    with h5py.File(path, "w") as data:
        data["SHOWERS"] = np.arange(4)
        data["TRIGGERS"] = np.array(
            [(b"A,B",), (b"A",), (b"B,B",)], dtype=[("telescope_list", "S3")]
        )
    simtel = job / f"gamma_run{run:06d}.simtel.zst"
    simtel.touch()
    write_data_to_file(
        {
            "schema_name": "simulate_prod_job_metadata",
            "schema_version": "2.0.0",
            "product_type": "simulate_prod_job",
            "job_id": job.name,
            "status": "complete",
            "catalog_metadata": {"runNumber": run},
            "configuration": {
                "run_number": run,
                "primary": "gamma",
                "site": "North",
                "array_layout_name": "CTAO-North-Alpha",
                "model_version": "8.0.0",
                "simulation_software": ["corsika", "sim_telarray"],
                "azimuth_angle": {"value": 180, "unit": "deg"},
                "zenith_angle": {"value": 20, "unit": "deg"},
                "energy_min": {"value": 30, "unit": "GeV"},
                "energy_max": {"value": 3, "unit": "TeV"},
                "view_cone_min": {"value": 0, "unit": "deg"},
                "view_cone_max": {"value": 0, "unit": "deg"},
                "cores_per_shower": 1,
                "core_scatter_max": {"value": 500, "unit": "m"},
                "showers_per_run": 4,
                "model_parameter_overrides": {},
                "atmosphere": {},
            },
            "files": {"reduced_event_data": [path.name], "sim_telarray": [simtel.name]},
        },
        job / "simulate_prod_job_metadata.yml",
    )


def test_extract_samples_rejects_gaps_in_gamma_runs(tmp_test_directory):
    directory = Path(tmp_test_directory) / "candidate" / "north" / "derived"
    _write_rates(directory)
    for run in (1, 3):
        _write_run(directory, run)
    with pytest.raises(ValueError, match="Missing run numbers in selected production groups: 2"):
        samples.extract_samples(directory, directory)


def test_extract_samples(tmp_test_directory):
    root = Path(tmp_test_directory)
    paths = [root / label / "north" / "derived" for label in ("baseline", "candidate")]
    for directory in paths:
        _write_rates(directory)
        _write_run(directory)
    reference, current = samples.extract_samples(*paths)
    assert reference == current
    probability = reference["North"].pop("trigger_probability/0.03TeV/3TeV/20deg/180deg/4x1")
    assert probability["method"] == "unpaired_difference"
    assert np.isclose(probability["values"], [0.25], rtol=1e-12, atol=0.0).all()
    assert reference["North"] == {
        "nsb_bias_rate/MSTN-01/22": {"method": "unpaired_ratio", "values": [95, 105]},
        "triggered_count_ratio/0.03TeV/3TeV/20deg/180deg/4x1": {
            "method": "unpaired_ratio",
            "values": [1],
        },
    }


def test_invalid_products(tmp_test_directory):
    root = Path(tmp_test_directory)
    north = root / "north" / "derived"
    with pytest.raises(ValueError, match="Different sites"):
        samples.extract_samples(north, root / "south" / "derived")
    north.mkdir(parents=True)
    with pytest.raises(ValueError, match="Different sites"):
        equivalence_comparison_report.compare(
            {"baseline_path": north, "candidate_path": root / "south" / "derived"}, {}, {}, None
        )
    with pytest.raises(ValueError, match="No NSB run tables"):
        samples._nsb_samples(north)
    with pytest.raises(ValueError, match="No gamma run products"):
        samples._gamma_samples(root, "North")
    with pytest.raises(ValueError, match="Invalid gamma run counts"):
        samples._run_counts([])


@pytest.mark.parametrize(("duration", "message"), [(0, "Invalid NSB"), (1, "Inconsistent")])
def test_bad_rates(tmp_test_directory, duration, message):
    directory = Path(tmp_test_directory)
    _write_rates(directory, duration)
    with pytest.raises(ValueError, match=message):
        samples._nsb_samples(directory)


def _write_sparse_rates(directory, out_of, rate, error):
    path = directory / "bias_curves" / "MSTN-01"
    path.mkdir(parents=True)
    Table(
        {
            "threshold": [22],
            "run1": [100.0],
            "run2": [200.0],
            "run3": [np.nan],
            "Out of": [out_of],
            "Time (s)": [2.0],
            "Rate (Hz)": [rate],
            "Error (Hz)": [error],
        }
    ).write(path / "nsb_rates.ecsv", format="ascii.ecsv")


def test_runs_without_threshold_are_excluded(tmp_test_directory):
    directory = Path(tmp_test_directory)
    _write_sparse_rates(directory, out_of=2000, rate=150, error=50)
    assert samples._nsb_samples(directory)["nsb_bias_rate/MSTN-01/22"] == [100, 200]


@pytest.mark.parametrize(("out_of", "error"), [(2001, 50), (3000, 150**0.5)])
def test_unequal_exposures_are_rejected(tmp_test_directory, out_of, error):
    """An odd event total or a Poisson-only error for scattered counts rules out equality."""
    directory = Path(tmp_test_directory)
    _write_sparse_rates(directory, out_of=out_of, rate=150, error=error)
    with pytest.raises(ValueError, match="Cannot establish equal per-run exposure"):
        samples._nsb_samples(directory)


def test_unmatched_thresholds(tmp_test_directory):
    root = Path(tmp_test_directory)
    paths = [root / label / "north" / "derived" for label in ("baseline", "candidate")]
    for directory, threshold in zip(paths, [21, 22], strict=True):
        _write_rates(directory, threshold=threshold)
        _write_run(directory)
    reference, current = samples.extract_samples(*paths)
    assert reference["North"].keys() - current["North"].keys() == set()
    assert current["North"].keys() - reference["North"].keys() == {"nsb_bias_rate/MSTN-01/22"}


def test_baseline_only_telescope_is_skipped(tmp_test_directory, caplog):
    root = Path(tmp_test_directory)
    baseline, candidate = (root / label / "north" / "derived" for label in ("baseline", "cand"))
    _write_rates(baseline)
    _write_rates(candidate)
    shutil.copytree(baseline / "bias_curves" / "MSTN-01", baseline / "bias_curves" / "LSTN-01")
    reference, current = {}, {}
    with caplog.at_level("INFO"):
        samples._add_nsb_samples(baseline, candidate, reference, current)
    assert reference.keys() == {"nsb_bias_rate/MSTN-01/22"}
    assert current.keys() == {"nsb_bias_rate/MSTN-01/22"}
    assert "baseline-only NSB thresholds" in caplog.text


def test_candidate_only_telescope_is_skipped(tmp_test_directory, caplog):
    root = Path(tmp_test_directory)
    baseline, candidate = (root / label / "north" / "derived" for label in ("baseline", "cand"))
    _write_rates(baseline)
    _write_rates(candidate)
    shutil.copytree(candidate / "bias_curves" / "MSTN-01", candidate / "bias_curves" / "LSTN-01")
    reference, current = {}, {}
    with caplog.at_level("INFO"):
        samples._add_nsb_samples(baseline, candidate, reference, current)
    assert reference.keys() == {"nsb_bias_rate/MSTN-01/22"}
    assert current.keys() == {"nsb_bias_rate/MSTN-01/22"}
    assert "Skipping 2 candidate-only NSB thresholds" in caplog.text


@pytest.mark.parametrize(
    ("writer", "margin", "expected"),
    [
        (_write_rates, "nsb_bias_rate", "nsb_bias_rate/MSTN-01/22"),
        (_write_rates, "nsb_bias_rate/MSTN-01/22", "nsb_bias_rate/MSTN-01/22"),
        (_write_run, "trigger_probability", "trigger_probability/0.03TeV/3TeV/20deg/180deg/4x1"),
        (
            _write_run,
            "triggered_count_ratio",
            "triggered_count_ratio/0.03TeV/3TeV/20deg/180deg/4x1",
        ),
    ],
)
def test_selected_products(tmp_test_directory, writer, margin, expected):
    root = Path(tmp_test_directory)
    paths = [root / label / "north" / "derived" for label in ("baseline", "candidate")]
    for directory in paths:
        writer(directory)
    reference, current = samples.extract_samples(*paths, margins={margin: 0.02})
    assert reference == current
    assert set(reference["North"]) == {expected}


def test_disjoint_telescopes_are_no_reference(tmp_test_directory, mocker):
    mocker.patch.object(equivalence_comparison_report.plots, "plot_verdict_table")
    root = Path(tmp_test_directory)
    baseline, candidate = (root / label / "north" / "derived" for label in ("baseline", "cand"))
    _write_rates(baseline)
    _write_rates(candidate)
    shutil.move(candidate / "bias_curves" / "MSTN-01", candidate / "bias_curves" / "LSTN-01")
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": [], "summary": {}}
    args = {
        "baseline_path": str(baseline),
        "candidate_path": str(candidate),
        "baseline_label": "baseline",
        "candidate_label": "candidate",
    }

    complete = equivalence_comparison_report.compare(args, {"nsb_bias_rate": 1.0}, result, None)

    assert complete is False
    assert result["status"] == "no_reference"
    assert result["comparisons"] == {}
    assert result["diagnostics"] == ["No reference and candidate samples to compare."]
