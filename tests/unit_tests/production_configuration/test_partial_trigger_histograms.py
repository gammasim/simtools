"""Tests for split-and-merge filling of trigger histograms."""

from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest

from simtools.production_configuration import trigger_histograms
from simtools.production_configuration.production_event_data_helpers import (
    _accumulate_trigger_topology,
    _initialize_trigger_topology_accumulator,
    merge_trigger_topology,
)
from simtools.sim_events.histograms import EventDataHistograms

_FILE_INFO = {
    "energy_min": 0.01 * u.TeV,
    "energy_max": 100.0 * u.TeV,
    "core_scatter_min": 0.0 * u.m,
    "core_scatter_max": 500.0 * u.m,
    "viewcone_min": 0.0 * u.deg,
    "viewcone_max": 5.0 * u.deg,
    "scatter_area": 1.0 * u.cm**2,
    "solid_angle": 1.0 * u.sr,
}


def _event_data(seed, size=200):
    """Return shower, triggered-shower and trigger data of one input file."""
    rng = np.random.default_rng(seed)
    shower_id = rng.integers(0, 50, size)
    shower = SimpleNamespace(
        file_id=np.zeros(size),
        shower_id=shower_id,
        simulated_energy=rng.uniform(0.02, 50.0, size),
        core_distance_shower=rng.uniform(0.0, 450.0, size),
        angular_distance=rng.uniform(0.0, 4.0 + seed * 0.1, size),
        x_core_shower=rng.uniform(-300.0, 300.0, size),
        y_core_shower=rng.uniform(-300.0, 300.0, size),
    )
    names = np.array(["LSTN-01", "LSTN-02", "MSTN-01"])
    triggered = SimpleNamespace(
        file_id=shower.file_id,
        shower_id=shower_id,
        angular_distance=shower.angular_distance,
        telescope_list=[list(names[: rng.integers(1, 4)]) for _ in range(size)],
    )
    return shower, triggered


def _accumulate(seeds):
    """Accumulate the files given by ``seeds`` without finalizing."""
    histograms = EventDataHistograms.create_accumulator(array_name="test")
    topology = _initialize_trigger_topology_accumulator()
    for seed in seeds:
        shower, triggered = _event_data(seed)
        histograms.accumulate(_FILE_INFO, shower, shower, triggered)
        _accumulate_trigger_topology(
            shower,
            triggered,
            topology,
            {
                "energy": histograms.energy_bins,
                "core_distance": histograms.core_distance_bins,
                "angular_distance": histograms.view_cone_bins,
            },
        )
    histograms.release_fill_definitions()
    return histograms, topology


def _shift_edges_by_last_digit(histograms, topology):
    """Emulate bin edges computed on another processor."""
    subsets = [
        h for by_subset in topology["subset_histograms"].values() for h in by_subset.values()
    ]
    for histogram in [*histograms.histograms.values(), *subsets]:
        histogram.edges = [np.nextafter(edges, np.inf) for edges in histogram.edges]


def test_merged_parts_equal_single_accumulation():
    expected, expected_topology = _accumulate([1, 2, 3, 4, 5])
    merged, topology = _accumulate([1, 2])
    for seeds in ([], [3], [4, 5]):
        histograms, part_topology = _accumulate(seeds)
        _shift_edges_by_last_digit(histograms, part_topology)
        merged.merge(histograms)
        merge_trigger_topology(topology, part_topology)
    expected.finalize()
    merged.finalize()

    assert list(merged.histograms) == list(expected.histograms)
    for name, histogram in expected.histograms.items():
        np.testing.assert_array_equal(merged.histograms[name].values, histogram.values, name)
    assert merged.data_ranges == expected.data_ranges
    for key in ("trigger_multiplicity", "trigger_combinations", "telescope_participation"):
        assert list(topology[key].items()) == list(expected_topology[key].items())
    assert topology["subset_multiplicity"] == expected_topology["subset_multiplicity"]
    for quantity, by_subset in expected_topology["subset_histograms"].items():
        assert list(topology["subset_histograms"][quantity]) == list(by_subset)
        for subset, histogram in by_subset.items():
            np.testing.assert_array_equal(
                topology["subset_histograms"][quantity][subset].values, histogram.values
            )


def test_merge_rejects_different_exposure():
    merged, _ = _accumulate([1])
    other, _ = _accumulate([2])
    other.file_info = other.file_info | {"energy_max": 10.0 * u.TeV}
    with pytest.raises(ValueError, match="different exposure metadata"):
        merged.merge(other)


def test_partial_chunks_cover_files_in_order(tmp_test_directory):
    files = [f"file_{index}" for index in range(5)]
    chunks = trigger_histograms._partial_chunks(files, tmp_test_directory / "a.fits.zst", 2)

    assert [chunk for _, chunk in chunks] == [files[:2], files[2:4], files[4:]]
    assert len({path for path, _ in chunks}) == 3


def test_merge_reports_missing_partial_results(mocker, tmp_test_directory):
    args_dict = {"files_per_job": 1, "merge_partial_histograms": True}

    with pytest.raises(FileNotFoundError, match="2 partial result"):
        trigger_histograms._split_directory_jobs(
            args_dict,
            mocker.Mock(),
            [("group", ["a", "b"])],
            tmp_test_directory,
            tmp_test_directory,
        )
