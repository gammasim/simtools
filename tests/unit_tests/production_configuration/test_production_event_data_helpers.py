"""Tests for production event-data helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from simtools.production_configuration import production_event_data_helpers as helpers


def test_resolve_telescope_configs_prefers_layout_and_falls_back_to_array_elements(mocker):
    mock_resolve = mocker.patch(
        "simtools.production_configuration.production_event_data_helpers.resolve_array_layout_name",
        return_value="alpha",
    )
    mock_get = mocker.patch(
        "simtools.production_configuration.production_event_data_helpers."
        "get_array_elements_from_model_repository",
        return_value={"alpha": ["LSTN-01"]},
    )

    assert helpers.resolve_telescope_configs(
        {"array_layout_name": "alpha", "model_version": "1.0.0", "site": "North"}
    ) == {"alpha": ["LSTN-01"]}
    mock_resolve.assert_called_once_with("alpha", "1.0.0")
    mock_get.assert_called_once_with(["alpha"], "North", "1.0.0", context=None)
    assert helpers.resolve_telescope_configs({"array_element_list": ["LSTN-01"]}) == {
        "array_element_list": ["LSTN-01"]
    }

    with pytest.raises(ValueError, match="No telescope configuration provided"):
        helpers.resolve_telescope_configs({})


def test_resolve_telescope_configs_passes_scalar_model_version_to_repository(mocker):
    mock_resolve = mocker.patch(
        "simtools.production_configuration.production_event_data_helpers.resolve_array_layout_name",
        return_value="alpha",
    )
    mock_get = mocker.patch(
        "simtools.production_configuration.production_event_data_helpers."
        "get_array_elements_from_model_repository",
        return_value={"alpha": ["LSTN-01"]},
    )

    result = helpers.resolve_telescope_configs(
        {
            "array_layout_name": ["alpha"],
            "model_version": ["7.0.0"],
            "site": "North",
        }
    )

    assert result == {"alpha": ["LSTN-01"]}
    mock_resolve.assert_called_once_with(["alpha"], "7.0.0")
    mock_get.assert_called_once_with(["alpha"], "North", "7.0.0", context=None)


def test_resolve_telescope_configs_rejects_multiple_model_versions(mocker):
    mocker.patch(
        "simtools.production_configuration.production_event_data_helpers.resolve_array_layout_name"
    )

    with pytest.raises(ValueError, match="requires exactly one model version"):
        helpers.resolve_telescope_configs(
            {
                "array_layout_name": ["alpha"],
                "model_version": ["7.0.0", "7.1.0"],
                "site": "North",
            }
        )


def test_normalize_telescope_configs_normalizes_dict_and_list_inputs(mocker):
    mocker.patch(
        "simtools.production_configuration.production_event_data_helpers."
        "normalize_array_element_identifier_container",
        side_effect=lambda value: [str(item).upper() for item in value],
    )

    from_dict = helpers.normalize_telescope_configs({"alpha": ["lstn-01"]})
    from_list = helpers.normalize_telescope_configs(
        [{"array_name": "beta", "telescope_ids": ["mstn-01"]}]
    )

    assert from_dict == [{"array_name": "alpha", "telescope_ids": ["LSTN-01"]}]
    assert from_list == [{"array_name": "beta", "telescope_ids": ["MSTN-01"]}]


def test_accumulate_histograms_by_telescope_config_accumulates_and_finalizes(mocker):
    event_source = mocker.Mock()
    reader = mocker.Mock()
    reader.filter_by_telescopes.return_value = ("filtered_data", "filtered_shower")
    event_source.iter_event_data.return_value = [
        ("reader", ("file_info", "shower", "triggered_shower", "triggered_data"))
    ]
    accumulator = mocker.Mock()
    accumulator_all = mocker.Mock()
    mocker.patch(
        "simtools.production_configuration.production_event_data_helpers.EventDataHistograms",
        return_value=event_source,
    )
    mocker.patch(
        "simtools.production_configuration.production_event_data_helpers."
        "EventDataHistograms.create_accumulator",
        side_effect=[accumulator, accumulator_all],
    )
    event_source.iter_event_data.return_value = [
        (reader, ("file_info", "shower", "triggered_shower", "triggered_data"))
    ]

    result = helpers.accumulate_histograms_by_telescope_config(
        "prod*.fits.zst",
        [
            {"array_name": "alpha", "telescope_ids": ["LSTN-01"]},
            {"array_name": "all", "telescope_ids": []},
        ],
        energy_bins_per_decade=4,
        fill_efficiency_histogram=True,
    )

    reader.filter_by_telescopes.assert_called_once_with(
        "triggered_data",
        "triggered_shower",
        telescope_list=["LSTN-01"],
        minimum_triggered_telescopes=2,
    )
    accumulator.accumulate.assert_called_once_with(
        "file_info", "shower", "filtered_shower", "filtered_data", simulated_counts={}
    )
    accumulator_all.accumulate.assert_called_once_with(
        "file_info", "shower", "triggered_shower", "triggered_data", simulated_counts={}
    )
    shared = accumulator.accumulate.call_args.kwargs["simulated_counts"]
    assert accumulator_all.accumulate.call_args.kwargs["simulated_counts"] is shared
    accumulator.finalize.assert_called_once_with(fill_efficiency_histogram=True)
    accumulator_all.finalize.assert_called_once_with(fill_efficiency_histogram=True)
    assert result == [
        ({"array_name": "alpha", "telescope_ids": ["LSTN-01"]}, accumulator),
        ({"array_name": "all", "telescope_ids": []}, accumulator_all),
    ]


def test_trigger_topology_helpers_track_counts_and_subsets(mocker):
    mocker.patch(
        "simtools.production_configuration.production_event_data_helpers."
        "names.get_array_element_type_from_name",
        side_effect=lambda telescope: telescope[:3],
    )
    accumulator = helpers._initialize_trigger_topology_accumulator()
    shower_data = SimpleNamespace(
        simulated_energy=[0.2, 0.5],
        core_distance_shower=[10.0, 20.0],
        angular_distance=[0.1, 0.2],
    )
    triggered_data = SimpleNamespace(telescope_list=[["LST-1"], ["LST-1", "MST-1"]])

    bin_edges = {
        "energy": np.array([0.1, 0.3, 1.0]),
        "core_distance": np.array([0.0, 15.0, 30.0]),
        "angular_distance": np.array([0.0, 0.15, 0.3]),
    }

    helpers._accumulate_trigger_topology(shower_data, triggered_data, accumulator, bin_edges)

    assert accumulator["trigger_multiplicity"] == {1: 1, 2: 1}
    assert accumulator["trigger_combinations"] == {"LST-1": 1, "LST-1,MST-1": 1}

    assert accumulator["telescope_participation"] == {"LST-1": 2, "MST-1": 1}
    assert accumulator["subset_multiplicity"]["single_telescope"] == {1: 1}
    assert accumulator["subset_multiplicity"]["mixed_type"] == {2: 1}
    subset_histograms = accumulator["subset_histograms"]
    np.testing.assert_array_equal(subset_histograms["energy"]["mixed_type"].values, [0, 1])
    assert helpers._subset_counts_for_trigger(("LST-1", "LST-2")) == {"LST": 2}
    helpers._accumulate_trigger_topology(None, triggered_data, accumulator, bin_edges)
    helpers._accumulate_trigger_topology(shower_data, triggered_data, accumulator, bin_edges)
    np.testing.assert_array_equal(subset_histograms["energy"]["mixed_type"].values, [0, 2])


def test_fill_subset_histograms_counts_values_rounded_beyond_edges():
    subset_histograms = {"core_distance": {}}

    helpers._fill_subset_histograms(
        subset_histograms,
        {"core_distance": {"LST": [10.0, 30.00001, 31.0]}},
        {"core_distance": np.array([0.0, 15.0, 30.0])},
    )

    np.testing.assert_array_equal(subset_histograms["core_distance"]["LST"].values, [1, 1])


def test_accumulate_trigger_topology_ignores_unknown_and_non_selected_telescopes(mocker):
    mocker.patch(
        "simtools.production_configuration.production_event_data_helpers."
        "names.get_array_element_type_from_name",
        side_effect=lambda telescope: {"LST-1": "LST", "MST-1": "MST"}[telescope],
    )
    accumulator = helpers._initialize_trigger_topology_accumulator()
    shower_data = SimpleNamespace(
        simulated_energy=[0.2, 0.5],
        core_distance_shower=[10.0, 20.0],
        angular_distance=[0.1, 0.2],
    )
    triggered_data = SimpleNamespace(
        telescope_list=[["LST-1", "Unknown_30"], ["LST-1", "MST-1", "Unknown_30"]]
    )

    helpers._accumulate_trigger_topology(
        shower_data,
        triggered_data,
        accumulator,
        {
            "energy": [0.0, 1.0],
            "core_distance": [0.0, 30.0],
            "angular_distance": [0.0, 1.0],
        },
        allowed_telescopes=["LST-1", "MST-1"],
    )

    assert accumulator["trigger_multiplicity"] == {1: 1, 2: 1}
    assert accumulator["trigger_combinations"] == {"LST-1": 1, "LST-1,MST-1": 1}
