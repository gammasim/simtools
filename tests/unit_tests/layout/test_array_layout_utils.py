#!/usr/bin/python3

import json
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import pytest
from astropy.table import QTable

from simtools.io import ascii_handler
from simtools.layout import array_layout_utils

# Constants for patch paths
PATCH_ASCII_COLLECT_FILE = "simtools.layout.array_layout_utils.ascii_handler.collect_data_from_file"
PATCH_SITEMODEL = "simtools.layout.array_layout_utils.SiteModel"


def _write_position_file(tmp_test_directory):
    table = QTable()
    table["telescope_name"] = ["MSTS-01"]
    table["position_x"] = [26.86] * u.m
    table["position_y"] = [-12.5] * u.m
    table["position_z"] = [2200.0] * u.m
    table["utm_east"] = [217401.1] * u.m
    table["utm_north"] = [3185000.0] * u.m
    table["altitude"] = [2200.0] * u.m
    file_path = tmp_test_directory / "south-positions.ecsv"
    table.write(file_path, format="ascii.ecsv", overwrite=True)
    return file_path


def _read_position_record(tmp_test_directory):
    record_file = Path(tmp_test_directory, "MSTS-01", "telescope.position-5.7.0.json")
    assert record_file.exists()
    return ascii_handler.collect_data_from_file(record_file)


@pytest.fixture
def mock_model_data_writer():
    with patch("simtools.layout.array_layout_utils.ModelDataWriter") as mock:
        yield mock


_ARRAY_LAYOUT = "array.layout"


class _LayoutBundle:
    """Minimal model bundle holding one array.layout parameter."""

    def __init__(self):
        self.design = None
        self.parameters = {
            _ARRAY_LAYOUT: {
                "parameter_version": "1.0.0",
                "schema_version": "1.0.0",
                "value": {
                    "value": [
                        {"name": "test_layout", "elements": ["MSTS-01", "SSTS-01", "MSTS-02"]},
                        {"name": "1mst", "elements": ["MSTS-01"]},
                    ]
                },
            }
        }

    def has(self, path):
        return path in self.parameters

    def value(self, path):
        return self.parameters[path]["value"]

    def parameter_version(self, path):
        return self.parameters[path]["parameter_version"]


@pytest.fixture
def layout_model_repository(mocker):
    """Model repository with an inline South array.layout (no model data files)."""
    reader = mocker.MagicMock()
    reader.bundle.return_value = _LayoutBundle()
    return reader


@pytest.fixture
def test_path():
    return "/test/path"


def test_write_array_layouts(mock_model_data_writer, run_context):
    array_layouts = {"value": [{"name": "test_array", "elements": ["tel1", "tel2"]}]}
    args_dict = {
        "site": "North",
        "updated_parameter_version": "v1",
    }
    output_file = run_context.paths.get_output_file(
        "layout-v1.json", sub_dir=Path("array", "layout")
    )
    array_layout_utils.write_array_layouts(array_layouts, args_dict, context=run_context)

    mock_model_data_writer.write_model_record.assert_called_once_with(
        parameter="array.layout",
        value={"value": array_layouts["value"]},
        instrument="OBS-North",
        parameter_version="v1",
        output_file=output_file,
        metadata_input_dict=args_dict,
        context=run_context,
    )


def test_merge_array_layouts():
    # Define test inputs
    layouts_1 = {
        "value": [
            {"name": "array1", "elements": ["tel1", "tel2"]},
            {"name": "array2", "elements": ["tel3", "tel4"]},
            {"name": "array duplicate", "elements": ["tel1", "tel2"]},
        ]
    }

    layouts_2 = [
        {"name": "array 3", "elements": ["tel1", "tel2"]},  # Same elements as array1
        {"name": "array 4", "elements": ["tel5", "tel6"]},  # New elements
    ]

    # Call function
    merged = array_layout_utils.merge_array_layouts(layouts_1, layouts_2)

    # Assert results
    assert len(merged["value"]) == 3

    # Check renamed layout (array1 -> array-3) and no spaces in name
    assert any(
        layout["name"] == "array-3" and sorted(layout["elements"]) == ["tel1", "tel2"]
        for layout in merged["value"]
    )

    # Check unchanged layout
    assert any(
        layout["name"] == "array2" and sorted(layout["elements"]) == ["tel3", "tel4"]
        for layout in merged["value"]
    )

    # Check newly added layout with normalized name
    assert any(
        layout["name"] == "array-4" and sorted(layout["elements"]) == ["tel5", "tel6"]
        for layout in merged["value"]
    )

    # Check uniqueness by element list (no duplicates)
    element_keys = [tuple(sorted(layout["elements"])) for layout in merged["value"]]
    assert len(element_keys) == len(set(element_keys))

    # Ensure all names are normalized
    assert all(" " not in layout["name"] for layout in merged["value"])


def test_get_ctao_array_element_name():
    # Test normal case
    array_element_ids = {
        "array_elements": [{"id": "T1", "name": "telescope1"}, {"id": "T2", "name": "telescope2"}]
    }

    assert array_layout_utils._get_ctao_array_element_name("T1", array_element_ids) == "telescope1"
    assert array_layout_utils._get_ctao_array_element_name("T2", array_element_ids) == "telescope2"

    # Test non-existent id
    assert array_layout_utils._get_ctao_array_element_name("T3", array_element_ids) is None

    # Test empty array elements
    empty_elements = {"array_elements": []}
    assert array_layout_utils._get_ctao_array_element_name("T1", empty_elements) is None

    # Test missing array_elements key
    empty_dict = {}
    assert array_layout_utils._get_ctao_array_element_name("T1", empty_dict) is None


@patch("simtools.layout.array_layout_utils.names")
def test_get_ctao_layouts_per_site(mock_names):
    # Mock site determination function
    mock_names.get_site_from_array_element_name.side_effect = lambda x: (
        "north" if "N" in x else "south"
    )

    # Test data
    site = "north"
    sub_arrays = {
        "subarrays": [
            {"name": "array1", "array_element_ids": ["T1", "T2"]},
            {"name": "array2", "array_element_ids": ["T3", "T4"]},
        ]
    }
    array_element_ids = {
        "array_elements": [
            {"id": "T1", "name": "N_tel1"},
            {"id": "T2", "name": "N_tel2"},
            {"id": "T3", "name": "S_tel1"},
            {"id": "T4", "name": "S_tel2"},
        ]
    }

    # Call function
    layouts = array_layout_utils._get_ctao_layouts_per_site(site, sub_arrays, array_element_ids)

    # Assert results
    assert len(layouts) == 1
    assert layouts[0]["name"] == "array1"
    assert layouts[0]["elements"] == ["N_tel1", "N_tel2"]

    # Test empty subarrays
    layouts = array_layout_utils._get_ctao_layouts_per_site(
        site, {"subarrays": []}, array_element_ids
    )
    assert len(layouts) == 0

    # Test missing keys
    layouts = array_layout_utils._get_ctao_layouts_per_site(site, {}, array_element_ids)
    assert len(layouts) == 0

    # Test array with no matching elements
    site = "south"
    layouts = array_layout_utils._get_ctao_layouts_per_site(
        site,
        {"subarrays": [{"name": "array1", "array_element_ids": ["T1", "T2"]}]},
        array_element_ids,
    )
    assert len(layouts) == 0


def test_retrieve_ctao_array_layouts_from_url():
    subarray_metadata = {"CTA PRODUCT ID": "test-uuid-1234", "CTA DATA MODEL VERSION": 2}
    with (
        patch("simtools.layout.array_layout_utils.gen") as mock_gen,
        patch(
            "simtools.layout.array_layout_utils.ascii_handler.collect_data_from_git"
        ) as mock_ascii_handler,
    ):
        mock_gen.is_url.return_value = True
        mock_ascii_handler.side_effect = [
            {"array_elements": []},
            {"subarrays": [], "metadata": subarray_metadata},
        ]

        layouts, associated_data = array_layout_utils.retrieve_ctao_array_layouts(
            site="north", repository_url="https://test.com", branch_name="test-branch"
        )

        mock_gen.is_url.assert_called_once_with("https://test.com")
        assert mock_ascii_handler.call_count == 2
        mock_ascii_handler.assert_any_call(
            file_name="array-element-ids.json",
            git_repository="https://test.com",
            git_branch="test-branch",
        )
        mock_ascii_handler.assert_any_call(
            file_name="subarray-ids.json",
            git_repository="https://test.com",
            git_branch="test-branch",
        )
        assert layouts == []
        assert associated_data == [
            {
                "id": "test-uuid-1234",
                "description": "CTAO subarray identifiers",
                "filename": "subarray-ids.json",
                "url": "https://test.com",
                "branch": "test-branch",
            }
        ]


def test_retrieve_ctao_array_layouts_from_file(test_path):
    subarray_metadata = {"CTA PRODUCT ID": "file-uuid-5678"}
    with (
        patch("simtools.layout.array_layout_utils.gen") as mock_gen,
        patch(PATCH_ASCII_COLLECT_FILE) as mock_ascii_handler,
    ):
        mock_gen.is_url.return_value = False
        mock_ascii_handler.side_effect = [
            {"array_elements": []},
            {"subarrays": [], "metadata": subarray_metadata},
        ]

        _, associated_data = array_layout_utils.retrieve_ctao_array_layouts(
            site="north", repository_url=test_path, branch_name="test-branch"
        )

        mock_gen.is_url.assert_called_once_with(test_path)
        assert mock_ascii_handler.call_count == 2
        assert associated_data == [
            {
                "id": "file-uuid-5678",
                "description": "CTAO subarray identifiers",
                "filename": "subarray-ids.json",
                "url": None,
                "branch": "test-branch",
            }
        ]


def test_build_associated_data_from_metadata():
    metadata = {"CTA PRODUCT ID": "abc-123", "CTA DATA MODEL VERSION": 2}
    result = array_layout_utils._build_associated_data_from_metadata(
        metadata, url="https://example.org/repo/-/raw/", branch="main"
    )
    assert result == [
        {
            "id": "abc-123",
            "description": "CTAO subarray identifiers",
            "filename": "subarray-ids.json",
            "url": "https://example.org/repo/-/raw/",
            "branch": "main",
        }
    ]

    assert array_layout_utils._build_associated_data_from_metadata({}) == []
    assert (
        array_layout_utils._build_associated_data_from_metadata({"CTA DATA MODEL VERSION": 2}) == []
    )


def test_validate_array_layouts_with_model_repository_valid():
    model_elements = ["tel1", "tel2", "tel3", "tel4"]

    array_layouts = {
        "value": [
            {"name": "array1", "elements": ["tel1", "tel2"]},
            {"name": "array2", "elements": ["tel3", "tel4"]},
        ]
    }

    result = array_layout_utils.validate_array_layouts_with_model_repository(
        model_elements, array_layouts
    )
    assert result == array_layouts


def test_validate_array_layouts_with_model_repository_invalid():
    model_elements = ["tel1", "tel2"]

    array_layouts = {
        "value": [
            {"name": "array1", "elements": ["tel1", "tel2"]},
            {"name": "array2", "elements": ["tel3", "tel4"]},  # tel3, tel4 not in model repository
        ]
    }

    with pytest.raises(ValueError, match=r"Invalid array elements found: \['tel3', 'tel4'\]"):
        array_layout_utils.validate_array_layouts_with_model_repository(
            model_elements, array_layouts
        )


def test_get_array_layout_elements():
    layouts = {
        "value": [
            {"name": "hyper_array", "elements": ["MSTS-01", "MSTS-301"]},
        ]
    }

    assert array_layout_utils.get_array_layout_elements(layouts, "hyper_array") == [
        "MSTS-01",
        "MSTS-301",
    ]

    with pytest.raises(ValueError, match="Reference array layout 'missing' not found"):
        array_layout_utils.get_array_layout_elements(layouts, "missing")

    with pytest.raises(ValueError, match="Reference array layout 'empty' has no elements"):
        array_layout_utils.get_array_layout_elements(
            {"value": [{"name": "empty", "elements": []}]}, "empty"
        )


def test_validate_array_layout_subset_of_reference_valid():
    result = array_layout_utils.validate_array_layout_subset_of_reference(
        layout_name="dual-camera",
        elements=["MSTS-301", "MSTS-01"],
        reference_elements=["MSTS-01", "MSTS-301", "SSTS-01"],
        reference_layout_name="hyper_array",
    )

    assert result == {
        "name": "dual-camera",
        "elements": ["MSTS-301", "MSTS-01"],
    }


def test_validate_array_layout_subset_of_reference_invalid_element():
    with pytest.raises(ValueError, match="outside reference layout 'hyper_array'"):
        array_layout_utils.validate_array_layout_subset_of_reference(
            layout_name="invalid",
            elements=["MSTS-01", "MSTS-999"],
            reference_elements=["MSTS-01", "MSTS-301"],
            reference_layout_name="hyper_array",
        )

    with pytest.raises(ValueError, match="must be a non-empty string"):
        array_layout_utils.validate_array_layout_subset_of_reference(
            layout_name=" ",
            elements=["MSTS-01"],
            reference_elements=["MSTS-01"],
            reference_layout_name="hyper_array",
        )


def test_validate_array_layout_subset_of_reference_duplicate_or_empty():
    with pytest.raises(ValueError, match="duplicate telescopes"):
        array_layout_utils.validate_array_layout_subset_of_reference(
            layout_name="duplicate",
            elements=["MSTS-01", "MSTS-01"],
            reference_elements=["MSTS-01"],
            reference_layout_name="hyper_array",
        )


def test_prepare_array_layouts_for_submission_direct(layout_model_repository):
    args = {
        "array_layouts": None,
        "array_layout_name": "dual-camera",
        "array_element_list": ["MSTS-01", "SSTS-01"],
        "reference_array_layout": "test_layout",
        "site": "South",
        "model_version": ["8.0.0"],
        "parameter_version": "1.0.0",
        "updated_parameter_version": "1.0.1",
    }

    result, model_version = array_layout_utils.prepare_array_layouts_for_submission(
        layout_model_repository, args
    )

    assert model_version == "8.0.0"
    assert result["value"][-1] == {"name": "dual-camera", "elements": ["MSTS-01", "SSTS-01"]}
    assert any(layout["name"] == "test_layout" for layout in result["value"])


def test_prepare_array_layouts_for_submission_rejects_existing_name(layout_model_repository):
    args = {
        "array_layouts": None,
        "array_layout_name": "1mst",
        "array_element_list": ["MSTS-01"],
        "reference_array_layout": "test_layout",
        "site": "South",
        "model_version": ["8.0.0"],
        "parameter_version": "1.0.0",
        "updated_parameter_version": "1.0.1",
    }

    with pytest.raises(ValueError, match="already exists"):
        array_layout_utils.prepare_array_layouts_for_submission(layout_model_repository, args)


def test_prepare_array_layouts_for_submission_rejects_other_parameter_version(
    layout_model_repository,
):
    args = {
        "array_layouts": None,
        "array_layout_name": "dual-camera",
        "array_element_list": ["MSTS-01"],
        "reference_array_layout": "hyper_array",
        "site": "South",
        "model_version": ["8.0.0"],
        "parameter_version": "9.9.9",
        "updated_parameter_version": "9.9.10",
    }

    with pytest.raises(ValueError, match=r"parameter version 1.0.0, not 9.9.9"):
        array_layout_utils.prepare_array_layouts_for_submission(layout_model_repository, args)


def test_prepare_array_layouts_for_submission_file_input(mocker):
    model_source = mocker.Mock()
    layouts = {"value": [{"name": "existing", "elements": ["MSTS-01"]}]}
    mocker.patch.object(
        array_layout_utils.ascii_handler, "collect_data_from_file", return_value=layouts
    )
    args = {
        "array_layouts": "array_layouts.json",
        "array_layout_name": None,
        "array_element_list": None,
        "model_version": "7.0.0",
    }

    result, model_version = array_layout_utils.prepare_array_layouts_for_submission(
        model_source, args
    )

    assert result is layouts
    assert model_version == "7.0.0"
    model_source.bundle.assert_not_called()


def write_layout_record(directory, site, layouts):
    """Write an array.layout record file and return its path."""
    path = Path(directory) / f"layout-{site}.json"
    record = {
        "parameter": "array.layout",
        "instrument": f"OBS-{site}",
        "parameter_version": "1.0.0",
        "value": {"value": layouts},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_prepare_array_layouts_for_submission_adds_layout_to_file(mocker, tmp_test_directory):
    file_path = write_layout_record(
        tmp_test_directory,
        "South",
        [{"name": "hyper_array", "elements": ["MSTS-01", "SSTS-01", "SSTS-02"]}],
    )
    model_source = mocker.Mock()
    args = {
        "array_layouts": str(file_path),
        "array_layout_name": "dual-camera",
        "array_element_list": ["MSTS-01", "SSTS-01"],
        "reference_array_layout": "hyper_array",
        "site": "South",
        "model_version": "7.0.0",
        "updated_parameter_version": "3.0.0",
    }

    result, model_version = array_layout_utils.prepare_array_layouts_for_submission(
        model_source, args
    )

    assert model_version == "7.0.0"
    assert [layout["name"] for layout in result["value"]] == ["hyper_array", "dual-camera"]
    model_source.bundle.assert_not_called()


def test_prepare_array_layouts_for_submission_file_and_layout_require_version(mocker):
    args = {
        "array_layouts": "array_layouts.json",
        "array_layout_name": "new-layout",
        "array_element_list": ["MSTS-01"],
        "site": "South",
        "model_version": "7.0.0",
    }

    with pytest.raises(ValueError, match=r"requires: updated_parameter_version$"):
        array_layout_utils.prepare_array_layouts_for_submission(mocker.Mock(), args)


def test_read_base_array_layouts_from_file(mocker, tmp_test_directory):
    layouts = [{"name": "alpha", "elements": ["LSTN-01"]}]
    file_path = write_layout_record(tmp_test_directory, "North", layouts)
    model_source = mocker.Mock()

    result = array_layout_utils.read_base_array_layouts(
        model_source, "North", "6.3.0", parameter_version="2.0.0", file_path=file_path
    )

    assert result == {"value": layouts}
    model_source.bundle.assert_not_called()


def test_read_base_array_layouts_rejects_file_of_other_site(mocker, tmp_test_directory):
    file_path = write_layout_record(tmp_test_directory, "South", [])

    with pytest.raises(ValueError, match="is for site South, not North"):
        array_layout_utils.read_base_array_layouts(
            mocker.Mock(), "North", "6.3.0", file_path=file_path
        )


def test_read_base_array_layouts_from_model(layout_model_repository):
    result = array_layout_utils.read_base_array_layouts(
        layout_model_repository, "South", "8.0.0", parameter_version="1.0.0"
    )

    assert any(layout["name"] == "test_layout" for layout in result["value"])


def test_prepare_array_layouts_for_submission_rejects_missing_direct_arguments(mocker):
    with pytest.raises(ValueError, match="Direct layout input requires"):
        array_layout_utils.prepare_array_layouts_for_submission(
            mocker.Mock(), {"array_layouts": None}
        )


def test_prepare_array_layouts_for_submission_rejects_multiple_model_versions(mocker):
    args = {
        "array_layouts": "array_layouts.json",
        "array_layout_name": None,
        "array_element_list": None,
        "model_version": ["7.0.0", "7.0.1"],
    }
    mocker.patch.object(
        array_layout_utils.ascii_handler, "collect_data_from_file", return_value={"value": []}
    )

    with pytest.raises(ValueError, match="exactly one model version"):
        array_layout_utils.prepare_array_layouts_for_submission(mocker.Mock(), args)


@pytest.fixture
def minimal_args_dict():
    return {
        "array_layout_name_background": None,
        "array_layout_name": None,
        "plot_all_layouts": False,
        "array_layout_parameter_file": None,
        "array_layout_name_from_parameter_file": None,
        "array_layout_file": None,
        "array_element_list": None,
        "site": "North",
        "model_version": "1.0.0",
        "coordinate_system": "ground",
    }


def test_read_layouts_returns_empty_lists_when_no_inputs(minimal_args_dict):
    layouts, background = array_layout_utils.read_layouts(minimal_args_dict)
    assert layouts == []
    assert background is None


def test_read_layouts_rejects_parameter_file_selector_without_parameter_file(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["array_layout_name"] = ["alpha"]
    args["array_layout_name_from_parameter_file"] = ["beta"]

    with pytest.raises(
        ValueError,
        match="array_layout_name_from_parameter_file requires array_layout_parameter_file",
    ):
        array_layout_utils.read_layouts(args)


def test_read_layouts_with_array_layout_name_background(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["array_layout_name_background"] = "bg_layout"
    args["array_layout_name"] = "main_layout"
    with patch(
        "simtools.layout.array_layout_utils.get_array_layouts_from_model_repository"
    ) as mock_get:
        mock_get.side_effect = [
            {"array_elements": ["tel1", "tel2"]},
            {"name": "main_layout", "site": "North", "array_elements": ["tel3", "tel4"]},
        ]
        layouts, background = array_layout_utils.read_layouts(args)
        assert background == ["tel1", "tel2"]
        assert isinstance(layouts, list)
        assert layouts[0]["name"] == "main_layout"
        # Assert get_array_layouts_from_model_repository was called twice with expected arguments
        expected_calls = [
            (
                (
                    args["array_layout_name_background"],
                    args["site"],
                    args["model_version"],
                    args["coordinate_system"],
                ),
            ),
            (
                (
                    args["array_layout_name"],
                    args["site"],
                    args["model_version"],
                    args["coordinate_system"],
                ),
            ),
        ]
        actual_calls = mock_get.call_args_list
        assert len(actual_calls) == 2
        for actual, expected in zip(actual_calls, expected_calls):
            assert actual[0] == expected[0]


def test_read_layouts_with_plot_all_layouts(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["plot_all_layouts"] = True
    with patch(
        "simtools.layout.array_layout_utils.get_array_layouts_from_model_repository"
    ) as mock_get:
        mock_get.return_value = [{"name": "layout1", "array_elements": ["tel1"]}]
        layouts, background = array_layout_utils.read_layouts(args)
        assert isinstance(layouts, list)
        assert layouts[0]["name"] == "layout1"
        assert background is None


def test_read_layouts_with_array_layout_parameter_file(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["array_layout_parameter_file"] = "param_file.json"
    with patch(
        "simtools.layout.array_layout_utils.get_array_layouts_from_parameter_file"
    ) as mock_get:
        mock_get.return_value = [{"name": "layout_param", "array_elements": ["telA"]}]
        layouts, background = array_layout_utils.read_layouts(args)
        assert isinstance(layouts, list)
        assert layouts[0]["name"] == "layout_param"
        assert background is None


def test_read_layouts_selects_array_layout_from_parameter_file(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["array_layout_parameter_file"] = "param_file.json"
    args["array_layout_name_from_parameter_file"] = ["layout_param"]
    with patch(
        "simtools.layout.array_layout_utils.get_array_layouts_from_parameter_file"
    ) as mock_get:
        mock_get.return_value = [{"name": "layout_param", "array_elements": ["telA"]}]
        layouts, background = array_layout_utils.read_layouts(args)

    assert layouts == [{"name": "layout_param", "array_elements": ["telA"]}]
    assert background is None
    mock_get.assert_called_once_with(
        "param_file.json",
        "1.0.0",
        "ground",
        ["layout_param"],
        context=None,
    )


def test_read_layouts_with_array_layout_file(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["array_layout_file"] = "layout_file.txt"
    with patch("simtools.layout.array_layout_utils.get_array_layouts_from_file") as mock_get:
        mock_get.return_value = [{"name": "layout_file", "array_elements": ["telB"]}]
        layouts, background = array_layout_utils.read_layouts(args)
        assert isinstance(layouts, list)
        assert layouts[0]["name"] == "layout_file"
        assert background is None


def test_read_layouts_with_array_element_list(minimal_args_dict):
    args = minimal_args_dict.copy()
    args["array_element_list"] = ["telC", "telD"]
    with patch(
        "simtools.layout.array_layout_utils.get_array_layouts_using_telescope_lists_from_model_repository"
    ) as mock_get:
        mock_get.return_value = [{"name": "list", "array_elements": ["telC", "telD"]}]
        layouts, background = array_layout_utils.read_layouts(args)
        assert isinstance(layouts, list)
        assert layouts[0]["name"] == "list"
        assert background is None


def test_create_regular_array_simple():
    table = array_layout_utils.create_regular_array(
        "1MST", "North", n_telescopes=1, telescope_type="MST", telescope_distance=100 * u.m
    )
    assert len(table) == 1
    assert table.meta["array_name"] == "1MST"
    assert table.meta["site"] == "North"
    assert table["position_x"][0].value == 0
    assert table["position_y"][0].value == 0
    assert table["position_z"][0].value == 0


def test_create_regular_array_four_telescopes_square(mocker):
    mocker.patch(
        "simtools.layout.array_layout_utils.names.generate_array_element_name_from_type_site_id",
        side_effect=lambda tel_type, site, idx: f"{tel_type}_{site}_{idx}",
    )
    table = array_layout_utils.create_regular_array(
        "4MST", "South", n_telescopes=4, telescope_type="MST", telescope_distance=120 * u.m
    )
    assert len(table) == 4
    assert table.meta["array_name"] == "4MST"
    assert table.meta["site"] == "South"
    assert set(table["telescope_name"]) == {f"MST_South_0{i}" for i in range(1, 5)}
    for x, y, z in zip(table["position_x"], table["position_y"], table["position_z"]):
        assert abs(abs(x.value) - 120) < 1e-6 or abs(x.value) < 1e-6
        assert abs(abs(y.value) - 120) < 1e-6 or abs(y.value) < 1e-6
        assert z.value == 0


def test_create_regular_array_star_shape(mocker):
    mocker.patch(
        "simtools.layout.array_layout_utils.names.generate_array_element_name_from_type_site_id",
        side_effect=lambda tel_type, site, idx: f"{tel_type}_{site}_{idx}",
    )
    table = array_layout_utils.create_regular_array(
        "4LST",
        "North",
        n_telescopes=4,
        telescope_type="LST",
        telescope_distance=150 * u.m,
        shape="star",
    )
    assert len(table) == 4
    assert table.meta["array_name"] == "4LST"
    assert set(table["telescope_name"]) == {f"LST_North_0{i}" for i in range(1, 5)}
    assert table["position_x"].to_value(u.m).tolist() == [150, 0, -150, 0]
    assert table["position_y"].to_value(u.m).tolist() == [0, 150, 0, -150]
    assert all(z.value == 0 for z in table["position_z"])


def test_create_regular_array_errors():
    distance = 100 * u.m

    with pytest.raises(ValueError, match="Unsupported number of telescopes"):
        array_layout_utils.create_regular_array(
            "5MST", "South", n_telescopes=5, telescope_type="MST", telescope_distance=distance
        )

    with pytest.raises(ValueError, match="Unsupported array shape: circle"):
        array_layout_utils.create_regular_array(
            "1MST",
            "North",
            n_telescopes=1,
            telescope_type="MST",
            telescope_distance=distance,
            shape="circle",
        )


def test_write_array_elements_from_file_to_repository_utm(tmp_test_directory):
    array_layout_utils.write_array_elements_from_file_to_repository(
        coordinate_system="utm",
        input_file=_write_position_file(tmp_test_directory),
        repository_path=tmp_test_directory,
        parameter_version="5.7.0",
    )
    record = _read_position_record(tmp_test_directory)

    assert record["parameter"] == "telescope.position"
    assert record["instrument"] == "MSTS-01"
    assert record["parameter_version"] == "5.7.0"
    assert record["value"]["authoritative"] == "utm"
    assert record["value"]["utm"]["x"]["value"] == pytest.approx(217401.1)
    assert record["value"]["ground"]["x"]["value"] == pytest.approx(26.86)


def test_write_array_elements_from_file_to_repository_requires_both_systems(tmp_test_directory):
    table = QTable({"telescope_name": ["MSTS-01"], "position_x": [26.86] * u.m})
    input_file = tmp_test_directory / "ground_only.ecsv"
    table.write(input_file, format="ascii.ecsv", overwrite=True)

    with pytest.raises(ValueError, match="missing: position_y"):
        array_layout_utils.write_array_elements_from_file_to_repository(
            coordinate_system="ground",
            input_file=input_file,
            repository_path=tmp_test_directory,
            parameter_version="5.7.0",
        )


def test_write_array_elements_from_file_to_repository_ground(tmp_test_directory):
    array_layout_utils.write_array_elements_from_file_to_repository(
        coordinate_system="ground",
        input_file=_write_position_file(tmp_test_directory),
        repository_path=tmp_test_directory,
        parameter_version="5.7.0",
    )
    record = _read_position_record(tmp_test_directory)

    assert record["value"]["authoritative"] == "ground"
    assert record["value"]["ground"]["site"] == "South"
    assert record["value"]["ground"]["y"] == {"value": pytest.approx(-12.5), "unit": "m"}
    assert record["value"]["utm"]["reference_point"] == "ground_level"


def test_write_array_elements_from_file_to_repository_error(tmp_test_directory):
    with pytest.raises(
        ValueError, match=r"Unsupported coordinate system: invalid. Allowed are 'utm' and 'ground'."
    ):
        array_layout_utils.write_array_elements_from_file_to_repository(
            coordinate_system="invalid",
            input_file=_write_position_file(tmp_test_directory),
            repository_path=tmp_test_directory,
            parameter_version="5.7.0",
        )


@pytest.fixture
def mock_telescope_names(mocker):
    """Fixture for mocking telescope name generation."""
    return mocker.patch(
        "simtools.layout.array_layout_utils.names.generate_array_element_name_from_type_site_id",
        side_effect=lambda tel_type, site, idx: f"{tel_type}_{site}_{idx}",
    )


def test_write_array_elements_info_yaml_basic(tmp_path):
    array_table = QTable(
        {
            "telescope_name": ["MST_North_01", "MST_North_02"],
            "position_x": [100, -100] * u.m,
            "position_y": [100, -100] * u.m,
            "position_z": [0, 0] * u.m,
        },
        meta={"array_name": "2MST", "site": "North"},
    )
    output_file = tmp_path / "test_layout.yaml"

    array_layout_utils.write_array_elements_info_yaml(
        array_table, "North", "6.0.0", output_file, "2.0.0"
    )

    assert output_file.exists()
    data = ascii_handler.collect_data_from_file(output_file)

    assert data["model_version"] == "6.0.0"
    assert data["model_update"] == "patch_update"
    assert "6.0.0" in data["model_version_history"]
    assert "2MST" in data["description"]

    array_layouts = data["changes"]["OBS-North"]["array_layouts"]
    assert array_layouts["version"] == "2.0.0"
    assert array_layouts["value"][0]["name"] == "2MST"
    assert set(array_layouts["value"][0]["elements"]) == {"MST_North_01", "MST_North_02"}

    tel_01 = data["changes"]["MST_North_01"]["array_element_position_ground"]
    assert tel_01["version"] == "2.0.0"
    assert tel_01["value"] == [100.0, 100.0, 0.0]
    assert tel_01["unit"] == "m"


def test_resolve_array_layout_name_resolves_stringified_by_version_layout():
    array_layout_name = str(
        {
            "by_version": {
                "<7.0.0": "alpha",
                ">=7.0.0": "CTAO-North-Alpha",
            }
        }
    )

    assert (
        array_layout_utils.resolve_array_layout_name(array_layout_name, "7.0.0")
        == "CTAO-North-Alpha"
    )


def test_resolve_array_layout_name_unwraps_single_item_list():
    assert (
        array_layout_utils.resolve_array_layout_name(["CTAO-North-Alpha"], "7.0.0")
        == "CTAO-North-Alpha"
    )


def test_resolve_array_layout_name_keeps_invalid_stringified_dict():
    invalid_layout = "{not valid"

    assert array_layout_utils.resolve_array_layout_name(invalid_layout, "7.0.0") == invalid_layout
