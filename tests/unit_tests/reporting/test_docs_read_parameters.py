from pathlib import Path

import pytest

from simtools.reporting.docs_read_parameters import ReadParameters


def _reader(model_repository, run_context, output_path, **args):
    arguments = {"model_version": "8.0.0", "simulation_software": "sim_telarray"}
    arguments.update(args)
    return ReadParameters(
        arguments, output_path, model_reader=model_repository, context=run_context
    )


@pytest.fixture
def report_path(tmp_test_directory):
    return Path(tmp_test_directory) / "reports" / "8.0.0"


def test_format_parameter_value_scalars_and_lists(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    assert reader._format_parameter_value("p", {"value": 2.5, "unit": "cm"}) == "2.5 cm"
    assert reader._format_parameter_value("p", 3) == "3"
    assert reader._format_parameter_value("p", {"value": [1, 2, 3], "unit": "m"}) == (
        "1 m, 2 m, 3 m"
    )
    assert reader._format_parameter_value("p", {"value": [5.0] * 6, "unit": "m"}) == ("all: 5.0 m")


def test_format_parameter_value_links_lists_of_dicts(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    value = reader._format_parameter_value("array.layout", [{"name": "a", "elements": ["LSTN-01"]}])

    assert value == "[View Array Layouts](#array-layouts)"


def test_parameter_reference_link(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path, telescope="LSTN-01")

    link = reader._parameter_reference_link("telescope.camera.pixels.rotation")

    assert link == (
        '<a href="../../parameters/LSTN-01.html#telescope-camera-pixels-rotation">'
        "telescope.camera.pixels.rotation</a>"
    )


def test_is_markdown_link(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    assert reader.is_markdown_link("[a](b)")
    assert not reader.is_markdown_link("plain text")


def test_report_base_version(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    assert reader._report_base_version({"model_update": "full_update"}) is None
    assert (
        reader._report_base_version(
            {"model_update": "patch_update", "model_version_history": ["7.0.0", "7.0.1"]}
        )
        == "7.0.1"
    )


def test_model_version_rejects_list(model_repository, run_context, report_path):
    reader = _reader(model_repository, run_context, report_path)

    with pytest.raises(ValueError, match="Only one model version"):
        reader.model_version = ["8.0.0", "7.0.0"]
