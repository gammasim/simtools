from pathlib import Path

import pytest

from simtools.reporting.docs_read_parameters import ReadParameters


@pytest.fixture
def reader(model_repository, run_context, tmp_test_directory):
    return ReadParameters(
        {"telescope": "LSTN-01", "site": "North", "model_version": "8.0.0"},
        Path(tmp_test_directory) / "delta" / "8.0.0",
        model_reader=model_repository,
        context=run_context,
    )


def _record(value, version="1.0.0", owner="LSTN-01"):
    return {"value": value, "parameter_version": version, "owner": owner}


def test_values_equal_tolerates_small_numeric_differences(reader):
    assert reader._values_equal({"value": 1.0}, {"value": 1.0 + 1e-15})
    assert not reader._values_equal({"value": 1.0}, {"value": 1.1})
    assert reader._values_equal([1, [2.0, None]], [1, [2.0, None]])
    assert not reader._values_equal([1, 2], [1, 2, 3])
    assert reader._values_equal(None, None)
    assert not reader._values_equal(None, 1)


def test_parameter_changed_by_version_or_value(reader):
    assert reader._parameter_changed(None, _record(1))
    assert reader._parameter_changed(_record(1), _record(1, version="2.0.0"))
    assert reader._parameter_changed(_record(1.0), _record(2.0))
    assert not reader._parameter_changed(_record(1.0), _record(1.0))


def test_build_delta_changes_lists_only_changed_parameters(reader):
    base = {
        "telescope.camera.pixels.rotation": _record({"value": 0.0, "unit": "deg"}),
        "telescope.position": _record({"ground": {"x": 1}}),
    }
    current = {
        "telescope.camera.pixels.rotation": _record({"value": 90.0, "unit": "deg"}),
        "telescope.position": _record({"ground": {"x": 1}}),
        "telescope.camera.pixels.count": _record({"value": 3}, owner="LSTN-design"),
    }

    changes = reader._build_delta_changes(base, current)

    assert [change.base_param_version for change in changes] == ["-", "1.0.0"]
    assert any("telescope.camera.pixels.rotation" in change.parameter for change in changes)
    assert len(changes) == 2


def test_build_delta_changes_respects_parameter_filter(reader):
    base = {"a.b": _record(1.0), "c.d": _record(1.0)}
    current = {"a.b": _record(2.0), "c.d": _record(2.0)}

    changes = reader._build_delta_changes(base, current, parameters=["a.b"])

    assert len(changes) == 1
    assert changes[0].base_value == "1.0"
    assert changes[0].new_value == "2.0"


def test_format_value_for_delta_counts_table_rows(reader):
    rows = [{"name": "a", "elements": []}, {"name": "b", "elements": []}]

    assert reader._format_value_for_delta("array.layout", _record({"value": rows})) == "2 rows"
    assert reader._format_value_for_delta("p", None) == "-"


def test_produce_delta_report_returns_false_without_base_version(reader, model_repository):
    base_version = "7.0.0"
    assert base_version not in model_repository.model_versions()

    assert reader._produce_delta_report(base_version, "LSTN-01", "title") is False
