from pathlib import Path

import pytest

from simtools.model_repository.repository import ModelRepositoryError


@pytest.fixture
def reader(make_reader):
    return make_reader(output="delta/8.0.0")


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
        "telescope.camera.rotation": _record({"value": 0.0, "unit": "deg"}),
        "telescope.position": _record({"ground": {"x": 1}}),
    }
    current = {
        "telescope.camera.rotation": _record({"value": 90.0, "unit": "deg"}),
        "telescope.position": _record({"ground": {"x": 1}}),
        "telescope.camera.number_of_pixels": _record({"value": 3}, owner="LSTN-design"),
    }

    changes = reader._build_delta_changes(base, current)

    assert [change.base_param_version for change in changes] == ["-", "1.0.0"]
    assert any("telescope.camera.rotation" in change.parameter for change in changes)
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


def test_values_equal_compares_dicts_and_other_values(reader):
    assert reader._values_equal({"a": [1.0, 2.0]}, {"a": [1.0, 2.0]})
    assert not reader._values_equal({"a": 1}, {"b": 1})
    assert not reader._values_equal({"a": 1}, {"a": 2})
    assert reader._values_equal("x", "x")
    assert not reader._values_equal("x", "y")


@pytest.fixture
def delta_repository(report_repository, place_telescope):
    for version, rotation, parameter_version in (("7.0.0", 0.0, "1.0.0"), ("8.0.0", 90.0, "2.0.0")):
        for element in ("LSTN-design", "LSTN-01"):
            report_repository.set_record(
                version,
                element,
                "telescope.camera.rotation",
                {"value": rotation, "unit": "deg"},
                parameter_version,
                owner="LSTN-design",
                design="LSTN-design",
            )
    return report_repository


def _text(reader, element):
    return (Path(reader.output_path) / f"{element}.md").read_text(encoding="utf-8")


def test_delta_report_of_changed_array_element(delta_repository, reader):
    assert reader._produce_array_element_delta_report("7.0.0")

    text = _text(reader, "LSTN-01")
    assert "# LSTN-01" in text
    assert "relative to **7.0.0**" in text
    assert "Full base report: [7.0.0](../7.0.0/LSTN-01.md)" in text
    assert "based on the design model [LSTN-design](LSTN-design.md)" in text
    assert "| 1.0.0 | 2.0.0 | 0.0 deg | 90.0 deg |" in text


def test_delta_report_without_changes(delta_repository, reader):
    delta_repository.set_record(
        "8.0.0",
        "LSTN-01",
        "telescope.camera.rotation",
        {"value": 0.0, "unit": "deg"},
        "1.0.0",
        owner="LSTN-design",
    )

    assert reader._produce_array_element_delta_report("7.0.0")

    assert "No parameter changes detected." in _text(reader, "LSTN-01")


def test_delta_report_of_design_has_no_design_note(delta_repository, reader):
    reader.array_element = "LSTN-design"

    assert reader._produce_array_element_delta_report("7.0.0")

    assert "based on the design model" not in _text(reader, "LSTN-design")


def test_delta_report_of_design_without_site_letter_uses_given_site(report_repository, reader):
    for version, rotation in (("7.0.0", 0.0), ("8.0.0", 90.0)):
        report_repository.set_record(
            version,
            "MSTx-FlashCam",
            "telescope.camera.rotation",
            {"value": rotation, "unit": "deg"},
        )

    def site_of(_model_version, element):
        raise ModelRepositoryError(f"cannot determine the site of telescope {element}")

    report_repository.site_of = site_of
    reader.array_element = "MSTx-FlashCam"

    assert reader._produce_array_element_delta_report("7.0.0")

    assert "| 0.0 deg | 90.0 deg |" in _text(reader, "MSTx-FlashCam")


def test_delta_report_is_skipped_without_base_element(delta_repository, reader):
    assert not reader._produce_delta_report("7.0.0", "LSTN-02", "title")
    assert not reader._produce_delta_report("7.0.0", "SSTS-design", "title")


def test_observatory_delta_report_lists_changed_tables(delta_repository, reader):
    rows = {"value": [{"a": 1}, {"a": 2}]}
    delta_repository.set_record("7.0.0", "OBS-North", "array.fake_rows", {"value": [{"a": 1}]})
    delta_repository.set_record("8.0.0", "OBS-North", "array.fake_rows", rows)
    delta_repository.set_record("7.0.0", "OBS-North", "array.same", [{"a": 1}])
    delta_repository.set_record("8.0.0", "OBS-North", "array.same", [{"a": 1}])
    delta_repository.set_record("8.0.0", "OBS-North", "array.scalar", {"value": 1.0, "unit": "m"})

    assert reader._produce_observatory_delta_report("7.0.0")

    text = _text(reader, "OBS-North")
    assert "Observatory Parameters - North Site (delta report)" in text
    assert "| 1 rows | 2 rows |" in text
    assert "## Fake Rows" in text
    assert "## Same" not in text
    assert "## Scalar" not in text
    assert "| - | 1.0.0 | - | 1.0 m |" in text


def test_format_value_for_delta_of_table_reference(reader):
    record = _record({"table": "angles.ecsv"}, owner="LSTN-design")

    text = reader._format_value_for_delta("p", record)

    assert text.startswith("[angles.ecsv](")
    assert "model_parameters/LSTN-design/p/angles.ecsv" in text
