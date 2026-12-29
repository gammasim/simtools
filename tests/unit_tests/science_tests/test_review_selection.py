from pathlib import Path

import jsonschema
import pytest
import yaml

from simtools.science_tests.review_selection import _load_review_selection

UTF_8 = "utf-8"
RELEASE_SITES = {
    "north": {"site_label": "North"},
    "south": {"site_label": "South"},
}
ENTITIES = {
    "telescopes": ["MSTN-01", "MSTN-design"],
    "calibration_devices": ["ILLN-01"],
}
LAYOUTS = {"North": ["CTAO-North-Alpha", "CTAO-North-Beta"], "South": ["CTAO-South-Beta"]}


def write_selection(tmp_test_directory, **overrides):
    selection = {
        "telescopes": ["MSTN-01"],
        "calibration_devices": [],
        "sites": ["North", "South"],
        "layouts": [
            {"site": "North", "name": "CTAO-North-Alpha"},
            {"site": "South", "name": "CTAO-South-Beta"},
        ],
        "computing_resources": True,
    }
    selection.update(overrides)
    path = Path(tmp_test_directory) / "review.yml"
    path.write_text(yaml.safe_dump(selection), encoding=UTF_8)
    return path


def test_load_review_selection_resolves_in_declared_order(tmp_test_directory):
    path = write_selection(
        tmp_test_directory,
        sites=["South", "North"],
        layouts=[
            {"site": "North", "name": "CTAO-North-Beta"},
            {"site": "North", "name": "CTAO-North-Alpha"},
        ],
    )

    result = _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)

    assert result["telescopes"] == ["MSTN-01"]
    assert result["site_keys"] == ["south", "north"]
    assert result["layouts"] == [
        {"site": "North", "site_key": "north", "name": "CTAO-North-Beta"},
        {"site": "North", "site_key": "north", "name": "CTAO-North-Alpha"},
    ]


def test_empty_selection_is_valid(tmp_test_directory):
    path = write_selection(
        tmp_test_directory, telescopes=[], calibration_devices=[], sites=[], layouts=[]
    )

    result = _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)

    assert result["telescopes"] == []
    assert result["site_keys"] == []
    assert result["layouts"] == []


def test_missing_selection_returns_none(tmp_test_directory):
    path = Path(tmp_test_directory) / "absent.yml"

    assert _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS) is None


def test_case_mismatch_is_not_resolved_by_prefix_or_casefold(tmp_test_directory):
    path = write_selection(tmp_test_directory, telescopes=["mstn-01"])

    with pytest.raises(ValueError, match="Unknown telescopes"):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)


def test_unknown_fields_and_duplicate_selections_are_rejected(tmp_test_directory):
    path = write_selection(tmp_test_directory, extra=True)
    with pytest.raises(
        jsonschema.exceptions.ValidationError, match="Additional properties are not allowed"
    ):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)
    path = write_selection(tmp_test_directory, telescopes=["MSTN-01", "MSTN-01"])
    with pytest.raises(jsonschema.exceptions.ValidationError, match="non-unique elements"):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)


def test_layout_site_conflicts_and_unknown_layouts_are_rejected(tmp_test_directory):
    path = write_selection(
        tmp_test_directory, layouts=[{"site": "South", "name": "CTAO-North-Alpha"}]
    )
    with pytest.raises(ValueError, match="Unknown layout"):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)
    path = write_selection(
        tmp_test_directory, sites=["North"], layouts=[{"site": "South", "name": "CTAO-South-Beta"}]
    )
    with pytest.raises(ValueError, match="unselected site"):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)


def test_unsafe_path_component_is_rejected(tmp_test_directory):
    path = write_selection(tmp_test_directory, telescopes=["../MSTN-01"])

    with pytest.raises(ValueError, match="Unsafe path component"):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)


def test_shared_device_selection_requires_exact_available_name(tmp_test_directory):
    path = write_selection(tmp_test_directory, calibration_devices=["ILLN-01"])
    result = _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)
    assert result["calibration_devices"] == ["ILLN-01"]
    path = write_selection(tmp_test_directory, calibration_devices=["MSFN-01"])
    with pytest.raises(ValueError, match="Unknown calibration_devices"):
        _load_review_selection(path, RELEASE_SITES, ENTITIES, LAYOUTS)


def test_element_name_equal_to_selected_site_label_is_rejected(tmp_test_directory):
    path = write_selection(tmp_test_directory, telescopes=["North"])
    entities = {**ENTITIES, "telescopes": ["North", "MSTN-01"]}

    with pytest.raises(ValueError, match="clashes with a review site or computing folder"):
        _load_review_selection(path, RELEASE_SITES, entities, LAYOUTS)


def test_element_name_computing_is_rejected(tmp_test_directory):
    path = write_selection(tmp_test_directory, telescopes=["computing"])
    entities = {**ENTITIES, "telescopes": ["computing", "MSTN-01"]}

    with pytest.raises(ValueError, match="clashes with a review site or computing folder"):
        _load_review_selection(path, RELEASE_SITES, entities, LAYOUTS)


def test_name_in_telescopes_and_calibration_devices_is_rejected(tmp_test_directory):
    path = write_selection(
        tmp_test_directory, telescopes=["MSTN-01"], calibration_devices=["MSTN-01"]
    )
    entities = {**ENTITIES, "calibration_devices": ["MSTN-01"]}

    with pytest.raises(ValueError, match="listed in both telescopes and calibration_devices"):
        _load_review_selection(path, RELEASE_SITES, entities, LAYOUTS)
