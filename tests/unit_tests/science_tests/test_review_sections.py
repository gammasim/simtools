"""Keep reference availability and presentation scopes independent."""

from pathlib import Path

from simtools.science_tests import review_sections as sections


def test_sections_restrict_flashers_and_keep_other_references(bundle):
    bundle.suites["north"].update(
        camera_telescopes=["MSTN-01", "LSTN-01"],
        test_telescopes={"flasher_response.scan": ["LSTN-01"]},
        required_tests=["compare.bias_curves", "compare.flasher_response"],
    )
    snapshots = {"v2": (bundle, None, "Missing"), "v1": (None, None, "No baseline.")}
    scope = ("telescope", "MSTN-01", "north")
    bias, flash = list(sections.sections(bundle, snapshots, [scope], False))
    assert bias[1].reference.name == "v1"
    assert "No baseline." in bias[1].runner_reason
    assert flash[1].runner_status == "N/A"


def test_shared_device_retains_contributing_instruments(bundle):
    members = ["MSTN-01", "LSTN-01"]
    bundle.suites["north"]["camera_telescopes"] = members
    selection = {
        "site_keys": ["north"],
        "sites": ["North"],
        "calibration_devices": ["ILLN-01"],
        "associations": {"ILLN-01": members},
        "telescopes": [],
        "layouts": [],
        "computing_resources": False,
    }
    page, _, scopes, calibration = next(sections.pages(bundle, selection))
    assert page == Path("ILLN-01")
    assert calibration is True
    assert [s[1] for s in scopes] == members


def test_pages_use_element_site_and_layout_paths_in_selection_order(bundle):
    selection = {
        "site_keys": ["north"],
        "sites": ["North"],
        "telescopes": ["MSTN-01"],
        "calibration_devices": ["ILLN-01"],
        "associations": {},
        "layouts": [{"site": "North", "site_key": "north", "name": "CTAO-North-Alpha"}],
        "computing_resources": True,
    }
    bundle.suites["north"]["camera_telescopes"] = ["MSTN-01"]
    result = list(sections.pages(bundle, selection))
    assert [(page, calibration) for page, _, _, calibration in result] == [
        (Path("MSTN-01"), False),
        (Path("ILLN-01"), True),
        (Path("North"), False),
        (Path("North", "CTAO-North-Alpha"), False),
        (Path("computing"), False),
    ]


def test_runner_limits_keep_array_and_telescope_scopes_separate(bundle):
    bundle.catalogue["compare"] = {"acceptance_rule": "rules"}
    bundle.rules["rules"] = {
        "metrics": [
            {
                "select": {"scope": "whole_array", "plot": "core", "metric": "ks"},
                "key": "value",
                "maximum": 0.01,
            },
            {"select": {"scope": "telescope_type"}, "key": "value", "maximum": 0.3},
            {"key": "summary.max_mean_charge_relative_difference", "maximum": 0.02},
        ]
    }
    assert sections._limits(bundle, "compare") == (
        "core (ks, value) <= 0.01",
        "max mean charge relative difference <= 0.02",
    )
