from pathlib import Path

import pytest
import yaml

from simtools.science_tests import campaign as science_campaign
from simtools.science_tests import comparison_policy as policy
from simtools.science_tests import definitions as defs

RELEASE_DIR = "release_dir"
UTF_8 = "utf-8"
OTHER_CHAIN = {"production.gamma.grid": {"simulation_software": ["corsika", "other"]}}
CROSS_CHAIN = {"mode": "cross_chain", "reference": "simtel", "acceptance": "required"}
REGRESSION = {"mode": "regression", "acceptance": "required"}
PROVENANCE = {
    "simtools_version": "2.0.0",
    "interaction_model": "epos/urqmd",
    "simulation_models_git_revision": "v1.0.0",
}
FLAVOURS = {
    "sim_telarray": {},
    "obdeect": {
        "configuration_overrides": OTHER_CHAIN,
        "references": {
            "simtel": {"flavour": "sim_telarray", "declared_axis": "simulation_software"}
        },
        "comparisons": {"compare": CROSS_CHAIN},
        "context": {defs.BASELINE_PATH: None},
    },
}


@pytest.fixture
def flavoured(campaign):
    path = campaign[RELEASE_DIR] / defs.RELEASE_FILE
    release = yaml.safe_load(path.read_text(encoding=UTF_8))
    release |= PROVENANCE | {"flavours": FLAVOURS, "comparisons": {"compare": REGRESSION}}
    path.write_text(yaml.safe_dump(release, sort_keys=False), encoding=UTF_8)
    return campaign


def load(campaign, flavour):
    return defs.load_release(
        campaign[RELEASE_DIR], context_file=campaign["context_file"], flavour=flavour
    )


def test_load_release_merges_flavour(flavoured):
    assert defs.release_flavours(flavoured[RELEASE_DIR]) == ["sim_telarray", "obdeect"]
    bundle = load(flavoured, "obdeect")
    assert bundle.flavour == "obdeect"
    assert bundle.release["configuration_overrides"] == OTHER_CHAIN
    assert bundle.release["comparisons"] == {"compare": CROSS_CHAIN}
    assert bundle.context[defs.BASELINE_PATH] is None
    assert load(flavoured, "sim_telarray").release["comparisons"] == {"compare": REGRESSION}
    policy.validate_comparisons(bundle)


@pytest.mark.parametrize("flavour", [None, "unknown"])
def test_load_release_requires_known_flavour(flavoured, flavour):
    with pytest.raises(ValueError, match="obdeect"):
        load(flavoured, flavour)


def test_flavour_paths_and_sibling_reference(flavoured):
    bundle = load(flavoured, "obdeect")
    root = Path(bundle.context[defs.CANDIDATE_PATH])
    reports = bundle.release_dir / "reports"
    values = defs.site_replacements(policy.test_bundle(bundle, "compare"), "north", root / "work")
    assert values[defs.CANDIDATE_SITE_PATH] == str(root / "obdeect" / "north")
    assert values[defs.BASELINE_SITE_PATH] == str(root / "sim_telarray" / "north")
    assert values[defs.CANDIDATE_REPORTS_PATH] == str(reports / "obdeect" / "north")
    assert values[defs.BASELINE_REPORTS_PATH] == str(reports / "sim_telarray" / "north")
    assert values[defs.BASELINE_LABEL] == "v2-sim_telarray"


def test_regression_baseline_uses_flavour_directory_if_present(flavoured):
    bundle = load(flavoured, "sim_telarray")
    baseline = Path(bundle.context[defs.BASELINE_PATH])
    values = defs.site_replacements(bundle, "north", baseline)
    assert values[defs.BASELINE_SITE_PATH] == str(baseline / "north")
    (baseline / "sim_telarray").mkdir(parents=True)
    values = defs.site_replacements(bundle, "north", baseline)
    assert values[defs.BASELINE_SITE_PATH] == str(baseline / "sim_telarray" / "north")


def test_missing_baseline_gives_no_reference(flavoured, successful_workflow):
    path = flavoured[RELEASE_DIR] / defs.RELEASE_FILE
    release = yaml.safe_load(path.read_text(encoding=UTF_8))
    release["flavours"]["obdeect"]["comparisons"] = {"compare": REGRESSION}
    path.write_text(yaml.safe_dump(release, sort_keys=False), encoding=UTF_8)

    summary = science_campaign.run_release(**flavoured, flavour="obdeect")

    results = {item["test"]: item for item in summary["results"] if item["site"] == "north"}
    assert results["compare"]["status"] == "no_reference"
    assert "No baseline" in results["compare"]["reason"]
    reports = flavoured[RELEASE_DIR] / "reports" / "obdeect"
    assert (reports / "release-summary.md").is_file()
    assert summary["flavour"] == "obdeect"


def test_flavour_excludes_tests(flavoured):
    path = flavoured[RELEASE_DIR] / defs.RELEASE_FILE
    release = yaml.safe_load(path.read_text(encoding=UTF_8))
    full = load(flavoured, "obdeect")
    site, suite = next(iter(full.suites.items()))
    excluded = suite["required_tests"][-1]
    release["flavours"]["obdeect"]["exclude_tests"] = [excluded]
    path.write_text(yaml.safe_dump(release, sort_keys=False), encoding=UTF_8)
    assert excluded not in load(flavoured, "obdeect").suites[site]["required_tests"]
    assert excluded in load(flavoured, "sim_telarray").suites[site]["required_tests"]
