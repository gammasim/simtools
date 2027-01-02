import json
from pathlib import Path

import pytest
import yaml

from simtools.science_tests import campaign as science_campaign
from simtools.science_tests import comparison_policy as policy
from simtools.science_tests import definitions as defs

COMPARE = "compare"
DERIVE = "derive"
NORTH = "north"
RELEASE_DIR = "release_dir"
STATUS = "status"
UTF_8 = "utf-8"
REFERENCES = {"simtel": {"release": "v2-simtel", "declared_axis": "simulation_software"}}
CROSS_CHAIN = {"mode": "cross_chain", "reference": "simtel", "acceptance": "required"}
REFERENCE_ONLY = {"mode": "reference_only", "acceptance": "required"}
ABSOLUTE = {"mode": "absolute", "acceptance": "required"}
PROVENANCE = {
    "simtools_version": "2.0.0",
    "interaction_model": "epos/urqmd",
    "simulation_models_git_revision": "v1.0.0",
    "model_version": "7",
}
OTHER_CHAIN = {"production.gamma.grid": {"simulation_software": ["corsika", "other"]}}


def runner_dir(campaign):
    """Return the runner output directory of the campaign candidate release."""
    return defs.runner_path(
        defs.load_release(campaign[RELEASE_DIR], context_file=campaign["context_file"])
    )


def update_yaml(path, **values):
    data = yaml.safe_load(path.read_text(encoding=UTF_8)) if path.is_file() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data | values), encoding=UTF_8)


def declare(campaign, comparisons, **values):
    """Declare comparisons and write the release definition of the sim_telarray reference."""
    release = campaign[RELEASE_DIR]
    update_yaml(
        release / defs.RELEASE_FILE,
        comparisons=comparisons,
        **{"references": REFERENCES, "configuration_overrides": OTHER_CHAIN} | PROVENANCE | values,
    )
    update_yaml(
        release.parents[1] / "v2-simtel" / release.name / defs.RELEASE_FILE,
        release_label="v2-simtel",
        required_sites=[NORTH],
        **PROVENANCE,
    )


def set_rule(campaign, **rule):
    path = campaign["template_dir"] / "acceptance" / "thresholds.yml"
    rules = yaml.safe_load(path.read_text(encoding=UTF_8))["rules"]
    rules["comparison"].update(rule)
    update_yaml(path, rules=rules)


def statuses(summary):
    return {record["id"]: record[STATUS] for record in summary["results"]}


@pytest.mark.parametrize(
    ("comparisons", "values", "message"),
    [
        ({"unknown": REFERENCE_ONLY, COMPARE: CROSS_CHAIN}, {}, "not in the test catalogue"),
        ({}, {}, "compare: required comparison without a declared mode"),
        ({COMPARE: CROSS_CHAIN | {"reference": "other"}}, {}, "unknown reference 'other'"),
        ({COMPARE: {"mode": "cross_chain", "acceptance": "required"}}, {}, "requires a reference"),
        ({COMPARE: CROSS_CHAIN | {"mode": "reference_only"}}, {}, "does not use a reference"),
        ({COMPARE: ABSOLUTE}, {}, "without baseline products"),
        ({COMPARE: CROSS_CHAIN, DERIVE: ABSOLUTE}, {}, "acceptance rule with metrics"),
        ({COMPARE: CROSS_CHAIN, DERIVE: CROSS_CHAIN}, {}, "reads baseline products"),
        (
            {COMPARE: {"mode": "regression", "acceptance": "required"}},
            {"baseline": ""},
            "or a release baseline",
        ),
    ],
)
def test_validate_comparisons_rejects_inconsistent_policies(campaign, comparisons, values, message):
    declare(campaign, comparisons, **values)
    with pytest.raises(ValueError, match=message):
        policy.validate_comparisons(defs.load_release(campaign[RELEASE_DIR]))


def test_validate_comparisons_accepts_consistent_or_absent_policies(campaign, bundle):
    policy.validate_comparisons(bundle)
    declare(campaign, {COMPARE: CROSS_CHAIN, DERIVE: REFERENCE_ONLY})
    policy.validate_comparisons(defs.load_release(campaign[RELEASE_DIR]))


def test_test_bundle_selects_reference_paths_and_reports(bundle):
    bundle.release |= {"references": REFERENCES, "comparisons": {COMPARE: CROSS_CHAIN}}
    bundle.workflow_release_dir = bundle.release_dir
    baseline = Path(bundle.context[defs.BASELINE_PATH])

    selected = policy.test_bundle(bundle, COMPARE)
    replacements = defs.site_replacements(selected, NORTH, "/work")

    reference = baseline.parent / "v2-simtel" / NORTH
    reports = baseline.parent / "v2-simtel" / "runner"
    assert replacements[defs.BASELINE_SITE_PATH] == str(reference)
    assert replacements[defs.BASELINE_REPORTS_PATH] == str(reports / NORTH)
    assert replacements[defs.BASELINE_LABEL] == "v2-simtel"
    assert selected.release["declared_axis"] == "simulation_software"
    assert selected.workflow_release_dir == bundle.release_dir
    assert bundle.context[defs.BASELINE_PATH] == str(baseline)
    assert policy.test_bundle(bundle, DERIVE) is bundle


def test_test_bundle_without_reference_has_no_baseline(bundle):
    bundle.release["comparisons"] = {DERIVE: REFERENCE_ONLY}
    selected = policy.test_bundle(bundle, DERIVE)
    assert defs.BASELINE_LABEL not in defs.site_replacements(selected, NORTH, "/work")


@pytest.mark.parametrize(
    ("status", "declared", "expected"),
    [
        ("fail", {}, "fail"),
        ("underpowered", CROSS_CHAIN, "underpowered"),
        ("warn", CROSS_CHAIN, "warn"),
        ("pass", CROSS_CHAIN | {"acceptance": "advisory"}, "pass"),
        ("fail", CROSS_CHAIN | {"acceptance": "advisory"}, "advisory"),
        ("warn", CROSS_CHAIN | {"acceptance": "advisory"}, "advisory"),
        ("underpowered", CROSS_CHAIN | {"acceptance": "advisory"}, "advisory"),
        ("incomplete", CROSS_CHAIN | {"acceptance": "advisory"}, "incomplete"),
        ("pending", REFERENCE_ONLY | {"acceptance": "advisory"}, "pending"),
        ("pass", REFERENCE_ONLY, "reference_created"),
        ("warn", REFERENCE_ONLY, "warn"),
        ("warn", REFERENCE_ONLY | {"acceptance": "advisory"}, "reference_created"),
        ("fail", REFERENCE_ONLY, "fail"),
    ],
)
def test_apply_policy_never_accepts_missing_products(status, declared, expected):
    assert policy.apply_policy({STATUS: status}, declared)[STATUS] == expected


def test_cross_chain_campaign_reads_reference_products(campaign, successful_workflow):
    set_rule(campaign, mode="thresholds")
    declare(campaign, {COMPARE: CROSS_CHAIN, DERIVE: REFERENCE_ONLY})

    summary = science_campaign.run_release(
        campaign[RELEASE_DIR], sites=[NORTH], tests=[DERIVE, COMPARE]
    )

    results = {record["test"]: record for record in summary["results"] if record["site"] == NORTH}
    assert results[COMPARE][STATUS] == "pass"
    assert results[COMPARE]["baseline"] == "v2-simtel"
    assert results[DERIVE][STATUS] == "reference_created"
    assert results[DERIVE]["baseline"] is None
    workflow = yaml.safe_load(Path(successful_workflow[1][1]).read_text(encoding=UTF_8))
    baseline_path = workflow["applications"][0]["configuration"]["baseline_path"]
    assert Path(baseline_path).parts[-2:] == ("v2-simtel", NORTH)
    markdown = runner_dir(campaign) / "release-summary.md"
    assert "| cross_chain (v2-simtel) | completed | pass |" in markdown.read_text(encoding=UTF_8)


def test_reference_must_differ_only_in_declared_axis(campaign):
    declare(campaign, {COMPARE: CROSS_CHAIN}, interaction_model="qgs3/urqmd")
    with pytest.raises(ValueError, match="undeclared axis 'interaction_model' differs"):
        science_campaign.run_release(campaign[RELEASE_DIR], dry_run=True)


def test_comparison_without_reference_is_reported_but_not_run(campaign, successful_workflow):
    declare(campaign, {COMPARE: REFERENCE_ONLY})
    context = campaign[RELEASE_DIR] / defs.CONTEXT_FILE
    update_yaml(context, **{defs.BASELINE_PATH: None})

    summary = science_campaign.run_release(campaign[RELEASE_DIR])

    assert successful_workflow == []
    assert statuses(summary) == {"compare.north": "no_reference", "compare.south": "no_reference"}
    assert summary["qualified"] is True


def test_comparison_without_reference_does_not_satisfy_dependents(campaign, successful_workflow):
    path = campaign["template_dir"] / "catalogue.yml"
    tests = yaml.safe_load(path.read_text(encoding=UTF_8))["tests"]
    tests["summary"] = tests[DERIVE] | {"depends_on": [COMPARE]}
    update_yaml(path, tests=tests)
    products = campaign["template_dir"] / "acceptance" / "expected-products.yml"
    expected = yaml.safe_load(products.read_text(encoding=UTF_8))["tests"]
    update_yaml(products, tests=expected | {"summary": expected[DERIVE]})
    for site in (NORTH, "south"):
        update_yaml(
            campaign["template_dir"] / "sites" / f"{site}.yml", required_tests=[COMPARE, "summary"]
        )
    declare(campaign, {COMPARE: REFERENCE_ONLY})
    update_yaml(campaign[RELEASE_DIR] / defs.CONTEXT_FILE, **{defs.BASELINE_PATH: None})

    with pytest.raises(RuntimeError, match=r"summary\.north: Dependency failed"):
        science_campaign.run_release(campaign[RELEASE_DIR], sites=[NORTH])

    summary = json.loads((runner_dir(campaign) / "release-summary.json").read_text(encoding=UTF_8))
    assert statuses(summary)["compare.north"] == "no_reference"
    assert statuses(summary)["summary.north"] == "blocked"


@pytest.mark.parametrize(
    ("requires", "status"),
    [([], "reference_created"), ([f"{defs.BASELINE_SITE_PATH}/data.fits.zst"], "no_reference")],
)
def test_resumed_prerequisite_applies_comparison_policy(
    campaign, bundle, successful_workflow, requires, status
):
    """Resume reuses products, except for a comparison without reference."""
    for key in (defs.CANDIDATE_PATH, defs.BASELINE_PATH, defs.PRODUCTION_CONFIGURATION_PATH):
        Path(bundle.context[key]).mkdir(parents=True, exist_ok=True)
        (Path(bundle.context[key]) / "input").write_text("configured", encoding=UTF_8)
    path = campaign["template_dir"] / "catalogue.yml"
    tests = yaml.safe_load(path.read_text(encoding=UTF_8))["tests"]
    tests[DERIVE] |= {"affects_production": True, "requires": tests[DERIVE].get("requires", [])}
    tests[DERIVE]["requires"] += requires
    update_yaml(path, tests=tests)
    update_yaml(campaign[RELEASE_DIR] / defs.RELEASE_FILE, comparisons={DERIVE: REFERENCE_ONLY})
    for site in (NORTH, "south"):
        update_yaml(campaign["template_dir"] / "sites" / f"{site}.yml", required_tests=[DERIVE])
    grid = Path(bundle.context[defs.CANDIDATE_PATH]) / "work/science-tests/north/derive"
    grid.mkdir(parents=True)
    (grid / "metrics.json").write_text('{"count": 2}', encoding=UTF_8)

    summary = science_campaign.run_release(
        campaign[RELEASE_DIR],
        sites=[NORTH],
        application_args={"resume_release": True},
    )

    assert statuses(summary)["derive.north"] == status
    assert successful_workflow == []


def test_missing_reference_product_blocks_advisory_comparison(campaign, successful_workflow):
    path = campaign["template_dir"] / "catalogue.yml"
    tests = yaml.safe_load(path.read_text(encoding=UTF_8))["tests"]
    tests[COMPARE]["requires"] = [f"{defs.BASELINE_SITE_PATH}/data.fits.zst"]
    update_yaml(path, tests=tests)
    declare(campaign, {COMPARE: CROSS_CHAIN | {"acceptance": "advisory"}})

    with pytest.raises(RuntimeError, match=r"v2-simtel/north/data\.fits\.zst"):
        science_campaign.run_release(campaign[RELEASE_DIR], sites=[NORTH])

    summary = json.loads((runner_dir(campaign) / "release-summary.json").read_text(encoding=UTF_8))
    assert statuses(summary)["compare.north"] == "incomplete"
    assert summary["qualified"] is False
    assert successful_workflow == []


def test_resume_checks_only_comparisons_with_reference(bundle, mocker):
    required = {"uses_baseline": True, "requires": [f"{defs.BASELINE_SITE_PATH}/missing.fits.zst"]}
    test = mocker.Mock(
        site=NORTH,
        replacements={defs.BASELINE_SITE_PATH: "/missing"},
        definition=required | {"comparison": REFERENCE_ONLY},
    )
    science_campaign._validate_inputs(bundle, test)
    test.definition = required | {"comparison": CROSS_CHAIN}
    with pytest.raises(ValueError, match="Missing or empty required product"):
        science_campaign._validate_inputs(bundle, test)
