import json
import logging
from pathlib import Path

import pytest
import yaml

from simtools.science_tests import campaign as campaign_runner
from simtools.science_tests import definitions as defs

MODELS = "/models"
BASELINE_OLD = "baseline: old\n"
COMPARE_NORTH = "compare.north"
CONTEXT_FILE = "context_file"
RELEASE_DIR = "release_dir"
REPORTS = "reports"
RUN_ID = "run_id"
SCIENCE_TESTS = "science_tests"
SETUP = "setup"
SITE_NORTH = "site: north\n"
SITES = "sites"
SITES_NORTH_YML = "sites/north.yml"
SOUTH = "south"

ENCODING = "utf-8"


def runner_dir(campaign, label=None):
    """Return the runner output directory of the candidate release, optionally labelled."""
    bundle = defs.load_release(campaign[RELEASE_DIR], context_file=campaign[CONTEXT_FILE])
    if label is None:
        return defs.runner_path(bundle)
    return Path(bundle.context[defs.CANDIDATE_PATH]) / "variants" / label / "runner"


TEMPLATE = defs.TEMPLATE_DIRECTORY
CONTEXT_TEMPLATE = "context.example.yml"
NORTH = "north"
DERIVE = "derive"
COMPARE = "compare"
STATUS = "status"
RESULTS = "results"
BASELINE_VERSION = "v0.38.0"
MODEL_REVISION = "v0.18.0"


def write_files(root, files):
    for relative, contents in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding=ENCODING)


def results_by_id(summary):
    return {result["id"]: result for result in summary[RESULTS]}


def test_setup_release_creates_release_from_templates(tmp_test_directory, caplog):
    root = Path(tmp_test_directory) / SETUP
    release = root / "v1.2.3" / SCIENCE_TESTS
    write_files(
        root / TEMPLATE,
        {
            defs.RELEASE_FILE: f"release_label: {defs.RELEASE_LABEL}\n",
            "sites/east.yml": "site: east\n",
            "sites/west.yml": "---\nsite: west\n",
            CONTEXT_TEMPLATE: f"{defs.CANDIDATE_PATH}: /data/{defs.RELEASE_LABEL}\n",
        },
    )
    with caplog.at_level(logging.INFO):
        campaign_runner.setup_release(release)

    assert (release / defs.RELEASE_FILE).read_text(encoding=ENCODING) == (
        "---\nrelease_label: v1.2.3\n"
    )
    assert "/data/v1.2.3" in (release / defs.CONTEXT_FILE).read_text(encoding=ENCODING)
    assert sorted(path.name for path in (release / SITES).iterdir()) == ["east.yml", "west.yml"]
    assert "Created science-test setup" in caplog.text
    with pytest.raises(FileExistsError, match="already exist"):
        campaign_runner.setup_release(release)


def test_setup_release_overrides_baseline_and_models(tmp_test_directory):
    root = Path(tmp_test_directory) / SETUP
    release = root / "not a label" / SCIENCE_TESTS
    write_files(
        root / TEMPLATE,
        {
            defs.RELEASE_FILE: BASELINE_OLD,
            SITES_NORTH_YML: SITE_NORTH,
            CONTEXT_TEMPLATE: f"# Keep\n{defs.BASELINE_PATH}: ${{ROOT}}/old\n",
        },
    )
    campaign_runner.setup_release(
        release,
        baseline_version=BASELINE_VERSION,
        simulation_models_git_revision=MODEL_REVISION,
    )

    settings = yaml.safe_load((release / defs.RELEASE_FILE).read_text(encoding=ENCODING))
    assert settings == {"baseline": BASELINE_VERSION, defs.MODELS_GIT_REVISION: MODEL_REVISION}
    context = (release / defs.CONTEXT_FILE).read_text(encoding=ENCODING)
    assert "# Keep" in context
    assert yaml.safe_load(context)[defs.BASELINE_PATH] == f"${{ROOT}}/{BASELINE_VERSION}"


def test_setup_release_requires_templates_and_valid_baseline(tmp_test_directory):
    root = Path(tmp_test_directory) / SETUP
    template = root / TEMPLATE
    (template / SITES).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="site templates not found"):
        campaign_runner.setup_release(root / "v1" / SCIENCE_TESTS)
    write_files(template, {SITES_NORTH_YML: SITE_NORTH, CONTEXT_TEMPLATE: "{}\n"})
    with pytest.raises(FileNotFoundError, match="setup templates not found"):
        campaign_runner.setup_release(root / "v1" / SCIENCE_TESTS)
    write_files(template, {defs.RELEASE_FILE: BASELINE_OLD})
    with pytest.raises(ValueError, match="requires __SCIENCE_BASELINE_PATH__"):
        campaign_runner.setup_release(root / "v1" / SCIENCE_TESTS, baseline_version="v0")
    for baseline in ("", "../baseline"):
        with pytest.raises(ValueError, match="filename-safe"):
            campaign_runner.setup_release(root, baseline_version=baseline)


def test_dry_run_plans_required_tests_without_writes(campaign, successful_workflow):
    summary = campaign_runner.run_release(**campaign, dry_run=True)

    assert {result[STATUS] for result in summary[RESULTS]} == {"planned"}
    assert len(summary[RESULTS]) == 2
    assert not successful_workflow
    assert not runner_dir(campaign).exists()


def test_run_writes_summary_and_keeps_subset_results(campaign, successful_workflow):
    first = campaign_runner.run_release(**campaign, tests=[DERIVE, COMPARE])
    second = campaign_runner.run_release(**campaign, sites=["SOUTH"], tests=[COMPARE])

    assert results_by_id(first)[COMPARE_NORTH][STATUS] == "warn"
    assert results_by_id(second)[COMPARE_NORTH][STATUS] == "warn"
    assert results_by_id(second)["compare.south"][RUN_ID] != first[RESULTS][0][RUN_ID]
    assert first["qualified"] is False
    runner = runner_dir(campaign)
    written = json.loads((runner / "release-summary.json").read_text(encoding=ENCODING))
    # Without a container image, the host installation is recorded.
    assert written["software"]["container_image"] is None
    assert written["software"]["simtools"]
    assert "acceptance.md" in {path.name for path in (runner / NORTH / COMPARE).iterdir()}


def test_rerunning_dependency_invalidates_dependent_result(campaign, successful_workflow):
    campaign_runner.run_release(**campaign, sites=[NORTH], tests=[DERIVE, COMPARE])
    summary = campaign_runner.run_release(**campaign, sites=[NORTH], tests=[DERIVE])
    assert results_by_id(summary)[COMPARE_NORTH][STATUS] == "not_run"


def test_run_without_baseline_tests_accepts_missing_baseline(campaign, successful_workflow):
    context = yaml.safe_load(campaign[CONTEXT_FILE].read_text(encoding=ENCODING))
    context[defs.BASELINE_PATH] = context[defs.CANDIDATE_PATH]
    campaign[CONTEXT_FILE].write_text(yaml.safe_dump(context), encoding=ENCODING)

    campaign_runner.run_release(**campaign, tests=[DERIVE])
    with pytest.raises(ValueError, match="non-overlapping"):
        campaign_runner.run_release(**campaign, tests=[COMPARE])


def test_run_raises_for_failed_tests(campaign, mocker):
    mocker.patch(
        "simtools.science_tests.execution.run_applications", side_effect=RuntimeError("boom")
    )
    with pytest.raises(RuntimeError, match=r"derive\.north: boom"):
        campaign_runner.run_release(**campaign, sites=[NORTH], tests=[DERIVE])


def test_production_requires_explicit_selection_and_preflight(campaign, mocker, caplog):
    catalogue_path = campaign["template_dir"] / "catalogue.yml"
    catalogue = yaml.safe_load(catalogue_path.read_text(encoding=ENCODING))
    catalogue["tests"][DERIVE]["produces_production"] = True
    catalogue_path.write_text(yaml.safe_dump(catalogue), encoding=ENCODING)
    with pytest.raises(ValueError, match="--allow_production"):
        campaign_runner.run_release(**campaign, tests=[DERIVE])

    mocker.patch("simtools.science_tests.execution.preview", return_value={})
    execute = mocker.patch.object(campaign_runner, "execute_tests", return_value=[])
    validate = mocker.patch.object(campaign_runner, "validate_context_paths")
    scheduler = mocker.patch.object(campaign_runner, "check_scheduler_access")
    canary = mocker.patch.object(campaign_runner, "run_worker_canary")
    with caplog.at_level(logging.WARNING):
        campaign_runner.run_release(**campaign, tests=[DERIVE], allow_production=True)
    assert "without --preflight" in caplog.text
    campaign_runner.run_release(**campaign, tests=[DERIVE], allow_production=True, preflight=True)

    validate.assert_called_once()
    scheduler.assert_called()
    assert [call.args[0].site for call in canary.call_args_list] == [NORTH, SOUTH]
    assert canary.call_args.args[2].parts[-2:] == ("preflight", SOUTH)
    assert execute.call_count == 2
    campaign_runner.run_release(
        **campaign,
        tests=[DERIVE],
        allow_production=True,
        preflight=True,
        application_args={"run_label": "non-linear"},
    )
    context = yaml.safe_load(campaign[CONTEXT_FILE].read_text(encoding=ENCODING))
    assert validate.call_args.args[0][defs.CANDIDATE_PATH] == context[defs.CANDIDATE_PATH]
    assert "variants/non-linear" in str(canary.call_args.args[2])


def test_run_applies_release_model_source(campaign, successful_workflow, mocker):
    release_path = campaign[RELEASE_DIR] / defs.RELEASE_FILE
    release = yaml.safe_load(release_path.read_text(encoding=ENCODING))
    release[defs.MODELS_PATH] = MODELS
    release_path.write_text(yaml.safe_dump(release), encoding=ENCODING)
    signature = mocker.spy(defs, "campaign_signature")

    campaign_runner.run_release(
        **campaign, sites=[NORTH], tests=[DERIVE], application_args={defs.MODELS_GIT_PATH: "/git"}
    )

    assert signature.call_args.args[1] == {defs.MODELS_PATH: MODELS}


def test_labeled_run_isolates_data_and_reports(campaign, successful_workflow):
    original = campaign_runner.run_release(**campaign, sites=[NORTH], tests=[DERIVE])
    labeled = campaign_runner.run_release(
        **campaign, sites=[NORTH], tests=[DERIVE], application_args={"run_label": "non-linear"}
    )
    original_result = results_by_id(original)["derive.north"]
    result = results_by_id(labeled)["derive.north"]
    assert "/variants/non-linear/" in result["execution_provenance"]
    assert original_result["execution_provenance"] != result["execution_provenance"]
    labeled_runner = runner_dir(campaign, "non-linear")
    assert (labeled_runner / NORTH / DERIVE / "metrics.json").is_file()
    assert (labeled_runner / "release-summary.json").is_file()
    assert (runner_dir(campaign) / NORTH / DERIVE / "metrics.json").is_file()
    second = campaign_runner.run_release(
        **campaign, sites=[SOUTH], tests=[DERIVE], application_args={"run_label": "non-linear"}
    )
    assert results_by_id(second)["derive.north"][STATUS] == result[STATUS]


def test_labeled_run_uses_and_signs_release_workflow_override(campaign, successful_workflow):
    catalogue = yaml.safe_load(
        (campaign["template_dir"] / "catalogue.yml").read_text(encoding=ENCODING)
    )
    workflow = catalogue["tests"][DERIVE]["workflow"]
    template = campaign["template_dir"] / workflow
    override = campaign[RELEASE_DIR] / workflow
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(template.read_text(encoding=ENCODING), encoding=ENCODING)
    args = {"run_label": "variant"}
    bundle = defs.load_release(**campaign)
    labeled = campaign_runner._apply_run_label(bundle, args["run_label"])
    assert defs.test_definition(labeled, DERIVE)["workflow_path"] == override
    campaign_runner.run_release(**campaign, sites=[NORTH], tests=[DERIVE], application_args=args)
    override.write_text(override.read_text(encoding=ENCODING) + "\n# updated\n", encoding=ENCODING)
    second = campaign_runner.run_release(
        **campaign, sites=[SOUTH], tests=[DERIVE], application_args=args
    )
    assert "derive.north" not in results_by_id(second)


@pytest.mark.parametrize("label", ["", "../escape", ".", "a/b"])
def test_run_rejects_invalid_label(campaign, label):
    with pytest.raises(ValueError, match=r"run_label.*filename-safe"):
        campaign_runner.run_release(**campaign, dry_run=True, application_args={"run_label": label})


PROVENANCE = {
    "simulation_models_git_revision": MODEL_REVISION,
    "model_version": "8.0.0",
    "interaction_model": "qgs3",
    "configuration_overrides": {
        "production.gamma.grid": {"simulation_software": ["corsika", "sim_telarray"]}
    },
}


def _write_baseline_release(campaign, **changes):
    """Write the baseline release.yml next to the candidate release (sibling version)."""
    baseline_dir = campaign[RELEASE_DIR].parent.parent / "v1" / SCIENCE_TESTS
    write_files(
        baseline_dir.parent.parent,
        {
            f"v1/{SCIENCE_TESTS}/{defs.RELEASE_FILE}": yaml.safe_dump(
                {
                    "release_label": "v1",
                    "required_sites": [NORTH, SOUTH],
                    "simtools_version": "1.0.0",
                }
                | PROVENANCE
                | changes
            )
        },
    )


def _set_candidate_release(campaign, **changes):
    release_path = campaign[RELEASE_DIR] / defs.RELEASE_FILE
    release = yaml.safe_load(release_path.read_text(encoding=ENCODING))
    release_path.write_text(
        yaml.safe_dump(release | {"simtools_version": "1.0.0"} | PROVENANCE | changes),
        encoding=ENCODING,
    )


def test_declared_axis_passes_when_only_declared_axis_differs(campaign):
    _write_baseline_release(campaign)
    _set_candidate_release(campaign, declared_axis="simtools", simtools_version="2.0.0")

    summary = campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])
    assert results_by_id(summary)["derive.north"][STATUS] == "planned"


def test_declared_axis_rejects_additional_differing_axis(campaign):
    _write_baseline_release(campaign)
    _set_candidate_release(
        campaign, declared_axis="simtools", simtools_version="2.0.0", model_version="8.1.0"
    )

    with pytest.raises(ValueError, match="model_version"):
        campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])


def _with_images(campaign, mocker, corsika7):
    """Configure candidate and baseline images whose manifests differ only in CORSIKA7."""
    images = {}
    for name, version in (("candidate.sif", corsika7), ("baseline.sif", "v7.8050")):
        image = campaign[RELEASE_DIR] / name
        image.touch()
        images[str(image)] = {
            "simtools": {"version": "2.0.0"},
            "build_options": {"corsika_source_tag": version, "simtel_tag": "v2025"},
        }
    context = yaml.safe_load(campaign[CONTEXT_FILE].read_text(encoding=ENCODING))
    context[defs.CONTAINER_IMAGE_PATH] = str(campaign[RELEASE_DIR] / "candidate.sif")
    context[defs.BASELINE_IMAGE_PATH] = str(campaign[RELEASE_DIR] / "baseline.sif")
    campaign[CONTEXT_FILE].write_text(yaml.safe_dump(context), encoding=ENCODING)

    def cat_manifest(command, **_):
        image = command[command.index("--cleanenv") + 1]
        return mocker.Mock(returncode=0, stdout=json.dumps(images[image]))

    return mocker.patch("subprocess.run", side_effect=cat_manifest)


@pytest.mark.parametrize(("corsika7", "declared"), [("v7.8060", "corsika7"), ("v7.8050", None)])
def test_declared_axis_compares_image_software(campaign, mocker, corsika7, declared):
    run = _with_images(campaign, mocker, corsika7)
    _write_baseline_release(campaign)
    _set_candidate_release(campaign, declared_axis="simtools", simtools_version="2.0.0")
    if declared:
        with pytest.raises(ValueError, match="undeclared axis 'corsika7' differs"):
            campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])
        _set_candidate_release(
            campaign, declared_axis=["simtools", declared], simtools_version="2.0.0"
        )

    summary = campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])

    assert results_by_id(summary)["derive.north"][STATUS] == "planned"
    assert {call.args[0][3] for call in run.call_args_list} == {
        str(campaign[RELEASE_DIR] / "candidate.sif"),
        str(campaign[RELEASE_DIR] / "baseline.sif"),
    }


def test_declared_axis_without_baseline_image_is_unknown(campaign, mocker):
    _with_images(campaign, mocker, "v7.8050")
    context = yaml.safe_load(campaign[CONTEXT_FILE].read_text(encoding=ENCODING))
    context.pop(defs.BASELINE_IMAGE_PATH)
    campaign[CONTEXT_FILE].write_text(yaml.safe_dump(context), encoding=ENCODING)
    _write_baseline_release(campaign)
    _set_candidate_release(campaign, declared_axis="simtools", simtools_version="2.0.0")

    with pytest.raises(ValueError, match=r"'corsika7' differs \(unknown value\)"):
        campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])


def test_declared_axis_checked_against_baseline_chain(campaign):
    chain = ["corsika", "corsika_to_stream", "obdeect_camera"]
    _write_baseline_release(campaign)
    _set_candidate_release(
        campaign,
        declared_axis="simulation_software",
        configuration_overrides={"production.gamma.grid": {"simulation_software": chain}},
    )

    summary = campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])
    assert summary[RESULTS]


def test_declared_axis_requires_baseline_release_file(campaign):
    _set_candidate_release(campaign, declared_axis="simtools", simtools_version="2.0.0")

    with pytest.raises(FileNotFoundError, match=r"v1.*release\.yml"):
        campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])


def test_declared_axis_requires_baseline_label(campaign):
    release_path = campaign[RELEASE_DIR] / defs.RELEASE_FILE
    release = yaml.safe_load(release_path.read_text(encoding=ENCODING))
    release.pop("baseline")
    release["declared_axis"] = "simtools"
    release_path.write_text(yaml.safe_dump(release), encoding=ENCODING)

    with pytest.raises(ValueError, match="requires a baseline release"):
        campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])


def test_release_without_declared_axis_skips_baseline_check(campaign):
    _set_candidate_release(campaign, model_version="8.1.0")

    summary = campaign_runner.run_release(**campaign, dry_run=True, tests=[DERIVE])
    assert summary[RESULTS]


def test_resume_resolves_dependencies_and_reuses_grid(campaign, bundle, successful_workflow):
    for key in (defs.CANDIDATE_PATH, defs.BASELINE_PATH, defs.PRODUCTION_CONFIGURATION_PATH):
        write_files(Path(bundle.context[key]), {"input": "configured"})
    catalogue = bundle.template_dir / "catalogue.yml"
    data = defs.load_yaml(catalogue)
    data["tests"][DERIVE]["affects_production"] = True
    catalogue.write_text(yaml.safe_dump(data), encoding=ENCODING)
    options = campaign | {"application_args": {"resume_release": True}, "sites": [NORTH]}
    with pytest.raises(ValueError, match="Missing or empty required product"):
        campaign_runner.run_release(**options, dry_run=True)
    grid = Path(bundle.context[defs.CANDIDATE_PATH]) / "work/science-tests/north/derive"
    write_files(grid, {"metrics.json": "reviewed"})
    plan = campaign_runner.run_release(**options, dry_run=True)
    assert {r["test"] for r in plan[RESULTS] if r[STATUS] == "planned"} == {DERIVE, COMPARE}
    assert not successful_workflow
    summary = campaign_runner.run_release(**options)
    assert results_by_id(summary)["derive.north"]["execution"] == "reused"
    assert len(successful_workflow) == 1
    assert (grid / "metrics.json").read_text(encoding=ENCODING) == "reviewed"


def test_resume_requires_permission_for_implicit_production(campaign, bundle):
    catalogue = bundle.template_dir / "catalogue.yml"
    data = defs.load_yaml(catalogue)
    data["tests"][DERIVE]["produces_production"] = True
    catalogue.write_text(yaml.safe_dump(data), encoding=ENCODING)
    with pytest.raises(ValueError, match="allow_production"):
        campaign_runner.run_release(**campaign, application_args={"resume_release": True})


def test_resume_rejects_missing_paths_and_overwrite(campaign):
    with pytest.raises(ValueError, match="non-empty path"):
        campaign_runner.run_release(" ")
    options = campaign | {"application_args": {"resume_release": True}}
    with pytest.raises(ValueError, match="overwrite"):
        campaign_runner.run_release(**options, overwrite=True)
    with pytest.raises(ValueError, match="is missing or empty"):
        campaign_runner.run_release(**options, dry_run=True)


def test_validate_grid_all_rows_and_provenance():
    release = PROVENANCE | {
        "declared_axis": "simtools",
        "simtools_version": "1.1.0",
        "interaction_model": "epos/urqmd",
    }
    metadata = {
        "site": "North",
        "simulation_software": ["corsika", "sim_telarray"],
        "ctao": {
            "activity": {"software": {"version": "1.1.0.dev0"}},
            "context": {
                "application_configuration": {
                    "arguments": {defs.MODELS_GIT_REVISION: MODEL_REVISION}
                }
            },
        },
    }
    row = {
        "model_version": "8.0.0",
        "corsika_he_interaction": "epos",
        "corsika_le_interaction": "urqmd",
    }
    validate = campaign_runner._validate_grid
    validate(release, NORTH, "grid", [row], metadata)
    validate({}, NORTH, "grid", [row], metadata)
    untagged = {"activity": {"software": {"version": "1.0.1.dev4+gabc"}}}
    validate(release, NORTH, "grid", [row], metadata | {"ctao": metadata["ctao"] | untagged})
    tagged = {"activity": {"software": {"version": "1.0.0"}}}
    with pytest.raises(ValueError, match="simtools is '1\\.0\\.0'"):
        validate(release, NORTH, "grid", [row], metadata | {"ctao": metadata["ctao"] | tagged})
    with pytest.raises(ValueError, match="non-empty grid"):
        validate(release, SOUTH, "grid", [row], metadata)
    with pytest.raises(ValueError, match="row 2: interaction_model"):
        validate(release, NORTH, "grid", [row, row | {"corsika_he_interaction": "qgs3"}], metadata)
    with pytest.raises(ValueError, match="models_revision"):
        validate(
            release,
            NORTH,
            "grid",
            [row],
            metadata | {"ctao": {"activity": metadata["ctao"]["activity"]}},
        )


def test_validate_runtime_matches_release(caplog):
    release = PROVENANCE | {"simtools_version": "1.1.0"}
    image = {"sha256": "digest"}
    models = {"requested_revision": MODEL_REVISION, "resolved_commit": "commit"}
    result = {
        "provenance": {"container_image": image, "simulation_models": models},
        "dependency_compatibility": {"target_simtools": "1.1.0.dev1"},
    }
    campaign_runner._validate_runtime(release, result)
    with pytest.raises(ValueError, match="image runs simtools"):
        campaign_runner._validate_runtime(release | {"simtools_version": "2.0.0"}, result)
    result["dependency_compatibility"]["target_simtools"] = "1.0.0+g5599188"
    with caplog.at_level(logging.WARNING):
        campaign_runner._validate_runtime(release, result)
    assert "untagged simtools 1.0.0+g5599188" in caplog.text
    for rejected in ("1.0.0", "0.9.0+g5599188", "1.2.0.dev3"):
        result["dependency_compatibility"]["target_simtools"] = rejected
        with pytest.raises(ValueError, match="image runs simtools"):
            campaign_runner._validate_runtime(release, result)
    result["dependency_compatibility"]["target_simtools"] = "1.1.0.dev1"
    models.update(resolved_commit=None, reason="unknown revision")
    with pytest.raises(ValueError, match="unknown revision"):
        campaign_runner._validate_runtime(release, result)
    image.update(sha256=None, reason="unreadable")
    with pytest.raises(ValueError, match="unreadable"):
        campaign_runner._validate_runtime(release, result)


def test_resume_requires_baseline_for_each_telescope(bundle):
    test = campaign_runner.prepare_test(bundle, NORTH, COMPARE, {}, "check")
    bundle.suites[NORTH]["camera_telescopes"] = ["MSTN-01", "LSTN-01"]
    root = Path(test.replacements[defs.BASELINE_SITE_PATH])
    test.definition["requires"] = [
        f"{defs.BASELINE_SITE_PATH}/gamma/*.yml",
        f"{defs.BASELINE_SITE_PATH}/derived/bias_curves/*/nsb_rates.ecsv",
    ]
    write_files(
        root, {"gamma/job.yml": "data", "derived/bias_curves/MSTN-01/nsb_rates.ecsv": "rates"}
    )
    with pytest.raises(ValueError, match="LSTN-01"):
        campaign_runner._validate_inputs(bundle, test)
    write_files(root, {"derived/bias_curves/LSTN-01/nsb_rates.ecsv": "rates"})
    campaign_runner._validate_inputs(bundle, test)


@pytest.mark.parametrize(("flavour", "match"), [("obdeect", None), (None, "LSTN-01")])
def test_resume_baseline_telescope_missing_only_without_flavour(bundle, flavour, match):
    """A flavoured release compares a telescope without baseline products as no_reference."""
    bundle.flavour = flavour
    test = campaign_runner.prepare_test(bundle, NORTH, COMPARE, {}, "check")
    bundle.suites[NORTH]["camera_telescopes"] = ["MSTN-01", "LSTN-01"]
    root = Path(test.replacements[defs.BASELINE_SITE_PATH])
    test.definition["requires"] = [
        f"{defs.BASELINE_SITE_PATH}/derived/bias_curves/*/nsb_rates.ecsv",
    ]
    write_files(root, {"derived/bias_curves/MSTN-01/nsb_rates.ecsv": "rates"})
    if match:
        with pytest.raises(ValueError, match=match):
            campaign_runner._validate_inputs(bundle, test)
    else:
        campaign_runner._validate_inputs(bundle, test)


def test_resume_baseline_follows_test_telescope_selection(bundle):
    test = campaign_runner.prepare_test(bundle, NORTH, COMPARE, {}, "check")
    bundle.suites[NORTH]["camera_telescopes"] = ["MSTN-01", "LSTN-01"]
    bundle.suites[NORTH].setdefault("test_telescopes", {})[COMPARE] = ["MSTN-01"]
    root = Path(test.replacements[defs.BASELINE_SITE_PATH])
    test.definition["requires"] = [
        f"{defs.BASELINE_SITE_PATH}/derived/bias_curves/*/nsb_rates.ecsv",
    ]
    write_files(root, {"derived/bias_curves/MSTN-01/nsb_rates.ecsv": "rates"})
    campaign_runner._validate_inputs(bundle, test)


def test_resume_blocks_underpowered_grid(bundle):
    test = campaign_runner.prepare_test(bundle, NORTH, DERIVE, {}, "check")
    write_files(test.work, {"metrics.json": '{"count": 1}'})
    metric = {
        "file": str(test.work / "metrics.json"),
        "key": "count",
        "minimum": 2,
        "violation_status": "underpowered",
    }
    test.definition.update(
        affects_production=True, rule={"mode": "thresholds", "metrics": [metric]}
    )
    with pytest.raises(ValueError, match="Acceptance failure"):
        campaign_runner._validate_inputs(bundle, test)


def test_resume_checks_later_runtime_before_grids(bundle):
    test = campaign_runner.prepare_test(bundle, NORTH, DERIVE, {}, "check")
    test.definition["produces_production"] = True
    test.result.update(
        provenance={"container_image": {"sha256": "digest"}, "simulation_models": {}},
        dependency_compatibility={"target_simtools": "1.0.0"},
        additional_runtimes=[
            {"provenance": {"container_image": {"sha256": None, "reason": "second image"}}}
        ],
    )
    bundle.release.clear()
    with pytest.raises(ValueError, match="second image"):
        campaign_runner._validate_inputs(bundle, test)
