import hashlib
import json
import os
import subprocess
from importlib import metadata
from pathlib import Path

import pytest
import yaml

from simtools.configuration.arguments import SIMULATION_MODELS_GIT_PATH, SIMULATION_MODELS_PATH
from simtools.configuration.configurator import Configurator
from simtools.model_repository import dependency_versions
from simtools.science_tests import definitions as defs
from simtools.science_tests import execution
from simtools.science_tests.definitions import runner_path

MODELS = "/models"
PRODUCTION_SIF = "/production.sif"
LSTN_01 = "LSTN-01"
MSTN_01 = "MSTN-01"
SIMTOOLS_SIMULATION_MODELS_GIT_PATH = "SIMTOOLS_SIMULATION_MODELS_GIT_PATH"
APPLICATION = "application"
APPLICATIONS = "applications"
C_ATMOSPHERE = "c.atmosphere"
COLLECT_PRODUCTION = "collect_production"
CONFIGURATION = "configuration"
HTCONDOR = "htcondor"
COVERAGE = "coverage"
FIGURE_FORMAT = "figure_format"
INCOMPLETE = "incomplete"
OUTPUT_PATH = "output_path"
PENDING = "pending"
PRODUCES_PRODUCTION = "produces_production"
RUNTIME = "runtime"
RUNTIME_ENVIRONMENT = "runtime_environment"
SUBMITTED = "submitted"
TELESCOPE = "telescope"
UTF_8 = "utf-8"
WORKFLOW_YML = "workflow.yml"

NORTH = "north"
DERIVE = "derive"
COMPARE = "compare"
RUN_ID = "run"
STATUS = "status"
VALIDATOR = "simtools-validate-telescope-throughput"
MODELS_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"


def write_workflow(bundle, name, *applications, **extra):
    path = bundle.template_dir / name
    data = {
        "schema_version": "0.7.0",
        "schema_name": "application_workflow.metaschema",
        APPLICATIONS: list(applications),
        **extra,
    }
    path.write_text(yaml.safe_dump(data), encoding=UTF_8)


def prepare(bundle, test_id=DERIVE, args=None):
    return execution.prepare_test(bundle, NORTH, test_id, args or {}, RUN_ID)


def test_prepare_test_plans_without_runtime(bundle):
    test = prepare(bundle)

    assert test.result[STATUS] == "planned"
    assert test.result[RUNTIME] == "host (no container)"
    assert test.result["output_paths"] == [str(test.work)]
    assert test.work.parts[-2:] == (NORTH, DERIVE)


def test_prepare_uses_labeled_candidate_path(bundle):
    bundle.context[defs.CANDIDATE_PATH] = str(
        Path(bundle.context[defs.CANDIDATE_PATH]) / "variants" / "non-linear"
    )
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {APPLICATION: VALIDATOR, CONFIGURATION: {OUTPUT_PATH: f"{defs.CANDIDATE_SITE_PATH}/scan"}},
    )
    test = prepare(bundle)
    assert test.workflow[APPLICATIONS][0][CONFIGURATION][OUTPUT_PATH].endswith(
        "variants/non-linear/north/scan"
    )


def test_prepare_test_expands_telescopes_and_applies_overrides(bundle):
    bundle.suites[NORTH]["camera_telescopes"] = [LSTN_01, MSTN_01]
    bundle.release["configuration_overrides"] = {DERIVE: {FIGURE_FORMAT: ["pdf"]}}
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: VALIDATOR,
            CONFIGURATION: {
                TELESCOPE: defs.TELESCOPE,
                OUTPUT_PATH: f"{defs.CANDIDATE_SITE_PATH}/{defs.TELESCOPE}",
            },
        },
        {APPLICATION: "simtools-other", CONFIGURATION: {}},
    )

    applications = prepare(bundle).workflow[APPLICATIONS]

    assert [app[CONFIGURATION].get(TELESCOPE) for app in applications] == [
        LSTN_01,
        MSTN_01,
        None,
    ]
    assert applications[1][CONFIGURATION][OUTPUT_PATH].endswith("north/MSTN-01")
    assert all(app[CONFIGURATION][FIGURE_FORMAT] == ["pdf"] for app in applications)


def test_prepare_test_restricts_telescopes_to_test_telescopes(bundle):
    bundle.suites[NORTH]["camera_telescopes"] = [LSTN_01, MSTN_01]
    bundle.suites[NORTH]["test_telescopes"] = {DERIVE: [MSTN_01]}
    bundle.suites[NORTH]["telescope_configuration_overrides"] = {
        DERIVE: {MSTN_01: {"core_scatter": "10 2000 m"}}
    }
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: VALIDATOR,
            CONFIGURATION: {TELESCOPE: defs.TELESCOPE, "core_scatter": "10 1900 m"},
        },
    )

    apps = prepare(bundle).workflow[APPLICATIONS]

    assert [app[CONFIGURATION][TELESCOPE] for app in apps] == [MSTN_01]
    assert apps[0][CONFIGURATION]["core_scatter"] == "10 2000 m"


def test_prepare_test_rejects_test_telescopes_not_in_camera_telescopes(bundle):
    bundle.suites[NORTH]["camera_telescopes"] = [LSTN_01]
    bundle.suites[NORTH]["test_telescopes"] = {DERIVE: [MSTN_01]}
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {APPLICATION: VALIDATOR, CONFIGURATION: {TELESCOPE: defs.TELESCOPE}},
    )
    with pytest.raises(ValueError, match=r"Telescopes \['MSTN-01'\].*not in camera_telescopes"):
        prepare(bundle)


def test_prepare_test_applies_telescope_settings_only_to_selected_test(bundle):
    bundle.suites[NORTH]["camera_telescopes"] = [LSTN_01, MSTN_01]
    bundle.suites[NORTH]["telescope_configuration_overrides"] = {
        DERIVE: {
            LSTN_01: {"core_scatter": "10 1000 m"},
            MSTN_01: {"core_scatter": "10 2000 m"},
        }
    }
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: VALIDATOR,
            CONFIGURATION: {TELESCOPE: defs.TELESCOPE, "core_scatter": "10 1900 m"},
        },
    )
    apps = prepare(bundle).workflow[APPLICATIONS]
    assert [app[CONFIGURATION]["core_scatter"] for app in apps] == ["10 1000 m", "10 2000 m"]
    del bundle.suites[NORTH]["telescope_configuration_overrides"][DERIVE][MSTN_01]
    with pytest.raises(ValueError, match="Missing telescope configuration override for MSTN-01"):
        prepare(bundle)


def test_prepare_test_requires_telescopes_and_declared_changes(bundle):
    write_workflow(
        bundle, WORKFLOW_YML, {APPLICATION: VALIDATOR, CONFIGURATION: {"t": defs.TELESCOPE}}
    )
    with pytest.raises(ValueError, match="set camera_telescopes"):
        prepare(bundle)
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {APPLICATION: "simtools-compare", CONFIGURATION: {"compare_by": [C_ATMOSPHERE]}},
    )
    with pytest.raises(ValueError, match="not in expected_changes"):
        prepare(bundle)
    bundle.release["expected_changes"] = [C_ATMOSPHERE]
    prepare(bundle)


def test_prepare_test_rejects_unsupported_site(bundle):
    bundle.catalogue[DERIVE]["sites"] = ["south"]
    with pytest.raises(ValueError, match="does not support site"):
        prepare(bundle)


def test_prepare_test_adds_shared_runtime_and_production_preview(bundle, mocker):
    (bundle.template_dir / defs.RUNTIME_FILE).write_text(
        yaml.safe_dump(
            {RUNTIME_ENVIRONMENT: {"container_engine": "apptainer", "image": "/image.sif"}}
        ),
        encoding=UTF_8,
    )
    assert "apptainer (image: /image.sif)" == prepare(bundle).result[RUNTIME]

    preview = mocker.patch.object(execution, "preview", return_value={"ok": True})
    bundle.catalogue[DERIVE][PRODUCES_PRODUCTION] = True
    backend = bundle.template_dir / "backend.yml"
    backend.write_text(yaml.safe_dump({"container_image": PRODUCTION_SIF}), encoding=UTF_8)
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: "simtools-simulate-prod",
            CONFIGURATION: {"backend": HTCONDOR, "backend_config": str(backend)},
        },
    )
    test = prepare(bundle)

    assert test.result["dependency_compatibility"] == {"ok": True}
    assert preview.call_args.args[1] == PRODUCTION_SIF
    assert test.result["provenance"]["container_image"]["path"] == PRODUCTION_SIF
    assert RUNTIME_ENVIRONMENT not in test.workflow

    second = bundle.template_dir / "second.yml"
    second.write_text(yaml.safe_dump({"container_image": "second.sif"}), encoding=UTF_8)
    write_workflow(
        bundle,
        WORKFLOW_YML,
        *[
            {
                APPLICATION: "simtools-simulate-prod",
                CONFIGURATION: {"backend": HTCONDOR, "backend_config": str(path)},
            }
            for path in (backend, second)
        ],
    )
    resumed = prepare(bundle, args={"resume_release": True})
    assert [call.args[1] for call in preview.call_args_list[-2:]] == [PRODUCTION_SIF, "second.sif"]
    runtime = resumed.result["additional_runtimes"][0]
    assert runtime["provenance"]["container_image"]["path"] == "second.sif"


def test_run_test_executes_workflow_and_publishes_report(bundle, successful_workflow):
    test = prepare(bundle)
    execution.run_test(test, RUN_ID)

    assert test.result[STATUS] == "pass"
    assert successful_workflow[0][1] == str(test.work / execution.WORKFLOW_RECORD)
    assert (runner_path(bundle, bundle.flavour) / NORTH / DERIVE / "metrics.json").is_file()


def test_run_test_records_execution_failures(bundle, mocker):
    test = prepare(bundle)
    mocker.patch.object(execution, "run_applications", side_effect=RuntimeError("boom"))
    execution.run_test(test, RUN_ID)
    assert test.result[STATUS] == INCOMPLETE
    assert test.result["error"] == "boom"


def test_run_test_publishes_acceptance_failures_and_warnings(bundle, successful_workflow, mocker):
    evaluation = {
        STATUS: "fail",
        "reason": "Acceptance failure (1): a=5",
        "acceptance_failures": ["a=5 outside [0, 4]"],
        "acceptance_warnings": ["b high"],
    }
    mocker.patch.object(execution, "evaluate_products", return_value=evaluation)
    test = prepare(bundle)

    execution.run_test(test, RUN_ID)

    assert test.result[STATUS] == "fail"
    assert test.result["report"] == "north/derive"
    assert "acceptance_failures" not in test.result
    deviations = runner_path(bundle, bundle.flavour) / NORTH / DERIVE / "acceptance.md"
    assert deviations.read_text(encoding=UTF_8) == (
        "# Acceptance deviations\n\n- Failure: a=5 outside [0, 4]\n- b high\n"
    )


def test_execute_tests_runs_dependencies_first(bundle, successful_workflow):
    tests = [prepare(bundle), prepare(bundle, COMPARE)]
    results = execution.execute_tests(tests, bundle.catalogue, RUN_ID)
    assert [result[STATUS] for result in results] == ["pass", "warn"]
    assert [call[0] for call in successful_workflow] == [NORTH, NORTH]


def test_execute_tests_blocks_dependents(bundle, mocker):
    derive, compare = prepare(bundle), prepare(bundle, COMPARE)

    def fail(test, *_args):
        test.result[STATUS] = SUBMITTED if test.test_id == DERIVE else "pass"

    mocker.patch.object(execution, "run_test", side_effect=fail)
    results = execution.execute_tests([derive, compare], bundle.catalogue, RUN_ID)
    assert results[1][STATUS] == PENDING

    def incomplete(test, *_args):
        test.result[STATUS] = INCOMPLETE

    execution.run_test.side_effect = incomplete
    results = execution.execute_tests([derive, compare], bundle.catalogue, RUN_ID)
    assert results[1][STATUS] == "blocked"


def test_execute_collects_production(bundle, mocker):
    bundle.catalogue[DERIVE][COLLECT_PRODUCTION] = True
    test = prepare(bundle)
    collect = mocker.patch.object(execution, COLLECT_PRODUCTION, return_value={STATUS: PENDING})
    assert execution._execute(test, overwrite=False) == {STATUS: PENDING}
    collect.return_value = {COVERAGE: {}}
    mocker.patch.object(execution, "evaluate_products", return_value={STATUS: "pass"})
    assert execution._execute(test, overwrite=False) == {STATUS: "pass", COVERAGE: {}}


def test_execute_reports_submitted_production(bundle, successful_workflow):
    test = prepare(bundle)
    test.definition[PRODUCES_PRODUCTION] = True
    assert execution._execute(test, overwrite=False)[STATUS] == SUBMITTED


def test_derived_products_are_reused_only_when_current(bundle, successful_workflow, mocker):
    mocker.patch.object(execution, "validate_derived_workflow")
    bundle.catalogue[DERIVE]["derived_output"] = defs.REPORT_PATH
    test = prepare(bundle)
    execution._execute(test, overwrite=False)
    assert len(successful_workflow) == 1

    assert execution._execute(test, overwrite=False)["execution"] == "reused"
    test.workflow[APPLICATIONS][0][CONFIGURATION]["changed"] = True
    with pytest.raises(ValueError, match="stale"):
        execution._execute(test, overwrite=False)
    execution._execute(test, overwrite=True)
    assert len(successful_workflow) == 2


def test_reused_derived_products_reject_changed_collection(bundle, successful_workflow, mocker):
    mocker.patch.object(execution, "validate_derived_workflow")
    bundle.catalogue[DERIVE]["derived_output"] = defs.REPORT_PATH
    test = prepare(bundle)
    execution._execute(test, overwrite=False)
    test.workflow["collection"] = {
        "output_path": str(test.work / "collected"),
        "files": ["*/bias_curve.png"],
        "preserve_relative_paths": True,
    }
    with pytest.raises(ValueError, match="collection settings changed"):
        execution._execute(test, overwrite=False)
    assert len(successful_workflow) == 1


def test_selected_model_source_environment_hides_inactive_source(monkeypatch):
    monkeypatch.setenv(MODELS_PATH_ENV, MODELS)
    with execution._selected_model_source_environment({defs.MODELS_GIT_PATH: "/git"}):
        assert (
            Configurator()._source_value(
                SIMULATION_MODELS_PATH, os.environ[MODELS_PATH_ENV], "environment"
            )
            is None
        )
    assert os.environ[MODELS_PATH_ENV] == MODELS
    monkeypatch.delenv(SIMTOOLS_SIMULATION_MODELS_GIT_PATH, raising=False)
    with execution._selected_model_source_environment({defs.MODELS_PATH: MODELS}):
        assert (
            Configurator()._source_value(
                SIMULATION_MODELS_GIT_PATH,
                os.environ[SIMTOOLS_SIMULATION_MODELS_GIT_PATH],
                "environment",
            )
            is None
        )
    assert SIMTOOLS_SIMULATION_MODELS_GIT_PATH not in os.environ
    with execution._selected_model_source_environment({}):
        assert os.environ[MODELS_PATH_ENV] == MODELS


def test_log_planned(bundle, caplog):
    with caplog.at_level("INFO"):
        execution.log_planned(prepare(bundle))
    assert "Planned science test: derive.north" in caplog.text
    assert Path(caplog.records[-1].getMessage().split(": ")[-1]).name == DERIVE


def test_prepare_test_overrides_workers_only_for_flasher(bundle):
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {APPLICATION: "simtools-simulate-flasher", CONFIGURATION: {"max_workers": 4}},
        {APPLICATION: "simtools-analyze-flasher-response", CONFIGURATION: {}},
    )
    applications = prepare(bundle, args={"max_workers": 8}).workflow[APPLICATIONS]
    assert applications[0][CONFIGURATION]["max_workers"] == 8
    assert "max_workers" not in applications[1][CONFIGURATION]
    assert prepare(bundle).workflow[APPLICATIONS][0][CONFIGURATION]["max_workers"] == 4


def test_prepare_test_expands_flashes_from_catalogue(bundle):
    bundle.catalogue[DERIVE]["expand_flasher_scan"] = True
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: "simtools-simulate-flasher",
            CONFIGURATION: {
                "run_mode": "full_simulation",
                "max_workers": 4,
                "flasher_photons": [30, 100],
                "number_of_events": 20,
                "run_number": 100,
            },
        },
        {
            APPLICATION: "simtools-analyze-flasher-response",
            CONFIGURATION: {
                "simtel_files": [
                    "/".join(
                        (
                            "",
                            "scan",
                            "run__FLASHER_RUN__",
                            "sim_telarray",
                            "data__FLASHER_RUN__.zst",
                        )
                    )
                ],
            },
        },
        {
            APPLICATION: "simtools-plot-simtel-events",
            CONFIGURATION: {
                "output_path": "/report/__FLASHER_PHOTONS__",
            },
        },
    )
    apps = prepare(bundle).workflow[APPLICATIONS]
    assert apps[1][CONFIGURATION]["illumination"] == [30, 100]
    assert len(apps) == 4
    assert apps[-1][CONFIGURATION]["output_path"] == "/report/100"


def test_prepare_flasher_scan_expands_telescope_specific_levels(bundle):
    bundle.catalogue[DERIVE]["expand_flasher_scan"] = True
    bundle.suites[NORTH]["camera_telescopes"] = [LSTN_01, MSTN_01]
    bundle.suites[NORTH]["telescope_configuration_overrides"] = {
        DERIVE: {
            LSTN_01: {"flasher_photons": [10, 100]},
            MSTN_01: {"flasher_photons": [30, 300, 3000]},
        }
    }
    path = (
        f"{defs.CANDIDATE_SITE_PATH}/{defs.TELESCOPE}/"
        f"run__FLASHER_RUN__/sim_telarray/event__FLASHER_RUN__.zst"
    )
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: "simtools-simulate-flasher",
            CONFIGURATION: {
                "telescopes": [defs.TELESCOPE],
                "run_mode": "full_simulation",
                "max_workers": 4,
                "flasher_photons": [10, 20],
                "number_of_events": 20,
                "output_path": f"{defs.CANDIDATE_SITE_PATH}/{defs.TELESCOPE}",
            },
        },
        {
            APPLICATION: "simtools-analyze-flasher-response",
            CONFIGURATION: {
                "telescope": defs.TELESCOPE,
                "simtel_files": [path],
            },
        },
        {
            APPLICATION: "simtools-plot-simtel-events",
            CONFIGURATION: {
                "telescope": defs.TELESCOPE,
                "output_path": f"{defs.REPORT_PATH}/{defs.TELESCOPE}/__FLASHER_PHOTONS__",
            },
        },
    )
    bundle.release["configuration_overrides"] = {DERIVE: {"simulation_software": ["chain"]}}
    apps = prepare(bundle).workflow[APPLICATIONS]
    assert [app[CONFIGURATION]["illumination"] for app in apps[2:4]] == [[10, 100], [30, 300, 3000]]
    assert len(apps[4:]) == 5
    assert all("flasher_photons" not in app[CONFIGURATION] for app in apps[2:])
    assert [app[CONFIGURATION]["simulation_software"] for app in apps[:2]] == [["chain"]] * 2
    assert all("simulation_software" not in app[CONFIGURATION] for app in apps[2:])


def _git(path, *arguments):
    """Run a Git command in a directory and return its stripped output."""
    return subprocess.run(
        ["git", "-C", str(path), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _head(path):
    return _git(path, "rev-parse", "HEAD")


def _commit(path, message):
    """Create an empty commit with a fixed identity and return its full hash."""
    _git(
        path,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        message,
    )
    return _head(path)


def _git_repository(path):
    """Create a Git checkout with one commit and return its path."""
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    _commit(path, "initial")
    return path


@pytest.fixture(autouse=True)
def clear_provenance_caches():
    execution._simtools_commit.cache_clear()
    execution._image_digest.cache_clear()
    yield
    execution._simtools_commit.cache_clear()
    execution._image_digest.cache_clear()


@pytest.fixture
def simtools_checkout(tmp_path, monkeypatch):
    """Place the module inside a Git checkout, as an editable installation would be."""
    checkout = _git_repository(tmp_path / "checkout")
    (checkout / "pyproject.toml").write_text("[project]\nname = 'simtools'\n", encoding=UTF_8)
    _commit(checkout, "pyproject")
    module = checkout / "src" / "simtools" / "science_tests" / "execution.py"
    monkeypatch.setattr(execution, "__file__", str(module))
    return checkout


def _write_runtime(bundle, image):
    (bundle.template_dir / defs.RUNTIME_FILE).write_text(
        yaml.safe_dump({RUNTIME_ENVIRONMENT: {"container_engine": "apptainer", "image": image}}),
        encoding=UTF_8,
    )


def test_collection_records_backend_image(bundle, tmp_test_directory):
    image = Path(tmp_test_directory) / "collection.sif"
    image.write_bytes(b"collection")
    bundle.catalogue[DERIVE][COLLECT_PRODUCTION] = True
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {
            APPLICATION: "simtools-simulate-prod",
            CONFIGURATION: {
                "backend": HTCONDOR,
                "backend_config": {"container_image": str(image)},
            },
        },
    )
    record = prepare(bundle).result["provenance"]["container_image"]
    assert record["path"] == str(image)
    assert record["sha256"] == hashlib.sha256(b"collection").hexdigest()


def test_filesystem_model_provenance(bundle, tmp_test_directory):
    record = prepare(bundle, args={defs.MODELS_PATH: Path(tmp_test_directory)}).result
    models = json.loads(json.dumps(record))["provenance"]["simulation_models"]
    assert models["path"] == str(tmp_test_directory)
    assert models["requested_revision"] is None
    assert models["resolved_commit"] is None
    assert models["checkout_head_matches"] is None
    assert "Filesystem" in models["reason"]


def test_prepare_test_records_resolved_provenance(bundle, tmp_test_directory):
    catalogue_ref = dependency_versions.model_repository_revision(
        dependency_versions.load_dependency_catalog()
    )
    models = _git_repository(Path(tmp_test_directory) / "models")
    _git(models, "tag", catalogue_ref)
    image = Path(tmp_test_directory) / "production.sif"
    image.write_bytes(b"sif image bytes")
    _write_runtime(bundle, str(image))

    record = prepare(bundle, args={defs.MODELS_GIT_PATH: models}).result
    provenance = json.loads(json.dumps(record))["provenance"]
    assert provenance["simulation_models"]["path"] == str(models)

    assert provenance["simtools"]["version"] == execution.__version__
    assert provenance["simulation_models"]["resolved_commit"] == _head(models)
    assert provenance["simulation_models"]["requested_revision"] == catalogue_ref
    assert provenance["container_image"] == {
        "path": str(image),
        "sha256": hashlib.sha256(b"sif image bytes").hexdigest(),
        "reason": None,
    }


def test_configured_revision_resolves_to_its_commit_when_head_differs(bundle, tmp_path):
    models = _git_repository(tmp_path / "models")
    configured_commit = _head(models)
    _git(models, "tag", "release-ref")
    head_commit = _commit(models, "later")

    simulation_models = prepare(
        bundle,
        args={defs.MODELS_GIT_PATH: str(models), defs.MODELS_GIT_REVISION: "release-ref"},
    ).result["provenance"]["simulation_models"]

    assert simulation_models == {
        "path": str(models),
        "requested_revision": "release-ref",
        "resolved_commit": configured_commit,
        "checkout_head_matches": False,
        "reason": None,
    }
    assert head_commit != configured_commit


def test_missing_configured_revision_falls_back_to_catalogue_revision(bundle, tmp_path):
    catalogue_ref = dependency_versions.model_repository_revision(
        dependency_versions.load_dependency_catalog()
    )
    models = _git_repository(tmp_path / "models")
    catalogue_commit = _head(models)
    _git(models, "tag", catalogue_ref)
    _commit(models, "later")

    simulation_models = prepare(
        bundle,
        args={defs.MODELS_GIT_PATH: str(models), defs.MODELS_GIT_REVISION: None},
    ).result["provenance"]["simulation_models"]

    assert simulation_models == {
        "path": str(models),
        "requested_revision": catalogue_ref,
        "resolved_commit": catalogue_commit,
        "checkout_head_matches": False,
        "reason": None,
    }


def test_unresolvable_revision_records_null_commit_with_reason(bundle, tmp_path):
    models = _git_repository(tmp_path / "models")

    simulation_models = prepare(
        bundle,
        args={defs.MODELS_GIT_PATH: str(models), defs.MODELS_GIT_REVISION: "no-such-ref"},
    ).result["provenance"]["simulation_models"]

    assert simulation_models["requested_revision"] == "no-such-ref"
    assert simulation_models["resolved_commit"] is None
    assert simulation_models["checkout_head_matches"] is None
    assert simulation_models["reason"].startswith("Cannot resolve Git revision 'no-such-ref'")


def test_prepare_test_records_null_provenance_with_reasons(bundle, tmp_path):
    models = tmp_path / "not-a-checkout"
    models.mkdir()
    image = tmp_path / "missing.sif"
    _write_runtime(bundle, str(image))

    provenance = prepare(bundle, args={defs.MODELS_GIT_PATH: str(models)}).result["provenance"]

    assert provenance["simulation_models"]["resolved_commit"] is None
    assert provenance["simulation_models"]["checkout_head_matches"] is None
    assert provenance["simulation_models"]["reason"].startswith("Cannot resolve Git revision")
    assert provenance["container_image"]["sha256"] is None
    assert "Cannot read container image" in provenance["container_image"]["reason"]


def test_prepare_test_records_no_model_or_container_provenance(bundle):
    provenance = prepare(bundle).result["provenance"]

    assert provenance["simulation_models"] == {
        "path": None,
        "requested_revision": None,
        "resolved_commit": None,
        "checkout_head_matches": None,
        "reason": "No simulation_models_git_path configured.",
    }
    assert provenance["container_image"] == {
        "path": None,
        "sha256": None,
        "reason": "No container image (host execution).",
    }


def test_git_head_requires_checkout_top_level(tmp_path):
    repository = _git_repository(tmp_path / "repository")
    (repository / "subdirectory").mkdir()

    revision, reason = execution._git_head(repository)
    assert revision == _head(repository)
    assert reason is None

    revision, reason = execution._git_head(repository / "subdirectory")
    assert revision is None
    assert "is not the top level of a Git checkout" in reason


def test_git_head_reports_missing_git_executable(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))

    revision, reason = execution._git_head(tmp_path)

    assert revision is None
    assert reason.startswith("Cannot resolve the Git revision")


def test_image_digest_skips_non_sif_images(tmp_path):
    digest, reason = execution._image_digest(str(tmp_path / "image:tag"))

    assert digest is None
    assert reason.startswith("Container image is not a .sif file")


def test_simtools_commit_from_direct_url(monkeypatch):
    commit = "a" * 40

    class Distribution:
        @staticmethod
        def read_text(name):
            assert name == "direct_url.json"
            return f'{{"vcs_info": {{"commit_id": "{commit}"}}}}'

    monkeypatch.setattr(metadata, "distribution", lambda _name: Distribution)

    assert execution._simtools_commit() == commit


@pytest.mark.parametrize(
    "direct_url",
    ["not json", "[]", '{"vcs_info": {"commit_id": "not-a-revision"}}'],
)
def test_simtools_commit_falls_back_to_checkout_for_unusable_direct_url(
    simtools_checkout, monkeypatch, direct_url
):
    class Distribution:
        @staticmethod
        def read_text(_name):
            return direct_url

    monkeypatch.setattr(metadata, "distribution", lambda _name: Distribution)

    assert execution._simtools_commit() == _head(simtools_checkout)


def test_simtools_commit_falls_back_to_checkout_without_package_metadata(
    simtools_checkout, monkeypatch
):
    def missing(_name):
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(metadata, "distribution", missing)

    assert execution._simtools_commit() == _head(simtools_checkout)


def test_simtools_commit_is_none_outside_a_git_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "unpacked"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text("[project]\nname = 'simtools'\n", encoding=UTF_8)
    monkeypatch.setattr(
        execution,
        "__file__",
        str(checkout / "src" / "simtools" / "science_tests" / "execution.py"),
    )

    def missing(_name):
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(metadata, "distribution", missing)

    assert execution._simtools_commit() is None


def test_simtools_commit_ignores_git_repository_without_simtools_project(tmp_path, monkeypatch):
    checkout = _git_repository(tmp_path / "other-project")
    monkeypatch.setattr(
        execution,
        "__file__",
        str(checkout / "src" / "simtools" / "science_tests" / "execution.py"),
    )

    def missing(_name):
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(metadata, "distribution", missing)

    assert execution._simtools_commit() is None


def test_resume_release_restricts_submission(bundle, successful_workflow):
    test = prepare(bundle, args={"resume_release": True})
    test.definition[PRODUCES_PRODUCTION] = True
    with pytest.raises(ValueError, match="asynchronous production grids with a backend from"):
        execution._prepare_resumption(test)
    application = test.workflow[APPLICATIONS][0]
    application[APPLICATION] = "simtools-simulate-prod"
    application[CONFIGURATION].update(backend=HTCONDOR, job_grid_file="grid.ecsv")
    execution.run_test(test, "run")
    assert application[CONFIGURATION]["resume_submission"]
    assert test.result[STATUS] == "pass"
    assert test.result["execution"] == SUBMITTED


def test_collection_wait_timeout(bundle, mocker):
    test = prepare(bundle, args={"resume_release": True})
    directory = Path(test.replacements[defs.CANDIDATE_SITE_PATH]) / "htcondor-1"
    directory.mkdir(parents=True)
    data = {
        "backend": "htcondor",
        "work_dir": str(directory),
        "job_ids": ["job"],
        "scheduler_id": 1,
        "process_ids": {"job": 0},
        "metadata": {"state": SUBMITTED},
    }
    (directory / "submission.json").write_text(json.dumps(data), encoding=UTF_8)
    scheduler = mocker.Mock()
    scheduler.Schedd.return_value.query.return_value = [{"ProcId": 0, "JobStatus": 2}]
    mocker.patch.dict("sys.modules", {"htcondor2": scheduler})
    clock = mocker.patch.object(execution, "time")
    clock.monotonic.side_effect = [0, 60, 86401]
    result = execution._collect(test, recover=False)
    assert result[STATUS] == PENDING
    assert "Wait limit" in result["reason"]
    clock.sleep.assert_called_once_with(60)


@pytest.mark.parametrize(("state", "expected"), [("completed", "reused"), (SUBMITTED, SUBMITTED)])
def test_resumed_submission_recognizes_completed_production(
    bundle, successful_workflow, state, expected
):
    test = prepare(bundle, args={"resume_release": True})
    test.definition[PRODUCES_PRODUCTION] = True
    test.workflow[APPLICATIONS] = [
        {
            APPLICATION: "simtools-simulate-prod",
            CONFIGURATION: {"backend": "htcondor", "job_grid_file": "grid.yml"},
        }
    ]
    directory = execution.production_directory(test.definition, test.replacements)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / execution.SUBMISSION_FILE).write_text(
        json.dumps({"metadata": {"state": state}}), encoding=UTF_8
    )
    execution.run_test(test, RUN_ID)
    assert test.result["execution"] == expected
    assert len(successful_workflow) == 1


def test_prepare_test_gives_no_simulation_software_to_analysis(bundle):
    bundle.release["configuration_overrides"] = {
        DERIVE: {"simulation_software": ["obdeect_camera"], FIGURE_FORMAT: ["pdf"]}
    }
    write_workflow(
        bundle,
        WORKFLOW_YML,
        {APPLICATION: "simtools-simulate-pedestals", CONFIGURATION: {}},
        {APPLICATION: "simtools-analyze-pedestals", CONFIGURATION: {}},
    )

    simulation, analysis = prepare(bundle).workflow[APPLICATIONS]

    assert simulation[CONFIGURATION]["simulation_software"] == ["obdeect_camera"]
    assert "simulation_software" not in analysis[CONFIGURATION]
    assert analysis[CONFIGURATION][FIGURE_FORMAT] == ["pdf"]
