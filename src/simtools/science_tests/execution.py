"""Prepare and execute science-test workflows for one site.

A workflow is resolved from its template: applications referencing the telescope
placeholder are repeated for each telescope of the site, placeholders are replaced, release
configuration overrides are applied, and the shared runtime environment is added. The
effective workflow is written to the test's work directory and executed from there.
"""

import copy
import functools
import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import yaml

from simtools.constants import SCHEMA_PATH
from simtools.data_model import schema
from simtools.io.ascii_handler import to_builtin
from simtools.job_execution.backends.registry import backends_with, get_backend
from simtools.model_repository import dependency_versions
from simtools.production_configuration.comparison import validate_comparison_inputs
from simtools.production_configuration.compatibility import preview
from simtools.production_configuration.production_file_selection import normalize_for_comparison
from simtools.production_configuration.trigger_histograms import validate_derived_workflow
from simtools.science_tests import definitions as defs
from simtools.science_tests.acceptance import evaluate_products, matched_files
from simtools.science_tests.comparison_policy import (
    ACCEPTANCE_KEY,
    ADVISORY,
    NO_REFERENCE,
    REFERENCE_CREATED,
    apply_policy,
    lacks_reference,
)
from simtools.science_tests.flasher_scan import expand as expand_flasher_scan
from simtools.science_tests.production import (
    SUBMISSION_FILE,
    archive_failed_production,
    check_inputs,
    collect_production,
    production_directory,
)
from simtools.science_tests.reports import write_test_report
from simtools.utils import names
from simtools.utils.value_conversion import replace_placeholders_recursively
from simtools.version import __version__, is_valid_revision
from simtools.workflows.simtools_runner import (
    apply_execution_overrides,
    get_explicit_env_file,
    model_source_options,
    resolve_nested_configuration_files,
    run_applications,
)

EXECUTION_LOG = "execution.log"
WORKFLOW_RECORD = "workflow.yml"
STATUS = "status"
PASSED = {"pass", "warn", ADVISORY, NO_REFERENCE, REFERENCE_CREATED}
# A test without reference creates no products, so it cannot satisfy a dependency.
_DEPENDENCY_PASSED = PASSED - {NO_REFERENCE}
_APPLICATIONS = "applications"
_CONFIGURATION = "configuration"
_RUNTIME_ENVIRONMENT = "runtime_environment"
_IGNORE_RUNTIME = "ignore_runtime_environment"
_DERIVED_OUTPUT = "derived_output"
_PRODUCES_PRODUCTION = "produces_production"
_EXECUTION = "execution"
_REASON = "reason"
_TELESCOPES_KEY = "camera_telescopes"
_TEST_TELESCOPES_KEY = "test_telescopes"
_WORKFLOW_PATH = "workflow_path"
_LOG_FILE = "log_file"
_PROVENANCE_PATH = "provenance_path"
_WORKFLOW = "workflow"
_BASELINE = "baseline"
_COMPARISON = "comparison"
_RUNTIME = "runtime"
_OUTPUT_PATHS = "output_paths"
_PLANNED = "planned"
_COLLECT_PRODUCTION = "collect_production"
_PENDING = "pending"
_SUBMITTED = "submitted"
_IMAGE = "image"
# Settings that change on every execution and do not invalidate derived products.
_PER_EXECUTION_SETTINGS = {"activity_id", "disable_log_file", "label"}
_DIGEST_CHUNK_BYTES = 1024 * 1024

logger = logging.getLogger(__name__)


@dataclass
class PreparedTest:
    """Resolved workflow and planned result of one site/test pair."""

    site: str
    test_id: str
    definition: dict
    replacements: dict
    args: dict
    workflow: dict
    work: Path
    report_root: Path
    result: dict
    flavour: str | None = None


def prepare_test(bundle, site, test_id, application_args, run_id):
    """Resolve one site/test workflow without executing it.

    Parameters
    ----------
    bundle : ReleaseDefinition
        Release definitions.
    site, test_id : str
        Site and test names.
    application_args : dict
        Runner arguments including the model source.
    run_id : str
        Identifier shared by all tests of one runner call.

    Returns
    -------
    PreparedTest
        Prepared test with its planned result.
    """
    definition = defs.test_definition(bundle, test_id)
    if site not in definition["sites"]:
        raise ValueError(f"Test {test_id!r} does not support site {site!r}.")
    work = defs.candidate_path(bundle) / "work" / "science-tests" / site / test_id
    workflow_path = definition[_WORKFLOW_PATH]
    replacements = defs.site_replacements(bundle, site, work) | {
        defs.CONFIG_DIRECTORY: str(workflow_path.parent.resolve())
    }
    args = {
        _IGNORE_RUNTIME: False,
        "ignore_existing_parameter_version": False,
        **application_args,
        "steps": None,
        _LOG_FILE: str(work / EXECUTION_LOG),
        _PROVENANCE_PATH: str(work / WORKFLOW_RECORD),
    }
    workflow = _resolve_workflow(bundle, site, test_id, definition, replacements, args)
    runtime = None if args[_IGNORE_RUNTIME] else workflow.get(_RUNTIME_ENVIRONMENT)
    image = runtime.get(_IMAGE) if runtime else None
    inputs = _runtime_inputs(definition, workflow[_APPLICATIONS], args, replacements, image)
    output_paths = [app[_CONFIGURATION].get("output_path") for app in workflow[_APPLICATIONS]]
    result = {
        "id": f"{test_id}.{site}",
        "test": test_id,
        "site": site,
        _WORKFLOW: str(definition[_WORKFLOW]),
        _BASELINE: bundle.release.get(_BASELINE),
        "candidate": bundle.release["release_label"],
        _COMPARISON: definition[_COMPARISON],
        "execution_provenance": str(work),
        "report": None,
        "run_id": run_id,
        _RUNTIME: _runtime_description(runtime),
        "software": {
            "simtools": __version__,
            "simulation_models": args.get(defs.MODELS_GIT_REVISION),
        },
        **inputs,
        _OUTPUT_PATHS: list(dict.fromkeys(filter(None, output_paths)))
        or [replacements[defs.CANDIDATE_SITE_PATH]],
        _EXECUTION: _PLANNED,
        STATUS: _PLANNED,
    }
    return PreparedTest(
        site=site,
        test_id=test_id,
        definition=definition,
        replacements=replacements,
        args=args,
        workflow=workflow,
        work=work,
        report_root=defs.runner_path(bundle, bundle.flavour) / site / test_id,
        result=result,
        flavour=bundle.flavour,
    )


def execute_tests(tests, catalogue, run_id, overwrite=False, recover_production=False):
    """Execute prepared tests in order, blocking tests whose selected dependencies failed.

    Parameters
    ----------
    tests : list of PreparedTest
        Prepared tests in dependency order.
    catalogue : dict
        Test definitions by name.
    run_id : str
        Identifier used for archives.
    overwrite : bool
        Rebuild derived products and allow retrying failed productions.

    Returns
    -------
    list of dict
        Test results.
    """
    results = []
    for test in tests:
        result = test.result
        if lacks_reference(test.definition):
            reason = "The release declares that no reference exists for this comparison."
            results.append(_without_reference(result, reason))
            continue
        upstream = {
            f"{name}.{test.site}" for name in defs.dependency_order([test.test_id], catalogue)[:-1]
        }
        upstream_status = {r[STATUS] for r in results if r["id"] in upstream}
        if test.flavour and upstream_status - _DEPENDENCY_PASSED == {NO_REFERENCE}:
            results.append(_without_reference(result, "A dependency has no reference."))
            continue
        if upstream_status - _DEPENDENCY_PASSED:
            waiting = _DEPENDENCY_PASSED | {_SUBMITTED, _PENDING}
            status = _PENDING if upstream_status <= waiting else "blocked"
            results.append(
                result
                | {
                    STATUS: status,
                    _EXECUTION: status,
                    _REASON: "Dependency failed or is not complete.",
                }
            )
            continue
        reason = missing_reference(test)
        if reason and _has_candidate_inputs(test):
            results.append(_without_reference(result, reason))
            continue
        _log_test(result, "Running")
        run_test(test, run_id, overwrite, recover_production)
        results.append(result)
    return results


def missing_reference(test):
    """Return why a flavoured comparison runs without reference products, or None.

    A flavour without a configured baseline has no reference. Missing products of a declared
    reference are tolerated only for an advisory comparison: a required comparison returns
    None, runs, and is incomplete without its evidence. Releases without flavours require
    their reference products.

    Parameters
    ----------
    test : PreparedTest
        Prepared test.

    Returns
    -------
    str or None
        Reason for the ``no_reference`` status.
    """
    if not test.flavour or not test.definition["uses_baseline"]:
        return None
    if defs.BASELINE_PATH not in test.replacements:
        return f"No baseline is configured for flavour {test.flavour}."
    if test.definition[_COMPARISON].get(ACCEPTANCE_KEY) != ADVISORY:
        return None
    for pattern in test.definition.get("requires", []):
        if "__SCIENCE_BASELINE" in pattern:
            try:
                matched_files(replace_placeholders_recursively(pattern, test.replacements))
            except ValueError as exc:
                return str(exc)
    return None


def _has_candidate_inputs(test):
    """Return whether the required candidate-side products exist."""
    try:
        for pattern in test.definition.get("requires", []):
            if "__SCIENCE_BASELINE" not in pattern:
                matched_files(replace_placeholders_recursively(pattern, test.replacements))
    except ValueError:
        return False
    return True


def _without_reference(result, reason):
    """Record a comparison that is not run for lack of a reference."""
    result.update({STATUS: NO_REFERENCE, _EXECUTION: "not_run", _REASON: reason})
    logger.info("%s: %s %s", result["id"], NO_REFERENCE, reason)
    return result


def run_test(test, run_id, overwrite=False, recover_production=False):
    """Execute one prepared test, evaluate its products, and publish its report.

    Parameters
    ----------
    test : PreparedTest
        Prepared test.
    run_id : str
        Identifier used for archives.
    overwrite : bool
        Rebuild derived products and allow retrying failed productions.
    """
    definition, replacements, result = test.definition, test.replacements, test.result
    result.update({_EXECUTION: "completed", STATUS: "pass"})
    try:
        if overwrite and definition.get(_PRODUCES_PRODUCTION):
            archive_failed_production(
                definition, replacements, run_id, (test.work, test.report_root)
            )
        if definition.get(_PRODUCES_PRODUCTION) and test.args.get("resume_release"):
            _prepare_resumption(test)
            definition = definition | {_PRODUCES_PRODUCTION: False}
        check_inputs(definition, replacements)
        validate_comparison_inputs(
            test.workflow[_APPLICATIONS],
            [replacements[defs.CANDIDATE_SITE_PATH], replacements[defs.BASELINE_SITE_PATH]],
        )
        previous = _completed_submissions(test)
        evaluated = _execute(test, overwrite, recover_production)
        if previous and evaluated[STATUS] in PASSED and previous == _completed_submissions(test):
            evaluated[_EXECUTION] = "reused"
            if test.definition.get(_PRODUCES_PRODUCTION):
                evaluated[_REASON] = "Reused completed production."
        result.update(apply_policy(evaluated, definition[_COMPARISON]))
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        result.update(status="incomplete", execution="failed", error=str(exc))
    write_test_report(
        test.work,
        test.report_root,
        result,
        definition.get("publish_report", True),
    )
    logger.info("%s: %s %s", result["id"], result[STATUS], result.get(_REASON, ""))


def log_planned(test):
    """Log the runtime and output paths of a planned test."""
    _log_test(test.result, "Planned")


def _log_test(result, action):
    logger.info("%s science test: %s", action, result["id"])
    logger.info("  Runtime: %s", result[_RUNTIME])
    logger.info("  Output: %s", ", ".join(result[_OUTPUT_PATHS]))


def _completed_submissions(test):
    """Identify completed manifests before and after submission plan reconciliation."""
    if not test.args.get("resume_release") or not (
        test.definition.get(_PRODUCES_PRODUCTION) or test.definition.get(_COLLECT_PRODUCTION)
    ):
        return {}
    directory = production_directory(test.definition, test.replacements)
    manifests = {}
    for path in directory.rglob(SUBMISSION_FILE):
        data = path.read_bytes()
        if json.loads(data).get("metadata", {}).get("state") != "completed":
            return {}
        manifests[path] = hashlib.sha256(data).hexdigest()
    return manifests


def _prepare_resumption(test):
    """Delegate duplicate protection to the persistent per-grid submission plan."""
    for application in test.workflow[_APPLICATIONS]:
        config = application[_CONFIGURATION]
        if (
            application["application"] != "simtools-simulate-prod"
            or not get_backend(config.get("backend", "local")).supports_resume
            or not config.get("job_grid_file")
            or config.get("wait")
        ):
            resumable = ", ".join(backends_with("supports_resume"))
            raise ValueError(
                "Resumption requires asynchronous production grids with a backend from: "
                f"{resumable}."
            )
        config["resume_submission"] = True


def _collect(test, recover):
    """Poll a resumed production until completion or the release wait deadline."""
    deadline = time.monotonic() + 86400
    while True:
        result = collect_production(test.definition, test.replacements, recover=recover)
        if result.get(STATUS) != _PENDING or not test.args.get("resume_release"):
            return result
        if time.monotonic() >= deadline:
            return result | {_REASON: "Wait limit reached. Resume to continue collection."}
        logger.info("Waiting for production jobs for %s", test.test_id)
        time.sleep(60)


def _execute(test, overwrite, recover_production=False):
    """Collect, reuse, or execute the workflow and return its evaluated status."""
    definition, replacements, args = test.definition, test.replacements, test.args
    if definition.get(_COLLECT_PRODUCTION):
        collected = _collect(test, recover_production)
        if collected.get(STATUS) == _PENDING:
            return collected
        return evaluate_products(definition, replacements) | collected
    if not overwrite and _reusable_derived_product(test):
        return evaluate_products(definition, replacements) | {
            _EXECUTION: "reused",
            _REASON: "Reused complete derived products; use --overwrite to rebuild them.",
        }
    if definition.get(_DERIVED_OUTPUT):
        _remove(Path(replace_placeholders_recursively(definition[_DERIVED_OUTPUT], replacements)))
    _remove(test.work)
    args["config_file"] = str(_write_workflow(test.work, test.workflow))
    try:
        with _selected_model_source_environment(args):
            run_applications(args, replacements=replacements)
    finally:
        log_file = Path(args[_LOG_FILE])
        if log_file.is_file():
            test.result["execution_log"] = str(log_file)
    if definition.get(_DERIVED_OUTPUT):
        validate_derived_workflow(test.workflow[_APPLICATIONS])
    evaluated = evaluate_products(definition, replacements)
    if definition.get(_PRODUCES_PRODUCTION):
        return {
            STATUS: "pass" if test.args.get("resume_release") else _SUBMITTED,
            _EXECUTION: _SUBMITTED,
            _REASON: "Jobs submitted. Collection checks job completion and production outputs.",
        }
    return evaluated


def _takes_overrides(definition, application):
    """Return whether configuration overrides apply: in a flasher scan only to the simulation."""
    return (
        not definition.get("expand_flasher_scan")
        or application.get("application") == "simtools-simulate-flasher"
    )


def _overrides_of(definition, application):
    """
    Return the configuration overrides of one application of a test.

    Analysis applications have no simulation chain, so they get no ``simulation_software``.
    """
    overrides = dict(definition["configuration_overrides"])
    if application.get("application", "").startswith("simtools-analyze-"):
        overrides.pop("simulation_software", None)
    return overrides


def _resolve_workflow(bundle, site, test_id, definition, replacements, args):
    """Expand, resolve, override, and validate one test workflow."""
    workflow = defs.load_yaml(definition[_WORKFLOW_PATH])
    telescopes = selected_telescopes(bundle.suites[site], test_id)
    overrides = bundle.suites[site].get("telescope_configuration_overrides", {}).get(test_id, {})
    workflow[_APPLICATIONS] = [
        expanded
        for application in workflow.get(_APPLICATIONS, [])
        for expanded in _expand_telescopes(
            application, telescopes, overrides if _takes_overrides(definition, application) else {}
        )
    ]
    workflow = replace_placeholders_recursively(workflow, replacements)
    allowed_changes = set(bundle.release.get("expected_changes", []))
    for application in workflow[_APPLICATIONS]:
        configuration = application.setdefault(_CONFIGURATION, {})
        if _takes_overrides(definition, application):
            configuration.update(_overrides_of(definition, application))
        if application.get("application") == "simtools-simulate-flasher" and args.get(
            "max_workers"
        ):
            configuration["max_workers"] = args["max_workers"]
        undeclared = set(configuration.get("compare_by", [])) - allowed_changes
        if undeclared:
            raise ValueError(f"Comparison by {sorted(undeclared)} is not in expected_changes.")
    if definition.get("expand_flasher_scan"):
        workflow[_APPLICATIONS] = expand_flasher_scan(workflow[_APPLICATIONS])
    apply_execution_overrides(
        workflow[_APPLICATIONS], args, model_source_options(args), get_explicit_env_file(args)
    )
    production = definition.get(_PRODUCES_PRODUCTION) or definition.get(_COLLECT_PRODUCTION)
    if not production and _RUNTIME_ENVIRONMENT not in workflow:
        runtime = defs.shared_runtime_environment(
            bundle.template_dir, replacements, definition.get("runtime_role")
        )
        if runtime is not None:
            workflow[_RUNTIME_ENVIRONMENT] = runtime
    schema.validate_dict_using_schema(
        workflow, schema_file=SCHEMA_PATH / "application_workflow.metaschema.yml", offline=True
    )
    return workflow


def selected_telescopes(suite, test_id):
    """Return the telescopes a test expands over: its own list if configured, else the site's."""
    camera_telescopes = suite.get(_TELESCOPES_KEY, [])
    selected = suite.get(_TEST_TELESCOPES_KEY, {}).get(test_id)
    if selected is None:
        return camera_telescopes
    unlisted = sorted(set(selected) - set(camera_telescopes))
    if unlisted:
        raise ValueError(
            f"Telescopes {unlisted} in {_TEST_TELESCOPES_KEY}[{test_id!r}] are not in "
            f"{_TELESCOPES_KEY}; add them to {_TELESCOPES_KEY} or remove them from "
            f"{_TEST_TELESCOPES_KEY}."
        )
    return selected


def _expand_telescopes(application, telescopes, overrides):
    """Repeat an application for each telescope if it references the telescope placeholder."""
    if defs.TELESCOPE not in json.dumps(application):
        return [application]
    if not telescopes:
        raise ValueError(f"Workflow uses {defs.TELESCOPE}; set {_TELESCOPES_KEY} for the site.")
    expanded = []
    for telescope in telescopes:
        if overrides and telescope not in overrides:
            raise ValueError(f"Missing telescope configuration override for {telescope}.")
        item = replace_placeholders_recursively(
            application, {defs.TELESCOPE: names.validate_array_element_name(telescope)}
        )
        item.setdefault(_CONFIGURATION, {}).update(overrides.get(telescope, {}))
        expanded.append(item)
    return expanded


def _runtime_description(runtime):
    if runtime is None:
        return "host (no container)"
    return f"{runtime.get('container_engine', 'docker')} (image: {runtime.get(_IMAGE)})"


def _provenance(args, image):
    """Return the simtools, simulation-model and container inputs of a test."""
    digest, digest_reason = _image_digest(image)
    return {
        "simtools": {"version": __version__, "commit": _simtools_commit()},
        "simulation_models": _simulation_models_provenance(args),
        "container_image": {"path": image, "sha256": digest, "reason": digest_reason},
    }


@functools.cache
def _simtools_commit():
    """Return the installed simtools commit, from package metadata or its editable checkout."""
    commit = _installed_direct_url_commit()
    if commit is None:
        checkout = Path(__file__).resolve().parents[3]
        if (checkout / "pyproject.toml").is_file():
            commit, _reason = _git_head(checkout)
    return commit


def _installed_direct_url_commit():
    """Return the commit recorded in the installed package's direct URL metadata."""
    try:
        direct_url = metadata.distribution("simtools").read_text("direct_url.json")
        commit = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    except metadata.PackageNotFoundError, ValueError, AttributeError:
        return None
    return commit if is_valid_revision(commit) else None


def _simulation_models_provenance(args):
    """Return the simulation-model revision a run reads, resolved to a commit in its checkout."""
    filesystem = args.get(defs.MODELS_PATH)
    path = filesystem or args.get(defs.MODELS_GIT_PATH)
    provenance = {
        "path": str(path) if path else None,
        "requested_revision": None,
        "resolved_commit": None,
        "checkout_head_matches": None,
        "reason": None,
    }
    if filesystem:
        return provenance | {"reason": "Filesystem model source has no Git revision."}
    if not path:
        return provenance | {"reason": "No simulation_models_git_path configured."}
    requested = args.get(defs.MODELS_GIT_REVISION) or dependency_versions.model_repository_revision(
        dependency_versions.load_dependency_catalog()
    )
    if not requested:
        return provenance | {
            "reason": "No simulation-model revision configured or in the dependency catalogue."
        }
    commit, reason = _resolve_commit(path, requested)
    if commit is None:
        return provenance | {"requested_revision": requested, "reason": reason}
    head, _reason = _resolve_commit(path, "HEAD")
    return provenance | {
        "requested_revision": requested,
        "resolved_commit": commit,
        "checkout_head_matches": None if head is None else head == commit,
    }


def _resolve_commit(path, ref):
    """Return the full commit a Git ref names in a checkout, or None and a reason."""
    try:
        commit = _git(path, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"Cannot resolve Git revision {ref!r} in {path}: {exc}"
    if not is_valid_revision(commit):
        return None, f"Unexpected Git commit for {ref!r} in {path}: {commit!r}"
    return commit, None


def _git_head(path):
    """Return the HEAD commit of a Git checkout root, or None and a reason."""
    try:
        toplevel = _git(path, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"Cannot resolve the Git revision of {path}: {exc}"
    if Path(toplevel).resolve() != Path(path).resolve():
        return None, f"{path} is not the top level of a Git checkout."
    return _resolve_commit(path, "HEAD")


def _git(path, *arguments):
    """Run a fixed Git query in a directory and return its stripped output."""
    completed = subprocess.run(
        ["git", "-C", str(path), *arguments],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return completed.stdout.strip()


@functools.cache
def _image_digest(image):
    """Return the SHA-256 of a readable .sif image, or None and a reason if not recorded."""
    if not image:
        return None, "No container image (host execution)."
    path = Path(image)
    if path.suffix != ".sif":
        return None, f"Container image is not a .sif file: {image}"
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(_DIGEST_CHUNK_BYTES):
                digest.update(chunk)
    except OSError as exc:
        return None, f"Cannot read container image {image}: {exc}"
    return digest.hexdigest(), None


def _runtime_inputs(definition, applications, args, replacements, image):
    """Preview each resumed application using its own resolved inputs."""
    if definition.get(_PRODUCES_PRODUCTION):
        if not applications:
            raise ValueError("Production requires at least one application.")
        result = _production_runtime(applications[0], args, replacements, image)
        if args.get("resume_release") and len(applications) > 1:
            result["additional_runtimes"] = [
                _production_runtime(app, args, replacements, image) for app in applications[1:]
            ]
        return result
    if definition.get(_COLLECT_PRODUCTION) and applications:
        _, image = _production_inputs(applications[0], args, replacements, image)
    return {"provenance": _provenance(args, image)}


def _production_inputs(application, args, replacements, image):
    """Resolve one application's backend independently of other workflow steps."""
    application = copy.deepcopy(application)
    resolve_nested_configuration_files([application], replacements)
    selected = args | application.get(_CONFIGURATION, {})
    config = selected.get("backend_config")
    if isinstance(config, dict):
        runtime = get_backend(selected.get("backend", "local")).job_runtime(config)
        image = runtime.container_image or image
    return selected, image


def _production_runtime(application, args, replacements, image):
    """Record the same model source and image used for compatibility checks."""
    selected, image = _production_inputs(application, args, replacements, image)
    return {
        "provenance": _provenance(selected, image),
        "dependency_compatibility": preview(
            selected, image or replacements.get(defs.CONTAINER_IMAGE_PATH)
        ),
    }


def _reusable_derived_product(test):
    """Return whether existing derived products were produced with the current settings."""
    definition = test.definition
    if not definition.get(_DERIVED_OUTPUT):
        return False
    output = Path(replace_placeholders_recursively(definition[_DERIVED_OUTPUT], test.replacements))
    if not output.is_dir() or not any(output.iterdir()):
        return False
    try:
        previous = defs.load_yaml(Path(test.args[_PROVENANCE_PATH]))
        if _settings(previous) != _settings(test.workflow):
            raise ValueError("derivation settings changed")
        if previous.get("collection") != test.workflow.get("collection"):
            raise ValueError("collection settings changed")
        validate_derived_workflow(test.workflow[_APPLICATIONS])
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(
            f"Derived products are incomplete or stale ({exc}); rerun with --overwrite."
        ) from exc
    return True


def _settings(workflow):
    """Return application configurations without per-execution bookkeeping."""
    return normalize_for_comparison(
        [
            {
                key: value
                for key, value in app[_CONFIGURATION].items()
                if key not in _PER_EXECUTION_SETTINGS
            }
            for app in workflow[_APPLICATIONS]
        ]
    )


def _write_workflow(work, workflow):
    """Write the effective workflow executed by the runner."""
    work.mkdir(parents=True, exist_ok=True)
    path = work / WORKFLOW_RECORD
    path.write_text(
        yaml.safe_dump(to_builtin(workflow), sort_keys=False, explicit_start=True),
        encoding="utf-8",
    )
    return path


def _remove(path):
    if path.exists():
        shutil.rmtree(path)


@contextmanager
def _selected_model_source_environment(args):
    """Hide the inactive model source of a parent environment file from child applications."""
    inactive = None
    if args.get(defs.MODELS_GIT_PATH):
        inactive = "SIMTOOLS_SIMULATION_MODELS_PATH"
    elif args.get(defs.MODELS_PATH):
        inactive = "SIMTOOLS_SIMULATION_MODELS_GIT_PATH"
    previous = os.environ.get(inactive) if inactive else None
    if inactive:
        os.environ[inactive] = "None"
    try:
        yield
    finally:
        if inactive and previous is None:
            os.environ.pop(inactive, None)
        elif inactive:
            os.environ[inactive] = previous
