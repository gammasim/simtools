"""Set up and run the science tests of one release."""

import logging
import re
from dataclasses import replace
from pathlib import Path

import yaml
from packaging.version import Version

from simtools.production_configuration.jobs_io import read_job_grid
from simtools.runtime.provenance import runtime_software
from simtools.science_tests import definitions as defs
from simtools.science_tests.acceptance import UNDERPOWERED, evaluate_products, matched_files
from simtools.science_tests.comparison_policy import (
    apply_policy,
    lacks_reference,
    reference_bundles,
    test_bundle,
    validate_comparisons,
)
from simtools.science_tests.execution import (
    PASSED,
    execute_tests,
    log_planned,
    missing_reference,
    prepare_test,
    selected_telescopes,
)
from simtools.science_tests.preflight import (
    check_declared_axis,
    check_scheduler_access,
    provenance_from_release,
    run_worker_canary,
    validate_context_paths,
)
from simtools.science_tests.reports import release_summary, write_summary
from simtools.utils.general import get_uuid
from simtools.utils.value_conversion import replace_placeholders_recursively

_ENCODING = "utf-8"
_PRODUCES_PRODUCTION = "produces_production"
_FAILED = {"fail", "incomplete", "blocked", UNDERPOWERED}
_STATUS = "status"
_SITES_DIRECTORY = "sites"

logger = logging.getLogger(__name__)


def run_release(
    release_dir,
    *,
    context_file=None,
    template_dir=None,
    sites=None,
    tests=None,
    dry_run=False,
    allow_production=False,
    preflight=False,
    overwrite=False,
    recover_production=False,
    application_args=None,
    flavour=None,
):
    """Validate and run the selected site/test pairs of one release.

    Parameters
    ----------
    release_dir : str or pathlib.Path
        Directory containing release.yml and optional site overrides.
    context_file : str or pathlib.Path or None
        Context with candidate, baseline, and production-configuration paths;
        ``<release_dir>/context.yml`` by default.
    template_dir : str or pathlib.Path or None
        Shared template; discovered above the release directory by default.
    sites, tests : iterable of str or None
        Selected sites and tests; the required tests of each site by default. Dependencies
        selected together run first; otherwise their products must already exist.
    dry_run : bool
        Validate the complete selection without writes or execution.
    allow_production : bool
        Permit explicitly selected production tests after grid review.
    preflight : bool
        Check host paths and run one worker-side canary per site before production.
    overwrite : bool
        Rebuild derived products and archive failed, finished productions for a retry.
    recover_production : bool
        Resubmit only failed jobs from finished science-test productions.
    application_args : dict or None
        Common runner arguments. Set resume_release to resolve prerequisites,
        require reviewed production grids and wait for collection.
    flavour : str or None
        Release flavour to run; required if the release defines flavours.

    Returns
    -------
    dict
        Release summary with the result of every required site/test pair.

    Raises
    ------
    ValueError
        Invalid definitions, context, selection, or production permission.
    RuntimeError
        A selected test failed or is incomplete.
    """
    resume = _resume_requested(release_dir, application_args, overwrite)
    bundle = defs.load_release(release_dir, template_dir, context_file, flavour)
    validate_comparisons(bundle)
    selected_sites = defs.select(sites, bundle.suites, "site")
    selected_tests = None if tests is None else defs.select(tests, bundle.catalogue, "test")
    pairs = [
        (site, test_id)
        for site in selected_sites
        for test_id in _site_tests(bundle, site, selected_tests, resume)
    ]
    production = _authorize(bundle, pairs, selected_tests, dry_run, allow_production, resume)
    _validate_contexts(bundle, {test_id for _, test_id in pairs})
    software = {}
    for reference in (bundle, *reference_bundles(bundle).values()):
        _check_declared_axis(reference, software)
    preflight_bundle = bundle
    bundle = _apply_run_label(bundle, (application_args or {}).get("run_label"))
    application_args = defs.model_source_arguments(application_args, bundle)
    run_id = get_uuid()
    prepared = [
        prepare_test(test_bundle(bundle, test_id), site, test_id, application_args, run_id)
        for site, test_id in pairs
    ]
    if resume:
        _validate_resume(bundle, prepared, preflight_bundle.context)
    if dry_run:
        for test in prepared:
            log_planned(test)
        results = [test.result for test in prepared]
    else:
        if production:
            check_scheduler_access(
                test for test in prepared if test.definition.get(_PRODUCES_PRODUCTION)
            )
            _preflight(preflight_bundle, prepared, preflight or resume)
        results = _run_prepared(bundle, prepared, run_id, overwrite, recover_production, resume)
    model_source = {
        key: str(application_args[key])
        for key in defs.MODEL_SOURCE_KEYS
        if application_args.get(key) is not None
    }
    summary = release_summary(
        bundle, results, dry_run, defs.campaign_signature(bundle, model_source)
    )
    if not dry_run:
        summary["software"] = _runtime_software(
            bundle.context.get(defs.CONTAINER_IMAGE_PATH), software
        )
        write_summary(defs.runner_path(bundle, bundle.flavour), summary)
    failed = _FAILED | {"pending"} if resume else _FAILED
    failures = [result for result in results if result[_STATUS] in failed]
    if failures:
        details = "; ".join(
            f"{r['id']}: {r.get('error') or r.get('reason') or r[_STATUS]}" for r in failures
        )
        raise RuntimeError(f"Science tests failed: {details}")
    return summary


def _validate_contexts(bundle, test_ids):
    """Check the paths of each selected test with its own reference."""
    for test_id in sorted(test_ids):
        definition = defs.test_definition(bundle, test_id)
        uses_reference = definition["uses_baseline"] and not lacks_reference(definition)
        defs.validate_context(test_bundle(bundle, test_id), uses_reference)


def _resume_requested(release_dir, application_args, overwrite):
    """Reject ambiguous paths and incompatible modes before resolving templates."""
    if not str(release_dir).strip():
        raise ValueError("--release_dir requires a non-empty path.")
    resume = (application_args or {}).get("resume_release", False)
    if resume and overwrite:
        raise ValueError("--resume_release cannot be combined with --overwrite.")
    return resume


def _authorize(bundle, pairs, selected, dry_run, allow, resume):
    """Require explicit approval before any production, including implicit dependencies."""
    production = {name for _, name in pairs if bundle.catalogue[name].get(_PRODUCES_PRODUCTION)}
    if production and not dry_run and not (allow and (resume or production <= set(selected or []))):
        raise ValueError(
            f"Select production tests {sorted(production)} explicitly with --test or "
            "use --resume_release, with --allow_production after reviewing the generated grid."
        )
    return production


def _run_prepared(bundle, prepared, run_id, overwrite, recover, resume):
    """Keep reviewed grids immutable while running the rest of the dependency graph."""
    reused = []
    remaining = []
    for test in prepared:
        if resume and _reuses_products(test):
            evaluated = evaluate_products(test.definition, test.replacements)
            reused.append(
                test.result
                | apply_policy(evaluated, test.definition["comparison"])
                | {"execution": "reused"}
            )
        else:
            remaining.append(test)
    return reused + execute_tests(remaining, bundle.catalogue, run_id, overwrite, recover)


def _reuses_products(test):
    """Return whether a resumed test is evaluated from its products instead of executed.

    Production inputs are kept, except for a comparison without reference: it is reported
    ``no_reference`` as in a normal run.
    """
    return bool(
        test.definition.get("affects_production")
        and not lacks_reference(test.definition)
        and not missing_reference(test)
    )


def _validate_resume(bundle, prepared, context):
    """Collect host-side errors for every site before any worker is submitted."""
    errors = []
    try:
        validate_context_paths(context)
    except ValueError as exc:
        errors.append(str(exc))
    for test in prepared:
        try:
            _validate_inputs(bundle, test)
        except (OSError, ValueError) as exc:
            errors.append(f"{test.result['id']}: {exc}")
    if errors:
        raise ValueError("Release preflight failed:\n- " + "\n- ".join(errors))


def _validate_inputs(bundle, test):
    """Require baseline products, immutable reviewed grids and resolvable inputs."""
    absent = bundle.flavour and missing_reference(test)
    if not lacks_reference(test.definition) and not absent:
        _check_baseline_products(bundle, test)
    if _reuses_products(test):
        checked = evaluate_products(test.definition, test.replacements)
        if checked[_STATUS] not in PASSED:
            raise ValueError(checked["reason"])
    if not test.definition.get(_PRODUCES_PRODUCTION):
        return
    _validate_runtime(bundle.release, test.result)
    for runtime in test.result.get("additional_runtimes", []):
        _validate_runtime(bundle.release, runtime)
    for application in test.workflow["applications"]:
        path = application["configuration"]["job_grid_file"]
        rows, metadata = read_job_grid(path)
        _validate_grid(bundle.release, test.site, path, rows, metadata)


def _check_baseline_products(bundle, test):
    """Check site products and every telescope required by a bias scan.

    A flavoured release may lack the baseline products of a telescope; the comparison reports
    that telescope as ``no_reference``.
    """
    for pattern in test.definition.get("requires", []):
        if "__SCIENCE_BASELINE" in pattern:
            _check_baseline_pattern(bundle, test, pattern)


def _check_baseline_pattern(bundle, test, pattern):
    """Check one baseline product pattern, per selected telescope for a bias scan."""
    expanded = replace_placeholders_recursively(pattern, test.replacements)
    telescopes = selected_telescopes(bundle.suites[test.site], test.test_id)
    if "/bias_curves/*/" not in pattern or not telescopes:
        matched_files(expanded)
        return
    for telescope in telescopes:
        path = expanded.replace("/bias_curves/*/", f"/bias_curves/{telescope}/")
        try:
            matched_files(path)
        except ValueError:
            if not bundle.flavour:
                raise


def _validate_runtime(release, result):
    """Check a readable image, matching runtime and resolvable model source."""
    provenance = result["provenance"]
    image = provenance["container_image"]
    if not image["sha256"]:
        raise ValueError(f"Cannot verify production image: {image['reason']}")
    models = provenance["simulation_models"]
    version = release.get("simtools_version")
    runtime = result["dependency_compatibility"]["target_simtools"]
    if version and not _matches_release_version(runtime, version, "Production image"):
        raise ValueError(f"Production image runs simtools {runtime}, expected {version}.")
    revision = release.get(defs.MODELS_GIT_REVISION)
    if revision and (models["requested_revision"] != revision or not models["resolved_commit"]):
        raise ValueError(f"Cannot verify model revision {revision}: {models['reason']}")


def _matches_release_version(observed, expected, source):
    """Return whether simtools ``observed`` may produce release ``expected``.

    Untagged builds made before the release tag (local, development or post-release versions
    of the previous minor release) are accepted with a warning.
    """
    observed_version, expected_version = Version(observed), Version(expected)
    if observed_version.base_version == expected:
        return True
    untagged = observed_version.local or observed_version.is_devrelease
    untagged = untagged or observed_version.is_postrelease
    previous_minor = (expected_version.major, expected_version.minor - 1)
    if untagged and (observed_version.major, observed_version.minor) == previous_minor:
        logger.warning(
            f"{source} runs untagged simtools {observed}; accepted for release {expected}."
        )
        return True
    return False


def _validate_grid(release, site, path, rows, metadata):
    """Check all submitted rows and the generating software against release declarations."""
    if not rows or metadata.get("site", "").lower() != site.lower():
        raise ValueError(f"Expected a non-empty grid for {site} in {path}.")
    if not release.get(defs.DECLARED_AXIS_KEY):
        return
    expected = provenance_from_release(release)
    ctao = metadata.get("ctao", {})
    software = ctao.get("activity", {}).get("software", {})
    configuration = ctao.get("context", {}).get("application_configuration", {})
    version = software.get("version")
    if version and expected["simtools"]:
        if _matches_release_version(version, expected["simtools"], f"Grid {path}"):
            version = expected["simtools"]
    observed = {
        "simtools": Version(version).base_version if version else None,
        "models_revision": configuration.get("arguments", {}).get(defs.MODELS_GIT_REVISION),
        "simulation_software": metadata.get("simulation_software"),
    }
    for index, row in enumerate(rows, start=1):
        observed["model_version"] = row.get("model_version")
        observed["interaction_model"] = (
            f"{row.get('corsika_he_interaction')}/{row.get('corsika_le_interaction')}"
        )
        for axis, value in observed.items():
            if expected[axis] != value:
                raise ValueError(
                    f"{path} row {index}: {axis} is {value!r}, expected {expected[axis]!r}. "
                    "Regenerate and review the grid before submission."
                )


def _runtime_software(image, cache):
    """Return the software versions of a runtime image, reading each image once."""
    key = str(image) if image else None
    if key not in cache:
        cache[key] = runtime_software(image)
    return cache[key]


def _check_declared_axis(bundle, software):
    """Check a release that declares ``declared_axis`` against its baseline release.

    The baseline ``release.yml`` is read from the sibling version directory of the release,
    ``<versions>/<baseline>/<release directory name>/release.yml``. Simulation-software
    versions are read from the candidate image and the baseline image
    (``__SCIENCE_BASELINE_IMAGE_PATH__``), or from the host installation when neither is
    configured. They are unknown for a baseline without image when the candidate has one.
    A reference flavour shares the image of its release.
    """
    if bundle.release.get(defs.DECLARED_AXIS_KEY) is None:
        return
    if bundle.flavour and not bundle.context.get(defs.BASELINE_PATH):
        return
    candidate_image = bundle.context.get(defs.CONTAINER_IMAGE_PATH)
    candidate = _runtime_software(candidate_image, software)
    if bundle.reference_flavour:
        release = defs.load_yaml(bundle.release_dir / defs.RELEASE_FILE)
        reference = defs.merge_flavour(release, bundle.reference_flavour)
        check_declared_axis(bundle.release, reference, candidate, candidate)
        return
    baseline_dir = defs.baseline_release_dir(bundle)
    if baseline_dir is None:
        raise ValueError(f"A release with {defs.DECLARED_AXIS_KEY} requires a baseline release.")
    baseline = defs.load_yaml(baseline_dir / defs.RELEASE_FILE)
    defs.validate_config(baseline, "release.schema.yml")
    if bundle.flavour in baseline.get("flavours", {}):
        baseline = defs.merge_flavour(baseline, bundle.flavour)
    baseline_image = bundle.context.get(defs.BASELINE_IMAGE_PATH)
    baseline_software = {}
    if baseline_image or not candidate_image:
        baseline_software = _runtime_software(baseline_image, software)
    check_declared_axis(bundle.release, baseline, candidate, baseline_software)


def _apply_run_label(bundle, label):
    """Redirect release reports and candidate products to ``variants/<label>``."""
    if label is None:
        return bundle
    if not isinstance(label, str) or not defs.VALID_NAME.fullmatch(label):
        raise ValueError(f"run_label must be a filename-safe label: {label!r}")
    candidate_path = Path(bundle.context[defs.CANDIDATE_PATH]) / "variants" / label
    labeled = replace(
        bundle,
        release_dir=bundle.release_dir / "variants" / label,
        context=bundle.context | {defs.CANDIDATE_PATH: str(candidate_path)},
    )
    labeled.workflow_release_dir = bundle.release_dir
    return labeled


def _site_tests(bundle, site, selected_tests, resume):
    """Return the selected (or required) tests of a site in dependency order."""
    tests = bundle.suites[site]["required_tests"] if selected_tests is None else selected_tests
    return [
        test_id
        for test_id in defs.dependency_order(tests, bundle.catalogue)
        if resume or test_id in tests
    ]


def _preflight(bundle, prepared, preflight):
    """Check host paths and run one worker canary per site with production tests."""
    if not preflight:
        logger.warning(
            "Production science tests are submitted without --preflight; "
            "host and worker filesystem checks were skipped."
        )
        return
    validate_context_paths(bundle.context)
    canaries = {}
    for test in prepared:
        if test.definition.get(_PRODUCES_PRODUCTION):
            canaries.setdefault(test.site, test)
    for site, test in canaries.items():
        work_dir = test.work.parents[1] / "preflight" / site
        run_worker_canary(test, bundle.context, work_dir)


def setup_release(
    release_dir,
    template_dir=None,
    context_file=None,
    *,
    baseline_version=None,
    simulation_models_git_revision=None,
):
    """Create a release directory from the shared templates.

    Copies ``release.yml``, all site templates, and the context template, replacing the
    release-label placeholder by the name of the release directory's parent.

    Parameters
    ----------
    release_dir : str or pathlib.Path
        Destination directory.
    template_dir : str or pathlib.Path or None
        Shared template; discovered above the release directory by default.
    context_file : str or pathlib.Path or None
        Context template; ``context.example.yml`` of the template by default.
    baseline_version : str or None
        Baseline release label; also the last component of the baseline context path.
    simulation_models_git_revision : str or None
        Model Git revision recorded in the release definition.

    Returns
    -------
    pathlib.Path
        Created release directory.
    """
    if baseline_version is not None and not defs.VALID_NAME.fullmatch(baseline_version):
        raise ValueError(f"baseline_version must be a filename-safe label: {baseline_version!r}")
    release_dir = Path(release_dir).resolve()
    template_dir = defs.resolve_template_dir(release_dir, template_dir)
    release_label = release_dir.parent.name
    if not defs.VALID_NAME.fullmatch(release_label):
        release_label = "candidate"
    site_templates = template_dir / _SITES_DIRECTORY
    sites = sorted(site_templates.glob("*.yml"))
    if not sites:
        raise FileNotFoundError(f"Science-test site templates not found: {site_templates}")
    files = {release_dir / defs.RELEASE_FILE: template_dir / defs.RELEASE_FILE}
    files |= {release_dir / _SITES_DIRECTORY / site.name: site for site in sites}
    files[release_dir / defs.CONTEXT_FILE] = (
        Path(context_file) if context_file else template_dir / "context.example.yml"
    )
    existing = [str(target) for target in files if target.exists()]
    if existing:
        raise FileExistsError(f"Science-test setup files already exist: {', '.join(existing)}")
    missing = [str(source) for source in files.values() if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"Science-test setup templates not found: {', '.join(missing)}")
    overrides = {
        defs.RELEASE_FILE: {
            "baseline": baseline_version,
            defs.MODELS_GIT_REVISION: simulation_models_git_revision,
        },
        defs.CONTEXT_FILE: {defs.BASELINE_PATH: baseline_version},
    }
    rendered = {
        target: _render(source, release_label, overrides.get(target.name, {}))
        for target, source in files.items()
    }
    for target, contents in rendered.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding=_ENCODING)
    logger.info("Created science-test setup in %s", release_dir)
    logger.info("Edit %s and review %s before the dry run.", defs.CONTEXT_FILE, defs.RELEASE_FILE)
    return release_dir


def _render(source, release_label, overrides):
    """Return a template with the release label and the given top-level values replaced.

    Lines are replaced in place to keep template comments. The baseline context path keeps
    its parent directory and replaces only the release directory name.
    """
    contents = source.read_text(encoding=_ENCODING).replace(defs.RELEASE_LABEL, release_label)
    for key, value in overrides.items():
        if value is None:
            continue
        if key == defs.BASELINE_PATH:
            baseline = (yaml.safe_load(contents) or {}).get(key)
            if not baseline:
                raise ValueError(f"Setup context requires {key} to set the baseline.")
            value = str(Path(baseline).parent / value)
        line = yaml.safe_dump({key: value}, sort_keys=False).rstrip()
        pattern = rf"^{re.escape(key)}:.*$"
        if re.search(pattern, contents, flags=re.MULTILINE):
            contents = re.sub(pattern, lambda _match, line=line: line, contents, flags=re.MULTILINE)
        else:
            contents = f"{contents.rstrip()}\n{line}\n"
    return contents if contents.startswith("---") else f"---\n{contents}"
