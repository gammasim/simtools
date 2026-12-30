"""Read current science-test results without running the campaign."""

import json
from pathlib import Path

from simtools.science_tests import comparison_policy
from simtools.science_tests import definitions as defs
from simtools.science_tests.definitions import VALID_NAME
from simtools.science_tests.reports import SUMMARY_FILE


def _load_summary(release_dir, release_label, campaign_sha256=None, flavour=None):
    """Return a validated summary, or a reason why it cannot establish a verdict.

    The optional campaign digest must come from an independently established campaign
    identity; loading a report does not run preflight or compute that identity.
    """
    path = defs.reports_path(release_dir, flavour) / f"{SUMMARY_FILE}.json"
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None, "Release summary is missing or unreadable."
    if not isinstance(summary, dict) or summary.get("release") != release_label:
        return None, "Release summary identifies a different release."
    if summary.get("dry_run") is not False:
        return None, "Release summary is a dry run or does not declare its run type."
    if campaign_sha256 is not None and summary.get("campaign_sha256") != campaign_sha256:
        return None, "Release summary has a different campaign identity."
    results = summary.get("results")
    if (
        not isinstance(summary.get("qualified"), bool)
        or not isinstance(results, list)
        or not all(isinstance(row, dict) for row in results)
    ):
        return None, "Release summary lacks a valid verdict or current results."
    return summary, None


def current_report(release_dir, result, flavour=None):
    """Return the current report directory, excluding stale or unsafe paths."""
    relative = result.get("report")
    if result.get("status") in (None, "not_run") or not isinstance(relative, str):
        return None
    site, test = result.get("site"), result.get("test")
    if not all(isinstance(part, str) and VALID_NAME.fullmatch(part) for part in (site, test)):
        return None
    report = defs.reports_path("", flavour) / site / test
    expected = Path(release_dir).resolve() / report
    if relative != report.as_posix() or not expected.is_dir():
        return None
    return expected if expected.resolve() == expected else None


def reference_label(bundle, test_id):
    """Use the runner's baseline selection without opening any reference products."""
    return comparison_policy.test_bundle(bundle, test_id).release.get("baseline")


def _snapshot(bundle):
    """Read the recorded campaign only if it matches these release definitions."""
    settings = defs.model_source_arguments({}, bundle)
    source = {
        key: str(settings[key]) for key in defs.MODEL_SOURCE_KEYS if settings.get(key) is not None
    }
    digest = defs.campaign_signature(bundle, source)
    return _load_summary(
        bundle.release_dir, bundle.release["release_label"], digest, bundle.flavour
    )


def row(summary, site, test):
    """Select only a unique current result for the specified site and test."""
    rows = [
        item
        for item in (summary or {}).get("results", [])
        if item.get("site") == site and item.get("test") == test
    ]
    return rows[0] if len(rows) == 1 else {}


def products(directory, test, entity):
    """Find only named products of the requested measurement."""
    if directory is None:
        return ()
    if test == "derive.bias_curves":
        paths = [directory / entity / "bias_curve.ecsv"]
        paths.extend(sorted((directory / entity).glob("*_threshold/*.json")))
    elif test == "compare.atmospheres":
        paths = [directory / "atmosphere_summary.json"]
    elif test == "flasher_dc.scan":
        paths = [directory / "flasher_dc_pixels.ecsv", directory / "flasher_dc_summary.json"]
    elif test == "flasher_response.scan":
        paths = [directory / entity / "flasher_response_summary.ecsv"]
    else:
        paths = [
            directory / name
            for name in (
                "science-comparison.json",
                "comparison_metrics.csv",
                "resource_requirements.json",
                "comparison_inventory.json",
                "comparison_statistics.json",
            )
        ]
    return tuple(p for p in paths if p.is_file() and p.resolve() == p)


def observations(snapshot, site, test, entity, layout):
    """Read one side, retaining why a configured product cannot be used."""
    bundle, summary, reason = snapshot
    if not summary:
        return (), None, reason
    suite = bundle.suites.get(site, {})
    if not suite or (layout and suite.get("array_layout_name") != layout):
        return (), None, "Site or layout unavailable."
    result = row(summary, site, test)
    paths = products(current_report(bundle.release_dir, result, bundle.flavour), test, entity)
    if paths:
        return paths, result.get("run_id"), None
    status = result.get("status", "not_run").replace("_", " ")
    return (), None, f"No current product ({status})."


def load_snapshots(bundle):
    """Keep unavailable references local to the tests that select them."""
    own_label = bundle.release["release_label"]
    snapshots = {own_label: (bundle, *_snapshot(bundle))}
    flavours = {f"{own_label}-{name}": name for name in defs.release_flavours(bundle.release_dir)}
    tests = {
        test
        for suite in bundle.suites.values()
        for test in suite["required_tests"]
        if test.startswith("compare.")
    }
    for test in sorted(tests):
        label = reference_label(bundle, test)
        if not label or label in snapshots:
            continue
        if not VALID_NAME.fullmatch(label):
            raise ValueError(f"Invalid review reference: {label!r}")
        flavour = flavours.get(label)
        directory = bundle.release_dir.parent.parent / label / "science_tests"
        expected = label
        if flavour:
            directory, expected = bundle.release_dir, own_label
        elif bundle.flavour in defs.release_flavours(directory):
            flavour = bundle.flavour
        try:
            other = defs.load_release(directory, bundle.template_dir, flavour=flavour)
            if other.release["release_label"] != expected:
                raise ValueError("Unexpected release label.")
            snapshots[label] = (other, *_snapshot(other))
        except ValueError, OSError, KeyError:
            snapshots[label] = (None, None, "Reference definitions unavailable or invalid.")
    return snapshots
