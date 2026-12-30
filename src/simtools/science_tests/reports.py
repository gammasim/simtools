"""Publish per-test reports and the release summary of science tests."""

import json
import logging
import re
import shutil
from pathlib import Path

from simtools.science_tests.acceptance import FAILURES_KEY, UNDERPOWERED, WARNINGS_KEY
from simtools.science_tests.comparison_policy import (
    ADVISORY,
    MODE_KEY,
    NO_REFERENCE,
    REFERENCE_CREATED,
)
from simtools.science_tests.definitions import dependency_order, reports_path

SUMMARY_FILE = "release-summary"
ACCEPTANCE_FILE = "acceptance.md"
_REPORT = "report"
_STATUS = "status"
_EXECUTION = "execution"
_REASON = "reason"
_ACCEPTANCE_REPORT = "acceptance_report"
_PREVIOUS_REPORT = "previous_report"
_NOT_RUN = "not_run"
_JSON_SUFFIX = ".json"
_RELEASE = "release"
_FLAVOUR = "flavour"
_BASELINE = "baseline"
_SIGNATURE = "campaign_sha256"
_QUALIFIED = "qualified"
_RESULTS = "results"
_HISTORY = "production_history"
_UNKNOWN = "unknown"
_PUBLISHED = {
    "pass",
    "warn",
    "fail",
    "submitted",
    UNDERPOWERED,
    ADVISORY,
    REFERENCE_CREATED,
}
# Statuses that do not block qualification; all but pass require an explicit release policy.
_QUALIFYING = {"pass", ADVISORY, NO_REFERENCE, REFERENCE_CREATED}
_ENCODING = "utf-8"
# Work-directory files kept with the execution record but not published.
_UNPUBLISHED_FILES = {
    "execution.log",
    "workflow.yml",
    "effective-settings.json",
    "inventory.json",
}
_PUBLICATION_WARNING_FILES = 30
_PUBLICATION_WARNING_BYTES = 20 * 1024 * 1024

logger = logging.getLogger(__name__)


def write_test_report(work, report_root, release_dir, result, publish=True):
    """Publish the products of a completed test to the report directory.

    Parameters
    ----------
    work : pathlib.Path
        Work directory with the test products.
    report_root : pathlib.Path
        Report directory of this site/test.
    release_dir : pathlib.Path
        Release directory; report paths are recorded relative to it.
    result : dict
        Test result, updated with report paths and publication size. Acceptance failures
        and warnings are removed from the result and listed in the acceptance report.
    publish : bool
        Publish products; False removes any previous report.
    """
    failures = result.pop(FAILURES_KEY, [])
    warnings = result.pop(WARNINGS_KEY, [])
    result[_REPORT] = None
    if not publish:
        _remove(report_root)
        return
    report = report_root.relative_to(release_dir).as_posix()
    if result[_STATUS] not in _PUBLISHED:
        if report_root.exists():
            result[_PREVIOUS_REPORT] = report
        return
    staging = report_root.with_name(f".{report_root.name}.new")
    _remove(staging)
    if work.is_dir():
        shutil.copytree(work, staging, ignore=shutil.ignore_patterns(*_UNPUBLISHED_FILES))
    if failures or warnings:
        staging.mkdir(parents=True, exist_ok=True)
        _write_acceptance_report(staging, failures, warnings)
        result[_ACCEPTANCE_REPORT] = f"{report}/{ACCEPTANCE_FILE}"
    _remove(report_root)
    if not staging.is_dir() or not any(path.is_file() for path in staging.rglob("*")):
        _remove(staging)
        return
    staging.rename(report_root)
    result[_REPORT] = report
    result["publication"] = _publication_size(report_root)


def release_summary(bundle, results, dry_run, signature):
    """Merge new results into the previous summary of the same campaign definition.

    Parameters
    ----------
    bundle : ReleaseDefinition
        Release definitions.
    results : list of dict
        Results of this runner call.
    dry_run : bool
        Whether the results are planned only.
    signature : str
        Campaign digest; previous results are kept only for the same digest.

    Returns
    -------
    dict
        Release summary with results for all required site/test pairs.
    """
    catalogue = bundle.catalogue
    path = reports_path(bundle.release_dir, bundle.flavour) / f"{SUMMARY_FILE}{_JSON_SUFFIX}"
    previous = {}
    if path.is_file() and not dry_run:
        previous = json.loads(path.read_text(encoding=_ENCODING))
    records = {}
    if previous.get(_SIGNATURE) == signature:
        records = {record["id"]: record for record in previous.get(_RESULTS, [])}
    _invalidate_dependents(records, results, catalogue)
    records.update({result["id"]: result for result in results})
    required = []
    for site, suite in bundle.suites.items():
        for test_id in suite["required_tests"]:
            key = f"{test_id}.{site}"
            required.append(key)
            records.setdefault(
                key,
                {
                    "id": key,
                    "test": test_id,
                    "site": site,
                    _REPORT: None,
                    _STATUS: _NOT_RUN,
                    _EXECUTION: _NOT_RUN,
                    _REASON: "Not selected or not executed.",
                },
            )
    history = {record["id"]: record for record in previous.get(_HISTORY, [])}
    history.update(
        {result["id"]: result for result in results if _affects_production(catalogue, result)}
    )
    flavour = {_FLAVOUR: bundle.flavour} if bundle.flavour else {}
    return flavour | {
        _RELEASE: bundle.release["release_label"],
        _BASELINE: bundle.release.get(_BASELINE),
        "required_sites": list(bundle.suites),
        "dry_run": dry_run,
        _SIGNATURE: signature,
        _QUALIFIED: all(records[key][_STATUS] in _QUALIFYING for key in required),
        _RESULTS: sorted(records.values(), key=_site_test),
        _HISTORY: sorted(history.values(), key=_site_test),
    }


def write_summary(report_dir, summary):
    """Write the release summary as JSON and Markdown.

    Parameters
    ----------
    report_dir : pathlib.Path
        Release report directory.
    summary : dict
        Release summary returned by :func:`release_summary`.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{SUMMARY_FILE}{_JSON_SUFFIX}").write_text(
        json.dumps(summary, indent=2) + "\n", encoding=_ENCODING
    )
    lines = [
        f"# Science-test summary: {summary[_RELEASE]}",
        "",
        f"Qualified: {summary[_QUALIFIED]}",
        "",
        "| Site | Test | Comparison | Execution | Status | Reason | Report |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in summary[_RESULTS]:
        reason = result.get("error") or result.get(_REASON) or "-"
        links = [
            f"[{label}]({_relative_link(result[key], summary.get(_FLAVOUR))})"
            for key, label in ((_REPORT, _REPORT), (_ACCEPTANCE_REPORT, "deviations"))
            if result.get(key)
        ]
        lines.append(
            f"| {result['site']} | {result['test']} | {_comparison(result)} | "
            f"{result[_EXECUTION]} | {result[_STATUS]} | {reason} | {'; '.join(links) or '-'} |"
        )
    if summary[_HISTORY]:
        lines.extend(["", "## Production history", ""])
        lines.extend(
            f"- {record['id']}: {record[_EXECUTION]} ({record[_STATUS]}); "
            f"run ID `{record.get('run_id', _UNKNOWN)}`."
            for record in summary[_HISTORY]
        )
    (report_dir / f"{SUMMARY_FILE}.md").write_text("\n".join(lines) + "\n", encoding=_ENCODING)


def _invalidate_dependents(records, results, catalogue):
    """Mark kept results as not run when upstream evidence of the same site was rerun."""
    changed = [
        result
        for result in results
        if result.get(_EXECUTION) != "reused" or result[_STATUS] not in _QUALIFYING | {"warn"}
    ]
    for record in records.values():
        upstream = set(dependency_order([record["test"]], catalogue))
        for result in changed:
            if (
                result["site"] == record["site"]
                and result["id"] != record["id"]
                and (result["test"] in upstream or _affects_production(catalogue, result))
            ):
                record.update(
                    {
                        _STATUS: _NOT_RUN,
                        _EXECUTION: _NOT_RUN,
                        _REASON: "Upstream evidence changed; rerun required.",
                    }
                )


def _affects_production(catalogue, result):
    definition = catalogue[result["test"]]
    return bool(definition.get("produces_production") or definition.get("affects_production"))


def _write_acceptance_report(directory, failures, warnings):
    """Write acceptance failures (prefixed) and warnings, linking PDF page references."""
    pdfs = sorted(directory.glob("*.pdf"))
    lines = ["# Acceptance deviations", ""]
    entries = [f"Failure: {failure}" for failure in failures] + list(warnings)
    for entry in entries:
        if len(pdfs) == 1:
            entry = re.sub(r"PDF page (\d+)", rf"[PDF page \1]({pdfs[0].name}#page=\1)", entry)
        lines.append(f"- {entry}")
    (directory / ACCEPTANCE_FILE).write_text("\n".join(lines) + "\n", encoding=_ENCODING)


def _publication_size(report_root):
    """Return the published file count and size, warning for unusually large reports."""
    files = [path for path in report_root.rglob("*") if path.is_file()]
    byte_count = sum(path.stat().st_size for path in files)
    size = {"file_count": len(files), "byte_count": byte_count}
    if len(files) > _PUBLICATION_WARNING_FILES or byte_count > _PUBLICATION_WARNING_BYTES:
        size["warning"] = "Publication is larger than the compact-report guidance."
        logger.warning("Science-test publication %s is large: %s", report_root, size)
    return size


def _comparison(result):
    """Describe the declared comparison mode and its reference release."""
    mode = result.get("comparison", {}).get(MODE_KEY)
    if not mode:
        return "-"
    return f"{mode} ({result[_BASELINE]})" if result.get(_BASELINE) else mode


def _relative_link(path, flavour):
    return Path(path).relative_to(reports_path("", flavour)).as_posix()


def _site_test(record):
    return record["site"], record["test"]


def _remove(path):
    if path.exists():
        shutil.rmtree(path)
