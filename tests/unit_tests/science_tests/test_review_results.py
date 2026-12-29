"""Tests for read-only access to science-test summaries."""

import json
from pathlib import Path

from simtools.science_tests.review_results import _load_summary, current_report, reference_label


def _summary(directory, **updates):
    directory = Path(directory)
    summary = {
        "release": "v1",
        "dry_run": False,
        "campaign_sha256": "digest",
        "qualified": False,
        "results": [{"id": "test.north", "status": "fail"}],
        "production_history": [{"id": "test.north", "status": "pass"}],
    }
    summary.update(updates)
    reports = directory / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "release-summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


def test_load_summary_uses_current_results_and_verdict(tmp_test_directory):
    expected = _summary(tmp_test_directory)
    summary, reason = _load_summary(tmp_test_directory, "v1", "digest")
    assert reason is None
    assert summary == expected
    assert summary["results"][0]["status"] == "fail"
    assert summary["qualified"] is False


def test_load_summary_rejects_missing_invalid_and_inconsistent(tmp_test_directory):
    assert _load_summary(tmp_test_directory, "v1")[0] is None
    reports = Path(tmp_test_directory) / "reports"
    reports.mkdir()
    (reports / "release-summary.json").write_text("{", encoding="utf-8")
    assert _load_summary(tmp_test_directory, "v1")[0] is None
    for changes, expected in [
        ({"release": "other"}, "different release"),
        ({"dry_run": True}, "dry run"),
        ({"campaign_sha256": "other"}, "campaign identity"),
        ({"qualified": None}, "valid verdict"),
        ({"results": None}, "valid verdict"),
    ]:
        _summary(tmp_test_directory, **changes)
        summary, reason = _load_summary(tmp_test_directory, "v1", "digest")
        assert summary is None
        assert expected in reason


def test_current_report_rejects_stale_and_unsafe_paths(tmp_test_directory):
    report = Path(tmp_test_directory) / "reports" / "north" / "test"
    report.mkdir(parents=True)
    result = {"site": "north", "test": "test", "status": "pass", "report": "reports/north/test"}
    assert current_report(tmp_test_directory, result) == report.resolve()
    for change in [
        {"status": "not_run"},
        {"status": None},
        {"report": None, "previous_report": "reports/north/test"},
        {"report": "../reports/north/test"},
        {"report": "reports/south/test"},
        {"site": ".."},
        {"test": "missing"},
    ]:
        assert current_report(tmp_test_directory, result | change) is None


def test_current_report_rejects_redirected_directory(tmp_test_directory):
    root = Path(tmp_test_directory) / "reports" / "north"
    other = root / "other"
    other.mkdir(parents=True)
    (root / "test").symlink_to(other, target_is_directory=True)
    result = {"site": "north", "test": "test", "status": "pass", "report": "reports/north/test"}
    assert current_report(tmp_test_directory, result) is None


def test_references_are_independent_of_product_availability(bundle):
    bundle.release["baseline"] = "v0.40.0"
    bundle.release["references"] = {
        "simtel": {"release": "v0.41.0-simtel", "declared_axis": "simulation_software"}
    }
    bundle.release["comparisons"] = {
        "bias": {"mode": "regression"},
        "gamma": {"mode": "cross_chain", "reference": "simtel"},
        "scan": {"mode": "reference_only"},
        "absolute": {"mode": "absolute"},
    }
    assert reference_label(bundle, "gamma") == "v0.41.0-simtel"
    assert reference_label(bundle, "bias") == "v0.40.0"
    assert reference_label(bundle, "scan") is None
    assert reference_label(bundle, "absolute") is None


def test_corrupt_rows_or_wrong_layout_cannot_supply_a_plot(bundle):
    from simtools.science_tests.review_results import observations, row

    duplicate = {"test": "compare", "site": "north", "status": "pass"}
    summary = _summary(bundle.release_dir, results=[duplicate, duplicate])
    assert not row(summary, "north", "compare")
    assert observations((bundle, summary, None), "north", "compare", "LSTN-01", "other")[0] == ()
    _summary(bundle.release_dir, results=["unexpected"])
    assert _load_summary(bundle.release_dir, "v1")[0] is None


def test_product_scope_excludes_other_telescopes(tmp_test_directory):
    from simtools.science_tests.review_results import products

    directory = Path(tmp_test_directory)
    entity = directory / "MSTN-01"
    entity.mkdir()
    summary = entity / "flasher_response_summary.ecsv"
    summary.touch()
    assert products(directory, "flasher_response.scan", entity.name) == (summary,)
    assert not products(directory, "flasher_response.scan", "MSTN-02")
    for test, name in [
        ("compare.atmospheres", "atmosphere_summary.json"),
        ("flasher_dc.scan", "flasher_dc_pixels.ecsv"),
        ("compare.compute_resources", "resource_requirements.json"),
    ]:
        path = directory / name
        path.touch()
        assert products(directory, test, entity.name) == (path,)
