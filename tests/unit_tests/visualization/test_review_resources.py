"""Tests for review resource plots."""

import json
from pathlib import Path

from simtools.visualization import review_resources
from simtools.visualization.review_records import ReviewSection, ReviewSide


def _section(candidate, reference=()):
    return ReviewSection(
        entity_kind="site",
        entity_name="North",
        site="North",
        test_id="compute_resources",
        candidate=ReviewSide("candidate", bool(candidate), tuple(candidate)),
        reference=ReviewSide("reference", bool(reference), tuple(reference)),
        mode="record",
        qualification_role="advisory",
        runner_status="pass",
    )


def _summary(role, site="North", storage=False):
    item = {
        "site": site,
        "role": role,
        "wall_time_seconds_per_event_median": 1.0,
        "wall_time_seconds_per_event_p05": 0.8,
        "wall_time_seconds_per_event_p95": 1.2,
        "cpu_time_seconds_per_event_median": 0.5,
        "cpu_time_seconds_per_event_p05": 0.4,
        "cpu_time_seconds_per_event_p95": 0.6,
        "peak_rss_bytes_median": 2_000_000.0,
        "peak_rss_bytes_p05": 1_800_000.0,
        "peak_rss_bytes_p95": 2_200_000.0,
    }
    if storage:
        item.update(
            {
                "sim_telarray_storage_bytes_per_event_median": 4000.0,
                "sim_telarray_storage_bytes_per_event_p05": 3500.0,
                "sim_telarray_storage_bytes_per_event_p95": 4500.0,
            }
        )
    return item


def test_resource_plot_uses_per_event_statistics_and_sanitizes_skips(tmp_test_directory):
    root = Path(tmp_test_directory)
    source = root / "resource_requirements.json"
    source.write_text(
        json.dumps(
            {
                "resource_row_count": 2,
                "diagnostic_count": 1,
                "summary": [_summary("corsika"), _summary("sim_telarray", storage=True)],
                "diagnostics": [
                    {
                        "role": "corsika",
                        "job_id": "job-12345",
                        "message": "could not read /lustre/data/job-12345/file.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = review_resources.render(_section([source]), root / "figures")

    assert result.figures[0].path.is_file()
    assert "Valid process records: 2" in result.finding
    assert "Skipped by process: corsika 1" in result.finding
    assert "/lustre" not in result.finding
    assert "job-12345" not in result.finding
    assert "CORSIKA timings are not full-chain costs" in result.figures[0].caption


def test_empty_resource_summary_reports_counts_without_figure(tmp_test_directory):
    root = Path(tmp_test_directory)
    source = root / "resource_requirements.json"
    source.write_text(
        json.dumps(
            {"resource_row_count": 0, "diagnostic_count": 0, "summary": [], "diagnostics": []}
        ),
        encoding="utf-8",
    )

    result = review_resources.render(_section([source]), root / "figures")

    assert result.figures == ()
    assert "No valid resource samples" in result.finding


def test_storage_metric_is_omitted_when_no_process_measured_it(tmp_test_directory):
    data = {"summary": [_summary("corsika")]}

    metrics = review_resources._available_metrics(
        [("candidate", data, Path(tmp_test_directory) / "resource_requirements.json")]
    )

    assert "sim_telarray_storage_bytes_per_event" not in {metric for metric, _, _ in metrics}
