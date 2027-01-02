from pathlib import Path
from unittest.mock import MagicMock

import pytest
from astropy.table import Table

from simtools.science_tests import flasher_comparison_report


def test_missing_flasher_directory_reports_error(tmp_test_directory):
    path = Path(tmp_test_directory) / "missing"
    with pytest.raises(ValueError, match="Flasher summary directory does not exist"):
        flasher_comparison_report._read_flasher_summaries(path, [])


def test_compare_reports_camera_response_as_advisory(tmp_test_directory):
    root = Path(tmp_test_directory)
    scan = {
        "illumination": [1e5],
        "gain": ["HG"],
        "adc_sum": [1000.0],
        "adc_sum_std": [10.0],
        "peak_adc": [200.0],
        "peak_adc_std": [2.0],
        "adc_sum_noise": [5.0],
        "event_count": [100],
    }
    camera = {
        "illumination": [1e5],
        "gain": ["HG"],
        "expected_events": [100],
        "triggered_events": [100],
        "trigger_fraction": [1.0],
        "charge": [1000.0],
        "charge_noise": [5.0],
        "resolution": [0.02],
        "pixel_spread": [0.1],
        "saturated_fraction": [0.0],
        "charge_per_pe": [float("nan")],
    }
    for release, charge in (("new", 1100.0), ("old", 1000.0)):
        directory = root / release / "flasher_response.scan" / "LSTN-01"
        directory.mkdir(parents=True)
        Table(scan).write(directory / flasher_comparison_report.FLASHER_SUMMARY)
        Table({**camera, "charge": [charge]}).write(directory / "flasher_camera_summary.ecsv")
    args = {
        "candidate_path": root / "new" / "flasher_response.scan",
        "baseline_path": root / "old" / "flasher_response.scan",
        "telescopes": None,
        "saturation_fraction": 0.95,
        "baseline_label": "old",
        "candidate_label": "new",
    }
    result = {"diagnostics": []}

    # The PDF report is written by the caller; only its pages are added here.
    passed = flasher_comparison_report.compare(args, None, result, MagicMock())

    assert passed is True
    assert result["camera_response"]["LSTN-01"]["metrics"]["charge"]["exceeds_limit"] is True
    assert result["summary"]["n_camera_limits_exceeded"] == 1
