import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from simtools.visualization.review_flasher import render
from simtools.visualization.review_records import ReviewSide

SUMMARY_NAME = "flasher_response_summary.ecsv"


def write_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = Table(
        rows=rows,
        names=(
            "illumination",
            "gain",
            "response",
            "pixel",
            "adc_sum",
            "adc_sum_std",
            "event_count",
            "expected_event_count",
        ),
    )
    table.write(path, format="ascii.ecsv")
    return path


def row(level, gain, charge, count=50, expected=50, pixel=0):
    return (level, gain, "flasher", pixel, charge, charge * 0.1, count, expected)


def section(candidate_paths=(), reference_paths=(), kind="telescope"):
    return SimpleNamespace(
        entity_kind=kind,
        entity_name="MSTN-01" if kind == "telescope" else "ILLN-01",
        candidate=ReviewSide("candidate", bool(candidate_paths), tuple(candidate_paths)),
        reference=ReviewSide("reference", bool(reference_paths), tuple(reference_paths)),
    )


def test_render_single_side_reports_partial_counts_and_omits_missing_gain(tmp_test_directory):
    root = Path(tmp_test_directory)
    summary = write_summary(
        root / SUMMARY_NAME,
        [
            row(100, "none", np.nan, count=0),
            row(150, "none", np.nan, count=0),
            row(200, "HG", 20, count=33),
            row(250, "HG", 25),
            row(300, "HG", 30),
        ],
    )

    result = render(section((summary,)), root / "figures")

    assert result.figures[0].path == root / "figures" / "flasher-response.png"
    assert result.figures[0].path.is_file()
    assert "incomplete" in result.finding
    assert result.values[0].value == (
        "none pixel 0:100 0/50, none pixel 0:150 0/50, HG pixel 0:200 33/50, "
        "HG pixel 0:250 50/50, HG pixel 0:300 50/50"
    )


def test_render_two_sides_keeps_unequal_illumination_and_single_gain(tmp_test_directory):
    root = Path(tmp_test_directory)
    candidate = write_summary(
        root / "candidate" / SUMMARY_NAME, [row(100, "HG", 10), row(300, "HG", 30)]
    )
    reference = write_summary(
        root / "reference" / SUMMARY_NAME, [row(100, "HG", 8), row(200, "LG", 16)]
    )

    result = render(section((candidate,), (reference,)), root / "out")

    assert result.figures[0].path.stat().st_size > 0
    assert len(result.values) == 2
    assert [value.value for value in result.values] == [
        "HG pixel 0:100 50/50, HG pixel 0:300 50/50",
        "HG pixel 0:100 50/50, LG pixel 0:200 50/50",
    ]


def test_render_accepts_saved_comparison_without_saturation_limit(tmp_test_directory):
    root = Path(tmp_test_directory)
    summary = write_summary(root / SUMMARY_NAME, [row(100, "HG", 10), row(200, "HG", 15)])
    comparison = root / "science-comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "status": "complete",
                "comparisons": {
                    "MSTN-01": {
                        "channels": {
                            "HG": {
                                "saturation_onset_candidate": 200,
                                "saturation_onset_baseline": None,
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = render(section((summary, comparison)), root / "out")

    assert result.source_notes == ("candidate comparison: complete",)
    assert "comparison is available" in result.finding


def test_render_missing_summary_returns_no_empty_figure(tmp_test_directory):
    result = render(section(), Path(tmp_test_directory) / "figures")

    assert "No flasher response" in result.finding
    assert result.figures == ()


def test_selected_device_without_products_has_no_figure(tmp_test_directory):
    result = render(section(kind="calibration_device"), Path(tmp_test_directory) / "device-figures")

    assert "No flasher response" in result.finding
    assert result.figures == ()


def test_render_comparison_json_without_summary_returns_no_empty_figure(tmp_test_directory):
    path = Path(tmp_test_directory) / "science-comparison.json"
    path.write_text(json.dumps({"status": "incomplete", "comparisons": {}}), encoding="utf-8")

    result = render(section((path,)), Path(tmp_test_directory) / "figures")

    assert result.figures == ()
    assert result.source_notes == ("candidate comparison: incomplete",)


def test_summary_must_have_measurement_columns(tmp_test_directory):
    path = Path(tmp_test_directory) / SUMMARY_NAME
    Table({"illumination": [100]}).write(path, format="ascii.ecsv")

    with pytest.raises(ValueError, match="lacks columns"):
        render(section((path,)), Path(tmp_test_directory) / "figures")


def test_render_documented_dc_flasher_product_for_selected_device(tmp_test_directory):
    root = Path(tmp_test_directory)
    pixels = root / "flasher_dc_pixels.ecsv"
    Table(
        {
            "pixel_id": [0, 0, 1, 1],
            "nominal_rate_ghz": [0.0, 1.0, 0.0, 1.0],
            "baseline_shift_adc": [0.0, 10.0, 0.0, 8.0],
            "rate_residual_ghz": [0.0, 0.1, 0.0, -0.1],
        }
    ).write(pixels, format="ascii.ecsv")
    summary = root / "flasher_dc_summary.json"
    summary.write_text(
        json.dumps({"levels": [{"nominal_rate_ghz": 1.0, "events": 50}]}), encoding="utf-8"
    )

    result = render(section((pixels, summary), kind="calibration_device"), root / "figures")

    assert result.figures[0].path.name == "flasher-device-response.png"
    assert result.figures[0].path.is_file()
    assert result.values[0].value == "1.0 GHz: 50 events"
    assert "associated DC-flasher product" in result.finding


def test_response_ratios_use_only_matched_positive_reference_rows():
    from simtools.visualization.review_flasher import _matched_charge_ratios

    def sample(level, charge, count=50):
        return {"illumination": level, "adc_sum": charge, "event_count": count}

    levels, ratios = _matched_charge_ratios(
        [sample(100, 10), sample(200, 15), sample(300, 30, count=0)],
        [sample(100, 8), sample(250, 20), sample(300, 12)],
    )

    assert levels == [100.0]
    assert ratios == [1.25]


def test_finding_does_not_claim_complete_coverage_without_expected_counts(tmp_test_directory):
    path = Path(tmp_test_directory) / SUMMARY_NAME
    Table(
        {
            "illumination": [100],
            "gain": ["HG"],
            "adc_sum": [10],
            "adc_sum_std": [1],
            "event_count": [50],
        }
    ).write(path, format="ascii.ecsv")

    result = render(section((path,)), Path(tmp_test_directory) / "figures")

    assert "expected counts are unavailable" in result.finding
