import json
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import flasher_camera_compare as compare

NAN = float("nan")


def _row(**kwargs):
    row = {
        "illumination": 1e5,
        "gain": "HG",
        "expected_events": 100,
        "triggered_events": 100,
        "pixels": 1000,
        "trigger_fraction": 1.0,
        "charge": 1000.0,
        "charge_noise": 10.0,
        "resolution": 0.02,
        "pixel_spread": 0.1,
        "saturated_fraction": 0.0,
        "charge_per_pe": NAN,
    }
    row.update(kwargs)
    return row


def _keyed(*rows):
    return {(row["illumination"], row["gain"]): row for row in rows}


def test_flags_differences_beyond_limit_and_error():
    metrics = compare.compare_camera_response(
        _keyed(_row(charge=1100.0, pixel_spread=0.101)), _keyed(_row())
    )
    saturated = compare.compare_camera_response(
        _keyed(_row(saturated_fraction=0.2)), _keyed(_row())
    )

    assert metrics["charge"]["value"] == pytest.approx(0.1)
    assert metrics["charge"]["exceeds_limit"] is True
    assert metrics["charge"]["n_exceeding"] == 1
    assert json.dumps(metrics)
    assert metrics["charge"]["gain"] == "HG"
    assert metrics["pixel_spread"]["exceeds_limit"] is False
    assert saturated["saturated_fraction"]["exceeds_limit"] is True
    assert "charge" not in saturated
    assert metrics["trigger_fraction"]["value"] == pytest.approx(0)


def test_trigger_fraction_uses_binomial_error_and_skips_biased_charges():
    baseline = _row(trigger_fraction=0.5, triggered_events=50)
    within = compare.compare_camera_response(
        _keyed(_row(trigger_fraction=0.55, triggered_events=55)), _keyed(baseline)
    )
    beyond = compare.compare_camera_response(
        _keyed(_row(trigger_fraction=0.9, triggered_events=90)), _keyed(baseline)
    )

    assert within["trigger_fraction"]["exceeds_limit"] is False
    assert beyond["trigger_fraction"]["exceeds_limit"] is True
    assert "charge" not in within


@pytest.mark.parametrize(
    ("gain", "changes", "compared"),
    [
        ("HG", {"saturated_fraction": 0.5}, False),
        ("switched", {"saturated_fraction": 0.5}, False),
        ("switched", {"saturated_fraction": NAN}, False),
        ("switched", {}, True),
        ("LG", {"charge": 20.0}, False),
        ("LG", {}, True),
    ],
)
def test_charge_point_selection(gain, changes, compared):
    metrics = compare.compare_camera_response(
        _keyed(_row(gain=gain, **changes)), _keyed(_row(gain=gain, **changes))
    )

    assert ("charge" in metrics) is compared


def test_single_pe_points_and_zero_baseline():
    metrics = compare.compare_camera_response(
        _keyed(_row(charge_per_pe=102.0, charge=10.0)),
        _keyed(_row(charge_per_pe=100.0, charge=10.0)),
    )
    low_gain = compare.compare_camera_response(
        _keyed(_row(gain="LG", charge_per_pe=2.0)), _keyed(_row(gain="LG", charge_per_pe=1.0))
    )
    assert "charge_per_pe" not in low_gain
    zero = compare.compare_camera_response(_keyed(_row()), _keyed(_row(pixel_spread=0.0)))

    assert metrics["charge_per_pe"]["value"] == pytest.approx(0.02)
    assert metrics["charge_per_pe"]["exceeds_limit"] is True
    assert "charge" not in metrics
    assert "pixel_spread" not in zero


def test_single_pe_requires_complete_readout():
    partial = {"trigger_fraction": 0.5, "triggered_events": 50}
    metrics = compare.compare_camera_response(
        _keyed(_row(charge_per_pe=102.0, **partial)),
        _keyed(_row(charge_per_pe=100.0, trigger_fraction=1.0)),
    )

    assert "charge_per_pe" not in metrics
    assert "trigger_fraction" in metrics


def test_missing_errors_are_not_significant():
    candidate = _row(charge=1100.0, triggered_events=1, resolution=NAN, pixels=NAN)
    metrics = compare.compare_camera_response(
        _keyed(candidate), _keyed(_row(triggered_events=1, resolution=NAN, pixels=NAN))
    )
    spread = compare.compare_camera_response(
        _keyed(_row(pixel_spread=0.2)), _keyed(_row(pixels=NAN))
    )

    assert metrics["charge"]["value"] == pytest.approx(0.1)
    assert metrics["charge"]["exceeds_limit"] is False
    assert spread["pixel_spread"]["value"] == pytest.approx(1.0)
    assert spread["pixel_spread"]["exceeds_limit"] is False


def test_saturation_and_spread_need_significance():
    # The same difference is significant only with enough events or pixels.
    short = {"triggered_events": 2, "trigger_fraction": 1.0}
    small = compare.compare_camera_response(
        _keyed(_row(saturated_fraction=0.5, **short)), _keyed(_row(**short))
    )
    many = {"triggered_events": 10000, "expected_events": 10000}
    few = {"triggered_events": 100, "expected_events": 100}
    large = compare.compare_camera_response(
        _keyed(_row(saturated_fraction=0.05, **many)), _keyed(_row(**many))
    )
    medium = compare.compare_camera_response(
        _keyed(_row(saturated_fraction=0.05, **few)), _keyed(_row(**few))
    )
    few_pixels = compare.compare_camera_response(
        _keyed(_row(pixel_spread=0.108, pixels=10)), _keyed(_row(pixels=10))
    )
    many_pixels = compare.compare_camera_response(
        _keyed(_row(pixel_spread=0.108, pixels=10000)), _keyed(_row(pixels=10000))
    )

    assert small["saturated_fraction"]["exceeds_limit"] is False
    assert medium["saturated_fraction"]["exceeds_limit"] is False
    assert large["saturated_fraction"]["exceeds_limit"] is True
    assert few_pixels["pixel_spread"]["exceeds_limit"] is False
    assert many_pixels["pixel_spread"]["exceeds_limit"] is True


def _write(path, rows):
    path.mkdir(parents=True)
    Table(rows=rows).write(path / compare.SUMMARY_FILE)


def test_compare_directories(tmp_test_directory):
    root = Path(tmp_test_directory)
    for release, charge in (("new", 1000.0), ("old", 1001.0)):
        scan = root / release / "flasher_response.scan"
        _write(scan / "LSTN-01", [_row(charge=charge)])
        _write(
            root / release / compare.SINGLE_PE_DIRECTORY / "LSTN-01",
            [_row(illumination=1e3, charge_per_pe=charge, charge=np.float64(10))],
        )
    _write(root / "new" / "flasher_response.scan" / "MSTN-01", [_row()])

    result = compare.compare_camera_directories(
        root / "new" / "flasher_response.scan", root / "old" / "flasher_response.scan"
    )
    selected = compare.compare_camera_directories(
        root / "new" / "flasher_response.scan",
        root / "missing" / "flasher_response.scan",
        ["LSTN-01"],
    )

    assert result["LSTN-01"]["status"] == "compared"
    assert set(result["LSTN-01"]["metrics"]) >= {"charge", "charge_per_pe"}
    assert result["MSTN-01"] == {"status": "no_reference", "metrics": {}}
    assert selected == {"LSTN-01": {"status": "no_reference", "metrics": {}}}
