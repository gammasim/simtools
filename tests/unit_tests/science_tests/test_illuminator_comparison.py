"""Tests of the illuminator image comparison."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy.table import QTable

from simtools.science_tests import illuminator, illuminator_comparison

_X = np.array([-0.05, 0.0, 0.05, 0.0])
_Y = np.array([0.0, 0.0, 0.0, 0.05])


def _write(directory, images):
    directory.mkdir(parents=True)
    summary, pixels = illuminator.image_tables(_X, _Y, images, {"light_source": "ILLN-02"})
    summary.write(directory / illuminator.SUMMARY_FILE, format="ascii.ecsv")
    pixels.write(directory / illuminator.PIXEL_FILE, format="ascii.ecsv")


def _images(scale=1.0, shift=0.0):
    images = np.array(
        [[100.0, 300.0, 100.0, 20.0], [104.0, 296.0, 98.0, 22.0], [99.0, 303.0, 103.0, 18.0]]
    )
    images[:, 2] += shift
    return images * scale


def _compare(tmp_test_directory, baseline, candidate, tolerances=None):
    args = {
        "baseline_path": str(Path(tmp_test_directory) / "baseline"),
        "candidate_path": str(Path(tmp_test_directory) / "candidate"),
        "telescopes": [],
    }
    for side, images in (("baseline", baseline), ("candidate", candidate)):
        if images is not None:
            _write(Path(tmp_test_directory) / side / "LSTN-01", images)
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": []}
    complete = illuminator_comparison.compare(args, tolerances or {}, result, MagicMock())
    return complete, result


def test_identical_images(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _images(), _images())
    assert complete
    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert not any(change["advisory"] for change in changes.values())
    assert changes["pixel_share_reduced_chi2"]["value"] == pytest.approx(0.0)


def test_differences_beyond_limits(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _images(), _images(scale=1.2, shift=100.0))
    assert complete
    changes = result["comparisons"]["LSTN-01"]["changes"]
    for key in ("pe_total", "centroid_x", "length"):
        assert changes[key]["advisory"], key
        assert changes[key]["limit_fraction"] > 1
    assert changes["pe_total"]["relative"] > 0.2


def test_no_reference(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, None, _images())
    assert not complete
    assert result["status"] == "no_reference"


def test_missing_quantity_non_finite_and_zero():
    changes, diagnostics = {}, []
    row = {"mean": 0.0, "error": 0.0, "unit": "cm", "pitch": 5.0}
    limits = illuminator_comparison.DEFAULT_TOLERANCES
    compare = illuminator_comparison._compare_quantity
    compare("width", {"baseline": {}, "candidate": {"width": row}}, limits, changes, diagnostics)
    compare(
        "width",
        {"baseline": {"width": row}, "candidate": {"width": row}},
        limits,
        changes,
        diagnostics,
    )
    bad = row | {"mean": np.nan}
    compare(
        "length",
        {"baseline": {"length": row}, "candidate": {"length": bad}},
        limits,
        changes,
        diagnostics,
    )
    assert not changes
    assert diagnostics == [
        "width missing in baseline.",
        "width: baseline is zero.",
        "length: values are not comparable.",
    ]


def test_record_pixels_without_signal_or_matching_ids():
    changes, diagnostics = {}, []
    table = {
        "pixel_id": np.arange(2),
        "pe": np.zeros(2),
        "share": np.zeros(2),
        "share_error": np.zeros(2),
    }
    illuminator_comparison._record_pixels(table, table, changes, diagnostics)
    assert not changes
    assert not diagnostics
    illuminator_comparison._record_pixels(
        table, table | {"pixel_id": np.arange(3)}, changes, diagnostics
    )
    assert diagnostics == ["Pixel lists differ between baseline and candidate."]


@pytest.mark.parametrize("shift", [0, 1])
def test_zero_limits(tmp_test_directory, shift):
    limits = dict.fromkeys(illuminator_comparison.DEFAULT_TOLERANCES, 0.0)
    baseline = np.repeat(_images()[:1], 2, axis=0)
    candidate = np.repeat(_images(shift=shift)[:1], 2, axis=0)
    complete, result = _compare(tmp_test_directory, baseline, candidate, limits)
    assert complete
    for change in result["comparisons"]["LSTN-01"]["changes"].values():
        assert change["advisory"] is bool(shift)
        if shift:
            assert change["limit_fraction"] is None
        else:
            assert np.isclose(change["limit_fraction"], 0.0)


def test_centroid_zero_error(tmp_test_directory):
    baseline = np.repeat(_images()[:1], 2, axis=0)
    candidate = np.repeat(_images(shift=1)[:1], 2, axis=0)
    complete, result = _compare(tmp_test_directory, baseline, candidate)
    assert complete
    change = result["comparisons"]["LSTN-01"]["changes"]["centroid_x"]
    assert 0 < change["pixel_pitches"] < change["tolerance"]
    assert change["advisory"]


def test_missing_width_in_both_summaries(tmp_test_directory):
    args = {"telescopes": []}
    for side in ("baseline", "candidate"):
        root = Path(tmp_test_directory) / side
        args[f"{side}_path"] = str(root)
        directory = root / "LSTN-01"
        _write(directory, _images())
        path = directory / illuminator.SUMMARY_FILE
        summary = QTable.read(path, format="ascii.ecsv")
        summary[summary["quantity"] != "width"].write(path, format="ascii.ecsv", overwrite=True)
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": []}
    assert not illuminator_comparison.compare(args, {}, result, MagicMock())
    assert result["comparisons"]["LSTN-01"]["status"] == "incomplete"
    assert len(result["diagnostics"]) == 2
    assert all("Missing summary quantities: width" in text for text in result["diagnostics"])
