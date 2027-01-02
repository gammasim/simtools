"""Tests of the illuminator image comparison."""

from pathlib import Path

import numpy as np
import pytest

from simtools.science_tests import illuminator, illuminator_comparison
from simtools.visualization.visualize import pdf_report

_X = np.array([-0.05, 0.0, 0.05, 0.0])
_Y = np.array([0.0, 0.0, 0.0, 0.05])


def _write(directory, images, omit):
    directory.mkdir(parents=True)
    summary, pixels = illuminator.image_tables(_X, _Y, images, {"light_source": "ILLN-02"})
    if omit:
        summary = summary[summary["quantity"] != omit]
    summary.write(directory / illuminator.SUMMARY_FILE, format="ascii.ecsv")
    pixels.write(directory / illuminator.PIXEL_FILE, format="ascii.ecsv")


def _images(scale=1.0, shift=0.0):
    images = np.array(
        [[100.0, 300.0, 100.0, 20.0], [104.0, 296.0, 98.0, 22.0], [99.0, 303.0, 103.0, 18.0]]
    )
    images[:, 2] += shift
    return images * scale


def _compare(tmp_test_directory, baseline, candidate, tolerances=None, *, omit=None):
    args = {"telescopes": []}
    for side, images in (("baseline", baseline), ("candidate", candidate)):
        root = Path(tmp_test_directory) / side
        args[f"{side}_path"] = str(root)
        if images is not None:
            _write(root / "LSTN-01", images, omit)
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": []}
    with pdf_report(Path(tmp_test_directory) / "report.pdf") as pdf_pages:
        complete = illuminator_comparison.compare(args, tolerances or {}, result, pdf_pages)
    return complete, result


def _constant_images(shift=0):
    return np.repeat(_images(shift=shift)[:1], 2, axis=0)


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


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [(0.0, 0.0, "baseline is zero"), (1.0, np.nan, "values are not comparable")],
)
def test_invalid_width(before, after, reason):
    changes, diagnostics = {}, []
    row = {"error": 0.0, "unit": "cm"}
    tables = {
        "baseline": {"width": row | {"mean": before}},
        "candidate": {"width": row | {"mean": after}},
    }
    illuminator_comparison._compare_quantity("width", tables, {}, changes, diagnostics)
    assert not changes
    assert diagnostics == [f"width: {reason}."]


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
    complete, result = _compare(
        tmp_test_directory, _constant_images(), _constant_images(shift), limits
    )
    assert complete
    for change in result["comparisons"]["LSTN-01"]["changes"].values():
        assert change["advisory"] is bool(shift)
        if shift:
            assert change["limit_fraction"] is None
        else:
            assert np.isclose(change["limit_fraction"], 0.0)


def test_centroid_zero_error(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _constant_images(), _constant_images(1))
    assert complete
    change = result["comparisons"]["LSTN-01"]["changes"]["centroid_x"]
    assert 0 < change["pixel_pitches"] < change["tolerance"]
    assert change["advisory"]


def test_missing_width_in_both_summaries(tmp_test_directory):
    complete, result = _compare(tmp_test_directory, _images(), _images(), omit="width")
    assert not complete
    assert result["comparisons"]["LSTN-01"]["status"] == "incomplete"
    assert len(result["diagnostics"]) == 2
    assert all("Missing summary quantities: width" in text for text in result["diagnostics"])


def test_unexpected_quantity():
    changes, diagnostics = {}, []
    tables = {"baseline": {}, "candidate": {"extra": {}}}
    illuminator_comparison._compare_quantity("extra", tables, {}, changes, diagnostics)
    assert not changes
    assert diagnostics == ["Unexpected summary quantity: extra."]
