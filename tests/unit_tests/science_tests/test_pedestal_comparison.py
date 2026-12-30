from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import pedestal_comparison


def _write(directory, telescope, mean=(400.0,) * 10, std=(4.0,) * 10):
    path = directory / telescope
    path.mkdir(parents=True)
    n = len(mean)
    Table(
        {"gain": ["HG"] * n, "pixel": np.arange(n), "pedestal_mean": mean, "pedestal_std": std}
    ).write(path / "pedestal_summary.ecsv", format="ascii.ecsv")


def _compare(tmp_path, tolerances=None, telescopes=()):
    args = {
        "baseline_path": str(tmp_path / "baseline"),
        "candidate_path": str(tmp_path / "candidate"),
        "baseline_label": "old",
        "candidate_label": "new",
        "telescopes": list(telescopes),
    }
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": []}
    complete = pedestal_comparison.compare(args, tolerances or {}, result, MagicMock())
    return complete, result


def test_compare_flags_changes(tmp_path):
    _write(tmp_path / "baseline", "LSTN-01")
    _write(tmp_path / "candidate", "LSTN-01", mean=(402.0,) * 10, std=(4.0,) * 9 + (6.0,))

    complete, result = _compare(tmp_path)

    assert complete
    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert changes["pedestal_mean (HG)"]["relative"] == pytest.approx(0.005)
    assert not changes["pedestal_mean (HG)"]["advisory"]
    assert not changes["pedestal_rms (HG)"]["advisory"]
    assert changes["rms_outlier_fraction (HG)"]["value"] == pytest.approx(0.1)
    assert changes["rms_outlier_fraction (HG)"]["advisory"]

    _, result = _compare(tmp_path, {"pedestal_mean": 0.001, "rms_outlier_fraction": 0.2})
    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert changes["pedestal_mean (HG)"]["advisory"]
    assert not changes["rms_outlier_fraction (HG)"]["advisory"]


def test_compare_missing_telescope_and_pixels(tmp_path):
    _write(tmp_path / "baseline", "LSTN-01")
    _write(tmp_path / "baseline", "MSTN-01")
    _write(tmp_path / "candidate", "MSTN-01", mean=(400.0,) * 9, std=(4.0,) * 9)

    complete, result = _compare(tmp_path)

    assert not complete
    assert result["comparisons"]["LSTN-01"]["status"] == "incomplete"
    assert "Pixel lists differ" in result["comparisons"]["MSTN-01"]["diagnostics"][0]


def test_compare_no_reference(tmp_path):
    _write(tmp_path / "candidate", "LSTN-01")

    complete, result = _compare(tmp_path)

    assert not complete
    assert result["status"] == "no_reference"
    assert result["comparisons"] == {}


def test_compare_unknown_tolerance(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        _compare(tmp_path, {"d80": 0.1})
