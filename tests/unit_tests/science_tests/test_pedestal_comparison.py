import math

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import pedestal_comparison


def _write(directory, telescope, mean=(400.0,) * 10, std=(4.0,) * 10, gain="HG"):
    path = directory / telescope
    path.mkdir(parents=True)
    n = len(mean)
    Table(
        {"gain": [gain] * n, "pixel": np.arange(n), "pedestal_mean": mean, "pedestal_std": std}
    ).write(path / "pedestal_summary.ecsv", format="ascii.ecsv")


def test_compare_flags_changes(comparison_paths, run_comparison):
    _write(comparison_paths[0], "LSTN-01")
    _write(comparison_paths[1], "LSTN-01", mean=(402.0,) * 10, std=(4.0,) * 9 + (6.0,))

    complete, result, _ = run_comparison(pedestal_comparison.compare)

    assert complete
    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert math.isclose(changes["pedestal_mean (HG)"]["relative"], 0.005)
    assert not changes["pedestal_mean (HG)"]["advisory"]
    assert not changes["pedestal_rms (HG)"]["advisory"]
    assert math.isclose(changes["rms_outlier_fraction (HG)"]["value"], 0.1)
    assert changes["rms_outlier_fraction (HG)"]["advisory"]

    _, result, _ = run_comparison(
        pedestal_comparison.compare, {"pedestal_mean": 0.001, "rms_outlier_fraction": 0.2}
    )
    changes = result["comparisons"]["LSTN-01"]["changes"]
    assert changes["pedestal_mean (HG)"]["advisory"]
    assert not changes["rms_outlier_fraction (HG)"]["advisory"]


def test_compare_missing_telescope_and_pixels(comparison_paths, run_comparison):
    _write(comparison_paths[0], "LSTN-01")
    _write(comparison_paths[0], "MSTN-01")
    _write(comparison_paths[1], "MSTN-01", mean=(400.0,) * 9, std=(4.0,) * 9)

    complete, result, _ = run_comparison(pedestal_comparison.compare)

    assert not complete
    assert result["comparisons"]["LSTN-01"]["status"] == "incomplete"
    assert "Pixel lists differ" in result["comparisons"]["MSTN-01"]["diagnostics"][0]


@pytest.mark.parametrize(
    ("baseline", "message"),
    [
        ({"gain": "LG"}, "Gain channel HG missing in baseline"),
        ({"std": (np.nan,) * 10}, "Non-finite pedestal values"),
        ({"mean": (0.0,) * 10}, "Baseline camera-median pedestal_mean is zero"),
        ({"mean": (), "std": ()}, "Empty pedestal summary"),
    ],
)
def test_incomplete_channels(comparison_paths, run_comparison, baseline, message):
    _write(comparison_paths[0], "LSTN-01", **baseline)
    _write(comparison_paths[1], "LSTN-01")
    complete, result, _ = run_comparison(pedestal_comparison.compare)
    assert not complete
    assert message in result["diagnostics"][0]
