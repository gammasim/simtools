"""Tests for DC-flasher science metrics."""

import numpy as np
import pytest

from simtools.science_tests.flasher_dc import compare_rates


def test_compare_rates_preserves_pixel_qe_and_zero_map():
    photon_map = np.array([0.5, 1.5, 0.0])
    qe = np.array([0.8, 1.2, 0.0])
    off = np.array([0.2, 0.3, 0.0])
    on = off + 3 * photon_map * qe
    expected, residual = compare_rates(off, on, photon_map, qe, 3.0)
    assert expected == pytest.approx([1.2, 5.4, 0.0])
    assert residual == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_compare_rates_rejects_mismatched_pixel_counts():
    with pytest.raises(ValueError, match="same pixel count"):
        compare_rates([0.1], [0.1, 0.2], [1.0], [1.0], 3.0)


def test_compare_rates_rejects_nonfinite_monitoring():
    with pytest.raises(ValueError, match="must be finite"):
        compare_rates([0.1], [float("nan")], [1.0], [1.0], 3.0)


@pytest.mark.parametrize("rates", [[1.0, 3.0], [0.0, 0.0], [0.0, -1.0]])
def test_analyze_rejects_invalid_rate_sequence(rates, tmp_test_directory):
    from simtools.science_tests.flasher_dc import analyze

    with pytest.raises(ValueError, match=r"zero-rate|non-negative|increase strictly"):
        analyze(["first", "second"], rates, "MSTS-04", "map.json", tmp_test_directory)
