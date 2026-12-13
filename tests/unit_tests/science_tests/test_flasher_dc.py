"""Tests for DC-flasher science metrics."""

import numpy as np
import pytest

from simtools.science_tests.flasher_dc import compare_rates, response_model_rms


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
        analyze(["first", "second"], rates, "MSTS-04", "map.ecsv", tmp_test_directory)


def test_response_model_rms_is_zero_for_proportional_response():
    factors = np.array([0.9, 1.0, 1.1, 1.0])
    assert response_model_rms(300.0 * factors, factors, np.ones(4, dtype=bool)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_response_model_rms_detects_missing_factor():
    qe = np.array([0.95, 1.05, 0.97, 1.03])
    gain = 1.0 / qe
    shift = 300.0 * qe * gain
    active = np.ones(4, dtype=bool)
    assert response_model_rms(shift, qe * gain, active) == pytest.approx(0.0, abs=1e-12)
    assert response_model_rms(shift, qe, active) > 0.03


def test_response_model_rms_ignores_inactive_and_zero_factor_pixels():
    factors = np.array([1.0, 2.0, 0.0, 5.0])
    shift = np.array([10.0, 20.0, 7.0, 99.0])
    active = np.array([True, True, True, False])
    assert response_model_rms(shift, factors, active) == pytest.approx(0.0, abs=1e-12)


def test_response_model_rms_requires_two_pixels():
    with pytest.raises(ValueError, match="at least two pixels"):
        response_model_rms([1.0, 2.0], [1.0, 0.0], [True, True])


def _write_photon_table(path, pixel_ids, relative_photons):
    from astropy.table import Table

    Table({"pixel_id": pixel_ids, "relative_photons": relative_photons}).write(
        path, format="ascii.ecsv"
    )
    return path


def test_read_photon_map_orders_by_pixel_id(tmp_test_directory):
    from simtools.science_tests.flasher_dc import _read_photon_map

    path = _write_photon_table(tmp_test_directory / "map.ecsv", [2, 0, 1], [0.0, 0.5, 1.5])
    assert _read_photon_map(path) == pytest.approx([0.5, 1.5, 0.0])


@pytest.mark.parametrize(
    ("pixel_ids", "relative_photons"),
    [([0, 0], [1.0, 1.0]), ([0, 2], [1.0, 1.0]), ([0, 1], [0.0, 0.0]), ([0, 1], [1.0, -1.0])],
)
def test_read_photon_map_rejects_invalid_tables(tmp_test_directory, pixel_ids, relative_photons):
    from simtools.science_tests.flasher_dc import _read_photon_map

    path = _write_photon_table(tmp_test_directory / "map.ecsv", pixel_ids, relative_photons)
    with pytest.raises(ValueError, match="Photon map must"):
        _read_photon_map(path)
