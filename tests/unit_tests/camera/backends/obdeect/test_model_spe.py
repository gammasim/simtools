"""Tests of the single-photoelectron normalisation of the obdeect camera configuration."""

import numpy as np
import pytest

from simtools.camera.backends.obdeect import model_spe as obdeect_model_spe


def test_achieved_spe_norm_drops_trailing_zero_rows_as_sim_telarray():
    # sim_telarray keeps one zero row after the last non-zero response (sim_signal.c:122-127).
    expected = obdeect_model_spe.achieved_spe_norm([0.0, 1.0, 2.0, 3.0], [0.25, 0.5, 0.25, 0.0])
    padded = obdeect_model_spe.achieved_spe_norm(
        [0.0, 1.0, 2.0, 3.0, 4.0], [0.25, 0.5, 0.25, 0.0, 0.0]
    )
    assert padded == pytest.approx(expected)


def test_achieved_spe_norm_rejects_non_normalised_response():
    with pytest.raises(ValueError, match="not normalised"):
        obdeect_model_spe.achieved_spe_norm([1.0, 2.0, 3.0], [0.0, 1.0, 0.0])


def test_achieved_spe_norm_needs_three_points():
    with pytest.raises(ValueError, match="at least 3 points"):
        obdeect_model_spe.achieved_spe_norm([0.0, 1.0], [0.5, 0.5])


def test_achieved_spe_norm_of_normalised_response_is_below_one():
    # Table mean of the synthetic response used by the export tests (sim_telarray spe_norm).
    assert obdeect_model_spe.achieved_spe_norm([0.0, 1.0, 2.0], [0.25, 0.5, 0.25]) == pytest.approx(
        0.9333333, abs=1e-6
    )


def test_achieved_spe_norm_scales_linearly_with_amplitude_unit():
    amplitude = np.array([0.0, 1.0, 2.0])
    response = [0.25, 0.5, 0.25]
    base = obdeect_model_spe.achieved_spe_norm(amplitude, response)
    scaled = obdeect_model_spe.achieved_spe_norm(1.05 * amplitude, response)
    assert scaled == pytest.approx(1.05 * base)


@pytest.mark.parametrize(
    ("scale", "accepted"),
    [(1.05, True), (0.95, True), (1.2, False), (0.9, False)],
)
def test_achieved_spe_norm_tolerance_on_mean(scale, accepted):
    # The mean of the unscaled response is 0.9333; scaling the amplitudes scales the mean.
    amplitude = np.array([0.0, 1.0, 2.0]) * scale / 0.9333333
    response = [0.25, 0.5, 0.25]
    if accepted:
        assert obdeect_model_spe.achieved_spe_norm(amplitude, response) == pytest.approx(scale)
    else:
        with pytest.raises(ValueError, match="not normalised"):
            obdeect_model_spe.achieved_spe_norm(amplitude, response)


@pytest.mark.parametrize(
    ("value", "cast", "expected"),
    [(120.0, float, 120.0), (-1.0, float, 0.0), (0.0, float, 0.0), (20, int, 20), (-1, int, 0)],
)
def test_minimum_count_off_for_non_positive_values(value, cast, expected):
    result = obdeect_model_spe.minimum_count(value, cast)
    assert result == expected
    assert isinstance(result, cast)
