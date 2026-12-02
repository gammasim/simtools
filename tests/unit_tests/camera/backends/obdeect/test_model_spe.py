"""Tests of single-photoelectron normalization for obdeect cameras."""

import pytest
from obdeect.camera import simulate

from simtools.camera.backends.obdeect import model_spe


def test_achieved_spe_norm_uses_obdeect_sampler():
    amplitude = [0.0, 1.0, 2.0]
    response = [0.25, 0.5, 0.25]
    assert model_spe.achieved_spe_norm(amplitude, response) == pytest.approx(
        simulate.spe_mean(amplitude, response)
    )
    assert model_spe.achieved_spe_norm(amplitude, response) == pytest.approx(0.9333333, abs=1e-6)


def test_achieved_spe_norm_accepts_mean_outside_previous_tolerance():
    assert model_spe.achieved_spe_norm([0.0, 2.0, 4.0], [0.25, 0.5, 0.25]) == pytest.approx(
        1.8666667, abs=1e-6
    )


def test_achieved_spe_norm_rejects_empty_response():
    with pytest.raises(ValueError, match="positive integral"):
        model_spe.achieved_spe_norm([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])


def test_achieved_spe_norm_requires_obdeect_sampler_api(monkeypatch):
    monkeypatch.delattr(simulate, "spe_mean")
    with pytest.raises(RuntimeError, match="does not expose spe_mean"):
        model_spe.achieved_spe_norm([0.0, 1.0], [1.0, 1.0])


@pytest.mark.parametrize(
    ("value", "cast", "expected"),
    [(120.0, float, 120.0), (-1.0, float, 0.0), (0.0, float, 0.0), (20, int, 20), (-1, int, 0)],
)
def test_minimum_count_off_for_non_positive_values(value, cast, expected):
    result = model_spe.minimum_count(value, cast)
    assert result == expected
    assert isinstance(result, cast)
