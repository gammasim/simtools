import numpy as np
import pytest

from simtools.ray_tracing.window_study_analysis import measure_image


def test_measure_image_weighted_metrics():
    positions = np.array([[0.0, 0.0, 1.0], [0.01, 0.0, 1.0], [0.02, 0.0, 1.0]])
    result = measure_image(positions, [1.0, 2.0, 1.0], 10.0, 8, 1.0)
    assert result["centroid_x_deg"] == pytest.approx(0.01 * 180 / np.pi)
    assert result["centroid_y_deg"] == pytest.approx(0.0)
    assert result["d80_deg"] == pytest.approx(0.02 * 180 / np.pi)
    assert result["centroid_x_m"] == pytest.approx(0.01)
    assert result["effective_area_m2"] == pytest.approx(5.0)


@pytest.mark.parametrize(("positions", "weights"), [([], []), ([[0, 0]], [0])])
def test_measure_image_reports_undefined_psf_for_no_weight(positions, weights):
    result = measure_image(positions, weights, 1.0, 10, 1.0)
    assert np.isnan(result["centroid_x_deg"])
    assert np.isnan(result["d80_deg"])
    assert result["effective_area_m2"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("positions", "weights", "area", "sampled", "focal", "message"),
    [
        ([[0, 0]], [1, 1], 1, 1, 1, "same length"),
        ([[0, 0]], [-1], 1, 1, 1, "non-negative"),
        ([[0, 0]], [1], 0, 1, 1, "positive"),
    ],
)
def test_measure_image_rejects_invalid_input(positions, weights, area, sampled, focal, message):
    with pytest.raises(ValueError, match=message):
        measure_image(positions, weights, area, sampled, focal)
