"""Tests of the telescope optics section of the obdeect camera configuration."""

import pytest

from simtools.camera.backends.obdeect import (
    model as obdeect_model,
)
from simtools.camera.backends.obdeect import (
    model_optics as obdeect_model_optics,
)
from tests.unit_tests.builders.obdeect_camera import (
    camera_parameters,
    export_camera_model,
    scalar_entry,
)


def test_optics_section_in_metres_with_effective_focal_length_in_range():
    model = export_camera_model()
    assert model["optics"]["focal_length"] == pytest.approx(28.0)
    assert model["optics"]["effective_focal_length"] == pytest.approx(29.237)


@pytest.mark.parametrize(
    ("effective_cm", "expected_m"),
    [
        (2520.0, 25.2),  # 0.9 x focal length: inside the range
        (3500.0, 35.0),  # 1.25 x focal length: inside the range
        (2519.9, 0.0),  # below 0.9 x focal length: unknown
        (3500.1, 0.0),  # above 1.25 x focal length: unknown
        (0.0, 0.0),  # unknown in sim_telarray
        (-2900.0, 0.0),  # negative: outside the range
    ],
)
def test_effective_focal_length_outside_sim_range_is_written_as_zero(effective_cm, expected_m):
    parameters = camera_parameters()
    parameters["effective_focal_length"] = scalar_entry(
        [effective_cm, 0.0, 0.0, 0.0, 0.0], "cm", instrument="LSTN-design"
    )
    assert export_camera_model(parameters=parameters)["optics"][
        "effective_focal_length"
    ] == pytest.approx(expected_m)


def test_optics_provenance_recorded_and_nonpositive_focal_length_raises():
    model = export_camera_model()
    used = model["provenance"]["parameters"]
    assert used["focal_length"]["unit"] == "cm"
    assert used["effective_focal_length"]["instrument"] == "LSTN-design"
    parameters = camera_parameters()
    parameters["focal_length"] = scalar_entry(0.0, "cm", instrument="LSTN-design")
    with pytest.raises(ValueError, match="focal_length must be positive"):
        export_camera_model(parameters=parameters)


def _optics_source(focal_length_cm, effective_focal_length_cm):
    """Return the parameter reader of backends.obdeect.model for the focal lengths (cm)."""
    parameters = {
        "focal_length": scalar_entry(focal_length_cm, "cm"),
        "effective_focal_length": scalar_entry([effective_focal_length_cm, 0.0], "cm"),
    }
    return obdeect_model._Source(parameters, read_table=None)


def test_optics_section_converts_focal_lengths_to_metres():
    section = obdeect_model_optics.optics_section(_optics_source(2800.0, 2923.7))
    assert section == pytest.approx({"focal_length": 28.0, "effective_focal_length": 29.237})


def test_optics_section_rejects_nonpositive_focal_length():
    with pytest.raises(ValueError, match="focal_length must be positive"):
        obdeect_model_optics.optics_section(_optics_source(-2800.0, 2923.7))
