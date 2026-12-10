"""Tests for model-parameter output validation."""

import json
from pathlib import Path

import pytest

from simtools.testing.output_validation import model_parameters

REFERENCE_PATH = "telescope.camera.photodetector.pmt.gain_voltage_response"


def _write_output(directory, value):
    output = Path(directory) / "parameter.json"
    output.write_text(json.dumps({"value": value}), encoding="utf-8")
    return output


@pytest.fixture
def lst_gain_repository(model_repository):
    """Return the test model repository with a PMT gain voltage response for LSTN-01."""
    model_repository.set_record("LSTN-01", "telescope.camera.photodetector.type", "pmt")
    model_repository.set_record("LSTN-01", REFERENCE_PATH, {"value": 1.0})
    return model_repository


def test_validate_model_parameter_rejects_unscalable_value(
    tmp_test_directory, lst_gain_repository, model_version
):
    """Report when a generated value cannot be scaled numerically."""
    output = _write_output(tmp_test_directory, {"invalid": 1})

    with pytest.raises(AssertionError, match="cannot be scaled"):
        model_parameters.validate(
            output,
            {"reference_parameter_name": REFERENCE_PATH, "tolerance": 1.0e-5, "scaling": 2.0},
            {"telescope": "LSTN-01", "model_version": model_version},
            model_reader=lst_gain_repository,
        )


def test_validate_model_parameter_scaled_value_mapping(
    tmp_test_directory, lst_gain_repository, model_version
):
    """Compare value mappings, scaling only their numerical ``value`` entry."""
    output = _write_output(tmp_test_directory, {"value": 10.0, "unit": "GHz"})
    lst_gain_repository.set_record("LSTN-01", REFERENCE_PATH, {"value": 1.0, "unit": "GHz"})
    rule = {"reference_parameter_name": REFERENCE_PATH, "tolerance": 1.0e-5, "scaling": 0.1}

    model_parameters.validate(
        output,
        rule,
        {"telescope": "LSTN-01", "model_version": model_version},
        model_reader=lst_gain_repository,
    )

    rule["scaling"] = 0.5
    with pytest.raises(AssertionError, match="differs from the model reference"):
        model_parameters.validate(
            output,
            rule,
            {"telescope": "LSTN-01", "model_version": model_version},
            model_reader=lst_gain_repository,
        )
