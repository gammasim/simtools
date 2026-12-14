"""Tests for model-parameter output validation."""

import json
from pathlib import Path

import pytest
from astropy.table import Table

from simtools.testing.output_validation import model_parameters

REFERENCE_PATH = "telescope.camera.photodetector.pmt.gain_voltage_response"


def test_table_file_name_returns_only_table_references():
    assert model_parameters._table_file_name({"table": "nsb.ecsv"}) == "nsb.ecsv"
    assert model_parameters._table_file_name({"value": 1.0, "unit": "m"}) is None
    assert model_parameters._table_file_name("nsb.ecsv") is None


def test_compare_tables_scales_float_columns_and_matches_identifiers_exactly():
    reference = Table({"pixel_id": [1, 2], "pixel_rate": [1.0, 2.0]})
    generated = Table({"pixel_id": [1, 2], "pixel_rate": [0.1, 0.2]})
    assert model_parameters._compare_tables(generated, reference, 0.05, 10.0)
    assert not model_parameters._compare_tables(generated, reference, 0.05, 1.0)
    assert not model_parameters._compare_tables(
        Table({"pixel_id": [2, 1], "pixel_rate": [0.1, 0.2]}), reference, 0.05, 10.0
    )


def test_compare_tables_rejects_different_columns_and_lengths():
    reference = Table({"pixel_id": [1, 2], "pixel_rate": [1.0, 2.0]})
    assert not model_parameters._compare_tables(
        Table({"pixel_rate": [1.0, 2.0]}), reference, 0.05, 1.0
    )
    assert not model_parameters._compare_tables(
        Table({"pixel_id": [1], "pixel_rate": [1.0]}), reference, 0.05, 1.0
    )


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
