#!/usr/bin/python3

import json
from pathlib import Path

import pytest

from simtools.model import model_utils
from simtools.model.model_utils import (
    compute_telescope_transmission,
    export_model_files,
    read_overwrite_model_parameter_dict,
)

OVERWRITE = {"MSTS-01": {"telescope.camera.pixels.rotation": {"value": 1.0, "unit": "deg"}}}


def test_read_overwrite_model_parameter_dict_from_dict():
    assert read_overwrite_model_parameter_dict(OVERWRITE) == OVERWRITE


def test_read_overwrite_model_parameter_dict_from_json_string():
    assert read_overwrite_model_parameter_dict(json.dumps(OVERWRITE)) == OVERWRITE


def test_read_overwrite_model_parameter_dict_from_file(tmp_test_directory):
    file_name = Path(tmp_test_directory) / "overwrite.json"
    file_name.write_text(json.dumps(OVERWRITE), encoding="utf-8")
    assert read_overwrite_model_parameter_dict(str(file_name)) == OVERWRITE


def test_read_overwrite_model_parameter_dict_non_mapping_is_empty(tmp_test_directory):
    file_name = Path(tmp_test_directory) / "overwrite_list.json"
    file_name.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert read_overwrite_model_parameter_dict(str(file_name)) == {}
    assert read_overwrite_model_parameter_dict(3.0) == {}


def test_read_overwrite_model_parameter_dict_none(run_context):
    assert read_overwrite_model_parameter_dict(context=run_context) == {}


def test_export_model_files_update_if_necessary_skips(telescope_model_mst, tmp_test_directory):
    destination = Path(tmp_test_directory) / "skip"
    telescope_model_mst.model_files_exported = True
    export_model_files(telescope_model_mst, destination=destination, update_if_necessary=True)
    assert not destination.exists()


def test_compute_telescope_transmission():
    # Zero second parameter: transmission is the first parameter.
    assert compute_telescope_transmission([0.9, 0.0, 0.0, 1.0, 1.0], 10.0) == pytest.approx(0.9)
    value = compute_telescope_transmission([0.9, 1.0, 0.1, 2.0, 2.0], 1.0)
    assert 0.0 < value < 0.9


def test_module_public_names():
    assert model_utils.export_model_files is export_model_files
