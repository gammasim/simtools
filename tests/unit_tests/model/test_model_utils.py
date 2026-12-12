#!/usr/bin/python3

import json
import math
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


def test_read_overwrite_model_parameter_dict_non_mapping_raises(tmp_test_directory):
    file_name = Path(tmp_test_directory) / "overwrite_list.json"
    file_name.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping, not list"):
        read_overwrite_model_parameter_dict(str(file_name))
    with pytest.raises(ValueError, match="must be a mapping of the form"):
        read_overwrite_model_parameter_dict(3.0)


def test_read_overwrite_model_parameter_dict_none(run_context):
    assert read_overwrite_model_parameter_dict(context=run_context) == {}
    assert read_overwrite_model_parameter_dict(False) == {}


def test_read_overwrite_model_parameter_dict_null_element_is_accepted():
    assert read_overwrite_model_parameter_dict({"LSTN-01": None}) == {"LSTN-01": None}


def test_read_overwrite_model_parameter_dict_rejects_legacy_top_level_keys():
    legacy = {"model_version": "6.0.2", "changes": {"LSTN-design": {}}}
    with pytest.raises(ValueError, match="Overwrite entry 'model_version' must map"):
        read_overwrite_model_parameter_dict(legacy)


def test_read_overwrite_model_parameter_dict_rejects_legacy_changes(tmp_test_directory):
    legacy = {"changes": {"LSTN-design": {"camera_transmission": {"value": 0.1}}}}
    file_name = Path(tmp_test_directory) / "legacy_changes.json"
    file_name.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Overwrite entry 'changes': .*LSTN-design"):
        read_overwrite_model_parameter_dict(str(file_name))


def test_read_overwrite_model_parameter_dict_rejects_unknown_path():
    with pytest.raises(ValueError, match=r"Overwrite entry 'LSTN-01'.*camera_transmission"):
        read_overwrite_model_parameter_dict({"LSTN-01": {"camera_transmission": {"value": 0.1}}})


def test_export_model_files_update_if_necessary_skips(telescope_model_mst, tmp_test_directory):
    destination = Path(tmp_test_directory) / "skip"
    telescope_model_mst.model_files_exported = True
    export_model_files(telescope_model_mst, destination=destination, update_if_necessary=True)
    assert not destination.exists()


def test_compute_telescope_transmission_constant():
    transmission = {"function": "constant", "on_axis": {"value": 0.9}}
    assert compute_telescope_transmission(transmission, 10.0) == pytest.approx(0.9)


def test_compute_telescope_transmission_angular():
    transmission = {
        "function": "angular",
        "on_axis": {"value": 0.9},
        "amplitude": {"value": 0.1},
        "angular_scale": {"value": 2.0, "unit": "deg"},
        "power": {"value": 2.0},
        "outer_power": {"value": 2.0},
    }
    # t = sin(1 deg) / (2 deg); T = 0.9 / (1 + 0.1 * t**2)
    t = math.sin(math.radians(1.0)) / math.radians(2.0)
    assert compute_telescope_transmission(transmission, 1.0) == pytest.approx(
        0.9 / (1.0 + 0.1 * t**2.0), rel=1e-12
    )
    assert compute_telescope_transmission(transmission, 0.0) == pytest.approx(0.9)
    assert 0.0 < compute_telescope_transmission(transmission, 1.0) < 0.9


def test_module_public_names():
    assert model_utils.export_model_files is export_model_files
