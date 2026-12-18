#!/usr/bin/python3

import io
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable, Table

import simtools.simtel.simtel_file_writer as simtel_file_writer
from simtools.constants import SIM_TELARRAY_INCLUDE_FILENAME_MAX_LENGTH
from simtools.runtime.dependencies import (
    DEPENDENCY_METADATA_KEYS,
    SIMTEL_METADATA_BUILD_OPTION_KEYS,
)
from simtools.simtel.simtel_config_writer import (
    SimtelConfigWriter,
)

logger = logging.getLogger()


FADC_TEMPLATE_CONTRACT = {
    "table_format": "fadc_templates",
    "incompatible_tags": ["v2025-11-30-rc"],
}


def _write_fadc_templates(path):
    """Write a unified FADC template table with one row per template kind."""
    Table(
        rows=[
            ("single_pe", "HG", 1.0, 0.0, 0.0),
            ("intensity_dependent", "HG", 10.0, 0.0, 0.0),
        ],
        names=("template_kind", "gain", "intensity", "time", "amplitude"),
    ).write(path, format="ascii.ecsv", overwrite=True)
    return path


def test_incompatible_fadc_tag(simtel_config_writer, mocker, tmp_test_directory):
    mocker.patch(
        "simtools.simtel.simtel_config_writer.dependencies.get_build_options",
        return_value={"simtel_tag": "v2025-11-30-rc"},
    )
    _write_fadc_templates(Path(tmp_test_directory) / "pulse.ecsv")
    with pytest.raises(ValueError, match=r"fadc_templates.*v2025-11-30-rc"):
        simtel_config_writer._get_parameters_for_sim_telarray(
            {"fadc_pulse_shape": {"value": "pulse.ecsv"}},
            Path(tmp_test_directory) / "LSTN-01.cfg",
        )


@pytest.mark.parametrize(
    ("contract", "tag"),
    [({"table_format": "pulse"}, "v2025-11-30-rc"), (FADC_TEMPLATE_CONTRACT, "development")],
)
def test_compatible_fadc_tag(simtel_config_writer, mocker, contract, tag):
    mocker.patch(
        "simtools.simtel.simtel_config_writer.dependencies.get_build_options",
        return_value={"simtel_tag": tag},
    )
    simtel_config_writer._check_simtel_tag(contract)


def test_unknown_fadc_build_tag_warns(simtel_config_writer, mocker, caplog):
    mocker.patch(
        "simtools.simtel.simtel_config_writer.dependencies.get_build_options",
        side_effect=FileNotFoundError,
    )
    simtel_config_writer._check_simtel_tag(FADC_TEMPLATE_CONTRACT)
    assert "build options unavailable" in caplog.text


def test_missing_fadc_build_tag_warns(simtel_config_writer, mocker, caplog):
    mocker.patch(
        "simtools.simtel.simtel_config_writer.dependencies.get_build_options", return_value={}
    )
    simtel_config_writer._check_simtel_tag(FADC_TEMPLATE_CONTRACT)
    assert "build tag unavailable" in caplog.text


def test_fadc_build_tag_uses_runtime(simtel_config_writer, mocker):
    simtel_config_writer._context = simtel_config_writer._context.replace(run_time=["container"])
    get_options = mocker.patch(
        "simtools.simtel.simtel_config_writer.dependencies.get_build_options",
        return_value={"simtel_tag": "development"},
    )
    simtel_config_writer._check_simtel_tag(FADC_TEMPLATE_CONTRACT)
    get_options.assert_called_once_with(
        run_time=["container"], context=simtel_config_writer._context
    )


@pytest.fixture
def simtel_config_writer(model_version, run_context):
    return SimtelConfigWriter(
        site="North",
        model_version=model_version,
        label="test-simtel-config-writer",
        telescope_model_name="test_telescope",
        context=run_context.replace(
            software=SimpleNamespace(
                corsika_exe=Path("/mock/corsika_flat"),
                corsika_path=Path("/mock/corsika"),
                sim_telarray_path=Path("/mock/simtel"),
            )
        ),
    )


@pytest.fixture
def simtel_config_writer_south(model_version, run_context):
    return SimtelConfigWriter(
        site="South",
        model_version=model_version,
        layout_name="test_layout",
        label="test-simtel-config-writer-south",
        context=run_context.replace(
            software=SimpleNamespace(
                corsika_exe=Path("/mock/corsika_flat"),
                corsika_path=Path("/mock/corsika"),
                sim_telarray_path=Path("/mock/simtel"),
            )
        ),
    )


# Helper functions to reduce code duplication in tests
def create_trigger_dict(
    name,
    multiplicity=2,
    width=120.0,
    width_unit="ns",
    min_separation=None,
    minsep_unit="m",
    hard_stereo=True,
):
    """Create a standardized trigger dictionary for testing."""
    entry = {
        "name": name,
        "multiplicity": {"value": multiplicity},
        "width": {"value": width, "unit": width_unit},
        "hard_stereo": {"value": hard_stereo},
    }
    if min_separation is not None:
        entry["min_separation"] = {"value": min_separation, "unit": minsep_unit}
    return entry


def create_mock_telescope_model():
    """Create standard mock telescope model for testing."""
    return {
        "LSTS-01": mock.Mock(),
        "LSTS-02": mock.Mock(),
        "MSTS-01": mock.Mock(),
        "MSTS-02": mock.Mock(),
        "SSTS-01": mock.Mock(),
        "SSTS-02": mock.Mock(),
    }


def create_mock_array_triggers():
    """Create standard mock array triggers for testing."""
    return {
        "multiplicity": {"value": 2},
        "width": {"value": 400.0, "unit": "ns"},
        "min_separation": {"value": 30.0, "unit": "m"},
        "hard_stereo": {"value": False},
    }


def create_lsts_mock_trigger():
    """Create LSTS mock trigger response."""
    return {
        "multiplicity": {"value": 2},
        "width": {"value": 120.0, "unit": "ns"},
        "hard_stereo": {"value": True},
    }


def create_msts_different_params_mock_trigger():
    """Create MSTS mock trigger with different parameters."""
    return {
        "multiplicity": {"value": 2},
        "width": {"value": 300.0, "unit": "ns"},
        "min_separation": {"value": 25.0, "unit": "m"},
        "hard_stereo": {"value": False},
    }


def setup_mixed_trigger_test(
    simtel_config_writer, tmp_test_directory, lst_trigger, mst_trigger=None
):
    """Write the array trigger file for mock LST/MST/SST telescopes and return its lines."""
    telescope_model = create_mock_telescope_model()
    array_triggers = [
        {"name": "LSTS_array", **lst_trigger},
        {"name": "MSTS_array", **(mst_trigger or create_mock_array_triggers())},
        {"name": "SSTS_array", **create_mock_array_triggers()},
    ]
    result_file = simtel_config_writer._write_array_triggers_file(
        array_triggers, tmp_test_directory, telescope_model
    )

    assert result_file == "array_triggers.dat"
    file_path = tmp_test_directory / result_file
    assert file_path.exists()
    return file_path.read_text(encoding="utf-8").strip().split("\n")


def test_write_camera_file_skips_models_without_camera_components(
    simtel_config_writer, tmp_test_directory
):
    assert simtel_config_writer._write_camera_file({}, tmp_test_directory / "config.cfg") is None


def test_write_camera_file_uses_telescope_name_for_telescope_specific_camera(
    tmp_test_directory, model_version, mocker
):
    writer = SimtelConfigWriter(
        site="North",
        model_version=model_version,
        telescope_model_name="LSTN-01",
        telescope_design_model="LSTN-design",
    )
    parameters = {
        name: {"value": [], "owner": "LSTN-01"}
        for name in (
            "camera_rotate",
            "camera_pixel_types",
            "camera_pixel_layout",
            "camera_trigger_groups",
            "camera_trigger_members",
            "camera_trigger_type",
        )
    }
    mocker.patch.object(writer, "_camera_table_records", return_value=[])
    write_camera = mocker.patch(
        "simtools.simtel.simtel_config_writer.simtel_file_writer.write_camera_file",
        return_value="camera-LSTN-01.dat",
    )

    result = writer._write_camera_file(
        parameters, tmp_test_directory / "config.cfg", telescope_name="LSTN-01"
    )

    assert result == "camera-LSTN-01.dat"
    assert write_camera.call_args.args[1] == tmp_test_directory / "camera-LSTN-01.dat"


def test_write_camera_file_uses_telescope_name_for_mixed_camera(
    tmp_test_directory, model_version, mocker
):
    writer = SimtelConfigWriter(
        site="North",
        model_version=model_version,
        telescope_model_name="LSTN-02",
        telescope_design_model="LSTN-design",
    )
    parameters = {
        name: {"value": [], "owner": "LSTN-design"}
        for name in (
            "camera_rotate",
            "camera_pixel_types",
            "camera_pixel_layout",
            "camera_trigger_groups",
            "camera_trigger_members",
            "camera_trigger_type",
        )
    }
    parameters["camera_pixel_types"]["owner"] = "LSTN-02"
    mocker.patch.object(writer, "_camera_table_records", return_value=[])
    write_camera = mocker.patch(
        "simtools.simtel.simtel_config_writer.simtel_file_writer.write_camera_file",
        return_value="camera-LSTN-02.dat",
    )

    result = writer._write_camera_file(
        parameters, tmp_test_directory / "config.cfg", telescope_name="LSTN-02"
    )

    assert result == "camera-LSTN-02.dat"
    assert write_camera.call_args.args[1] == tmp_test_directory / "camera-LSTN-02.dat"


def test_write_camera_file_requires_all_camera_components(simtel_config_writer, tmp_test_directory):
    with pytest.raises(ValueError, match="Camera component parameters are missing"):
        simtel_config_writer._write_camera_file(
            {"camera_pixel_types": {"value": []}}, tmp_test_directory / "config.cfg"
        )


def test_write_camera_file_resolves_explicit_lightguide(
    simtel_config_writer, tmp_test_directory, mocker
):
    parameters = {
        "camera_rotate": {"value": 0.0},
        "camera_pixel_types": {
            "value": [
                {
                    "type_id": 1,
                    "pmt_type": 0,
                    "photocathode_shape": 0,
                    "photocathode_diameter_cm": 1.0,
                    "light_guide_shape": 1,
                    "light_guide_diameter_cm": 1.0,
                    "light_guide_depth_cm": 0.0,
                    "lightguide_angle_parameter": "lightguide_efficiency_vs_incidence_angle",
                }
            ]
        },
        "camera_pixel_layout": {"value": "layout.ecsv"},
        "camera_trigger_groups": {"value": "groups.ecsv"},
        "camera_trigger_members": {"value": "members.ecsv"},
        "camera_trigger_type": {"value": "majority"},
    }
    parameters["lightguide_efficiency_vs_incidence_angle"] = {"value": "angle.ecsv"}
    mocker.patch.object(simtel_config_writer, "_camera_table_records", return_value=[])
    mocker.patch.object(simtel_config_writer, "write_parameter_table", return_value="angle.dat")
    write_camera = mocker.patch(
        "simtools.simtel.simtel_config_writer.simtel_file_writer.write_camera_file"
    )

    simtel_config_writer._write_camera_file(parameters, tmp_test_directory / "config.cfg")

    configuration = write_camera.call_args.args[0]
    assert configuration["pixel_types"][0]["lightguide_angle_file"] == "angle.dat"
    simtel_config_writer.write_parameter_table.assert_called_once_with(
        "lightguide_efficiency_vs_incidence_angle",
        parameters["lightguide_efficiency_vs_incidence_angle"],
        tmp_test_directory,
        "lightguide_efficiency_vs_incidence_angle-config.dat",
        require_rows=True,
    )


def test_camera_pixels_join_optional_tables_by_pixel_id(
    simtel_config_writer, tmp_test_directory, mocker
):
    records = {
        "camera_pixel_layout": [{"pixel_id": 0, "x": 0.0}, {"pixel_id": 1, "x": 1.0}],
        "camera_pixel_relative_gain": [{"pixel_id": 1, "relative_gain": 1.2}],
    }
    parameters = {name: {"value": "table.ecsv"} for name in records}
    mocker.patch.object(
        simtel_config_writer,
        "_camera_table_records",
        side_effect=lambda _parameters, name, _destination: records[name],
    )

    pixels = simtel_config_writer._validated_camera_pixels(parameters, tmp_test_directory)

    assert [pixel["relative_detection_efficiency"] for pixel in pixels] == [1.0, 1.0]
    assert [pixel["relative_gain"] for pixel in pixels] == [1.0, 1.2]
    assert [pixel["enabled"] for pixel in pixels] == [True, True]


def test_camera_trigger_groups_take_kind_from_camera_trigger_type(
    simtel_config_writer, tmp_test_directory, mocker
):
    mocker.patch.object(
        simtel_config_writer, "_camera_table_records", return_value=[{"group_id": 0}]
    )

    groups = simtel_config_writer._camera_trigger_groups(
        {"camera_trigger_type": {"value": "digital_sum"}}, tmp_test_directory
    )

    assert groups == [{"group_id": 0, "kind": "digital_sum"}]


def test_add_required_parameters_writes_only_what_sim_telarray_requires():
    simtel_par = {}

    SimtelConfigWriter._add_required_parameters({}, simtel_par)

    assert simtel_par == {"stars": None}


def test_segmented_dual_mirror_telescope_keeps_model_mirror_list(
    simtel_config_writer, tmp_test_directory, mocker
):
    """The writer passes the mirror list of the model; the exporter decides on its presence."""
    parameters = {
        "mirror_class": {"value": 2},
        "primary_mirror_segmentation": {"value": [{"kind": "hex"}]},
        "mirror_list": {"value": "mirror_list-1.0.0.ecsv"},
    }
    mocker.patch.object(simtel_config_writer, "_write_camera_file", return_value=None)
    mocker.patch.object(
        simtel_config_writer,
        "_get_sim_telarray_config_parameter_name",
        side_effect=lambda parameter_name: parameter_name,
    )
    convert = mocker.patch.object(
        simtel_config_writer,
        "_convert_model_parameters_to_simtel_format",
        side_effect=lambda simtel_name, value, *_args, **_kwargs: (simtel_name, value),
    )

    result = simtel_config_writer._get_parameters_for_sim_telarray(
        parameters, tmp_test_directory / "config.cfg"
    )

    assert result["mirror_class"] == 2
    assert result["mirror_list"] == "mirror_list-1.0.0.ecsv"
    assert [call.kwargs["parameter_name"] for call in convert.call_args_list] == [
        "mirror_class",
        "primary_mirror_segmentation",
        "mirror_list",
    ]


def test_validate_include_file_name_length_rejects_long_names(simtel_config_writer):
    too_long_name = "a" * (SIM_TELARRAY_INCLUDE_FILENAME_MAX_LENGTH - 3) + ".cfg"

    with pytest.raises(ValueError, match=r"^sim_telarray include filename exceeds parser limit"):
        simtel_config_writer._validate_include_file_name_length(too_long_name)
    simtel_config_writer._validate_include_file_name_length("CTAO-LSTN-01.cfg")


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("bad<name.cfg", "Invalid sim_telarray include filename"),
        ("bad>name.cfg", "Invalid sim_telarray include filename"),
        ("bad\nname.cfg", "sim_telarray configuration values cannot contain control characters"),
        ("bad\rname.cfg", "sim_telarray configuration values cannot contain control characters"),
        ("bad\x00name.cfg", "sim_telarray configuration values cannot contain control characters"),
    ],
)
def test_validate_include_file_name_rejects_invalid_names(simtel_config_writer, filename, message):
    with pytest.raises(ValueError, match=message):
        simtel_config_writer._validate_include_file_name_length(filename)


@pytest.mark.parametrize("metadata", [{"AUTHOR": "bad\nline"}, {"bad\nkey": "value"}])
def test_global_metadata_rejects_control_characters(
    simtel_config_writer, tmp_test_directory, metadata
):
    with pytest.raises(ValueError, match="cannot contain control characters"):
        simtel_config_writer.write_telescope_config_file(
            tmp_test_directory / "config.txt", {}, global_metadata=metadata
        )


def test_write_tel_config_file(simtel_config_writer, io_handler, file_has_text):
    _file = io_handler.get_output_file(file_name="simtel-config-writer_telescope.txt")
    simtel_config_writer.write_telescope_config_file(
        config_file_path=_file,
        parameters={
            "num_gains": {
                "parameter": "num_gains",
                "value": 1,
                "unit": None,
            }
        },
    )
    assert file_has_text(_file, "num_gains = 1")

    simtel_config_writer.write_telescope_config_file(
        config_file_path=_file,
        parameters={
            "reference_point_longitude": {
                "parameter": "reference_point_longitude",
                "value": -70.316345,
                "unit": "deg",
            }
        },
    )
    assert not file_has_text(_file, "longitude = -70.316345")
    assert file_has_text(_file, "metaparam telescope set longitude=-70.316345")

    simtel_config_writer.write_telescope_config_file(
        config_file_path=_file,
        parameters={},
        additional_metadata={"nsb_applied_scaling_factor": 1.5},
    )
    assert file_has_text(_file, "metaparam telescope set nsb_applied_scaling_factor=1.5")


def test_write_tel_config_file_orders_generated_parameters_and_metadata(
    simtel_config_writer, tmp_test_directory, mocker
):
    mocker.patch.object(
        simtel_config_writer,
        "_write_camera_file",
        return_value="camera-MSTS-03.dat",
    )
    config_file = Path(tmp_test_directory) / "CTAO-MSTS-03.cfg"

    simtel_config_writer.write_telescope_config_file(
        config_file,
        {"fadc_pulse_shape": {"value": "pulse.dat"}},
        telescope_name="MSTS-03",
    )

    lines = config_file.read_text(encoding="utf-8").splitlines()
    parameter_lines = [line for line in lines if " = " in line and not line.startswith("%")]
    model_lines = [
        line
        for line in parameter_lines
        if line.split(" = ")[0] in {"camera_config_file", "discriminator_pulse_shape"}
        or line.startswith("fadc_pulse_shape")
    ]
    assert model_lines == [
        "camera_config_file = camera-MSTS-03.dat",
        "discriminator_pulse_shape = pulse.dat",
        "fadc_pulse_shape = pulse.dat",
    ]
    assert "metaparam telescope add camera_config_file" in lines
    assert "metaparam telescope add fadc_pulse_shape" in lines
    assert lines.count("metaparam telescope add discriminator_pulse_shape") == 1


def test_write_tel_config_adds_response_table_metadata(simtel_config_writer, tmp_test_directory):
    rows = []
    for gain in ("HG", "LG"):
        rows.extend(
            {
                "template_kind": "single_pe",
                "gain": gain,
                "intensity": 1.0,
                "time": time,
                "amplitude": amplitude,
            }
            for time, amplitude in ((0.0, 0.0), (1.0, 1.0))
        )
        for intensity in (10.0, 20.0):
            rows.extend(
                {
                    "template_kind": "intensity_dependent",
                    "gain": gain,
                    "intensity": intensity,
                    "time": time,
                    "amplitude": amplitude,
                }
                for time, amplitude in ((0.0, 0.0), (1.0, intensity))
            )
    QTable(rows=rows).write(
        Path(tmp_test_directory) / "fadc_pulse_shape-3.0.0.ecsv", format="ascii.ecsv"
    )
    config_file = Path(tmp_test_directory) / "CTAO-LSTN-01.cfg"
    simtel_config_writer.write_telescope_config_file(
        config_file,
        {
            "fadc_pulse_shape": {
                "value": "fadc_pulse_shape-3.0.0.ecsv",
                "owner": "LSTN-01",
            }
        },
        telescope_name="LSTN-01",
    )
    lines = config_file.read_text(encoding="utf-8").splitlines()
    assert "fadc_pulse_shape = fadc_pulse_shape-3.0.0-LSTN-01.dat" in lines
    assert (Path(tmp_test_directory) / "fadc_pulse_shape-3.0.0-LSTN-01.dat").is_file()
    assert "metaparam telescope add fadc_hg_response_table" in lines
    assert "metaparam telescope add fadc_lg_response_table" in lines


def test_write_tel_config_writes_legacy_pulse_shape_layout(
    simtel_config_writer, tmp_test_directory
):
    """Legacy tables (time, amplitude, amplitude_low_gain) are written as pulse tables."""
    QTable(
        {
            "time": [0.0, 1.0, 2.0] * u.ns,
            "amplitude": [0.0, 1.0, 0.5],
            "amplitude_low_gain": [0.0, 0.8, 0.4],
        }
    ).write(Path(tmp_test_directory) / "fadc_pulse_shape-2.0.0.ecsv", format="ascii.ecsv")
    config_file = Path(tmp_test_directory) / "CTAO-LSTN-01.cfg"

    simtel_config_writer.write_telescope_config_file(
        config_file,
        {"fadc_pulse_shape": {"value": "fadc_pulse_shape-2.0.0.ecsv", "owner": "LSTN-01"}},
        telescope_name="LSTN-01",
    )

    lines = config_file.read_text(encoding="utf-8").splitlines()
    assert "fadc_pulse_shape = fadc_pulse_shape-2.0.0-LSTN-01.dat" in lines
    assert not any(line.startswith("fadc_hg_response_table") for line in lines)
    written = (Path(tmp_test_directory) / "fadc_pulse_shape-2.0.0-LSTN-01.dat").read_text()
    assert [row.split() for row in written.splitlines()] == [
        ["0", "0", "0"],
        ["1", "1", "0.8"],
        ["2", "0.5", "0.4"],
    ]


def test_write_dummy_telescope_configuration_includes_camera_file(
    simtel_config_writer, tmp_test_directory
):
    config_file = Path(tmp_test_directory) / "InvalidTelescope.cfg"

    simtel_config_writer.write_dummy_telescope_configuration_file(
        {
            "num_gains": {"value": 1},
        },
        config_file,
        "InvalidTelescope",
    )

    lines = config_file.read_text(encoding="utf-8").splitlines()
    assert "camera_config_file = InvalidTelescope_single_pixel_camera.dat" in lines
    assert "metaparam telescope add camera_config_file" in lines


@pytest.mark.parametrize("value", ["value\ninjected = 1", "value\rinjected", "value\x00"])
def test_reject_control_characters_in_simtel_values(simtel_config_writer, value):
    with pytest.raises(ValueError, match="cannot contain control characters"):
        simtel_config_writer._get_value_string_for_simtel(value)


def test_get_value_string_for_simtel(simtel_config_writer):
    assert simtel_config_writer._get_value_string_for_simtel(None) == "none"
    assert simtel_config_writer._get_value_string_for_simtel(True) == 1
    assert simtel_config_writer._get_value_string_for_simtel(False) == 0
    assert simtel_config_writer._get_value_string_for_simtel([1, 2, 3]) == "1 2 3"
    assert simtel_config_writer._get_value_string_for_simtel(np.array([1, 2, 3])) == "1 2 3"
    assert simtel_config_writer._get_value_string_for_simtel(5) == 5


def test_convert_model_parameters_to_simtel_format(
    simtel_config_writer, tmp_test_directory, telescope_model_lst
):
    model_path = Path(tmp_test_directory) / "model"
    model_path.mkdir(exist_ok=True)

    simtel_name, value = simtel_config_writer._convert_model_parameters_to_simtel_format(
        "some_parameter", "some_value", model_path, {"LSTN-01": telescope_model_lst}
    )
    assert simtel_name == "some_parameter"
    assert value == "some_value"

    array_triggers = [
        {
            "name": "LSTN_single_telescope",
            "multiplicity": {"value": 1},
            "width": {"value": 10, "unit": "ns"},
            "min_separation": {"value": 40, "unit": "m"},
            "hard_stereo": {"value": True, "unit": None},
        },
    ]
    simtel_name, value = simtel_config_writer._convert_model_parameters_to_simtel_format(
        "array_triggers", array_triggers, model_path, {"LSTN-01": telescope_model_lst}
    )
    assert simtel_name == "array_triggers"
    assert value == "array_triggers.dat"

    with open(Path(model_path) / value) as f:
        content = f.read()
        assert "Trigger 1 of 1" in content
        assert "hardstereo" in content
        assert "minsep 4000" in content
        assert "width 10" in content


def test_convert_model_parameters_to_simtel_format_hard_stereo_false(
    simtel_config_writer, tmp_test_directory, telescope_model_lst
):
    model_path = Path(tmp_test_directory) / "model"
    model_path.mkdir(exist_ok=True)

    array_triggers = [
        {
            "name": "MSTS_single_telescope",
            "multiplicity": {"value": 1},
            "width": {"value": 10, "unit": "ns"},
            "min_separation": {"value": 40, "unit": "m"},
            "hard_stereo": {"value": False, "unit": None},
        },
    ]
    simtel_name, value = simtel_config_writer._convert_model_parameters_to_simtel_format(
        "array_triggers", array_triggers, model_path, {"MSTS-01": telescope_model_lst}
    )

    assert simtel_name == "array_triggers"
    assert value == "array_triggers.dat"

    with open(Path(model_path) / value) as f:
        content = f.read()
        assert "Trigger 1 of 1" in content
        assert "hardstereo" not in content
        assert "minsep 4000" in content
        assert "width 10" in content


def test_write_table_parameter_file_passes_through_non_dict_value(
    simtel_config_writer, tmp_test_directory
):
    result = simtel_config_writer._write_table_parameter_file(
        "fadc_pulse_shape",
        "already_a_file.dat",
        Path(tmp_test_directory) / "dummy.cfg",
        None,
    )

    assert result == "already_a_file.dat"


def test_convert_segmentation_records_to_simtel_file(simtel_config_writer, tmp_test_directory):
    config_path = Path(tmp_test_directory) / "telescope.cfg"
    result = simtel_config_writer._convert_model_parameters_to_simtel_format(
        "primary_segmentation",
        [
            {
                "kind": "ring",
                "count": 2,
                "r_min": {"value": 1, "unit": "cm"},
                "r_max": {"value": 2, "unit": "cm"},
                "dphi": {"value": 90, "unit": "deg"},
            }
        ],
        config_path,
        None,
        parameter_name="primary_mirror_segmentation",
        parameter_data={},
    )
    assert result == ("primary_segmentation", "primary_mirror_segmentation-telescope.dat")
    assert (Path(tmp_test_directory) / result[1]).is_file()


def test_convert_shared_segmentation_records_uses_design_name(tmp_test_directory):
    writer = SimtelConfigWriter(
        site="South",
        model_version="7.0.0",
        telescope_model_name="CTAO-SSTS-01",
        telescope_design_model="SSTS-design",
    )
    config_path = Path(tmp_test_directory) / "CTAO-SSTS-01.cfg"
    result = writer._convert_model_parameters_to_simtel_format(
        "primary_segmentation",
        [
            {
                "kind": "hex",
                "x": {"value": 0, "unit": "cm"},
                "y": {"value": 0, "unit": "cm"},
                "diameter": {"value": 1, "unit": "cm"},
            }
        ],
        config_path,
        None,
        parameter_name="primary_mirror_segmentation",
        parameter_data={"owner": "SSTS-design"},
    )

    assert result == ("primary_segmentation", "primary_mirror_segmentation-SSTS-design.dat")
    assert (Path(tmp_test_directory) / "primary_mirror_segmentation-SSTS-design.dat").is_file()


def test_get_sim_telarray_metadata_with_model_parameters(simtel_config_writer):
    model_parameters = {"mirror_class": {"value": 0}}

    tel_meta = simtel_config_writer._get_sim_telarray_metadata(
        "telescope", model_parameters, "test_telescope"
    )
    assert "metaparam telescope add mirror_class" in tel_meta

    site_meta = simtel_config_writer._get_sim_telarray_metadata("site", model_parameters, None)
    assert "metaparam global add mirror_class" in site_meta


def test_get_sim_telarray_metadata_without_model_parameters(simtel_config_writer):
    _tel = simtel_config_writer._get_sim_telarray_metadata(
        "telescope", None, simtel_config_writer._telescope_model_name
    )
    assert len(_tel) == 8
    assert f"camera_config_variant = {simtel_config_writer._telescope_model_name}" in _tel
    assert f"optics_config_variant = {simtel_config_writer._telescope_model_name}" in _tel
    # Check that variant fields have default value when telescope_design_model is not provided
    assert "camera_config_name = design_model_not_set" in _tel
    assert "optics_config_name = design_model_not_set" in _tel

    _site = simtel_config_writer._get_sim_telarray_metadata("site", None, None)
    assert f"site_config_name = {simtel_config_writer._site}" in _site
    assert f"array_config_name = {simtel_config_writer._layout_name}" in _site

    with pytest.raises(ValueError, match=r"^Unknown metadata type"):
        simtel_config_writer._get_sim_telarray_metadata("unknown", None, None)


def test_get_sim_telarray_metadata_includes_falsey_additional_metadata(simtel_config_writer):
    metadata = simtel_config_writer._get_sim_telarray_metadata(
        "site",
        None,
        None,
        {"primary": "gamma", "azimuth_angle": 0.0, "ha_angle": 0.0},
    )

    assert "metaparam global set primary=gamma" in metadata
    assert "metaparam global set azimuth_angle=0.0" in metadata
    assert "metaparam global set ha_angle=0.0" in metadata


def test_get_sim_telarray_metadata_raises_for_unknown_additional_metadata(simtel_config_writer):
    with pytest.raises(KeyError, match=r"Unknown sim_telarray metadata key emitted by writer"):
        simtel_config_writer._get_sim_telarray_metadata(
            "site", None, None, {"unknown_metadata_key": 1}
        )


def test_write_simtools_parameters_validates_metadata_lines(simtel_config_writer):
    file_obj = io.StringIO()

    with (
        mock.patch(
            "simtools.simtel.simtel_config_writer.dependencies.get_build_options",
            return_value={"avx_flag": ""},
        ),
        pytest.raises(ValueError, match=r"Empty string metadata value"),
    ):
        simtel_config_writer._write_simtools_parameters(file_obj)


def test_write_simtools_parameters(simtel_config_writer, tmp_test_directory, file_has_text):
    # Create a mock file to write to
    test_file = tmp_test_directory / "test_simtools_params.txt"
    with open(test_file, "w") as f:
        simtel_config_writer._write_simtools_parameters(f)

    # Check basic parameters are written
    assert file_has_text(test_file, "% Simtools parameters")
    assert file_has_text(test_file, "metaparam global set simtools_version")
    assert file_has_text(
        test_file,
        "metaparam global set simtools_model_production_version = "
        f"{simtel_config_writer._model_version}",
    )

    # Test with sim_telarray_path and build_opts.yml
    build_opts_file = tmp_test_directory / "build_opts.yml"
    with open(build_opts_file, "w") as f:
        f.write("build_date: 2023-01-01\nversion: 1.0.0")

    simtel_config_writer._context.software.sim_telarray_path = Path(tmp_test_directory)
    with open(test_file, "w") as f:
        simtel_config_writer._write_simtools_parameters(f)
        f.flush()

        # Check build_opts parameters are included
        assert file_has_text(test_file, "metaparam global set simtools_")

    # Test with invalid sim_telarray_path
    simtel_config_writer._context.software.sim_telarray_path = tmp_test_directory / "nonexistent"
    with open(test_file, "w") as f:
        simtel_config_writer._write_simtools_parameters(f)
    # Should still write basic parameters without build_opts
    assert file_has_text(test_file, "% Simtools parameters")
    assert file_has_text(test_file, "metaparam global set simtools_version")


def test_write_single_mirror_list_file(simtel_config_writer, tmp_test_directory, file_has_text):
    mirror_number = 1
    mirrors = mock.Mock()
    mirrors.get_single_mirror_parameters.return_value = (
        None,
        None,
        1.2 * u.m,
        16.0 * u.m,
        0,
    )
    single_mirror_list_file = tmp_test_directory / "single_mirror_list.dat"

    simtel_config_writer.write_single_mirror_list_file(
        mirror_number, mirrors, single_mirror_list_file, set_focal_length_to_zero=False
    )

    assert single_mirror_list_file.exists()
    assert file_has_text(single_mirror_list_file, "0. 0. 120.0 1600.0 0 0.")

    simtel_config_writer.write_single_mirror_list_file(
        mirror_number, mirrors, single_mirror_list_file, set_focal_length_to_zero=True
    )

    assert file_has_text(single_mirror_list_file, "0. 0. 120.0 0 0 0.")


@pytest.mark.parametrize(
    ("shape", "width", "exp", "expected_sigtime", "expected_twidth", "expected_exptime"),
    [
        ("gauss", 2.5, 0.0, 2.5, 0.0, 0.0),
        ("tophat", 5.0, 0.0, 0.0, 5.0, 0.0),
        ("exponential", 0.0, 3.2, 0.0, 0.0, 3.2),
        ("gauss-exponential", 3.2, 3.2, 3.2, 0.0, 3.2),
        ("GAUSS", 1.5, 0.0, 1.5, 0.0, 0.0),  # case insensitive
    ],
)
def test_get_flasher_parameters_for_sim_telarray_valid_shapes(
    simtel_config_writer, shape, width, exp, expected_sigtime, expected_twidth, expected_exptime
):
    parameters = {
        "flasher_pulse_shape": {"value": [shape, width, exp]},
    }
    result = simtel_config_writer._get_flasher_parameters_for_sim_telarray(parameters, {})

    assert result["laser_pulse_sigtime"] == pytest.approx(expected_sigtime)
    assert result["laser_pulse_twidth"] == pytest.approx(expected_twidth)
    assert result["laser_pulse_exptime"] == pytest.approx(expected_exptime)


@pytest.mark.parametrize("shape", ["unknown_shape", ""])
def test_get_flasher_parameters_for_sim_telarray_invalid_shapes(
    simtel_config_writer, caplog, shape
):
    parameters = {
        # Provide unified list but with an invalid shape token
        "flasher_pulse_shape": {"value": [shape, 0.0, 0.0]},
    }

    with caplog.at_level(logging.WARNING):
        result = simtel_config_writer._get_flasher_parameters_for_sim_telarray(parameters, {})

    assert all(
        result[key] == pytest.approx(0.0)
        for key in ["laser_pulse_sigtime", "laser_pulse_twidth", "laser_pulse_exptime"]
    )
    assert f"Flasher pulse shape '{shape}' without width definition" in caplog.text


def test_write_array_triggers_file_different_parameters(simtel_config_writer, tmp_test_directory):

    lines = setup_mixed_trigger_test(
        simtel_config_writer,
        tmp_test_directory,
        create_lsts_mock_trigger(),
        create_msts_different_params_mock_trigger(),
    )

    # Should have comment, hardstereo line for LSTs, individual and combined lines
    assert "# Array trigger definition" in lines[0]

    # Check that LST line has hardstereo
    lst_line = next(line for line in lines if "hardstereo" in line)
    assert "Trigger 2 of 1, 2 width 120.0 hardstereo" in lst_line

    # Check that MSTs have their own line (different parameters)
    mst_line = next(line for line in lines if "3, 4" in line and "width 300.0" in line)
    assert "Trigger 2 of 3, 4 width 300.0 minsep 2500.0" in mst_line

    # Check that SSTs have their own line (different parameters)
    sst_line = next(
        line for line in lines if "5, 6" in line and "width 400.0" in line and "3000" in line
    )
    assert "Trigger 2 of 5, 6 width 400.0 minsep 3000.0" in sst_line

    # Check that there's a combined line with all non-hardstereo telescopes using shortest values
    combined_line = next(line for line in lines if "3, 4, 5, 6" in line)
    assert "Trigger 2 of 3, 4, 5, 6 width 300.0 minsep 2500.0" in combined_line  # shortest values


def test_trigger_line(simtel_config_writer):
    tel_list = [1, 2, 3]
    width = 120.0 * u.ns
    minsep = 30.0 * u.m

    line = simtel_config_writer._trigger_line(2, tel_list, width, minsep, hardstereo=True)
    assert line == "Trigger 2 of 1, 2, 3 width 120.0 ns hardstereo minsep 30.0 m"

    line = simtel_config_writer._trigger_line(2, tel_list, width, minsep, hardstereo=False)
    assert line == "Trigger 2 of 1, 2, 3 width 120.0 ns minsep 30.0 m"

    line = simtel_config_writer._trigger_line(2, tel_list, width, None, hardstereo=True)
    assert line == "Trigger 2 of 1, 2, 3 width 120.0 ns hardstereo"


def _read_pulse_table(path: Path):
    """Helper to read pulse table two-column file into arrays."""
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh.readlines() if not ln.startswith("#")]
    t_vals = []
    y_vals = []
    for ln in lines:
        if not ln:
            continue
        t_str, y_str = ln.split()
        t_vals.append(float(t_str))
        y_vals.append(float(y_str))
    return np.array(t_vals), np.array(y_vals)


def test_write_light_pulse_table_gauss_exp_conv_creates_normalized_file(tmp_test_directory):
    out = Path(tmp_test_directory) / "pulse_shape_test.dat"
    result = simtel_file_writer.write_light_pulse_table_gauss_exp_conv(
        file_path=out,
        width_ns=2.5,
        exp_decay_ns=5.0,
        dt_ns=0.2,
        fadc_sum_bins=40,
        time_margin_ns=5.0,
    )
    assert isinstance(result, Path)
    assert out.exists()
    t, y = _read_pulse_table(out)
    assert y.size == t.size
    assert y.size > 2
    assert np.isclose(y.max(), 1.0, atol=1e-2)
    # With centering enabled in the writer, the time axis is shifted so the peak is at ~0.
    margin = 5.0
    bins = 40.0
    dt = 0.2
    assert np.allclose(np.diff(t), dt, atol=1e-9)
    # Peak near t=0
    i_max = int(np.argmax(y))
    assert abs(t[i_max]) <= dt
    # Coverage at least bins + 2*margin (symmetric window after centering)
    expected_span = bins + 2 * margin
    assert (t[-1] - t[0]) >= (expected_span - dt)


def test_write_light_pulse_table_gauss_exp_conv_missing_params_raises(tmp_test_directory):
    out = Path(tmp_test_directory) / "pulse_missing_params.dat"
    with pytest.raises(ValueError, match="width_ns"):
        simtel_file_writer.write_light_pulse_table_gauss_exp_conv(
            file_path=out,
            width_ns=None,
            exp_decay_ns=5.0,
            fadc_sum_bins=10,
        )


def test_write_array_triggers_file_without_minsep(simtel_config_writer, tmp_test_directory):
    def trigger(name, width):
        return {
            "name": name,
            "multiplicity": {"value": 3},
            "width": {"value": width, "unit": "ns"},
            "hard_stereo": {"value": False},
        }

    array_triggers = [
        trigger("LSTS_array", 300.0),
        trigger("MSTS_array", 400.0),
        trigger("SSTS_array", 400.0),
    ]
    telescope_model = dict.fromkeys(
        ["LSTS-01", "LSTS-02", "MSTS-01", "MSTS-02", "SSTS-01", "SSTS-02"]
    )
    simtel_config_writer._write_array_triggers_file(
        array_triggers, tmp_test_directory, telescope_model
    )

    lines = (tmp_test_directory / "array_triggers.dat").read_text(encoding="utf-8").splitlines()
    assert lines == [
        "# Array trigger definition",
        "Trigger 3 of 1, 2 width 300.0",
        "Trigger 3 of 3, 4, 5, 6 width 400.0",
        "Trigger 3 of 1, 2, 3, 4, 5, 6 width 300.0",
    ]


def test_write_simtools_parameters_without_corsika(
    simtel_config_writer, tmp_test_directory, file_has_text
):
    test_file = tmp_test_directory / "test_simtools_params.txt"
    simtel_config_writer._context.software.corsika_exe = None
    with open(test_file, "w") as f:
        simtel_config_writer._write_simtools_parameters(f)
    assert file_has_text(test_file, "metaparam global set simtools_corsika_exec = not_available")


def test_write_simtools_parameters_without_build_options(simtel_config_writer, tmp_test_directory):
    simtel_config_writer._context.software.sim_telarray_path = tmp_test_directory / "nonexistent"
    simtel_config_writer._context.software.corsika_path = tmp_test_directory / "nonexistent"
    test_file = tmp_test_directory / "test_simtools_params_no_build.txt"
    with open(test_file, "w") as f:
        simtel_config_writer._write_simtools_parameters(f)
    content = Path(test_file).read_text(encoding="utf-8")
    for key in SIMTEL_METADATA_BUILD_OPTION_KEYS:
        assert f"metaparam global set simtools_{key} = not_available" in content
    for key in DEPENDENCY_METADATA_KEYS:
        assert f"metaparam global set {key} = " in content


def test_write_simtools_parameters_with_minimal_dependency_manifest(
    simtel_config_writer, tmp_test_directory, monkeypatch
):
    manifest = Path(tmp_test_directory) / "minimal_dependency_manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_MANIFEST", str(manifest))
    test_file = Path(tmp_test_directory) / "test_simtools_params_minimal_manifest.txt"
    with open(test_file, "w") as f:
        simtel_config_writer._write_simtools_parameters(f)
    content = test_file.read_text(encoding="utf-8")
    assert "metaparam global set simtools_git_revision = not_available" in content
    assert "metaparam global set simtools_python_version = not_available" in content
    assert re.search(
        r"metaparam global set simtools_dependency_manifest_sha256 = [0-9a-f]{64}\n", content
    )


def test_write_angular_distribution_table_lambertian(tmp_test_directory):
    file_path = Path(tmp_test_directory) / "lambertian.dat"

    # Test default parameters
    simtel_file_writer.write_angular_distribution_table_lambertian(
        file_path=file_path,
        max_angle_deg=90.0,
        n_samples=100,
    )

    assert file_path.exists()
    content = file_path.read_text().splitlines()

    # Check header
    assert content[0].startswith("# angle[deg] relative_intensity")

    # Check number of lines (header + n_samples)
    assert len(content) == 101

    # Check first and last values
    first_line = content[1].split()
    last_line = content[-1].split()

    # Angle 0 -> cos(0) = 1
    assert float(first_line[0]) == pytest.approx(0.0)
    assert float(first_line[1]) == pytest.approx(1.0)

    # Angle 90 -> cos(90) = 0
    assert float(last_line[0]) == pytest.approx(90.0)
    assert float(last_line[1]) == pytest.approx(0.0, abs=1e-7)

    # Test with max_angle > 90 (should be clipped to 0)
    file_path_large = Path(tmp_test_directory) / "lambertian_large.dat"
    simtel_file_writer.write_angular_distribution_table_lambertian(
        file_path=file_path_large,
        max_angle_deg=180.0,
        n_samples=181,
    )

    content_large = file_path_large.read_text().splitlines()
    # Angle 180 -> cos(180) = -1 -> clipped to 0
    last_line_large = content_large[-1].split()
    assert float(last_line_large[0]) == pytest.approx(180.0)
    assert float(last_line_large[1]) == pytest.approx(0.0)


def _fadc_table(amplitudes, with_low_gain_reference=True):
    rows = []
    for gain, gain_amplitudes in (("HG", [1.0, 0.5]), ("LG", [2.0, 1.0])):
        if gain == "LG" and not with_low_gain_reference:
            continue
        rows.extend(
            {
                "template_kind": "single_pe",
                "gain": gain,
                "intensity": 1.0,
                "time": time,
                "amplitude": amplitude,
            }
            for time, amplitude in zip([0.0, 1.0], gain_amplitudes, strict=True)
        )
        for intensity in (10.0, 20.0):
            rows.extend(
                {
                    "template_kind": "intensity_dependent",
                    "gain": gain,
                    "intensity": intensity,
                    "time": time,
                    "amplitude": amplitude * intensity,
                }
                for time, amplitude in zip([0.0, 1.0], gain_amplitudes, strict=True)
            )
    table = QTable(rows=rows)
    table["time"] = np.tile([0.0, 1e-9], len(rows) // 2) * u.s
    return table


def test_unified_fadc_config_export(simtel_config_writer, tmp_test_directory):
    _fadc_table([]).write(
        Path(tmp_test_directory) / "fadc_pulse_shape-3.0.0.ecsv", format="ascii.ecsv"
    )
    result = simtel_config_writer._get_parameters_for_sim_telarray(
        {"fadc_pulse_shape": {"value": "fadc_pulse_shape-3.0.0.ecsv"}},
        Path(tmp_test_directory) / "LSTN-01.cfg",
    )
    assert {
        name: value
        for name, value in result.items()
        if name in {"fadc_hg_response_table", "fadc_lg_response_table"}
        or name.endswith("pulse_shape")
        or name == "stars"
    } == {
        "fadc_hg_response_table": "fadc_hg_response_table-LSTN-01.dat",
        "fadc_lg_response_table": "fadc_lg_response_table-LSTN-01.dat",
        "fadc_pulse_shape": "fadc_pulse_shape-LSTN-01.dat",
        "discriminator_pulse_shape": "fadc_pulse_shape-LSTN-01.dat",
        "stars": None,
    }
    assert "fadc_lg_noise" not in result
    assert (Path(tmp_test_directory) / result["fadc_pulse_shape"]).read_text().splitlines() == [
        "0 1 2",
        "1 0.5 1",
    ]
    assert (
        Path(tmp_test_directory) / result["fadc_hg_response_table"]
    ).read_text().splitlines() == [
        "10 0 10",
        "10 1 5",
        "20 0 20",
        "20 1 10",
    ]

    _fadc_table([], with_low_gain_reference=False).write(
        Path(tmp_test_directory) / "fadc_pulse_shape-no-lg.ecsv", format="ascii.ecsv"
    )
    with pytest.raises(ValueError, match="no LG reference pulse"):
        simtel_config_writer._get_parameters_for_sim_telarray(
            {"fadc_pulse_shape": {"value": "fadc_pulse_shape-no-lg.ecsv"}},
            Path(tmp_test_directory) / "LSTN-02.cfg",
        )


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({"fadc_pulse_shape": {"value": "fadc.dat"}}, "fadc.dat"),
        (
            {
                "fadc_pulse_shape": {"value": "fadc.dat"},
                "discriminator_pulse_shape": {"value": "disc.dat"},
            },
            "disc.dat",
        ),
        ({}, None),
    ],
)
def test_discriminator_pulse_shape_defaults_to_fadc_pulse_shape(
    simtel_config_writer, mocker, tmp_test_directory, parameters, expected
):
    mocker.patch.object(simtel_config_writer, "_write_camera_file", return_value=None)
    mocker.patch.object(
        simtel_config_writer,
        "_get_sim_telarray_config_parameter_name",
        side_effect=lambda parameter_name: parameter_name,
    )
    mocker.patch.object(
        simtel_config_writer,
        "_convert_model_parameters_to_simtel_format",
        side_effect=lambda simtel_name, value, *_args, **_kwargs: (simtel_name, value),
    )

    result = simtel_config_writer._get_parameters_for_sim_telarray(
        parameters, tmp_test_directory / "config.cfg"
    )

    assert result.get("discriminator_pulse_shape") == expected


def test_dual_mirror_telescope_without_mirror_list_writes_no_mirror_list(
    simtel_config_writer, tmp_test_directory, mocker
):
    """Without a model mirror list the writer adds none (the exporter writes 'none')."""
    mocker.patch.object(simtel_config_writer, "_write_camera_file", return_value=None)
    mocker.patch.object(
        simtel_config_writer,
        "_get_sim_telarray_config_parameter_name",
        side_effect=lambda parameter_name: parameter_name,
    )
    mocker.patch.object(
        simtel_config_writer,
        "_convert_model_parameters_to_simtel_format",
        side_effect=lambda simtel_name, value, *_args, **_kwargs: (simtel_name, value),
    )

    result = simtel_config_writer._get_parameters_for_sim_telarray(
        {"mirror_class": {"value": 2}}, tmp_test_directory / "config.cfg"
    )

    assert "mirror_list" not in result


def _trigger_entry(multiplicity, width, min_separation=None, hard_stereo=False):
    """Return one array trigger entry with model units (widths in ns, separations in m)."""
    entry = {
        "multiplicity": {"value": multiplicity},
        "width": {"value": width, "unit": "ns"},
        "hard_stereo": {"value": hard_stereo},
    }
    if min_separation is not None:
        entry["min_separation"] = {"value": min_separation, "unit": "m"}
    return entry


def test_write_array_triggers_file_uses_multiplicity_of_each_group(
    simtel_config_writer, tmp_test_directory
):
    telescope_model = dict.fromkeys(["LSTS-01", "LSTS-02", "MSTS-01", "MSTS-02", "MSTS-03"])
    array_triggers = [
        {"name": "LSTS_array", **_trigger_entry(3, 120.0)},
        {"name": "MSTS_array", **_trigger_entry(2, 300.0, min_separation=25.0)},
    ]

    simtel_config_writer._write_array_triggers_file(
        array_triggers, tmp_test_directory, telescope_model
    )

    lines = (tmp_test_directory / "array_triggers.dat").read_text(encoding="utf-8").splitlines()
    assert lines[1:] == [
        "Trigger 3 of 1, 2 width 120.0",
        "Trigger 2 of 3, 4, 5 width 300.0 minsep 2500.0",
        # combined line: smallest multiplicity and width, smallest separation of the groups
        "Trigger 2 of 1, 2, 3, 4, 5 width 120.0 minsep 2500.0",
    ]


def test_write_array_triggers_file_combined_line_uses_minimum_multiplicity(
    simtel_config_writer, tmp_test_directory
):
    telescope_model = dict.fromkeys(["LSTS-01", "MSTS-01", "MSTS-02"])
    array_triggers = [
        {"name": "LSTS_single_telescope", **_trigger_entry(1, 120.0)},
        {"name": "MSTS_array", **_trigger_entry(4, 200.0)},
    ]

    simtel_config_writer._write_array_triggers_file(
        array_triggers, tmp_test_directory, telescope_model
    )

    lines = (tmp_test_directory / "array_triggers.dat").read_text(encoding="utf-8").splitlines()
    assert lines[1:] == [
        "Trigger 1 of 1 width 120.0",
        "Trigger 4 of 2, 3 width 200.0",
        "Trigger 1 of 1, 2, 3 width 120.0",
    ]


def test_write_array_triggers_file_missing_entry_names_expected_entry(
    simtel_config_writer, tmp_test_directory
):
    with pytest.raises(ValueError, match="'LSTS_single_telescope'"):
        simtel_config_writer._write_array_triggers_file(
            [{"name": "LSTS_array", **_trigger_entry(2, 120.0)}],
            tmp_test_directory,
            dict.fromkeys(["LSTS-01"]),
        )


def test_conversion_does_not_swallow_array_trigger_errors(simtel_config_writer, tmp_test_directory):
    array_triggers = [{"name": "LSTS_array", **_trigger_entry(2, 120.0)}]
    with pytest.raises(ValueError, match="'LSTS_single_telescope'"):
        simtel_config_writer._convert_model_parameters_to_simtel_format(
            "array_triggers",
            array_triggers,
            tmp_test_directory,
            dict.fromkeys(["LSTS-01"]),
        )


def test_dummy_camera_file_references_written_funnel_file(simtel_config_writer, tmp_test_directory):
    config_file = Path(tmp_test_directory) / "Dummy.cfg"
    simtel_config_writer.write_dummy_telescope_configuration_file({}, config_file, "Dummy")

    camera_text = (tmp_test_directory / "Dummy_single_pixel_camera.dat").read_text(encoding="utf-8")
    funnel_file = camera_text.split('"')[1]
    assert funnel_file == "Dummy_funnel.dat"
    assert (Path(tmp_test_directory) / funnel_file).is_file()


def test_write_telescope_config_serializes_nonuniform_nsb_by_pixel(
    simtel_config_writer, tmp_test_directory, mocker
):
    config_path = Path(tmp_test_directory) / "telescope.cfg"
    mocker.patch.object(
        simtel_config_writer,
        "_get_parameters_for_sim_telarray",
        return_value={"nightsky_background": [0.25, 0.3, 0.35]},
    )
    mocker.patch.object(simtel_config_writer, "_get_sim_telarray_metadata", return_value=[])

    simtel_config_writer.write_telescope_config_file(config_path, {})

    lines = config_path.read_text().splitlines()
    assert [line for line in lines if line.startswith("nightsky_background")] == [
        "nightsky_background = (0-0): 0.25",
        "nightsky_background = (1-1): 0.3",
        "nightsky_background = (2-2): 0.35",
    ]


@pytest.mark.parametrize("rates", [[0.2], [0.2, 0.2, 0.2]])
def test_write_telescope_config_serializes_uniform_nsb_for_all_pixels(
    simtel_config_writer, tmp_test_directory, mocker, rates
):
    config_path = Path(tmp_test_directory) / "telescope.cfg"
    mocker.patch.object(
        simtel_config_writer,
        "_get_parameters_for_sim_telarray",
        return_value={"nightsky_background": rates},
    )
    mocker.patch.object(simtel_config_writer, "_get_sim_telarray_metadata", return_value=[])

    simtel_config_writer.write_telescope_config_file(config_path, {})

    assert "nightsky_background = all: 0.2\n" in config_path.read_text()
