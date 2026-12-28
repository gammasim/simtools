"""Tests of the obdeect camera configuration exporter."""

import json
import math
import re
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.table import Table
from obdeect.camera import model as camera_schema
from scipy.constants import elementary_charge

from simtools.camera.backends.obdeect import model as obdeect_model
from simtools.constants import RESOURCE_PATH
from tests.unit_tests.builders.obdeect_camera import (
    ANALOG_STEP_NS,
    PIXEL_IDS,
    TRACE_LENGTH_NS,
    TRACE_START_NS,
    camera_parameters,
    camera_pixel_types,
    camera_tables,
    digital_parameters,
    digital_with_members,
    export_camera_model,
    file_entry,
    majority_parameters,
    scalar_entry,
    with_units,
)


def test_schema_constants():
    assert obdeect_model.NATIVE_CAMERA_SCHEMA == camera_schema.SCHEMA


def test_required_parameter_resource_contains_expected_groups():
    required = yaml.safe_load(
        (Path(RESOURCE_PATH) / "obdeect_camera_required_parameters.yml").read_text(encoding="utf-8")
    )
    assert set(required) == {
        "common_scalars",
        "common_tables",
        "photomultiplier",
        "low_gain",
        "kinds",
    }
    assert "focal_length" in required["common_scalars"]
    assert "camera_pixel_layout" in required["common_tables"]
    assert "fadc_lg_sensitivity" in required["low_gain"]
    assert set(required["kinds"]) == {"analog_sum", "majority", "digital_sum"}
    assert "fadc_sensitivity" in required["low_gain"]
    assert {"dsum_threshold", "dsum_prescale", "dsum_presum_max"} <= set(
        required["kinds"]["digital_sum"]
    )


def test_export_units_and_geometry():
    model = export_camera_model()
    pixels = model["pixels"]
    assert model["schema"] == "obdeect.camera.model"
    assert model["pixel_size"] == pytest.approx(0.05)
    assert np.hypot(pixels["x"][1], pixels["y"][1]) == pytest.approx(0.05)
    assert np.hypot(pixels["x"][0], pixels["y"][0]) == pytest.approx(0.0)
    assert set(pixels["nz"]) == {1.0}
    assert set(pixels["z"]) == {0.0}
    assert pixels["nsb_rate"] == pytest.approx([0.2] * 7)
    assert pixels["time_offset"] == pytest.approx([0.0] * 7)


def test_z_offset_from_layout_is_written_in_metres():
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["z_offset_cm"][2] = 3.0
    model = export_camera_model(tables=tables)
    assert model["pixels"]["z"][2] == pytest.approx(0.03)


def test_pixel_order_and_identifiers_preserved():
    model = export_camera_model()
    assert model["pixels"]["id"] == PIXEL_IDS
    assert model["pixels"]["module"] == [1] * 7
    assert model["pixels"]["enabled"] == [1] * 7


def test_detection_and_spe_sections():
    model = export_camera_model()
    qe = model["detection"]["quantum_efficiency"]
    assert qe["x"] == [300.0, 400.0, 500.0]
    assert qe["y"] == pytest.approx([0.2, 0.3, 0.25])
    assert model["detection"]["collection_efficiency"] == pytest.approx(0.9)
    light_guide = model["detection"]["light_guide"]
    assert light_guide["x"] == pytest.approx(np.deg2rad([0.0, 30.0, 60.0]))
    assert model["spe"]["time_jitter"] == pytest.approx(0.7)
    assert model["spe"]["amplitude_pdf"]["y"] == pytest.approx([0.25, 0.5, 0.25])


def test_nsb_amplitude_pdf_uses_response_with_afterpulses():
    spe = export_camera_model()["spe"]
    assert spe["amplitude_pdf_nsb"]["x"] == pytest.approx([0.0, 1.0, 2.0])
    assert spe["amplitude_pdf_nsb"]["y"] == pytest.approx([0.25, 0.4, 0.35])
    assert spe["amplitude_pdf"]["y"] == pytest.approx([0.25, 0.5, 0.25])


def test_nsb_amplitude_pdf_omitted_without_afterpulse_column():
    tables = camera_tables()
    tables["pm_photoelectron_spectrum.ecsv"].remove_column("response_with_ap")
    model = export_camera_model(tables=tables)
    assert "amplitude_pdf_nsb" not in model["spe"]
    assert model["spe"]["amplitude_pdf"]["y"] == pytest.approx([0.25, 0.5, 0.25])


def test_nsb_amplitude_pdf_keeps_raw_columns_untrimmed():
    tables = camera_tables()
    tables["pm_photoelectron_spectrum.ecsv"]["response_with_ap"] = [0.25, 0.4, 0.0]
    model = export_camera_model(tables=tables)
    assert model["spe"]["amplitude_pdf_nsb"]["y"] == pytest.approx([0.25, 0.4, 0.0])
    assert len(model["spe"]["amplitude_pdf_nsb"]["x"]) == 3


def test_two_gains_and_electronics():
    model = export_camera_model()
    electronics = model["electronics"]
    assert electronics["sampling_rate"] == pytest.approx(1.024)
    assert electronics["n_samples"] == 40
    assert electronics["readout_offset"] == pytest.approx(-9.0 / 1.024)
    assert electronics["analog_step"] == pytest.approx(ANALOG_STEP_NS)
    assert electronics["trace_start"] == pytest.approx(TRACE_START_NS)
    assert electronics["trace_length"] == pytest.approx(TRACE_LENGTH_NS)
    assert electronics["photon_delay"] == pytest.approx(0.0)
    assert electronics["fadc_ac_coupled"] is True
    assert electronics["disc_ac_coupled"] is True
    high, low = electronics["gains"]
    assert high["amplitude"] == pytest.approx(25.0)
    assert low["amplitude"] == pytest.approx(1.28)
    assert high["pedestal"] == pytest.approx(400.0)
    assert low["max_signal"] == pytest.approx(4288)
    assert max(high["pulse_shape"]["y"]) == pytest.approx(1.0)
    assert max(low["pulse_shape"]["y"]) == pytest.approx(1.0)
    assert low["pulse_shape"]["y"][1] == pytest.approx(1.0)


def test_coupling_flags_written_as_given():
    parameters = camera_parameters()
    parameters["fadc_ac_coupled"] = scalar_entry(False)
    parameters["disc_ac_coupled"] = scalar_entry(False)
    electronics = export_camera_model(parameters=parameters)["electronics"]
    assert electronics["fadc_ac_coupled"] is False
    assert electronics["disc_ac_coupled"] is False


@pytest.mark.parametrize("name", ["fadc_ac_coupled", "disc_ac_coupled", "flatfielding"])
def test_non_boolean_flag_raises(name):
    parameters = camera_parameters()
    parameters[name] = scalar_entry("yes")
    with pytest.raises(ValueError, match=f"{name} must be true or false"):
        export_camera_model(parameters=parameters)


def test_single_gain_keeps_high_gain_only():
    parameters = camera_parameters()
    parameters["num_gains"] = scalar_entry(1)
    model = export_camera_model(parameters=parameters)
    assert len(model["electronics"]["gains"]) == 1
    assert len(model["variations"]["pedestal_sigma"]) == 1
    assert len(model["variations"]["sensitivity_relative_sigma"]) == 1
    assert len(model["variations"]["pedestal_event_sigma"]) == 1


def test_single_gain_does_not_need_low_gain_parameters():
    parameters = camera_parameters()
    parameters["num_gains"] = scalar_entry(1)
    for name in ("fadc_lg_var_sensitivity", "fadc_lg_sensitivity", "fadc_lg_var_pedestal"):
        del parameters[name]
    model = export_camera_model(parameters=parameters)
    assert model["variations"]["pedestal_sigma"] == pytest.approx([0.0])


def test_low_gain_max_signal_negative_takes_high_gain_limit():
    parameters = camera_parameters()
    parameters["fadc_lg_max_signal"] = scalar_entry(-1, unit="ct")
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["gains"][1]["max_signal"] == pytest.approx(4249)


def test_analog_trigger_groups_and_fields():
    model = export_camera_model()
    trigger = model["trigger"]
    assert trigger["kind"] == "analog_sum"
    first, second = trigger["groups"]
    assert first["pixels"] == [0, 1, 2]
    assert first["required"] == [1, 0, 0]
    assert first["multiplicity"] == 3
    assert second["pixels"] == [3, 4]
    assert second["required"] == [0, 0]
    assert second["multiplicity"] == 2
    assert trigger["pulse_shape"]["y"] == pytest.approx([0.0, 0.5, 1.0, 0.25])
    assert trigger["amplitude"] == pytest.approx(6.5)
    assert trigger["threshold"] == pytest.approx(200.0)
    assert trigger["clipping"] == pytest.approx(9999.0)
    assert trigger["gate_length"] == pytest.approx(2.0)
    assert trigger["hysteresis"] == pytest.approx(0.0)
    assert trigger["asum_shape"] == []
    assert trigger["asum_offset"] == pytest.approx(0.0)
    assert trigger["delay"] == pytest.approx(0.0)
    assert "gate_strict" not in trigger
    assert "threshold_scale" not in trigger


def test_trigger_minima_from_parameters():
    parameters = camera_parameters()
    parameters["min_photons"] = scalar_entry(120.0, instrument="LSTN-design")
    parameters["min_photoelectrons"] = scalar_entry(20, instrument="LSTN-design")
    trigger = export_camera_model(parameters=parameters)["trigger"]
    assert trigger["min_photons"] == pytest.approx(120.0)
    assert trigger["min_photoelectrons"] == 20
    assert isinstance(trigger["min_photoelectrons"], int)


def test_store_photoelectrons_is_exported_only_when_enabled():
    parameters = camera_parameters()
    assert "store_photoelectrons" not in export_camera_model(parameters=parameters)["trigger"]
    parameters["store_photoelectrons"] = scalar_entry(20, instrument="LSTN-design")
    trigger = export_camera_model(parameters=parameters)["trigger"]
    assert trigger["store_photoelectrons"] == 20
    assert isinstance(trigger["store_photoelectrons"], int)
    parameters["store_photoelectrons"] = scalar_entry(0, instrument="LSTN-design")
    assert export_camera_model(parameters=parameters)["trigger"]["store_photoelectrons"] == 0
    parameters["store_photoelectrons"] = scalar_entry(-5, instrument="LSTN-design")
    assert "store_photoelectrons" not in export_camera_model(parameters=parameters)["trigger"]


def test_absent_min_photons_is_off_and_not_recorded():
    parameters = camera_parameters()
    del parameters["min_photons"]
    model = export_camera_model(parameters=parameters)
    assert model["trigger"]["min_photons"] == pytest.approx(0.0)
    assert "min_photons" not in model["provenance"]["parameters"]


def test_trigger_minima_not_positive_are_written_as_zero():
    parameters = camera_parameters()
    parameters["min_photons"] = scalar_entry(-1.0, instrument="LSTN-design")
    parameters["min_photoelectrons"] = scalar_entry(0, instrument="LSTN-design")
    trigger = export_camera_model(parameters=parameters)["trigger"]
    assert trigger["min_photons"] == pytest.approx(0.0)
    assert trigger["min_photoelectrons"] == 0


def test_time_step_is_derived_from_sampling_rate_for_analog_sum():
    model = export_camera_model()
    assert model["trigger"]["time_step"] == pytest.approx(1.0 / (1.024 * 4))


def test_analog_asum_offset_and_delay_from_compensation():
    parameters = camera_parameters()
    parameters["asum_offset"] = scalar_entry(1.5, unit="ns")
    parameters["trigger_delay_compensation"] = scalar_entry(
        [0.2, 0.5, 0.0, 0.0], unit=["ns", "ns", "ns", "ns"]
    )
    trigger = export_camera_model(parameters=parameters)["trigger"]
    assert trigger["asum_offset"] == pytest.approx(1.5)
    assert trigger["delay"] == pytest.approx(-0.5)


def test_analog_gate_length_uses_absolute_value():
    parameters = camera_parameters()
    parameters["discriminator_gate_length"] = scalar_entry(-2.0, unit="ns")
    assert export_camera_model(parameters=parameters)["trigger"]["gate_length"] == pytest.approx(
        2.0
    )


def test_majority_trigger_fields():
    model = export_camera_model(parameters=majority_parameters(), tables=camera_tables("majority"))
    trigger = model["trigger"]
    assert trigger["kind"] == "majority"
    assert trigger["threshold"] == pytest.approx(28.6)
    assert trigger["threshold_scale"] == pytest.approx(1.0)
    assert trigger["amplitude"] == pytest.approx(6.5)
    assert trigger["clipping"] == pytest.approx(0.0)
    assert trigger["gate_length"] == pytest.approx(3.0)
    assert trigger["gate_strict"] is True
    assert trigger["hysteresis"] == pytest.approx(0.0)
    assert trigger["time_over_threshold"] == pytest.approx(2.0)
    assert trigger["sigsum_over_threshold"] == pytest.approx(0.0)
    assert trigger["output_amplitude"] == pytest.approx(525.0)
    assert trigger["output_rise_time"] == pytest.approx(0.8)
    assert trigger["output_fall_time"] == pytest.approx(0.75)
    assert trigger["min_time"] == pytest.approx(1.0)
    assert trigger["min_sigsum"] == pytest.approx(0.0)
    assert trigger["multiplicity_offset"] == pytest.approx(-0.5)
    assert trigger["delay"] == pytest.approx(0.0)
    assert trigger["pulse_shape"]["y"] == pytest.approx([0.0, 0.5, 1.0, 0.25])
    assert trigger["time_step"] == pytest.approx(1.0 / (1.024 * 4))
    assert "asum_shape" not in trigger


def test_majority_positive_gate_is_not_strict_and_delay_from_compensation():
    parameters = majority_parameters()
    parameters["discriminator_gate_length"] = scalar_entry(1.5, unit="ns")
    parameters["trigger_delay_compensation"] = scalar_entry(
        [0.25, 0.0, 0.0, 0.0], unit=["ns", "ns", "ns", "ns"]
    )
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("majority"))[
        "trigger"
    ]
    assert trigger["gate_strict"] is False
    assert trigger["gate_length"] == pytest.approx(1.5)
    assert trigger["delay"] == pytest.approx(-0.25)


def test_majority_multiplicity_offset_omitted_when_parameter_absent():
    parameters = majority_parameters()
    del parameters["multiplicity_offset"]
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("majority"))[
        "trigger"
    ]
    assert "multiplicity_offset" not in trigger


def test_majority_multiplicity_offset_from_parameter():
    parameters = majority_parameters()
    parameters["multiplicity_offset"] = scalar_entry(0.25)
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("majority"))[
        "trigger"
    ]
    assert trigger["multiplicity_offset"] == pytest.approx(0.25)


def test_majority_missing_discriminator_parameter_raises():
    parameters = majority_parameters()
    del parameters["teltrig_min_time"]
    with pytest.raises(ValueError, match="teltrig_min_time"):
        export_camera_model(parameters=parameters, tables=camera_tables("majority"))


def test_digital_sum_trigger_fields_and_time_step():
    model = export_camera_model(parameters=digital_parameters(), tables=camera_tables("digitalsum"))
    trigger = model["trigger"]
    assert trigger["kind"] == "digital_sum"
    assert trigger["threshold"] == pytest.approx(55.0)
    assert trigger["clipping"] == pytest.approx(0.0)
    assert trigger["gate_length"] == pytest.approx(0.0)
    assert trigger["hysteresis"] == pytest.approx(0.0)
    assert trigger["delay"] == pytest.approx(0.0)
    assert trigger["time_step"] == pytest.approx(4.0)
    assert "pulse_shape" not in trigger
    assert "amplitude" not in trigger


def test_digital_sum_clipping_is_dsum_clipping_not_pre_clipping():
    parameters = digital_parameters()
    parameters["dsum_clipping"] = scalar_entry(85, unit="ct")
    parameters["dsum_pre_clipping"] = scalar_entry(120, unit="ct")
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))[
        "trigger"
    ]
    assert trigger["clipping"] == 85
    assert trigger["dsum_pre_clipping"] == 120


def test_digital_sum_inactive_presum_and_equal_prescale_are_accepted():
    parameters = digital_parameters()
    parameters["dsum_prescale"] = scalar_entry([1.0, 1.0], unit=["null", "null"])
    model = export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))
    assert model["trigger"]["kind"] == "digital_sum"


@pytest.mark.parametrize(
    ("name", "value", "unit", "field", "expected"),
    [
        ("dsum_pedsub", False, None, "dsum_pedsub", False),
        ("dsum_ignore_below", 3, "ct", "dsum_ignore_below", 3),
        ("dsum_clipping", 85, "ct", "clipping", 85),
        ("dsum_zero_clip", 1, None, "dsum_zero_clip", 1),
        ("dsum_prescale", [42.0, 256.0], ["null", "null"], "dsum_prescale", [42, 256]),
        ("dsum_presum_shift", 1, None, "dsum_presum_shift", 1),
        ("dsum_presum_max", 127, None, "dsum_presum_max", 127),
        ("dsum_presum_max", 16777215, None, "dsum_presum_max", 0),
        ("dsum_offset", 1.5, "ns", "dsum_offset", pytest.approx(1.5)),
    ],
)
def test_digital_sum_setting_is_mapped(name, value, unit, field, expected):
    parameters = digital_parameters()
    parameters[name] = scalar_entry(value, unit=unit)
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))[
        "trigger"
    ]
    assert trigger[field] == expected


def test_digital_sum_prescale_equal_entries_written_as_unity():
    parameters = digital_parameters()
    parameters["dsum_prescale"] = scalar_entry([5.0, 5.0], unit=["null", "null"])
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))[
        "trigger"
    ]
    assert trigger["dsum_prescale"] == [1, 1]


def test_digital_sum_delay_from_trigger_delay_compensation_index_two():
    parameters = digital_parameters()
    parameters["trigger_delay_compensation"] = scalar_entry(
        [0.0, 0.0, 1.0, 0.0], unit=["ns", "ns", "ns", "ns"]
    )
    trigger = export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))[
        "trigger"
    ]
    assert trigger["delay"] == pytest.approx(-1.0)


def test_missing_dsum_pedsub_raises():
    parameters = digital_parameters()
    del parameters["dsum_pedsub"]
    with pytest.raises(ValueError, match="dsum_pedsub"):
        export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))


@pytest.mark.parametrize(
    ("name", "value", "unit"),
    [
        ("fadc_long_sum_bins", 4, None),
        ("fadc_long_event_threshold", 2, None),
        ("fadc_long_sum_offset", 1, None),
        ("fadc_per_channel", 2, None),
        ("hg_lg_variation", 0.1, None),
        ("transit_time_error", -1.0, "ns"),
        ("transit_time_calib_error", 0.1, "ns"),
        ("discriminator_var_sigsum_over_threshold", 0.5, "mV ns"),
        ("pixeltrg_time_step", 0.5, "ns"),
    ],
)
def test_unsupported_active_setting_raises_with_name(name, value, unit):
    parameters = camera_parameters()
    parameters[name] = scalar_entry(value, unit=unit)
    with pytest.raises(ValueError, match=f"{name}={value}"):
        export_camera_model(parameters=parameters)


@pytest.mark.parametrize(
    ("name", "unit"),
    [("fadc_long_sum_bins", None), ("transit_time_error", "ns"), ("fadc_per_channel", None)],
)
def test_unsupported_zero_or_one_settings_do_not_raise(name, unit):
    parameters = camera_parameters()
    neutral = {"fadc_per_channel": 1}.get(name, 0)
    parameters[name] = scalar_entry(neutral, unit=unit)
    model = export_camera_model(parameters=parameters)
    assert model["schema"] == "obdeect.camera.model"


def test_missing_trigger_current_limit_raises():
    parameters = camera_parameters()
    del parameters["trigger_current_limit"]
    with pytest.raises(ValueError, match="trigger_current_limit"):
        export_camera_model(parameters=parameters)


def test_missing_discriminator_output_var_percent_raises():
    parameters = majority_parameters()
    del parameters["discriminator_output_var_percent"]
    with pytest.raises(ValueError, match="discriminator_output_var_percent"):
        export_camera_model(parameters=parameters, tables=camera_tables("majority"))


def test_discriminator_output_variation_written_for_analog_sum():
    parameters = camera_parameters()
    parameters["discriminator_output_var_percent"] = scalar_entry(10.0, unit="%")
    model = export_camera_model(parameters=parameters)
    assert model["trigger"]["kind"] == "analog_sum"
    assert model["variations"]["discriminator_output_var_percent"] == pytest.approx(10.0)


def test_missing_mapped_parameter_raises_with_name():
    parameters = camera_parameters()
    del parameters["fadc_bins"]
    with pytest.raises(ValueError, match="fadc_bins"):
        export_camera_model(parameters=parameters)


def test_missing_fadc_sum_offset_raises():
    parameters = camera_parameters()
    del parameters["fadc_sum_offset"]
    with pytest.raises(ValueError, match="fadc_sum_offset"):
        export_camera_model(parameters=parameters)


def test_zero_total_transit_time_clears_the_dynode_terms():
    parameters = camera_parameters()
    parameters["pm_transit_time"] = scalar_entry([0.0, 9.7, 300.0, 1100.0], ["ns", "ns", "V", "V"])
    voltage = export_camera_model(parameters=parameters)["variations"]["voltage"]
    assert voltage["transit_time"] == pytest.approx(0.0)
    assert voltage["transit_time_first_dynode"] == pytest.approx(0.0)
    assert voltage["first_dynode_fraction"] == pytest.approx(0.0)


def test_missing_pm_gain_index_without_default_still_raises_name():
    parameters = camera_parameters()
    del parameters["fadc_mhz"]
    with pytest.raises(ValueError, match="fadc_mhz"):
        export_camera_model(parameters=parameters)


def test_missing_coupling_flag_raises_instead_of_defaulting():
    parameters = camera_parameters()
    del parameters["fadc_ac_coupled"]
    with pytest.raises(ValueError, match="fadc_ac_coupled"):
        export_camera_model(parameters=parameters)


def test_missing_low_gain_parameter_raises_for_two_gains():
    parameters = camera_parameters()
    del parameters["fadc_lg_var_pedestal"]
    with pytest.raises(ValueError, match="fadc_lg_var_pedestal"):
        export_camera_model(parameters=parameters)


def test_missing_high_gain_sensitivity_raises_for_two_gains():
    parameters = camera_parameters()
    del parameters["fadc_sensitivity"]
    with pytest.raises(ValueError, match="fadc_sensitivity"):
        export_camera_model(parameters=parameters)


@pytest.mark.parametrize("name", ["dsum_prescale", "dsum_presum_max"])
def test_missing_digital_sum_setting_raises(name):
    parameters = digital_parameters()
    del parameters[name]
    with pytest.raises(ValueError, match=name):
        export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))


def test_readout_window_larger_than_trace_raises():
    parameters = camera_parameters()
    parameters["fadc_sum_bins"] = scalar_entry(80)
    with pytest.raises(ValueError, match="fadc_sum_bins=80 exceeds fadc_bins=75"):
        export_camera_model(parameters=parameters)


def test_readout_offset_follows_sum_offset_and_sampling_rate():
    parameters = camera_parameters()
    parameters["fadc_sum_offset"] = scalar_entry(0)
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["readout_offset"] == pytest.approx(0.0)
    assert model["electronics"]["n_samples"] == 40


def test_pixel_count_mismatch_raises():
    parameters = camera_parameters()
    parameters["camera_pixels"] = scalar_entry(1855)
    with pytest.raises(ValueError, match="camera_pixels=1855"):
        export_camera_model(parameters=parameters)


def test_units_from_parameter_entries_are_converted():
    parameters = camera_parameters()
    parameters["fadc_mhz"] = scalar_entry(1.024, unit="GHz")
    parameters["transit_time_jitter"] = scalar_entry(700.0, unit="ps")
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["sampling_rate"] == pytest.approx(1.024)
    assert model["spe"]["time_jitter"] == pytest.approx(0.7)


def test_missing_focal_length_raises_with_name():
    parameters = camera_parameters()
    del parameters["focal_length"]
    with pytest.raises(ValueError, match="focal_length"):
        export_camera_model(parameters=parameters)


def test_provenance_records_parameters_used():
    model = export_camera_model()
    rotate = model["provenance"]["parameters"]["camera_rotate"]
    assert rotate["unit"] == "deg"
    assert rotate["version"] == "1.0.0"
    assert rotate["instrument"] == "LSTN-01"
    assert len(rotate["sha256"]) == 64
    assert model["provenance"]["model_version"] == "7.0.0"
    assert model["provenance"]["telescope"] == "LSTN-01"


def test_write_camera_model_round_trip(tmp_test_directory):
    model = export_camera_model()
    output = Path(tmp_test_directory) / "camera-model.json"
    obdeect_model.write_camera_model(model, output)
    text = output.read_text(encoding="utf-8")
    assert json.loads(text) == json.loads(json.dumps(model))
    assert text.startswith('{\n "detection"')
    assert text.endswith("}\n")


def test_nsb_rate_count_mismatch_raises():
    parameters = camera_parameters()
    parameters["nsb_pixel_rate"] = scalar_entry([0.2] * 3, unit="GHz")
    with pytest.raises(ValueError, match="nsb_pixel_rate has 3 values, expected 7"):
        export_camera_model(parameters=parameters)


def test_unsupported_number_of_gains_raises():
    parameters = camera_parameters()
    parameters["num_gains"] = scalar_entry(3)
    with pytest.raises(ValueError, match="num_gains=3"):
        export_camera_model(parameters=parameters)


def test_pixel_type_missing_from_definitions_raises():
    parameters = camera_parameters()
    parameters["camera_pixel_types"]["value"] = camera_pixel_types()
    parameters["camera_pixel_types"]["value"][0]["type_id"] = 5
    with pytest.raises(ValueError, match="Pixel type 1 used by the layout is not defined"):
        export_camera_model(parameters=parameters)


def test_trigger_member_outside_layout_raises():
    tables = camera_tables()
    tables["camera_trigger_members.ecsv"]["pixel_id"][0] = 999
    with pytest.raises(ValueError, match="unknown pixel 999"):
        export_camera_model(tables=tables)


def test_trigger_kind_mismatch_with_default_trigger_raises():
    parameters = camera_parameters()
    parameters["default_trigger"] = scalar_entry("DigitalSum")
    with pytest.raises(ValueError, match="Trigger kind mismatch"):
        export_camera_model(parameters=parameters)


def test_unknown_trigger_kind_raises():
    parameters = camera_parameters()
    parameters["default_trigger"] = scalar_entry("Pulsar")
    tables = camera_tables()
    tables["camera_trigger_groups.ecsv"]["kind"] = ["pulsar", "pulsar"]
    with pytest.raises(ValueError, match="unknown kind"):
        export_camera_model(parameters=parameters, tables=tables)


def test_multiple_trigger_kinds_raise():
    tables = camera_tables()
    groups = tables["camera_trigger_groups.ecsv"]
    groups["kind"][1] = "majority"
    with pytest.raises(ValueError, match="more than one trigger kind"):
        export_camera_model(tables=tables)


def test_analog_shaping_file_raises_and_can_be_ignored():
    parameters = camera_parameters()
    parameters["asum_shaping"] = file_entry("asum_shaping.ecsv")
    with pytest.raises(ValueError, match=re.escape("asum_shaping=asum_shaping.ecsv")):
        export_camera_model(parameters=parameters, ignore=())
    model = export_camera_model(parameters=parameters, ignore=("asum_shaping",))
    assert {"name": "asum_shaping", "value": "asum_shaping.ecsv"} in model["provenance"]["ignored"]


def test_analog_shaping_none_string_uses_discriminator_pulse():
    parameters = camera_parameters()
    parameters["asum_shaping"] = scalar_entry("none")
    model = export_camera_model(parameters=parameters)
    assert model["trigger"]["pulse_shape"]["y"] == pytest.approx([0.0, 0.5, 1.0, 0.25])


def test_ignore_unsupported_records_dropped_settings():
    parameters = camera_parameters()
    parameters["hg_lg_variation"] = scalar_entry(0.1)
    parameters["transit_time_calib_error"] = scalar_entry(0.1, unit="ns")
    model = export_camera_model(
        parameters=parameters, ignore=("transit_time_calib_error", "hg_lg_variation")
    )
    assert model["provenance"]["ignored"] == [
        {"name": "hg_lg_variation", "value": 0.1},
        {"name": "transit_time_calib_error", "value": 0.1},
    ]


def test_ignored_list_is_empty_when_nothing_is_active():
    assert export_camera_model()["provenance"]["ignored"] == []


def test_ignore_unsupported_single_string():
    parameters = camera_parameters()
    parameters["hg_lg_variation"] = scalar_entry(0.1)
    model = export_camera_model(parameters=parameters, ignore="hg_lg_variation")
    assert model["provenance"]["ignored"] == [{"name": "hg_lg_variation", "value": 0.1}]


def test_ignore_unsupported_rejects_inactive_name():
    with pytest.raises(ValueError, match="not active unsupported settings: \\['gain_variation'\\]"):
        export_camera_model(ignore=["gain_variation"])


def test_ignore_unsupported_leaves_other_active_settings_raising():
    parameters = camera_parameters()
    parameters["hg_lg_variation"] = scalar_entry(0.1)
    parameters["transit_time_calib_error"] = scalar_entry(0.1, unit="ns")
    with pytest.raises(ValueError, match=r"transit_time_calib_error=0\.1"):
        export_camera_model(parameters=parameters, ignore=["hg_lg_variation"])


def test_light_guides_from_several_tables_raise():
    parameters = camera_parameters()
    types = camera_pixel_types()
    types.append(dict(types[0], type_id=2, lightguide_angle_parameter="other"))
    parameters["camera_pixel_types"]["value"] = types
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["type_id"][1] = 2
    with pytest.raises(ValueError, match="several light guides"):
        export_camera_model(parameters=parameters, tables=tables)


def test_wavelength_only_camera_filter_is_angle_independent():
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry("filter.ecsv")
    tables = camera_tables()
    tables["filter.ecsv"] = with_units(
        {"wavelength": [300.0, 400.0], "transmission": [0.8, 0.9]}, {"wavelength": u.nm}
    )
    model = export_camera_model(parameters=parameters, tables=tables)
    camera_filter = model["detection"]["filter"]
    assert camera_filter["u"] == pytest.approx([0.0, np.pi / 2])
    assert camera_filter["v"] == pytest.approx([300.0, 400.0])
    assert camera_filter["values"] == pytest.approx([0.8, 0.9, 0.8, 0.9])


def test_camera_filter_2d_table_orientation_from_ecsv(tmp_test_directory):
    # Long-form ECSV rows (wavelength-major, shuffled), as the SSTS-01 camera_filter file.
    path = Path(tmp_test_directory) / "camera_filter.ecsv"
    table = Table(
        {
            "wavelength": [400.0, 300.0, 400.0, 300.0, 400.0, 300.0],
            "incidence_angle": [20.0, 20.0, 0.0, 0.0, 10.0, 10.0],
            "transmission": [0.6, 0.3, 0.4, 0.1, 0.5, 0.2],
        },
        names=("wavelength", "incidence_angle", "transmission"),
    )
    table["wavelength"].unit = u.nm
    table["incidence_angle"].unit = u.deg
    table.write(path, format="ascii.ecsv", overwrite=True)
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry("camera_filter.ecsv")
    tables = camera_tables()
    tables["camera_filter.ecsv"] = Table.read(path, format="ascii.ecsv")
    model = export_camera_model(parameters=parameters, tables=tables)
    camera_filter = model["detection"]["filter"]
    assert model["detection"]["filter_angle"] == "camera_axis"
    assert camera_filter["u"] == pytest.approx(np.deg2rad([0.0, 10.0, 20.0]))
    assert camera_filter["v"] == pytest.approx([300.0, 400.0])
    # Row-major [u][v]: the first row is u = 0 for both wavelengths.
    assert camera_filter["values"] == pytest.approx([0.1, 0.4, 0.2, 0.5, 0.3, 0.6])


def test_camera_filter_2d_keeps_quantum_efficiency_without_cover_factor():
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry("filter.ecsv")
    tables = camera_tables()
    tables["filter.ecsv"] = Table(
        {
            "wavelength": [300.0, 400.0, 300.0, 400.0],
            "incidence_angle": [0.0, 0.0, 30.0, 30.0],
            "transmission": [0.5, 0.9, 0.2, 0.3],
        },
        names=("wavelength", "incidence_angle", "transmission"),
    )
    tables["filter.ecsv"]["wavelength"].unit = u.nm
    tables["filter.ecsv"]["incidence_angle"].unit = u.deg
    model = export_camera_model(parameters=parameters, tables=tables)
    assert model["detection"]["quantum_efficiency"]["y"] == pytest.approx([0.2, 0.3, 0.25])


def test_camera_filter_2d_incomplete_grid_raises():
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry("filter.ecsv")
    tables = camera_tables()
    tables["filter.ecsv"] = Table(
        {
            "wavelength": [300.0, 400.0, 300.0],
            "incidence_angle": [0.0, 0.0, 30.0],
            "transmission": [0.5, 0.9, 0.2],
        },
    )
    with pytest.raises(ValueError, match="one row per wavelength and incidence angle"):
        export_camera_model(parameters=parameters, tables=tables)


def test_camera_filter_cannot_be_ignored_when_inactive():
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry("filter.ecsv")
    tables = camera_tables()
    tables["filter.ecsv"] = with_units(
        {"wavelength": [300.0, 400.0], "transmission": [0.8, 0.9]}, {"wavelength": u.nm}
    )
    with pytest.raises(ValueError, match="not active unsupported settings"):
        export_camera_model(parameters=parameters, tables=tables, ignore=("camera_filter",))


@pytest.mark.parametrize("value", [None, "", "none", " None "])
def test_disabled_camera_filter_needs_no_table(value):
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry(value)
    detection = export_camera_model(parameters=parameters)["detection"]
    assert "filter" not in detection
    assert "filter_angle" not in detection


def test_no_camera_filter_gives_no_filter_entry():
    model = export_camera_model()
    assert "filter" not in model["detection"]


def test_nsb_rate_applies_degradation_and_manual_scaling():
    # sim_config.c:6004-6008: nightsky = rate x mirror x mirror2 x camera x nsb_scaling_factor.
    parameters = camera_parameters()
    parameters["mirror_degraded_reflection"] = scalar_entry(0.784)
    parameters["secondary_mirror_degraded_reflection"] = scalar_entry(0.5)
    parameters["camera_degraded_efficiency"] = scalar_entry(0.9)
    parameters["nsb_scaling_factor"] = scalar_entry(1.2)
    model = export_camera_model(parameters=parameters)
    assert model["pixels"]["nsb_rate"] == pytest.approx([0.2 * 0.784 * 0.5 * 0.9 * 1.2] * 7)


def test_absent_mirror_degraded_reflection_is_identity():
    parameters = camera_parameters()
    del parameters["mirror_degraded_reflection"]
    model = export_camera_model(parameters=parameters)
    assert model["pixels"]["nsb_rate"] == pytest.approx([0.2] * 7)
    assert "mirror_degraded_reflection" not in model["provenance"]["parameters"]


def test_nsb_rate_excludes_pixel_qe_and_collection_efficiency():
    # sim applies qe_rel and collection efficiency after the nightsky rate (sim_config.c:6016).
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["relative_qe"] = [0.5] * 7
    parameters = camera_parameters()
    parameters["pm_collection_efficiency"] = scalar_entry(0.8)
    model = export_camera_model(parameters=parameters, tables=tables)
    assert model["pixels"]["qe_scale"] == pytest.approx([0.5] * 7)
    assert model["pixels"]["nsb_rate"] == pytest.approx([0.2] * 7)


def test_nsb_rate_is_zero_for_disabled_pixel():
    # sim_config.c:5994 and sim_imaging.c:6662: pixfact 0 for pixels that are off.
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["enabled"] = [0, 1, 1, 1, 1, 1, 1]
    model = export_camera_model(tables=tables)
    assert model["pixels"]["enabled"][0] == 0
    assert model["pixels"]["nsb_rate"] == pytest.approx([0.0] + [0.2] * 6)


def test_nsb_offaxis_function_one_scales_pixels_by_radius():
    # Ring pixels at r = 5 cm, reference radius 20 cm: 1 / (1 + 0.5 (5/20)^2).
    parameters = camera_parameters()
    parameters["nsb_offaxis"] = scalar_entry(
        [1.0, 0.5, 20.0, 2.0, 0.0], unit=[None, None, "cm", None, None]
    )
    rates = export_camera_model(parameters=parameters)["pixels"]["nsb_rate"]
    ring = 0.2 / (1.0 + 0.5 * (5.0 / 20.0) ** 2)
    assert rates == pytest.approx([0.2] + [ring] * 6)


def test_nsb_offaxis_power_p4_applies_to_factor():
    parameters = camera_parameters()
    parameters["nsb_offaxis"] = scalar_entry(
        [1.0, 0.5, 20.0, 2.0, 2.0], unit=[None, None, "cm", None, None]
    )
    rates = export_camera_model(parameters=parameters)["pixels"]["nsb_rate"]
    ring = 0.2 / (1.0 + 0.5 * (5.0 / 20.0) ** 2) ** 2
    assert rates == pytest.approx([0.2] + [ring] * 6)


def test_nsb_offaxis_unknown_function_raises():
    parameters = camera_parameters()
    parameters["nsb_offaxis"] = scalar_entry([2.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Unsupported nsb_offaxis function 2"):
        export_camera_model(parameters=parameters)


def test_nsb_offaxis_constant_function_is_accepted():
    parameters = camera_parameters()
    parameters["nsb_offaxis"] = scalar_entry([0.0, 0.0, 0.0, 0.0, 0.0])
    assert export_camera_model(parameters=parameters)["pixels"]["nsb_rate"] == pytest.approx(
        [0.2] * 7
    )


def test_nsb_sky_map_raises_and_none_is_accepted():
    parameters = camera_parameters()
    parameters["nsb_sky_map"] = file_entry("sky_map.ecsv")
    with pytest.raises(ValueError, match=re.escape("nsb_sky_map=sky_map.ecsv")):
        export_camera_model(parameters=parameters)
    parameters["nsb_sky_map"] = scalar_entry("none")
    assert export_camera_model(parameters=parameters)["pixels"]["nsb_rate"] == pytest.approx(
        [0.2] * 7
    )


def test_nsb_sky_map_absent_from_model_is_not_an_error():
    # Models without the optional nsb_sky_map parameter (e.g. model 7.0.0) export as no sky map.
    parameters = camera_parameters()
    del parameters["nsb_sky_map"]
    assert export_camera_model(parameters=parameters)["pixels"]["nsb_rate"] == pytest.approx(
        [0.2] * 7
    )


def test_identity_factors_absent_from_model_have_no_effect_and_are_not_recorded():
    parameters = camera_parameters()
    del parameters["secondary_mirror_degraded_reflection"]
    del parameters["nsb_scaling_factor"]
    model = export_camera_model(parameters=parameters)
    assert model["pixels"]["nsb_rate"] == pytest.approx([0.2] * 7)
    used = model["provenance"]["parameters"]
    assert "secondary_mirror_degraded_reflection" not in used
    assert "nsb_scaling_factor" not in used


def test_absent_gain_adjustment_leaves_pm_gain_unchanged():
    parameters = camera_parameters()
    reference = export_camera_model(parameters=parameters)["electronics"]["pixel_current"]
    del parameters["adjust_gain"]
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["pixel_current"]["pm_gain"] == pytest.approx(reference["pm_gain"])
    assert "adjust_gain" not in model["provenance"]["parameters"]


def test_nsb_scaling_factor_is_applied_to_the_nsb_rate():
    parameters = camera_parameters()
    parameters["nsb_scaling_factor"] = scalar_entry(2.0, "dimensionless", instrument="LSTN-design")
    assert export_camera_model(parameters=parameters)["pixels"]["nsb_rate"] == pytest.approx(
        [0.4] * 7
    )


def _sipm_parameters(pixel_cells=0):
    """Camera parameters of a SiPM camera: no PMT parameters, a pixel_cells parameter."""
    parameters = camera_parameters()
    for name in (
        "pm_collection_efficiency",
        "pm_average_gain",
        "pm_gain_index",
        "pm_transit_time",
        "pm_voltage_variation",
    ):
        del parameters[name]
    parameters["pixel_cells"] = scalar_entry(pixel_cells, instrument="SSTS-design")
    return parameters


def test_sipm_camera_has_no_photomultiplier_model():
    model = export_camera_model(parameters=_sipm_parameters())
    assert model["detection"]["collection_efficiency"] == pytest.approx(1.0)
    assert model["variations"]["voltage_relative_sigma"] == pytest.approx(0.0)
    assert model["variations"]["voltage"] == {
        "transit_time": 0.0,
        "transit_time_first_dynode": 0.0,
        "first_dynode_fraction": 0.0,
        "gain_index": 0.0,
    }
    used = model["provenance"]["parameters"]
    assert not {"pm_average_gain", "pm_gain_index", "pm_transit_time"} & set(used)


def test_sipm_cell_saturation_is_written_to_the_detection_section():
    model = export_camera_model(parameters=_sipm_parameters(pixel_cells=14400))
    assert model["detection"]["pixel_cells"] == 14400
    assert (
        "pixel_cells"
        not in export_camera_model(parameters=_sipm_parameters(pixel_cells=0))["detection"]
    )


def test_photomultiplier_camera_requires_all_photomultiplier_parameters():
    parameters = camera_parameters()
    del parameters["pm_average_gain"]
    with pytest.raises(ValueError, match="pm_average_gain"):
        export_camera_model(parameters=parameters)


def test_nsb_autoscale_airmass_telescope_value_written():
    # sim_config.c:5933-5938: the telescope value applies when the manual factor is 1.
    parameters = camera_parameters()
    parameters["nsb_autoscale_airmass"] = scalar_entry([0.84, 0.29])
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["nsb_autoscale_airmass"] == pytest.approx([0.84, 0.29])
    used = model["provenance"]["parameters"]["nsb_autoscale_airmass"]
    assert used["version"] == "1.0.0"
    assert used["unit"] is None


def test_missing_nsb_autoscale_airmass_raises():
    parameters = camera_parameters()
    del parameters["nsb_autoscale_airmass"]
    with pytest.raises(ValueError, match="nsb_autoscale_airmass"):
        export_camera_model(parameters=parameters)


def test_nsb_autoscale_airmass_zero_airglow_is_written_as_given():
    # a = 0 switches the auto-scale off in sim_telarray; the extinction is kept.
    parameters = camera_parameters()
    parameters["nsb_autoscale_airmass"] = scalar_entry([0.0, 0.29])
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["nsb_autoscale_airmass"] == pytest.approx([0.0, 0.29])


def test_nsb_autoscale_airmass_off_for_manual_scaling_factor():
    # sim_config.c:4037, 5934: auto-scale only for nsb_scaling_factor exactly 1. The manual factor
    # is already in nsb_rate, so [0, 0] is written.
    parameters = camera_parameters()
    parameters["nsb_autoscale_airmass"] = scalar_entry([0.84, 0.29])
    parameters["nsb_scaling_factor"] = scalar_entry(1.2)
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["nsb_autoscale_airmass"] == pytest.approx([0.0, 0.0])
    assert model["pixels"]["nsb_rate"] == pytest.approx([0.2 * 1.2] * 7)


def test_nsb_autoscale_airmass_kept_for_explicit_unit_scaling_factor():
    parameters = camera_parameters()
    parameters["nsb_autoscale_airmass"] = scalar_entry([0.84, 0.29])
    parameters["nsb_scaling_factor"] = scalar_entry(1.0)
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["nsb_autoscale_airmass"] == pytest.approx([0.84, 0.29])


@pytest.mark.parametrize("value", [[0.84], [0.84, 0.29, 0.1], 0.84])
def test_nsb_autoscale_airmass_needs_two_values(value):
    parameters = camera_parameters()
    parameters["nsb_autoscale_airmass"] = scalar_entry(value)
    with pytest.raises(ValueError, match="nsb_autoscale_airmass needs two values"):
        export_camera_model(parameters=parameters)


def test_unknown_unit_raises_with_parameter_name():
    parameters = camera_parameters()
    parameters["fadc_mhz"] = scalar_entry(1024.0, unit="furlong_per_fortnight_xyz")
    with pytest.raises(ValueError, match="fadc_mhz"):
        export_camera_model(parameters=parameters)


def test_variations_section_all_inactive():
    variations = export_camera_model()["variations"]
    assert variations["qe_relative_sigma"] == pytest.approx(0.0)
    assert variations["gain_relative_sigma"] == pytest.approx(0.0)
    assert variations["voltage_relative_sigma"] == pytest.approx(0.0)
    assert variations["sensitivity_relative_sigma"] == pytest.approx([0.0, 0.0])
    assert variations["pedestal_sigma"] == pytest.approx([0.0, 0.0])
    assert variations["pedestal_event_sigma"] == pytest.approx([0.0, 0.0])
    assert variations["discriminator_threshold_sigma"] == pytest.approx(0.0)
    assert variations["transit_time_sigma"] == pytest.approx(0.0)
    assert variations["flatfielding"] is True


def test_variations_section_values_from_parameters():
    parameters = camera_parameters()
    parameters.update(
        {
            "qe_variation": scalar_entry(0.063),
            "gain_variation": scalar_entry(0.0187),
            "pm_voltage_variation": scalar_entry(0.041),
            "transit_time_random": scalar_entry(0.36, unit="ns"),
            "fadc_var_pedestal": scalar_entry(0.4, unit="ct"),
            "fadc_sysvar_pedestal": scalar_entry(0.04, unit="ct"),
            "discriminator_var_gate_length": scalar_entry(0.1, unit="ns"),
            "discriminator_var_time_over_threshold": scalar_entry(0.2, unit="ns"),
            "discriminator_var_threshold": scalar_entry(0.2, unit="mV"),
            "discriminator_scale_threshold": scalar_entry(1.5),
            "flatfielding": scalar_entry(False),
        }
    )
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["qe_relative_sigma"] == pytest.approx(0.063)
    assert variations["gain_relative_sigma"] == pytest.approx(0.0187)
    assert variations["voltage_relative_sigma"] == pytest.approx(0.041)
    assert variations["transit_time_sigma"] == pytest.approx(0.36)
    assert variations["pedestal_sigma"] == pytest.approx([0.4, 0.4])
    assert variations["pedestal_event_sigma"] == pytest.approx([0.04, 0.04])
    assert variations["discriminator_gate_length_sigma"] == pytest.approx(0.1)
    assert variations["discriminator_time_over_threshold_sigma"] == pytest.approx(0.2)
    assert variations["discriminator_threshold_sigma"] == pytest.approx(0.3)
    assert variations["flatfielding"] is False


def test_variations_voltage_relation_from_transit_time_and_gain_index():
    voltage = export_camera_model()["variations"]["voltage"]
    assert voltage["transit_time"] == pytest.approx(24.74)
    assert voltage["transit_time_first_dynode"] == pytest.approx(9.0)
    assert voltage["first_dynode_fraction"] == pytest.approx(350.0 / 1066.0)
    assert voltage["gain_index"] == pytest.approx(4.5)


def test_variations_voltage_fraction_without_second_divisor():
    parameters = camera_parameters()
    parameters["pm_transit_time"] = scalar_entry(
        [24.74, 9.0, 0.3, 0.0], unit=["ns", "ns", "V", "V"]
    )
    voltage = export_camera_model(parameters=parameters)["variations"]["voltage"]
    assert voltage["first_dynode_fraction"] == pytest.approx(0.3)


def test_variations_low_gain_values_used_when_given():
    parameters = camera_parameters()
    parameters["fadc_lg_var_pedestal"] = scalar_entry(1.8, unit="ct")
    parameters["fadc_lg_sysvar_pedestal"] = scalar_entry(0.02, unit="ct")
    parameters["fadc_var_sensitivity"] = scalar_entry(0.02)
    parameters["fadc_lg_var_sensitivity"] = scalar_entry(0.03)
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["pedestal_sigma"] == pytest.approx([0.0, 1.8])
    assert variations["pedestal_event_sigma"] == pytest.approx([0.0, 0.02])
    assert variations["sensitivity_relative_sigma"] == pytest.approx([0.02, 0.03])
    assert variations["sensitivity_shared_between_gains"] is False


def test_variations_low_gain_sensitivity_equal_to_high_gain_is_not_shared():
    parameters = camera_parameters()
    parameters["fadc_var_sensitivity"] = scalar_entry(0.02)
    parameters["fadc_lg_sensitivity"] = scalar_entry(1.0, unit="ct / mV")
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["sensitivity_relative_sigma"] == pytest.approx([0.02, 0.02])
    assert variations["sensitivity_shared_between_gains"] is False


def test_low_gain_sensitivity_different_from_high_gain_raises():
    parameters = camera_parameters()
    parameters["fadc_lg_sensitivity"] = scalar_entry(1.2, unit="ct / mV")
    with pytest.raises(ValueError, match=r"fadc_lg_sensitivity=1\.2"):
        export_camera_model(parameters=parameters)


def test_shared_low_gain_sensitivity_draw_for_negative_sentinels():
    parameters = camera_parameters()
    parameters["fadc_var_sensitivity"] = scalar_entry(0.09)
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["sensitivity_shared_between_gains"] is True
    assert variations["sensitivity_relative_sigma"] == pytest.approx([0.09, 0.09])


def test_shared_low_gain_sensitivity_draw_for_special_value_minus_two():
    parameters = camera_parameters()
    parameters["fadc_var_sensitivity"] = scalar_entry(0.05)
    parameters["fadc_lg_sensitivity"] = scalar_entry(1.0, unit="ct / mV")
    parameters["fadc_lg_var_sensitivity"] = scalar_entry(-2.0)
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["sensitivity_shared_between_gains"] is True
    assert variations["sensitivity_relative_sigma"] == pytest.approx([0.05, 0.05])


def test_transit_time_error_and_compensation_written_as_given():
    parameters = camera_parameters()
    parameters["transit_time_error"] = scalar_entry(0.5, unit="ns")
    parameters["transit_time_compensate_step"] = scalar_entry(1.0, unit="ns")
    parameters["transit_time_compensate_error"] = scalar_entry(0.2, unit="ns")
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["transit_time_error"] == pytest.approx(0.5)
    assert variations["transit_time_compensate_step"] == pytest.approx(1.0)
    assert variations["transit_time_compensate_error"] == pytest.approx(0.2)


def test_transit_time_error_negative_other_than_minus_one_is_written_as_zero():
    parameters = camera_parameters()
    parameters["transit_time_error"] = scalar_entry(-0.5, unit="ns")
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["transit_time_error"] == pytest.approx(0.0)


def test_transit_time_compensate_negative_step_is_inactive():
    parameters = camera_parameters()
    parameters["transit_time_compensate_step"] = scalar_entry(-1.0, unit="ns")
    variations = export_camera_model(parameters=parameters)["variations"]
    assert variations["transit_time_compensate_step"] == pytest.approx(0.0)


def test_majority_variations_threshold_sigma_uses_scale():
    parameters = majority_parameters()
    parameters["discriminator_var_threshold"] = scalar_entry(2.0, unit="mV")
    parameters["discriminator_scale_threshold"] = scalar_entry(0.5)
    variations = export_camera_model(parameters=parameters, tables=camera_tables("majority"))[
        "variations"
    ]
    assert variations["discriminator_threshold_sigma"] == pytest.approx(1.0)


def test_scalar_without_value_raises_with_name():
    parameters = camera_parameters()
    parameters["fadc_noise"] = scalar_entry(None, unit="ct")
    with pytest.raises(ValueError, match="fadc_noise has no value"):
        export_camera_model(parameters=parameters)


def test_table_parameter_without_file_raises_with_name():
    parameters = camera_parameters()
    parameters["pm_photoelectron_spectrum"] = scalar_entry(None)
    with pytest.raises(ValueError, match="pm_photoelectron_spectrum has no file"):
        export_camera_model(parameters=parameters)


def test_missing_table_column_raises_with_name():
    tables = camera_tables()
    tables["quantum_efficiency.ecsv"] = Table({"wavelength": [300.0, 400.0]})
    with pytest.raises(
        ValueError, match="Column efficiency is missing in table quantum_efficiency"
    ):
        export_camera_model(tables=tables)


def test_duplicate_pixel_ids_raise():
    tables = camera_tables()
    tables["camera_pixel_layout.ecsv"]["pixel_id"][1] = PIXEL_IDS[0]
    with pytest.raises(ValueError, match="duplicate pixel_id"):
        export_camera_model(tables=tables)


def test_curve_with_repeated_abscissa_raises():
    tables = camera_tables()
    tables["quantum_efficiency.ecsv"] = with_units(
        {"wavelength": [300.0, 300.0, 400.0], "efficiency": [0.2, 0.3, 0.25]},
        {"wavelength": u.nm},
    )
    with pytest.raises(ValueError, match="Curve quantum_efficiency needs strictly increasing"):
        export_camera_model(tables=tables)


def test_camera_without_light_guide_has_no_light_guide_entry():
    parameters = camera_parameters()
    parameters["camera_pixel_types"]["value"] = [
        dict(entry, lightguide_angle_parameter=None) for entry in camera_pixel_types()
    ]
    model = export_camera_model(parameters=parameters)
    assert "light_guide" not in model["detection"]


def test_discriminator_pulse_without_positive_peak_raises():
    tables = camera_tables()
    tables["discriminator_pulse_shape.ecsv"] = Table(
        {"time": [0.0, 1.0, 2.0], "amplitude": [0, 0, 0]}
    )
    with pytest.raises(ValueError, match="no positive peak"):
        export_camera_model(tables=tables)


def test_digital_sum_presum_members_map_head_and_summed_pixels():
    # Group 0: member pixel 7 (head) pre-summed with pixel 0; member pixel 1.
    # Group 1: pixels 2 and 3 as single-pixel members.
    members = [(0, 0, 0, 7, 0), (0, 0, 1, 0, 0), (0, 1, 0, 1, 0), (1, 0, 0, 2, 0), (1, 1, 0, 3, 0)]
    parameters, tables = digital_with_members(members)
    group = export_camera_model(parameters=parameters, tables=tables)["trigger"]["groups"][0]
    assert group["pixels"] == [0, 2]
    assert group["presum_from"] == [[1], []]


def test_digital_sum_without_presum_has_no_presum_key():
    model = export_camera_model(parameters=digital_parameters(), tables=camera_tables("digitalsum"))
    assert all("presum_from" not in group for group in model["trigger"]["groups"])


def test_digital_sum_required_member_raises():
    members = [(0, 0, 0, 7, 1), (0, 1, 0, 1, 0), (1, 0, 0, 2, 0), (1, 1, 0, 3, 0)]
    parameters, tables = digital_with_members(members)
    with pytest.raises(ValueError, match="requires a member"):
        export_camera_model(parameters=parameters, tables=tables)


def test_majority_presum_members_map_head_and_summed_pixels():
    # Group 0: member pixel 7 (head) pre-summed with pixel 0; member pixel 1.
    # Group 1: pixels 2 and 3 as single-pixel members.
    members = [(0, 0, 0, 7, 0), (0, 0, 1, 0, 0), (0, 1, 0, 1, 0), (1, 0, 0, 2, 0), (1, 1, 0, 3, 0)]
    parameters = majority_parameters()
    tables = camera_tables("majority")
    tables["camera_trigger_members.ecsv"] = Table(
        {
            "group_id": [row[0] for row in members],
            "member_order": [row[1] for row in members],
            "pixel_order": [row[2] for row in members],
            "pixel_id": [row[3] for row in members],
            "required": [row[4] for row in members],
        }
    )
    model = export_camera_model(parameters=parameters, tables=tables)
    assert model["trigger"]["kind"] == "majority"
    assert model["trigger"]["groups"][0]["pixels"] == [0, 2]
    assert model["trigger"]["groups"][0]["presum_from"] == [[1], []]
    assert all("presum_from" not in group for group in model["trigger"]["groups"][1:])
    assert "camera_trigger_presum" not in [
        entry["name"] for entry in model["provenance"]["ignored"]
    ]


def test_analog_presum_raises_and_is_dropped_on_request():
    tables = camera_tables()
    tables["camera_trigger_members.ecsv"] = Table(
        {
            "group_id": [0, 0, 1, 1],
            "member_order": [0, 0, 0, 1],
            "pixel_order": [0, 1, 0, 0],
            "pixel_id": [7, 0, 2, 3],
            "required": [0, 0, 0, 0],
        }
    )
    with pytest.raises(ValueError, match="camera_trigger_presum=True"):
        export_camera_model(tables=tables, ignore=())
    model = export_camera_model(tables=tables, ignore=("camera_trigger_presum",))
    assert model["trigger"]["groups"][0]["pixels"] == [0]
    assert model["trigger"]["groups"][1]["pixels"] == [3, 4]
    assert "presum_from" not in model["trigger"]["groups"][0]
    assert {"name": "camera_trigger_presum", "value": True} in model["provenance"]["ignored"]


def test_digital_shaping_file_is_rebinned_with_centre_of_gravity():
    parameters, tables = digital_with_members([(0, 0, 0, 7, 0), (1, 0, 0, 2, 0)])
    parameters["dsum_shaping"] = file_entry("dsum_shaping.ecsv")
    tables["dsum_shaping.ecsv"] = Table({"sample": [0, 1, 2], "coefficient": [0.0, 2.0, 0.0]})
    trigger = export_camera_model(parameters=parameters, tables=tables)["trigger"]
    assert trigger["dsum_shape"] == [0, 2, 0]
    assert trigger["dsum_shape_offset"] == 1


def test_digital_shaping_flashcam_kernel_has_zero_centre():
    parameters, tables = digital_with_members([(0, 0, 0, 7, 0), (1, 0, 0, 2, 0)])
    parameters["dsum_shaping"] = file_entry("dsum_shaping.ecsv")
    tables["dsum_shaping.ecsv"] = Table(
        {"sample": [0, 1, 2, 3], "coefficient": [1.0, 1.0, -1.0, -1.0]}
    )
    trigger = export_camera_model(parameters=parameters, tables=tables)["trigger"]
    assert trigger["dsum_shape"] == [1, 1, -1, -1]
    assert trigger["dsum_shape_offset"] == 0


def test_digital_shaping_is_interpolated_on_one_sample_steps():
    parameters, tables = digital_with_members([(0, 0, 0, 7, 0), (1, 0, 0, 2, 0)])
    parameters["dsum_shaping"] = file_entry("dsum_shaping.ecsv")
    tables["dsum_shaping.ecsv"] = Table({"sample": [0, 2], "coefficient": [1.0, 3.0]})
    trigger = export_camera_model(parameters=parameters, tables=tables)["trigger"]
    assert trigger["dsum_shape"] == [1, 2, 3]
    assert trigger["dsum_shape_offset"] == 1


@pytest.mark.parametrize(
    ("sample", "coefficient", "match"),
    [
        ([0, 1], [0.5, 1.0], "must be an integer count"),
        ([0, 1], [0.0, 0.0], "all zero"),
        (list(range(501)), [1.0] * 501, "spans 501 samples"),
    ],
)
def test_digital_shaping_invalid_tables_raise(sample, coefficient, match):
    parameters, tables = digital_with_members([(0, 0, 0, 7, 0), (1, 0, 0, 2, 0)])
    parameters["dsum_shaping"] = file_entry("dsum_shaping.ecsv")
    tables["dsum_shaping.ecsv"] = Table({"sample": sample, "coefficient": coefficient})
    with pytest.raises(ValueError, match=match):
        export_camera_model(parameters=parameters, tables=tables)


def test_digital_shaping_renormalize_raises_and_can_be_ignored():
    parameters = digital_parameters()
    parameters["dsum_shaping_renormalize"] = scalar_entry(True)
    with pytest.raises(ValueError, match="dsum_shaping_renormalize=True"):
        export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))
    model = export_camera_model(
        parameters=parameters,
        tables=camera_tables("digitalsum"),
        ignore=("dsum_shaping_renormalize",),
    )
    assert model["trigger"]["kind"] == "digital_sum"


def test_digital_sum_disc_start_raises_and_has_no_trigger_path_offset():
    parameters = digital_parameters()
    parameters["disc_start"] = scalar_entry(3)
    with pytest.raises(ValueError, match="disc_start=3"):
        export_camera_model(parameters=parameters, tables=camera_tables("digitalsum"))
    model = export_camera_model(parameters=digital_parameters(), tables=camera_tables("digitalsum"))
    assert "trigger_path_offset" not in model["electronics"]


def test_trigger_path_offset_is_minus_disc_start_over_sampling_rate():
    parameters = camera_parameters()
    parameters["disc_start"] = scalar_entry(3)
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["trigger_path_offset"] == pytest.approx(-3.0 / 1.024)


def test_disc_bins_longer_than_trace_raises():
    parameters = camera_parameters()
    parameters["disc_bins"] = scalar_entry(80)
    with pytest.raises(ValueError, match=r"disc_bins=80 exceeds fadc_bins=75"):
        export_camera_model(parameters=parameters)


def test_pixel_current_from_limit_gain_and_normalised_spe():
    model = export_camera_model()
    current = model["electronics"]["pixel_current"]
    assert current["limit_ua"] == pytest.approx(20.0)
    assert current["pm_gain"] == pytest.approx(40000.0)
    assert current["elementary_charge_c"] == pytest.approx(elementary_charge, abs=0.0)
    assert math.isclose(current["spe_norm"], 1.0, abs_tol=1e-6)
    assert model["provenance"]["parameters"]["elementary_charge_c"] == {
        "source": "physical constant",
        "ref": "scipy.constants.elementary_charge",
        "value": elementary_charge,
    }


def test_pixel_current_pm_gain_uses_adjust_gain():
    parameters = camera_parameters()
    parameters["pm_average_gain"] = scalar_entry(30000.0)
    parameters["adjust_gain"] = scalar_entry(1.5)
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["pixel_current"]["pm_gain"] == pytest.approx(45000.0)


def test_out_of_range_pm_transit_time_is_refused():
    parameters = camera_parameters()
    parameters["pm_transit_time"] = scalar_entry([20.0, 25.0, 0.3, 0.0], ["ns", "ns", "V", "V"])
    with pytest.raises(ValueError, match="pm_transit_time out of range"):
        export_camera_model(parameters=parameters)


def test_ignored_low_gain_sensitivity_mean_is_written_as_high_gain():
    parameters = camera_parameters()
    parameters["fadc_lg_sensitivity"] = scalar_entry(1.2, unit="ct / mV")
    model = export_camera_model(parameters=parameters, ignore=("fadc_lg_sensitivity",))
    assert model["variations"]["sensitivity_shared_between_gains"] is False
    assert model["provenance"]["ignored"] == [{"name": "fadc_lg_sensitivity", "value": 1.2}]


def test_photon_delay_from_model_is_written_in_ns():
    parameters = camera_parameters()
    parameters["photon_delay"] = scalar_entry(19.0, unit="ns")
    model = export_camera_model(parameters=parameters)
    assert model["electronics"]["photon_delay"] == pytest.approx(19.0)
    assert model["provenance"]["parameters"]["photon_delay"]["unit"] == "ns"


def test_missing_photon_delay_raises():
    parameters = camera_parameters()
    del parameters["photon_delay"]
    with pytest.raises(ValueError, match="photon_delay"):
        export_camera_model(parameters=parameters)


@pytest.mark.parametrize("trace_length_ns", [40.0, 75.0 / 1.024 + 0.01])
def test_trace_length_not_a_whole_number_of_fadc_bins_raises(trace_length_ns):
    with pytest.raises(ValueError, match="must be the whole number fadc_bins=75"):
        export_camera_model(trace_length_ns=trace_length_ns)


def test_missing_camera_transmission_raises():
    parameters = camera_parameters()
    del parameters["camera_transmission"]
    with pytest.raises(ValueError, match="camera_transmission"):
        export_camera_model(parameters=parameters)


def test_camera_transmission_is_exported_as_detection_value():
    parameters = camera_parameters()
    parameters["camera_transmission"] = scalar_entry(0.9)
    model = export_camera_model(parameters=parameters)
    assert math.isclose(model["detection"]["camera_transmission"], 0.9)
    assert model["provenance"]["ignored"] == []
    assert model["provenance"]["parameters"]["camera_transmission"]["version"] == "1.0.0"
    assert "applied_upstream" not in model["provenance"]


@pytest.mark.parametrize("value", [0.0, -0.5, 1.2])
def test_camera_transmission_outside_unit_interval_raises(value):
    parameters = camera_parameters()
    parameters["camera_transmission"] = scalar_entry(value)
    with pytest.raises(ValueError, match="camera_transmission must be in"):
        export_camera_model(parameters=parameters)


def test_angle_free_filter_without_ignore_is_unchanged():
    parameters = camera_parameters()
    parameters["camera_filter"] = file_entry("filter.ecsv")
    tables = camera_tables()
    tables["filter.ecsv"] = with_units(
        {"wavelength": [300.0, 400.0], "transmission": [0.8, 0.9]}, {"wavelength": u.nm}
    )
    model = export_camera_model(parameters=parameters, tables=tables)
    assert "filter" in model["detection"]


def test_digital_shaping_single_sample_is_delta_with_no_offset():
    parameters, tables = digital_with_members([(0, 0, 0, 7, 0), (1, 0, 0, 2, 0)])
    parameters["dsum_shaping"] = file_entry("dsum_shaping.ecsv")
    tables["dsum_shaping.ecsv"] = Table({"sample": [0], "coefficient": [5.0]})
    trigger = export_camera_model(parameters=parameters, tables=tables)["trigger"]
    assert trigger["dsum_shape"] == [1]
    assert trigger["dsum_shape_offset"] == 0


def test_digital_shaping_table_needs_two_columns():
    parameters, tables = digital_with_members([(0, 0, 0, 7, 0), (1, 0, 0, 2, 0)])
    parameters["dsum_shaping"] = file_entry("dsum_shaping.ecsv")
    tables["dsum_shaping.ecsv"] = Table({"sample": [0, 1]})
    with pytest.raises(ValueError, match="needs a sample column and a coefficient column"):
        export_camera_model(parameters=parameters, tables=tables)


def test_dual_mirror_exports_the_telescope_aligned_orientation():
    # Positions, heights and rotation are those of the camera file; the normal points to -z.
    params, tables = camera_parameters(), camera_tables()
    layout = tables["camera_pixel_layout.ecsv"]
    layout["normal_x"][1] = 0.1
    layout["normal_y"][1] = -0.2
    layout["z_offset_cm"][1] = -3.0
    single = export_camera_model(parameters=params, tables=tables)
    params["mirror_class"] = scalar_entry(2, instrument="LSTN-design")
    dual = export_camera_model(parameters=params, tables=tables)
    p1, p2 = single["pixels"], dual["pixels"]
    assert "pixel_frame" not in single
    assert "mirror_class" not in single
    assert dual["pixel_frame"] == "T"
    assert dual["mirror_class"] == 2
    assert p2["id"] == p1["id"]
    assert np.allclose(p2["x"], p1["x"])
    assert np.allclose(p2["y"], p1["y"])
    assert np.allclose(p2["z"], p1["z"])
    assert np.allclose(p2["nx"], -np.asarray(p1["nx"]))
    assert np.allclose(p2["ny"], -np.asarray(p1["ny"]))
    assert np.allclose(p2["nz"], -np.asarray(p1["nz"]))
    assert dual["pixel_rotation"] == pytest.approx(single["pixel_rotation"])


def test_mirror_class_is_required_and_checked():
    params = camera_parameters()
    del params["mirror_class"]
    with pytest.raises(ValueError, match="mirror_class is required"):
        export_camera_model(parameters=params)
    params["mirror_class"] = scalar_entry(3, instrument="LSTN-design")
    with pytest.raises(ValueError, match="mirror_class must be 0 or 1"):
        export_camera_model(parameters=params)


def test_mirror_class_zero_is_single_mirror():
    """sim_telarray segmented dishes (MST and LST models carry 0) export as single mirrors."""
    params = camera_parameters()
    params["mirror_class"] = scalar_entry(0, instrument="LSTN-design")
    single = export_camera_model(parameters=params)
    params["mirror_class"] = scalar_entry(1, instrument="LSTN-design")
    assert single["pixel_rotation"] == pytest.approx(
        export_camera_model(parameters=params)["pixel_rotation"]
    )


def test_member_rows_by_group_orders_members_and_pixels():
    members = Table(
        {
            "group_id": [2, 1, 1, 1, 1],
            "member_order": [0, 1, 0, 0, 0],
            "pixel_order": [0, 0, 1, 0, 2],
            "pixel_id": [9, 8, 7, 6, 5],
            "required": [0, 1, 0, 0, 0],
        }
    )
    grouped = obdeect_model._member_rows_by_group(members)
    assert list(grouped) == [2, 1]
    assert list(grouped[1]) == [0, 1]
    assert [row["pixel_id"] for row in grouped[1][0]] == [6, 7, 5]
    assert grouped[1][1][0]["required"] == 1
    assert grouped[2][0][0]["pixel_id"] == 9
