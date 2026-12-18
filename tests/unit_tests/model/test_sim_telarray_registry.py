"""Tests for the sim_telarray parameter registry."""

import pytest

from simtools.model import sim_telarray_registry


def test_exported_parameter_returns_type_unit_and_file_flag():
    assert sim_telarray_registry.exported_parameter("asum_threshold") == (
        "float64",
        "mV",
        False,
    )
    assert sim_telarray_registry.exported_parameter("asum_shaping") == ("file", None, True)
    assert sim_telarray_registry.exported_parameter("camera_pixels") == ("int64", None, False)


def test_exported_parameter_rejects_unknown_names():
    with pytest.raises(KeyError, match="not in the registry"):
        sim_telarray_registry.exported_parameter("not_a_sim_telarray_parameter")


def test_config_name_maps_parameter_to_configuration_key():
    assert sim_telarray_registry.config_name("asum_shaping") == "asum_shaping_file"
    assert sim_telarray_registry.config_name("asum_threshold") == "asum_threshold"
    assert sim_telarray_registry.config_name("corsika_iact_io_buffer") is None
    assert sim_telarray_registry.config_name("unknown_parameter") is None


def test_default_values_are_keyed_by_configuration_name():
    defaults = sim_telarray_registry.default_values()

    assert defaults["asum_shaping_file"] == "none"
    assert defaults["dsum_prescale"] == [0, 0]
    assert defaults["discriminator_output_amplitude"] == pytest.approx(42.0)
    assert "camera_config_name" not in defaults


def test_meta_parameter_mode_and_metadata_definitions():
    assert sim_telarray_registry.meta_parameter_mode("reference_point_latitude") == "set"
    assert sim_telarray_registry.meta_parameter_mode("camera_pixels") is None

    definitions = sim_telarray_registry.metadata_definitions()
    definition = definitions["asum_threshold"]
    assert definition["source_type"] == "model_parameter"
    assert definition["mode"] == "add"
    assert definition["scope"] == "telescope"
    assert definition["value_schema"] == {"kind": "scalar", "data_type": "number"}
    assert definition["description"]
    assert definitions["latitude"]["mode"] == "set"
    assert definitions["latitude"]["scope"] == "global"


def test_table_contract_selects_format_by_table_columns():
    template_columns = ["template_kind", "gain", "intensity", "time", "amplitude"]
    contract = sim_telarray_registry.table_contract("fadc_pulse_shape", template_columns)
    assert contract["table_format"] == "fadc_templates"
    assert contract["units"]["time"] == "ns"
    assert contract["incompatible_tags"] == ["v2025-11-30-rc"]

    pulse = sim_telarray_registry.table_contract("fadc_pulse_shape", ["time", "amplitude"])
    assert pulse["table_format"] == "pulse"
    assert pulse["columns"] == ["time", "amplitude"]


def test_table_contract_rejects_tables_without_a_matching_format():
    with pytest.raises(ValueError, match="no sim_telarray table format matches"):
        sim_telarray_registry.table_contract("fadc_pulse_shape", ["intensity"])
    with pytest.raises(ValueError, match="no sim_telarray table format matches"):
        sim_telarray_registry.table_contract("camera_pixels", ["pixel_id"])


def test_incompatible_tags_are_listed_per_table_format():
    assert sim_telarray_registry.incompatible_tags("fadc_templates") == ["v2025-11-30-rc"]
    assert sim_telarray_registry.incompatible_tags("plain") == []
    assert sim_telarray_registry.incompatible_tags("unknown_format") == []


@pytest.mark.parametrize(
    "name", ["camera_degraded_map", "primary_mirror_degraded_map", "secondary_mirror_degraded_map"]
)
def test_degradation_maps_serialize_as_position_efficiency_rows(name):
    contract = sim_telarray_registry.table_contract(name, ["x", "y", "efficiency"])

    assert contract["table_format"] == "plain"
    assert contract["units"] == {"efficiency": "dimensionless", "x": "cm", "y": "cm"}
