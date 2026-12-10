"""Unit tests of export_common (conversion of model bundles to sim_telarray)."""

import pytest
from astropy.table import Table

from simtools.model import export_common


def test_shape_code_inverts_named_shapes():
    assert export_common._shape_code("circle") == 0
    assert export_common._shape_code("square", 0.0) == 2
    assert export_common._shape_code("hexagon", 0.0) == 3
    assert export_common._shape_code("hexagon", 30.0) == 1


def test_shape_code_rejects_unrepresented_input():
    with pytest.raises(export_common.ModelExportError, match="has no sim_telarray code"):
        export_common._shape_code("hexagon", 15.0)
    with pytest.raises(export_common.ModelExportError, match="unknown shape type"):
        export_common._shape_code("triangle")


def test_convert_scales_model_units_to_sim_telarray_units():
    assert export_common.convert_unit(0.5, "m", "cm") == pytest.approx(50.0)
    assert export_common.convert_unit(2.0, "GHz", "MHz") == pytest.approx(2000.0)
    assert export_common.convert_unit(3.0, "ns", "ns") == pytest.approx(3.0)
    with pytest.raises(export_common.ModelExportError, match="no conversion from 'm' to 'ns'"):
        export_common.convert_unit(1.0, "m", "ns")


def test_quantity_without_unit_keeps_the_value():
    assert export_common.quantity_value({"value": 4.2}, "cm") == pytest.approx(4.2)
    assert export_common.quantity_value(None, "cm") is None
    with pytest.raises(export_common.ModelExportError, match="expected a quantity"):
        export_common.quantity_value({"unit": "m"}, "cm")


def test_cast_follows_sim_telarray_types():
    assert export_common._cast("int64", 3.0) == 3
    assert export_common._cast("float64", 2) == pytest.approx(2.0)
    assert export_common._cast("boolean", 1) is True
    assert export_common._cast("float64", None) is None


def test_facets_table_keeps_row_order_and_uses_shape_codes():
    text = (
        "# %ECSV 1.0\n# ---\n# datatype:\n"
        "# - {name: facet_id, datatype: int64}\n"
        "# - {name: mirror_x, datatype: float64}\n"
        "# - {name: mirror_y, datatype: float64}\n"
        "# - {name: mirror_diameter, datatype: float64}\n"
        "# - {name: focal_length, datatype: float64}\n"
        "# - {name: shape, datatype: string}\n"
        "# - {name: shape_rotation, datatype: float64}\n"
        "# - {name: mirror_z, datatype: float64}\n"
        "# - {name: mirror_panel_id, datatype: int64}\n"
        "facet_id mirror_x mirror_y mirror_diameter focal_length shape shape_rotation mirror_z mirror_panel_id\n"
        "2 1.0 2.0 3.0 4.0 hexagon 30.0 5.0 2\n"
        "1 6.0 7.0 8.0 9.0 circle 0.0 10.0 1\n"
    )
    table = Table.read(text.splitlines(), format="ascii.ecsv")
    converted = Table.read(export_common.facets_table(text).splitlines(), format="ascii.ecsv")
    assert list(converted.colnames) == export_common._FACET_COLUMNS
    assert list(converted["shape_type"]) == [1, 0]
    assert list(converted["mirror_panel_id"]) == [2, 1]
    assert "facet_id" not in converted.colnames
    assert list(table["facet_id"]) == [2, 1]


def test_trigger_groups_and_members_use_sim_telarray_columns():
    groups = export_common._write_ecsv(
        Table({"group_id": [0, 1], "kind": ["analogsum", "analogsum"], "multiplicity": [3, 4]})
    )
    converted = Table.read(
        export_common.trigger_groups_table(groups).splitlines(), format="ascii.ecsv"
    )
    assert list(converted.colnames) == export_common._GROUP_COLUMNS
    assert list(converted["group_order"]) == [0, 1]
    assert list(converted["use_default_multiplicity"]) == [0, 0]
    assert list(converted["multiplicity"]) == [3, 4]

    members = export_common._write_ecsv(
        Table(
            {
                "group_id": [0, 0, 0],
                "member_id": [0, 0, 0],
                "role": ["head", "presummed", "presummed"],
                "pixel_id": [10, 12, 11],
                "required": [True, False, False],
            }
        )
    )
    members_table = Table.read(
        export_common.trigger_members_table(members).splitlines(), format="ascii.ecsv"
    )
    assert list(members_table.colnames) == export_common._MEMBER_COLUMNS
    assert list(members_table["pixel_order"]) == [0, 1, 2]
    assert list(members_table["pixel_id"]) == [10, 11, 12]
    assert list(members_table["required"]) == [1, 0, 0]


def test_schema_version_follows_the_emitted_table_format():
    assert export_common.compatible_schema_versions(
        "fadc_pulse_shape", None, ["time", "amplitude"]
    ) == [
        "0.3.0",
        "0.1.0",
    ]
    assert (
        export_common.compatible_schema_versions(
            "fadc_pulse_shape", None, ["template_kind", "gain", "intensity", "time", "amplitude"]
        )[0]
        == "0.4.0"
    )
    assert export_common.compatible_schema_versions("camera_pixels", "not a number") == []


def test_value_without_a_matching_schema_version_is_rejected(bundles):
    telescope, _, _ = bundles
    bundle = export_common.load_bundle(telescope)
    with pytest.raises(
        export_common.ModelExportError, match="no sim_telarray schema version matches"
    ):
        export_common.Output().put("flasher_type", 5, bundle, "telescope.camera.pixels.count")


def test_known_differences_have_names_and_reasons():
    assert export_common.KNOWN_DIFFERENCES
    for entry in export_common.KNOWN_DIFFERENCES:
        assert entry["names"]
        assert entry["reason"].strip()
        assert entry.get("kind", "absent") in ("absent", "value", "format-equivalent")


def test_values_equivalent_zero_pads_only_format_equivalent_names():
    sim_telarray = [0.96, 1.0, 0.0368, 6.795, 0.45]
    model = [0.96, 1.0, 0.0368, 6.795, 0.45, 0.0]
    assert export_common.values_equivalent("telescope_transmission", sim_telarray, model)
    assert not export_common.values_equivalent("nsb_pixel_rate", sim_telarray, model)
    assert export_common.values_equivalent("nsb_pixel_rate", sim_telarray, sim_telarray)
    assert not export_common.values_equivalent("telescope_transmission", [0.96], [0.97])
    assert export_common.values_equivalent("camera_pixels", 1855, 1855.0)
    assert not export_common.values_equivalent("camera_pixels", True, 1)
    assert export_common.values_equivalent("x", float("nan"), float("nan"))


def test_known_value_difference_is_class_scoped_for_sct_and_sst_airmass():
    entries = [
        entry
        for entry in export_common.KNOWN_DIFFERENCES
        if "nsb_autoscale_airmass" in entry["names"]
    ]
    assert [(entry["kind"], entry["classes"]) for entry in entries] == [
        ("value", ["element:SCT"]),
        ("value", ["element:SST"]),
    ]
