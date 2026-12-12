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
    assert list(converted.colnames) == [
        "group_id",
        "group_order",
        "kind",
        "use_default_multiplicity",
        "multiplicity",
    ]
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


def test_output_put_records_plain_entry_with_provenance(bundles):
    telescope, _, _ = bundles
    bundle = export_common.load_bundle(telescope)
    output = export_common.Output()
    output.put("flasher_type", "illuminator", bundle, "telescope.camera.trigger.algorithm")

    entry = output.parameters["flasher_type"]
    assert set(entry) == {"file", "owner", "parameter_version", "path", "type", "unit", "value"}
    assert entry["value"] == "illuminator"
    assert entry["type"] == "string"
    assert entry["file"] is False
    assert entry["path"] == "telescope.camera.trigger.algorithm"
    record = bundle.record("telescope.camera.trigger.algorithm")
    assert entry["owner"] == record["owner"]
    assert entry["parameter_version"] == record["parameter_version"]


def test_output_put_rejects_duplicate_and_unknown_names(bundles):
    telescope, _, _ = bundles
    bundle = export_common.load_bundle(telescope)
    output = export_common.Output()
    output.put("flasher_type", "illuminator", bundle, "telescope.camera.trigger.algorithm")

    with pytest.raises(export_common.ModelExportError, match="produced twice"):
        output.put("flasher_type", "flasher", bundle, "light_source.type")
    with pytest.raises(KeyError, match="not in the registry"):
        output.put("not_a_sim_telarray_name", 1, bundle, "light_source.type")
