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


def _table_text(columns):
    return export_common._write_ecsv(Table({name: [0, 1] for name in columns}))


@pytest.mark.parametrize(
    ("function", "columns"),
    [
        (export_common.trigger_groups_table, export_common._GROUP_COLUMNS),
        (export_common.trigger_members_table, export_common._MEMBER_COLUMNS),
    ],
)
def test_tables_with_sim_telarray_columns_pass_through_unchanged(function, columns):
    text = _table_text(columns)
    assert function(text) == text


def test_mirror_panel_table_is_written_with_sim_telarray_mirror_list_columns():
    text = _table_text(export_common._MIRROR_PANEL_COLUMNS)

    converted = Table.read(export_common.facets_table(text).splitlines(), format="ascii.ecsv")

    assert list(converted.colnames) == export_common._MIRROR_PANEL_COLUMNS
    assert list(converted["z"]) == [0, 1]


def test_mirror_panel_table_with_other_columns_is_rejected():
    with pytest.raises(export_common.ModelExportError, match="do not match"):
        export_common.facets_table(_table_text(["mirror_x", "mirror_y", "mirror_diameter"]))


@pytest.mark.parametrize(
    ("function", "columns"),
    [
        (export_common.trigger_groups_table, export_common._GROUP_COLUMNS),
        (export_common.trigger_members_table, export_common._MEMBER_COLUMNS),
    ],
)
def test_tables_with_other_columns_are_rejected(function, columns):
    with pytest.raises(export_common.ModelExportError, match="do not match"):
        function(_table_text([*columns[:-1], "other"]))


def test_output_put_records_plain_entry_with_provenance(bundles):
    telescope, _, _ = bundles
    bundle = export_common.load_bundle(telescope)
    output = export_common.Output()
    output.put("flasher_type", "illuminator", bundle, "telescope.camera.trigger.logic")

    entry = output.parameters["flasher_type"]
    assert set(entry) == {"file", "owner", "parameter_version", "path", "type", "unit", "value"}
    assert entry["value"] == "illuminator"
    assert entry["type"] == "string"
    assert entry["file"] is False
    assert entry["path"] == "telescope.camera.trigger.logic"
    record = bundle.record("telescope.camera.trigger.logic")
    assert entry["owner"] == record["owner"]
    assert entry["parameter_version"] == record["parameter_version"]


def test_output_put_rejects_duplicate_and_unknown_names(bundles):
    telescope, _, _ = bundles
    bundle = export_common.load_bundle(telescope)
    output = export_common.Output()
    output.put("flasher_type", "illuminator", bundle, "telescope.camera.trigger.logic")

    with pytest.raises(export_common.ModelExportError, match="produced twice"):
        output.put("flasher_type", "flasher", bundle, "light_source.type")
    with pytest.raises(KeyError, match="not in the registry"):
        output.put("not_a_sim_telarray_name", 1, bundle, "light_source.type")


def test_convert_rejects_physical_value_without_declared_sim_telarray_unit():
    with pytest.raises(export_common.ModelExportError, match="no sim_telarray unit declared"):
        export_common.convert_unit(1.0, "cm", None)
    assert export_common.convert_unit(0.8, "dimensionless", None) == pytest.approx(0.8)
    assert export_common.convert_unit(0.8, None, None) == pytest.approx(0.8)


def test_convert_uses_astropy_units_for_named_units():
    assert export_common.convert_unit(2.0, "\u00b5T", "uT") == pytest.approx(2.0)
    assert export_common.convert_unit(1.0, "g/cm2", "g / cm2") == pytest.approx(1.0)
    assert export_common.convert_unit(5.0, "us", "ns") == pytest.approx(5000.0)


class _RecordStub:
    """Bundle stand-in with one table-valued record at a fixed path."""

    def __init__(self, value, table_text=None):
        self._value = value
        self._table_text = table_text

    def value(self, path):
        return self._value

    def has(self, path):
        return self._value is not None

    def record(self, path):
        return {"owner": "LSTN-design", "parameter_version": "1.0.0"}

    def table_text(self, path, field):
        return self._table_text


def test_degradation_map_without_table_exports_none():
    out = export_common.Output()
    bundle = _RecordStub({"factor": {"value": 1.0}})

    export_common.put_degradation_map(
        out, bundle, "telescope.camera.window.degradation", "camera_degraded_map"
    )

    assert out.parameters["camera_degraded_map"]["value"] is None
    assert out.tables == {}


def test_degradation_map_table_exports_as_file_parameter():
    out = export_common.Output()
    text = _table_text(["x", "y", "efficiency"])
    bundle = _RecordStub(
        {"factor": {"value": 1.0}, "map": "degradation_map-1.0.0.ecsv"}, table_text=text
    )

    export_common.put_degradation_map(
        out, bundle, "telescope.camera.window.degradation", "camera_degraded_map"
    )

    entry = out.parameters["camera_degraded_map"]
    assert entry["file"] is True
    assert entry["value"] == "camera_window_degradation_map-1.0.0.ecsv"
    assert set(out.tables) == {"camera_window_degradation_map-1.0.0.ecsv"}


def test_same_leaf_records_export_distinct_tables():
    out = export_common.Output()
    text = _table_text(["x", "y", "reflectivity"])
    bundle = _RecordStub(
        {"factor": {"value": 1.0}, "map": "reflectivity-2.0.0.ecsv"}, table_text=text
    )

    export_common.put_degradation_map(
        out, bundle, "telescope.optics.primary.reflectivity", "mirror_reflectivity"
    )
    export_common.put_degradation_map(
        out, bundle, "telescope.optics.secondary.reflectivity", "secondary_mirror_reflectivity"
    )

    assert (
        out.parameters["mirror_reflectivity"]["value"] == "optics_primary_reflectivity-2.0.0.ecsv"
    )
    assert (
        out.parameters["secondary_mirror_reflectivity"]["value"]
        == "optics_secondary_reflectivity-2.0.0.ecsv"
    )
    assert set(out.tables) == {
        "optics_primary_reflectivity-2.0.0.ecsv",
        "optics_secondary_reflectivity-2.0.0.ecsv",
    }


def test_float_parameter_keeps_integer_value_and_unit_conversion_has_no_round_off():
    assert export_common._cast("float64", 300) == 300
    assert isinstance(export_common._cast("float64", 300), int)
    assert export_common._cast("float64", 1) == 1
    assert isinstance(export_common._cast("float64", 1.5), float)
    assert str(export_common.convert_unit(6.55, "m", "cm")) == "655.0"
    assert str(export_common.convert_unit(1608.3, "cm", "mm")) == "16083.0"
