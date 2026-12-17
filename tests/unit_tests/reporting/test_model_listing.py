import pytest

from simtools.reporting import model_listing as ml


def test_collection_of(model_repository):
    assert ml.collection_of("LSTN-01") == "telescopes"
    assert ml.collection_of("ILLN-design") == "calibration_devices"
    assert ml.collection_of("OBS-North") == "sites"
    assert ml.collection_of("global") is None


def test_table_reference_and_node_value():
    assert ml.table_reference({"table": "a.ecsv"}) == "a.ecsv"
    assert ml.table_reference({"value": 1.0, "unit": "m"}) is None
    assert ml.table_reference("a.ecsv") is None
    assert ml.node_value({"value": [1, 2]}) == [1, 2]
    assert ml.node_value({"value": 1, "unit": "m"}) == 1
    assert ml.node_value({"ground": {}}) == {"ground": {}}


def test_parameter_description_and_section():
    assert ml.parameter_description("telescope.camera.rotation") == (
        "Rotation angle of the whole camera, with all its pixels, about the camera axis."
    )
    assert ml.parameter_description("no.such.path") is None
    assert ml.parameter_section("telescope.camera.pixel.layout") == "camera"
    assert ml.parameter_section("telescope.position") == "telescope"


@pytest.mark.parametrize(
    ("path", "heading"),
    [
        ("array.layout", "Array Layouts"),
        ("array.trigger.configuration", "Array Trigger Configurations"),
        ("telescope.camera.pixel.geometry", "Geometry"),
    ],
)
def test_table_heading(path, heading):
    assert ml.table_heading(path) == heading
    assert ml.anchor(heading) == heading.lower().replace(" ", "-")


class _StubReader:
    """Minimal model reader: production tables and their design models."""

    def __init__(self, tables, designs):
        self._tables = tables
        self._designs = designs

    def production_table_names(self, model_version):
        return self._tables

    def production_table(self, model_version, element):
        return {"design": self._designs.get(element)}


def test_calibration_elements_with_designs_adds_missing_design_once():
    reader = _StubReader(
        ["ILLN-01", "ILLN-02"], {"ILLN-01": "ILLN-design", "ILLN-02": "ILLN-design"}
    )
    assert ml.calibration_elements_with_designs(reader, "1.0.0") == [
        "ILLN-01",
        "ILLN-02",
        "ILLN-design",
    ]


def test_calibration_elements_with_designs_keeps_listed_design():
    reader = _StubReader(["ILLN-01", "ILLN-design"], {"ILLN-01": "ILLN-design"})
    assert ml.calibration_elements_with_designs(reader, "1.0.0") == ["ILLN-01", "ILLN-design"]


@pytest.mark.parametrize(
    "reference",
    [
        "../escape.ecsv",
        "sub/../table.ecsv",
        "/abs/table.ecsv",
        "sub//table.ecsv",
        "..",
        ".",
        ".hidden.ecsv",
        "table name.ecsv",
    ],
)
def test_export_table_files_rejects_references_that_are_not_relative_paths(
    reference, tmp_test_directory
):
    records = {"some.path": {"value": {"table": reference}, "owner": "LSTN-design"}}
    with pytest.raises(ValueError, match="relative path of plain names"):
        ml.export_table_files(None, "7.0.0", records, tmp_test_directory)


def test_export_table_files_writes_table_under_its_file_name(tmp_test_directory):
    class _Bundle:
        @staticmethod
        def table_bytes(reference):
            return f"table {reference}".encode()

    class _Reader:
        @staticmethod
        def bundle(model_version, table):
            return _Bundle()

    reference = "assets/OBS-North/LST-1_table.v2.ecsv"
    records = {"some.path": {"value": {"table": reference}, "owner": "LSTN-design"}}
    exported = ml.export_table_files(_Reader(), "7.0.0", records, tmp_test_directory)
    assert exported["some.path"].name == "LST-1_table.v2.ecsv"
    assert exported["some.path"].read_bytes() == f"table {reference}".encode()


def test_design_model_of_element_without_production_table_is_none():
    reader = _StubReader(["MSTS-01"], {"MSTS-01": "MSTS-design"})
    assert ml.design_model(reader, "6.0.0", "MSTS-01") == "MSTS-design"
    assert ml.design_model(reader, "6.0.0", "MSTS-21") is None
