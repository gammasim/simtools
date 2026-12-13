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
    assert ml.parameter_description("telescope.camera.pixels.rotation") == (
        "Rotation of the pixel layout about the camera axis."
    )
    assert ml.parameter_description("no.such.path") is None
    assert ml.parameter_section("telescope.camera.pixels.layout") == "camera"
    assert ml.parameter_section("telescope.position") == "telescope"


@pytest.mark.parametrize(
    ("path", "heading"),
    [
        ("array.layout", "Array Layouts"),
        ("array.trigger.configuration", "Array Trigger Configurations"),
        ("telescope.camera.pixels.types", "Types"),
    ],
)
def test_table_heading(path, heading):
    assert ml.table_heading(path) == heading
    assert ml.anchor(heading) == heading.lower().replace(" ", "-")
