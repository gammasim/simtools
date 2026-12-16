"""Tests for reduced-event metadata helpers."""

import pytest

from simtools.constants import METADATA_JSON_SCHEMA
from simtools.data_model import schema
from simtools.io.ascii_handler import to_builtin
from simtools.model.array_model import ArrayModel
from simtools.sim_events.metadata import (
    build_simulation_metadata,
    build_standard_metadata,
    validate_simulation_metadata,
)


def test_build_standard_metadata_keeps_required_metadata_fields():
    """Produce a complete standard metadata document for embedded HDF5 output."""
    metadata = build_standard_metadata({}, "reduced_event_data.hdf5")

    schema.validate_dict_using_schema(metadata, schema_file=METADATA_JSON_SCHEMA)
    assert "instrument" in metadata["ctao"]
    assert metadata["ctao"]["curation"]["license"] == "CC-BY-SA-4.0"
    assert "configuration_id" not in metadata["ctao"]["activity"]


def test_build_standard_metadata_uses_requested_product_data_name():
    """Allow products other than reduced-event lists to identify themselves."""
    metadata = build_standard_metadata(
        {}, "trigger_histograms.hdf5", product_data_name="trigger_histograms"
    )

    assert metadata["ctao"]["product"]["data"]["model"]["name"] == "trigger_histograms"


def test_build_standard_metadata_normalizes_instrument_id(mocker):
    mocker.patch(
        "simtools.sim_events.metadata.MetadataCollector",
        return_value=type(
            "Collector",
            (),
            {"get_top_level_metadata": lambda self: {"ctao": {"instrument": {"ID": "CTA"}}}},
        )(),
    )

    metadata = build_standard_metadata({}, "output.hdf5")

    assert metadata["ctao"]["instrument"] == {"id": "CTA"}


def test_build_simulation_metadata_marks_missing_models_unavailable():
    metadata = build_simulation_metadata([{"run_number": 12}])

    assert metadata["models"]["status"] == "unavailable"
    assert metadata["models"]["arrays"] == []
    assert metadata["inputs"]["files"][0]["run_number"] == 12


def test_build_simulation_metadata_sums_per_input_event_counts():
    metadata = build_simulation_metadata(
        [
            {"simulated_events": 3, "triggered_events": 2},
            {"simulated_events": 4, "triggered_events": 1},
        ]
    )

    assert metadata["statistics"] == {"simulated_events": 7, "triggered_events": 3}


def test_build_simulation_metadata_marks_supplied_models_complete():
    metadata = build_simulation_metadata(
        [{"run_number": 12}], array_models=[{"layout_name": "alpha"}], simulation_software="corsika"
    )

    assert metadata["models"] == {
        "status": "complete",
        "arrays": [{"layout_name": "alpha"}],
    }
    assert metadata["provenance"]["simulation_software"] == {"name": "corsika"}


@pytest.fixture
def north_array_model(model_version, run_context, model_repository):
    """Real North array model built from the in-memory test model repository."""
    model_repository.set_record(
        "LSTN-01",
        "telescope.position",
        {
            "frame": "ground",
            "x": {"value": -70.91, "unit": "m"},
            "y": {"value": -52.35, "unit": "m"},
            "z": {"value": 45.0, "unit": "m"},
        },
    )
    return ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )


def test_array_model_export_keeps_telescope_context_and_parameter_records(north_array_model):
    exported = north_array_model.to_simulation_metadata_dict()
    telescope_model = north_array_model.telescope_models["LSTN-01"]
    record = exported["telescopes"]["LSTN-01"]

    assert record["model_version"] == "8.0.0"
    assert record["design_model"] == telescope_model.design_model
    assert record["site_name"] == "North"
    assert record["parameters"]["telescope.position"]["value"] == to_builtin(
        telescope_model.value("telescope.position")
    )
    assert exported["site_model"]["site_name"] == "North"
    assert exported["site_model"]["model_version"] == "8.0.0"
    assert "environment.atmosphere.profile" in exported["site_model"]["parameters"]
    assert exported["array_elements"]["LSTN-01"] == north_array_model.array_elements["LSTN-01"]


def test_validate_simulation_metadata_rejects_model_arrays_when_unavailable():
    metadata = build_simulation_metadata([])
    metadata["models"]["arrays"] = [{"model_version": "7.0.0"}]

    with pytest.raises(ValueError, match="must not contain model arrays"):
        validate_simulation_metadata(metadata)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({}, "missing required field"),
        (
            {
                "schema_name": "other",
                "schema_version": "1.0.0",
                "provenance": {},
                "inputs": {},
                "models": {"status": "complete"},
            },
            "Unsupported simulation metadata schema",
        ),
        (
            {
                "schema_name": "simtools.reduced_event_list.simulation_metadata",
                "schema_version": "1.0.0",
                "provenance": {},
                "inputs": {},
                "models": {"status": "invalid"},
            },
            "models.status",
        ),
    ],
)
def test_validate_simulation_metadata_rejects_invalid_documents(metadata, message):
    with pytest.raises(ValueError, match=message):
        validate_simulation_metadata(metadata)


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ([], "sim_telarray"),
        ([{}, {}], "sim_telarray"),
        ([{"simulation_software": "corsika"}], "corsika"),
        ([{"simulation_software": "example"}], "example"),
        ([{"simulation_software": "corsika"}, {}], "mixed"),
    ],
)
def test_simulation_software_is_supplied_by_input_reader(sources, expected):
    metadata = build_simulation_metadata(sources)
    assert metadata["provenance"]["simulation_software"]["name"] == expected
    explicit = build_simulation_metadata(sources, simulation_software="explicit")
    assert explicit["provenance"]["simulation_software"]["name"] == "explicit"


def test_build_standard_metadata_classifies_air_shower_events():
    metadata = build_standard_metadata(
        {
            "primary": "gamma",
            "site": "North",
            "configuration_id": "https://example.org/config/production",
            "product_curation": {"license": "CC-BY-SA-4.0"},
        },
        "reduced_event_data.hdf5",
    )

    schema.validate_dict_using_schema(metadata, schema_file=METADATA_JSON_SCHEMA)
    block = metadata["ctao"]
    data = block["product"]["data"]
    assert (data["level"], data["division"], data["association"], data["type"]) == (
        "SIM",
        "Event",
        "Array",
        "AirShowerSim",
    )
    assert data["model"]["name"] == "reduced_event_data"
    assert data["model"]["version"] is not None
    assert block["activity"]["configuration_id"] == "https://example.org/config/production"
    assert block["curation"] == {"license": "CC-BY-SA-4.0"}
