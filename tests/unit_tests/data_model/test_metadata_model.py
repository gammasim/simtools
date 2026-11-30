import pytest

from simtools.data_model import metadata_model


def test_resolve_references():
    yaml_data = {
        "example_data": {
            "example_object": {"type": "object", "properties": {"INSTRUMENT": {"type": "string"}}},
            "another_object": {
                "type": "object",
                "properties": {
                    "INSTRUMENT": {"$ref": "#/example_data/example_object/properties/INSTRUMENT"}
                },
            },
        }
    }

    expected_result = {
        "example_data": {
            "example_object": {"type": "object", "properties": {"INSTRUMENT": {"type": "string"}}},
            "another_object": {"type": "object", "properties": {"INSTRUMENT": {"type": "string"}}},
        }
    }

    assert metadata_model._resolve_references(yaml_data) == expected_result


def test_fill_defaults():
    schema = {
        "ctao": {
            "properties": {
                "CONTACT": {
                    "type": "object",
                    "properties": {
                        "organization": {"type": "string", "default": "CTAO"},
                        "number": {"type": "integer", "default": 30},
                    },
                },
                "DOCUMENTS": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "default": "a_document"},
                            "id": {"type": "integer", "default": 55},
                        },
                    },
                },
                "NO_DEFAULT": {
                    "type": "object",
                    "properties": {
                        "string_without_default": {
                            "type": "string",
                        },
                    },
                },
                "NO_DEFAULT_LIST": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "string_without_default": {
                                "type": "string",
                            },
                        },
                    },
                },
            }
        }
    }
    expected_result = {
        "ctao": {
            "CONTACT": {"organization": "CTAO", "number": 30},
            "DOCUMENTS": [{"name": "a_document", "id": 55}],
            "NO_DEFAULT": {},
            "NO_DEFAULT_LIST": [{}],
        }
    }

    assert metadata_model._fill_defaults(schema) == expected_result

    schema = {
        "ctao": {
            "CONTACT": {
                "type": "object",
                "no_properties": {
                    "organization": {"type": "string", "default": "CTAO"},
                    "number": {"type": "integer", "default": 30},
                },
            },
        }
    }

    with pytest.raises(KeyError, match=r"Missing 'properties' key in schema\."):
        metadata_model._fill_defaults(schema)


def test_add_required_fields():
    metadata = metadata_model.add_required_fields({"ctao": {"product": {"format": "json"}}})

    assert metadata["ctao"]["product"]["format"] == "json"
    assert metadata["ctao"]["product"]["data"]["model"] == {"name": None, "version": None}
    assert metadata["ctao"]["instrument"] == {"class": None, "id": None, "site": None, "type": None}
    assert metadata["ctao"]["contact"] == {"name": None}


def test_add_required_fields_in_associated_data():
    metadata = {"ctao": {"context": {"associated_data": [{"data": {"category": "SIM"}}]}}}

    metadata_model.add_required_fields(metadata)

    data = metadata["ctao"]["context"]["associated_data"][0]["data"]
    assert data["category"] == "SIM"
    assert data["level"] is None
    assert data["model"] == {"name": None, "version": None}


def test_get_default_metadata_dict_uses_ctao_block():
    metadata = metadata_model.get_default_metadata_dict()

    assert set(metadata) == {"ctao"}
    assert metadata["ctao"]["reference"]["version"] == "3.0.0"
    assert metadata["ctao"]["contact"]["organization"] == "CTAO"
    # references to '#/definitions/ctao/...' are resolved
    assert "$ref" not in str(metadata)


@pytest.mark.parametrize("observatory", ["ctao", "cta"])
def test_build_ctao_product_metadata(observatory):
    block = {
        "product": {
            "id": "0193e440-1250-7000-8000-123456789abc",
            "description": "Simulated air-shower events",
            "creation_time": "2026-01-02T03:04:05",
            "data": {
                "level": "SIM",
                "division": "Event",
                "association": "Array",
                "type": "AirShowerSim",
                "model": {"name": "ctao", "version": "2.2.0", "url": None},
            },
        },
        "instrument": {"site": "North", "id": "LSTN-01"},
        "curation": {"license": "CC-BY-SA-4.0"},
        "contact": {"name": "Producer", "organization": "CTAO", "email": "producer@example.org"},
        "process": {"type": "simulation"},
        "activity": {
            "id": "0193e440-1250-7000-8000-abcdef123456",
            "name": "simulate_prod",
            "start": "2026-01-02T03:04:05",
            "configuration_id": "https://example.org/configs/production-42",
        },
    }

    product = metadata_model.build_ctao_product_metadata({observatory: block})

    assert product["data"] == {
        "level": "SIM",
        "division": "Event",
        "association": "Array",
        "type": "AirShowerSim",
    }
    assert product["instance"] == {
        "id": block["product"]["id"],
        "site_id": "CTAO-North",
        "facility_name": "Simulated-CTAO",
    }
    assert product["model"] == {"name": "ctao", "version": "2.2.0"}
    assert product["activity"]["configuration_id"] == block["activity"]["configuration_id"]
    assert product["activity"]["process"] == "simulation"
    assert product["curation"] == block["curation"]


def test_build_ctao_product_metadata_leaves_unknown_classification_missing():
    product = metadata_model.build_ctao_product_metadata(
        {
            "ctao": {
                "product": {"data": {"division": "Service"}},
                "instrument": {"site": ["North", "South"]},
            }
        }
    )

    assert product["data"] == {
        "level": None,
        "division": "Service",
        "association": None,
        "type": None,
    }
    assert "site_id" not in product["instance"]
    assert "activity" not in product
    assert product["curation"] is None


def test_build_ctao_product_metadata_requires_observatory_block():
    with pytest.raises(ValueError, match="No CTAO metadata block"):
        metadata_model.build_ctao_product_metadata({})
