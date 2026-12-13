#!/usr/bin/python3

import copy
import getpass
import json
import logging
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.table import Table

import simtools.data_model.metadata_collector as metadata_collector
from simtools.constants import METADATA_JSON_SCHEMA, SCHEMA_PATH
from simtools.data_model import model_schema, product_checksum, schema
from simtools.io import ascii_handler
from simtools.sim_events import metadata_reader as event_metadata_reader
from simtools.simtel import metadata_reader as simtel_metadata_reader

logger = logging.getLogger()


@pytest.mark.parametrize("version", ["2.0.0", "2.1.0"])
def test_collector_uses_legacy_schema_key(version):
    collector = metadata_collector.MetadataCollector(schema_version=version)
    assert collector.observatory == "cta"
    assert "product" in collector.top_level_meta["cta"]


def test_associated_data_keeps_required_data_description(mocker):
    collector = metadata_collector.MetadataCollector.__new__(metadata_collector.MetadataCollector)
    collector.observatory = "ctao"
    collector.args_dict = {}
    collector._logger = logger
    data = {"category": "SIM", "level": "R1", "model": {"name": "setting", "version": "1.0.0"}}
    collector.input_metadata = [
        {"ctao": {"product": {"id": "input-id", "format": "yaml", "data": data}}}
    ]
    mocker.patch.object(collector, "_append_context_note_from_value_table")
    mocker.patch.object(collector, "_fill_application_configuration")
    context = {"associated_data": []}
    collector._fill_context_meta(context)
    assert context["associated_data"] == [{"id": "input-id", "format": "yaml", "data": data}]


def test_fill_contact_meta(args_dict_site, caplog):
    contact_dict = {}
    collector = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    collector._fill_contact_meta(contact_dict)
    with caplog.at_level(logging.WARNING):
        collector._fill_contact_meta(contact_dict)
    assert "No user name provided, take user info from system level." not in caplog.text
    assert contact_dict["name"] == getpass.getuser()


def test_fill_contact_meta_from_args():
    collector = metadata_collector.MetadataCollector.__new__(metadata_collector.MetadataCollector)
    collector._logger = logger
    collector.args_dict = {
        "user_name": "Jane Doe",
        "user_email": "jane.doe@example.org",
        "user_orcid": "0000-0000-0000-0000",
        "user_organization": "Example Lab",
    }
    contact_dict = {}
    collector._fill_contact_meta(contact_dict)
    assert contact_dict == {
        "name": "Jane Doe",
        "email": "jane.doe@example.org",
        "orcid": "0000-0000-0000-0000",
        "organization": "Example Lab",
    }


def test_get_site(args_dict_site, tmp_test_directory):
    _collector_1 = metadata_collector.MetadataCollector(
        args_dict=args_dict_site,
    )
    assert _collector_1.get_site() == "South"
    assert _collector_1.get_site(from_input_meta=True) is None

    input_metadata = copy.deepcopy(
        metadata_collector.MetadataCollector(
            args_dict=args_dict_site, clean_meta=False
        ).top_level_meta
    )
    input_metadata["ctao"]["instrument"]["site"] = "North"
    input_metadata["ctao"]["instrument"].pop("ID", None)
    input_metadata["ctao"]["instrument"]["id"] = "MSTS-07"
    metadata_file = Path(tmp_test_directory) / "north_metadata.json"
    metadata_file.write_text(json.dumps(input_metadata), encoding="utf-8")
    _collector_2 = metadata_collector.MetadataCollector(
        args_dict=args_dict_site, metadata_file_name=metadata_file
    )
    assert _collector_2.get_site(from_input_meta=True) == "North"
    assert _collector_2.get_site(from_input_meta=False) == "South"  # from args_dict


def test_read_input_metadata_from_file(
    args_dict_site, tmp_test_directory, simple_test_file, mocker
):
    metadata_1 = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    metadata_1.args_dict["input_meta"] = None

    assert metadata_1._read_input_metadata_from_file() is None

    metadata_1.args_dict["input_meta"] = "./file_does_not_exist.yml"
    with pytest.raises(
        FileNotFoundError, match=re.escape("No files found: ['./file_does_not_exist.yml']")
    ):
        metadata_1._read_input_metadata_from_file()

    metadata_1.args_dict["input_meta"] = None
    local_metadata_file = Path(tmp_test_directory) / "input_metadata.json"
    source_metadata = metadata_collector.MetadataCollector(
        args_dict=args_dict_site, clean_meta=False
    ).top_level_meta
    source_metadata["ctao"]["instrument"].pop("ID", None)
    source_metadata["ctao"]["instrument"]["id"] = "MSTS-07"
    local_metadata_file.write_text(json.dumps(source_metadata), encoding="utf-8")
    metadata_1.args_dict["input_meta"] = local_metadata_file
    assert len(metadata_1._read_input_metadata_from_file()) > 0

    test_dict = {
        "metadata": {"ctao": {"product": {"data": {"model": {"url": "from_input_meta"}}}}},
        "METADATA": {"ctao": {"product": {"data": {"model": {"url": "from_input_meta"}}}}},
    }
    with open(tmp_test_directory / "test_read_input_metadata_file.json", "w") as f:
        json.dump(test_dict, f)
    metadata_1.args_dict["input_meta"] = tmp_test_directory / "test_read_input_metadata_file.json"
    with pytest.raises(ValueError, match=r"^More than one metadata entry found in"):
        metadata_1._read_input_metadata_from_file()

    table = Table(
        {"value": [1]},
        meta={"CTAO": source_metadata["ctao"]},
    )
    local_ecsv_file = Path(tmp_test_directory) / "input_metadata.ecsv"
    table.write(local_ecsv_file, format="ascii.ecsv", overwrite=True)
    metadata_1.args_dict["input_meta"] = local_ecsv_file
    validate_schema = mocker.patch.object(metadata_collector.schema, "validate_dict_using_schema")
    assert len(metadata_1._read_input_metadata_from_file()) > 0
    mocker.stop(validate_schema)

    metadata_1.args_dict["input_meta"] = "tests/resources/file_not_there.ecsv"
    with pytest.raises(FileNotFoundError, match=r"^No files found:"):
        metadata_1._read_input_metadata_from_file()

    simtel_file = Path(tmp_test_directory) / "gamma.simtel.zst"
    simtel_file.write_bytes(b"")
    mocker.patch.object(
        simtel_metadata_reader,
        "read_sim_telarray_metadata",
        return_value=(
            {
                "site_config_name": "South",
                "array_config_name": "CTAO-South-Alpha",
                "simtools_simtel_tag": "v2026-01-01",
                "simtools_model_production_version": "6.0.2",
            },
            {
                1: {"optics_config_variant": "MSTS-01"},
            },
        ),
    )
    validate_simtel_metadata = mocker.patch.object(
        simtel_metadata_reader.sim_telarray_metadata,
        "validate_metadata_values",
    )
    metadata_1.args_dict["input_meta"] = simtel_file
    simtel_metadata = metadata_1._read_input_metadata_from_file()[0]
    assert validate_simtel_metadata.call_args_list == [
        mocker.call(
            {
                "site_config_name": "South",
                "array_config_name": "CTAO-South-Alpha",
                "simtools_simtel_tag": "v2026-01-01",
                "simtools_model_production_version": "6.0.2",
            }
        ),
        mocker.call({"optics_config_variant": "MSTS-01"}),
    ]
    assert simtel_metadata["ctao"]["product"]["filename"] == str(simtel_file)
    assert simtel_metadata["ctao"]["product"]["format"] == "simtel"
    assert simtel_metadata["ctao"]["instrument"]["site"] == "South"
    assert simtel_metadata["ctao"]["instrument"]["id"] == "CTAO-South-Alpha"
    assert simtel_metadata["ctao"]["product"]["data"]["model"]["version"] is None
    assert (
        '"simtools_model_production_version": "6.0.2"'
        in simtel_metadata["ctao"]["context"]["notes"][0]["text"]
    )
    assert simtel_metadata["ctao"]["context"]["associated_elements"][0]["id"] == "MSTS-01"

    corsika_file = Path(tmp_test_directory) / "gamma.corsika.zst"
    corsika_file.write_bytes(b"")
    mocker.patch.object(
        event_metadata_reader,
        "get_corsika_run_and_event_headers",
        return_value=(
            np.array((42, 7.8010), dtype=[("run_number", "i4"), ("version", "f4")]),
            np.array((1, 14), dtype=[("event_number", "i4"), ("particle_id", "i4")]),
        ),
    )
    metadata_1.args_dict["input_meta"] = corsika_file
    corsika_metadata = metadata_1._read_input_metadata_from_file()[0]
    assert corsika_metadata["ctao"]["product"]["filename"] == str(corsika_file)
    assert corsika_metadata["ctao"]["product"]["format"] == "corsika"
    assert corsika_metadata["ctao"]["activity"]["software"] == {
        "name": "corsika",
        "version": "7.8010",
    }
    assert '"run_number": 42' in corsika_metadata["ctao"]["context"]["notes"][0]["text"]

    metadata_1.args_dict["input_meta"] = simple_test_file
    with pytest.raises(ValueError, match=r"^Unknown metadata file format:"):
        metadata_1._read_input_metadata_from_file()


def test_read_input_metadata_from_ecsv(args_dict_site, caplog):
    metadata_1 = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(FileNotFoundError):
            metadata_1._read_input_metadata_from_ecsv("file_not_there.ecsv")
    assert "Failed reading metadata for" in caplog.text


def test_read_input_metadata_from_ecsv_without_metadata_block(args_dict_site, tmp_test_directory):
    ecsv_file = Path(tmp_test_directory) / "no_block.ecsv"
    Table({"value": [1]}, meta={"site": "North"}).write(ecsv_file, format="ascii.ecsv")

    with pytest.raises(KeyError, match="No ctao metadata block"):
        metadata_collector.MetadataCollector(
            args_dict=args_dict_site
        )._read_input_metadata_from_ecsv(ecsv_file)


@pytest.mark.parametrize("suffix", [".yml", ".ecsv"])
def test_read_input_metadata_from_legacy_cta_product(args_dict_site, tmp_test_directory, suffix):
    """Products written with metaschema 2.1.0 use the cta key and are read as ctao."""
    legacy = metadata_collector.MetadataCollector(args_dict=args_dict_site).get_top_level_metadata()
    block = legacy.pop("ctao")
    block["reference"]["version"] = "2.1.0"
    block["instrument"]["id"] = "MSTS-07"
    input_file = Path(tmp_test_directory) / f"legacy_input{suffix}"
    if suffix == ".yml":
        ascii_handler.write_data_to_file({"cta": block}, input_file)
    else:
        Table({"value": [1]}, meta={"cta": block}).write(input_file, format="ascii.ecsv")

    collector = metadata_collector.MetadataCollector(
        args_dict={**args_dict_site, "input_meta": input_file}
    )

    assert set(collector.input_metadata[0]) == {"ctao"}
    assert collector.input_metadata[0]["ctao"]["reference"]["version"] == "2.1.0"
    assert collector.get_data_model_schema_file_name() == block["product"]["data"]["model"].get(
        "url"
    )
    associated = collector.top_level_meta["ctao"]["context"]["associated_data"]
    assert associated[0]["id"] == block["product"]["id"]


_UPPERCASE_CTA_BLOCK = {
    "ACTIVITY": {
        "END": None,
        "ID": None,
        "NAME": "telescope_positions",
        "START": None,
        "TYPE": None,
    },
    "CONTACT": {
        "EMAIL": "a@email.org",
        "NAME": "CTAO Project Scientist",
        "ORGANIZATION": "CTAO North",
    },
    "INSTRUMENT": {"CLASS": None, "ID": None, "SITE": "North", "TYPE": None},
    "PROCESS": {"ID": None, "TYPE": None},
    "PRODUCT": {
        "CREATION_TIME": "2022-05-30T12:00:00+00:00",
        "DATA": {
            "ASSOCIATION": "Subarray",
            "CATEGORY": "CAL",
            "LEVEL": "R1",
            "MODEL": {
                "NAME": "telescope.position",
                "URL": (
                    "https://raw.githubusercontent.com/gammasim/simtools/main/"
                    "src/simtools/schemas/model_parameters/telescope/position.schema.yml"
                ),
                "VERSION": "0.1.0",
            },
            "TYPE": "Service",
        },
        "DESCRIPTION": "Telescope positions for the CTAO Northern site (UTM).",
        "FILENAME": "telescope_positions-North-utm.ecsv",
        "FORMAT": "ascii.ecsv",
        "ID": None,
        "VALID": {"START": "2022-05-30T12:00:00+00:00"},
    },
    "REFERENCE": {"VERSION": "1.0.0"},
}


@pytest.mark.parametrize("suffix", [".yml", ".ecsv"])
def test_read_input_metadata_from_uppercase_cta_product(args_dict_site, tmp_test_directory, suffix):
    """Products written with metaschema 1.0.0 use an uppercase CTA block and are read as ctao."""
    input_file = Path(tmp_test_directory) / f"uppercase_input{suffix}"
    metadata = {"CTA": copy.deepcopy(_UPPERCASE_CTA_BLOCK)}
    if suffix == ".yml":
        ascii_handler.write_data_to_file(metadata, input_file)
    else:
        Table({"value": [1]}, meta=metadata).write(input_file, format="ascii.ecsv")

    collector = metadata_collector.MetadataCollector(
        args_dict={**args_dict_site, "input_meta": input_file}
    )

    assert set(collector.input_metadata[0]) == {"ctao"}
    assert collector.input_metadata[0]["ctao"]["reference"]["version"] == "1.0.0"
    assert (
        collector.get_data_model_schema_file_name()
        == (collector.input_metadata[0]["ctao"]["product"]["data"]["model"]["url"])
    )


def test_merge_config_dicts(args_dict_site):
    d_low_priority = {
        "reference": {"version": "1.0.0"},
        "activity": {"name": "SetParameterFromExternal", "description": "Set data columns"},
        "datamodel": "model-A",
        "product": None,
    }

    d_high_priority = {
        "reference": {"version": "0.2.0"},
        "activity": {"name": None},
        "product": {"directory": "./"},
        "datamodel": "model-B",
    }
    d_high_priority_2 = copy.deepcopy(d_high_priority)
    # this should do only some thing with d_high_priority!
    _metadata = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    _metadata._merge_config_dicts(d_high_priority, d_low_priority, add_new_fields=True)

    d_merged = {
        "reference": {"version": "0.2.0"},
        "activity": {"name": "SetParameterFromExternal", "description": "Set data columns"},
        "product": {"directory": "./"},
        "datamodel": "model-B",
    }
    assert d_merged == d_high_priority

    d_merged_no_adding = {
        "reference": {"version": "0.2.0"},
        "activity": {"name": "SetParameterFromExternal"},
        "product": {"directory": "./"},
        "datamodel": "model-B",
    }
    _metadata._merge_config_dicts(d_high_priority_2, d_low_priority, add_new_fields=False)

    assert d_merged_no_adding == d_high_priority_2

    d_high_priority = None
    with pytest.raises(TypeError, match="Error merging dictionaries"):
        _metadata._merge_config_dicts(d_high_priority, d_low_priority, add_new_fields=None)


def test_fill_activity_meta(args_dict_site):
    file_writer_1 = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    file_writer_1._fill_activity_meta(file_writer_1.top_level_meta["ctao"]["activity"])

    # this is set by args_dict_site in conf.py  (although this is a unit test)
    assert file_writer_1.top_level_meta["ctao"]["activity"]["name"] == "integration_test"


def get_generic_input_meta():
    return {
        "contact": "my_name",
        "instrument": "my_instrument",
        "product": {
            "description": "my_product",
            "create_time": "2050-01-01",
        },
        "process": "process_description",
        "context": {
            "associated_elements": [
                {"site": "South", "class": "MST", "type": "FlashCam", "subtype": "D", "id:": None},
                {"site": "North", "class": "MST", "type": "NectarCam", "subtype": "7", "id:": None},
            ],
        },
    }


def get_example_input_schema_single_parameter():
    return {
        "version": "1.0.0",
        "name": "ref_lat",
        "description": "Latitude of site centre.",
        "short_description": "Latitude of site centre.",
        "data": [{"type": "double", "units": "deg", "allowed_range": {"min": -90.0, "max": 90.0}}],
    }


def test_fill_context_meta_associated_data_from_args(args_dict_site):
    collector = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    collector.input_metadata = None

    # associated_data present in args_dict: entries appended
    entry = {
        "id": "C25EE35E-8F9B-42C4-BFE4-96D9E1DB8256",
        "description": "CTAO subarray identifiers",
    }
    collector.args_dict = dict(args_dict_site)
    collector.args_dict["associated_data"] = [entry]
    context_dict = {"associated_data": []}
    collector._fill_context_meta(context_dict)
    assert context_dict["associated_data"] == [entry]

    # associated_data absent in args_dict: list stays empty
    collector.args_dict = dict(args_dict_site)
    context_dict = {"associated_data": []}
    collector._fill_context_meta(context_dict)
    assert context_dict["associated_data"] == []

    # associated_data key absent in context_dict: no error raised
    collector.args_dict["associated_data"] = [entry]
    context_dict = {}
    collector._fill_context_meta(context_dict)
    assert "associated_data" not in context_dict


def test_fill_context_meta_notes_from_value_table_without_meta(args_dict_site, tmp_test_directory):
    table_file = tmp_test_directory / "test_input.ecsv"
    table = Table({"x": [1.0, 2.0]})
    table.write(table_file, format="ascii.ecsv")

    collector = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    collector.input_metadata = None
    collector.args_dict = dict(args_dict_site)
    collector.args_dict["value"] = str(table_file)

    context_dict = {"notes": []}
    collector._fill_context_meta(context_dict)
    assert context_dict["notes"] == []


def test_fill_context_meta_notes_from_value_table_with_data_path(
    args_dict_site, tmp_test_directory
):
    table_file = tmp_test_directory / "test_input.ecsv"
    table = Table({"x": [1.0, 2.0]})
    table.meta["context_from_sim_telarray"] = "simtel context"
    table.write(table_file, format="ascii.ecsv")

    collector = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    collector.input_metadata = None
    collector.args_dict = dict(args_dict_site)
    collector.args_dict["value"] = "test_input.ecsv"
    collector.args_dict["data_path"] = str(tmp_test_directory)

    context_dict = {"notes": []}
    collector._fill_context_meta(context_dict)

    assert len(context_dict["notes"]) == 1
    assert context_dict["notes"][0]["title"] == "context_from_sim_telarray"
    assert context_dict["notes"][0]["text"] == "simtel context"


def test_write_metadata_to_yml(args_dict_site, tmp_test_directory, caplog):
    collector = metadata_collector.MetadataCollector(args_dict=args_dict_site)

    with pytest.raises(TypeError, match="No output file for metadata defined"):
        collector.write(yml_file=None)

    with caplog.at_level(logging.INFO):
        yml_file = collector.write(yml_file=tmp_test_directory.join("test_file.yml"))
    assert "Writing metadata to" in caplog.text
    assert Path(yml_file).exists()

    yml_file = collector.write(
        yml_file=tmp_test_directory.join("test_file.yml"), add_activity_name=True
    )
    assert Path(yml_file).exists()
    assert yml_file.name == "test_file.integration_test.meta.yml"

    with pytest.raises(FileNotFoundError, match=r"^Error writing metadata"):
        collector.write(yml_file="./this_directory_is_not_there/test_file.yml")


def test_get_data_model_schema_file_name():
    # from args_dict / command line
    args_dict = {"no_schema": "schema_file.yml"}
    _collector = metadata_collector.MetadataCollector(args_dict)
    schema_file = _collector.get_data_model_schema_file_name()
    assert schema_file is None

    args_dict = {"schema_file": str(METADATA_JSON_SCHEMA)}
    _collector = metadata_collector.MetadataCollector(args_dict, clean_meta=False)
    schema_file = _collector.get_data_model_schema_file_name()
    assert schema_file == args_dict["schema_file"]

    # from metadata
    _collector.top_level_meta["ctao"]["product"]["data"]["model"]["url"] = str(
        SCHEMA_PATH / "top_level_meta.schema.yml"
    )
    schema_file = _collector.get_data_model_schema_file_name()
    # test that priority is given to args_dict (if not none)
    assert schema_file == args_dict["schema_file"]
    _collector.args_dict["schema_file"] = None
    schema_file = _collector.get_data_model_schema_file_name()
    assert schema_file == str(SCHEMA_PATH / "top_level_meta.schema.yml")

    _collector.top_level_meta["ctao"]["product"]["data"]["model"].pop("url")
    schema_file = _collector.get_data_model_schema_file_name()
    assert schema_file is None

    # from data model_name
    _collector.model_parameter_name = "physics.first_interaction_height"
    schema_file = _collector.get_data_model_schema_file_name()
    assert Path(schema_file) == model_schema.get_descriptor_file(_collector.model_parameter_name)

    # from input metadata
    _collector.input_metadata = [
        {"ctao": {"product": {"data": {"model": {"url": "from_input_meta"}}}}}
    ]
    _collector.model_parameter_name = None
    schema_file = _collector.get_data_model_schema_file_name()
    assert schema_file == "from_input_meta"


def test_get_top_level_metadata(args_dict_site, mocker):
    mocker.patch(
        "simtools.data_model.metadata_collector.gen.now_date_time_in_isoformat",
        side_effect=[
            "2020-01-01T00:00:00+00:00",
            "2020-01-01T00:00:00+00:00",
            "2020-01-01T00:00:00+00:00",
            "2099-01-01T00:00:00+00:00",
        ],
    )
    collector = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    assert (
        collector.top_level_meta["ctao"]["activity"]["end"]
        == collector.top_level_meta["ctao"]["activity"]["start"]
    )

    # no update when activity cannot be found in the metadata
    collector.observatory = "not_cta"
    top_level_meta = collector.get_top_level_metadata()
    assert top_level_meta["ctao"]["activity"]["end"] == top_level_meta["ctao"]["activity"]["start"]

    collector.observatory = "ctao"  # back to default
    top_level_meta = collector.get_top_level_metadata()
    assert top_level_meta["ctao"]["activity"]["end"] > top_level_meta["ctao"]["activity"]["start"]


def test_read_input_metadata_from_yml_or_json_no_file():
    collector = metadata_collector.MetadataCollector(args_dict={})
    with pytest.raises(FileNotFoundError, match=r"Failed reading metadata from missing_file\.yml"):
        collector._read_input_metadata_from_yml_or_json("missing_file.yml")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            {"site": "South", "telescope": "MSTS-07"},
            {"site": "South", "class": "telescope", "type": "MSTS", "id": "MSTS-07"},
        ),
        (
            {"site": "North", "instrument": "ILLN-01"},
            {"site": "North", "class": "calibration_device", "type": "ILLN", "id": "ILLN-01"},
        ),
        (
            {"instrument": "OBS-North"},
            {"site": "North", "class": "site", "type": "North", "id": "OBS-North"},
        ),
        (
            {"site": "South", "instrument": "CTAO-South-Alpha"},
            {"site": "South", "class": "array", "id": "CTAO-South-Alpha"},
        ),
        ({"site": "North"}, {"site": "North", "class": "site", "type": "North", "id": "OBS-North"}),
        ({"instrument": "Dummy-Telescope"}, {"class": "array", "id": "Dummy-Telescope"}),
        (
            {"instrument": "configuration_corsika"},
            {"class": "array", "id": "configuration_corsika"},
        ),
    ],
)
def test_fill_instrument_meta(args, expected):
    collector = metadata_collector.MetadataCollector(args_dict={"label": "test", **args})
    instrument = collector.top_level_meta["ctao"]["instrument"]
    assert {key: value for key, value in instrument.items() if value is not None} == expected
    assert instrument.keys() == {"class", "id", "site", "type"}


def test_fill_instrument_meta_multiple_sites_without_instrument():
    with pytest.raises(ValueError, match="Multiple sites"):
        metadata_collector.MetadataCollector(
            args_dict={"label": "test", "site": ["North", "South"]}
        )
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "site": ["North", "South"], "instrument": "FlashCam"}
    )
    assert collector.top_level_meta["ctao"]["instrument"]["site"] == ["North", "South"]


def test_fill_product_meta_without_data_model_has_no_placeholders():
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "output_file": None}
    )
    product = collector.top_level_meta["ctao"]["product"]
    assert "filename" not in product
    assert product["format"] is None
    assert product["data"]["model"] == {"name": None, "version": None}
    assert product["data"]["level"] is None
    assert "type" not in product["data"]
    assert "undefined_model_name" not in str(collector.top_level_meta)
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "output_file": "/abs/output/table.ecsv"}
    )
    product = collector.top_level_meta["ctao"]["product"]
    assert (product["filename"], product["format"]) == ("table.ecsv", "ecsv")


def test_fill_product_meta_from_model_parameter_schema():
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "output_file": "location-1.0.0.json"},
        model_parameter_name="array.location",
    )
    product = collector.get_top_level_metadata()["ctao"]["product"]
    assert product["data"]["division"] == "Service"
    assert product["data"]["model"]["name"] == "array.location"
    assert (
        product["data"]["model"]["version"]
        == model_schema.get_descriptor("array.location")["schema_version"]
    )
    assert product["data"]["model"]["url"].startswith("https://")
    assert product["data"]["model"]["url"].endswith("/model_parameters/array/location.schema.yml")
    assert product["filename"] == "location-1.0.0.json"
    assert product["format"] == "json"


@pytest.mark.parametrize(
    ("parameter", "association"),
    [
        ("telescope.optics.primary.type", "Telescope"),
        ("telescope.camera.trigger.analog_sum.threshold", "Telescope"),
        ("array.location", "Site"),
        ("conditions.geomagnetic_field", "Site"),
        ("physics.first_interaction_height", None),
        ("software.sim_telarray.minimum_photons", None),
    ],
)
def test_model_parameter_product_association(parameter, association):
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test"}, model_parameter_name=parameter, clean_meta=False
    )
    metadata = collector.get_top_level_metadata()
    assert metadata["ctao"]["product"]["data"]["association"] == association
    schema.validate_dict_using_schema(metadata, schema_file=METADATA_JSON_SCHEMA, offline=True)


def test_output_metadata_has_no_local_schema_path(tmp_test_directory):
    local_schema = tmp_test_directory / "local.schema.yml"
    local_schema.write_text("name: local\nschema_version: 1.0.0\n", encoding="utf-8")
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "schema_file": str(local_schema)}
    )
    assert collector.get_top_level_metadata()["ctao"]["product"]["data"]["model"]["name"] == "local"
    assert "url" not in collector.get_top_level_metadata()["ctao"]["product"]["data"]["model"]
    assert collector.get_data_model_schema_file_name() == str(local_schema)


def test_fill_activity_meta_defaults_to_context_activity_id(args_dict_site):
    args = {key: value for key, value in args_dict_site.items() if key != "activity_id"}
    collector = metadata_collector.MetadataCollector(args_dict=args)
    activity = collector.top_level_meta["ctao"]["activity"]
    assert activity["id"] == collector.context.activity.activity_id
    assert activity["id"] != "UNDEFINED_ACTIVITY_ID"


def test_application_configuration_omits_local_paths(args_dict_site):
    args = {
        **args_dict_site,
        "simulation_models_path": "../simulation-models",
        "user_name": "Jane Doe",
    }
    collector = metadata_collector.MetadataCollector(args_dict=args)
    arguments = collector.top_level_meta["ctao"]["context"]["application_configuration"][
        "arguments"
    ]
    assert "output_path" not in arguments
    assert "simulation_models_path" not in arguments
    assert arguments["user_name"] == "Jane Doe"
    assert arguments["site"] == "South"


def test_get_data_model_schema_file_name_unknown_model_parameter():
    collector = metadata_collector.MetadataCollector(args_dict={"label": "test"})
    collector.model_parameter_name = "parameter_without_schema_file"
    assert collector.get_data_model_schema_file_name() is None


def test_data_model_url_for_remote_and_packaged_schema():
    assert metadata_collector._data_model_url("http://example.org/a.schema.yml") is None
    assert metadata_collector._data_model_url("https://example.org/a.schema.yml") == (
        "https://example.org/a.schema.yml"
    )
    assert metadata_collector._data_model_url(None) is None
    assert metadata_collector._data_model_url(
        metadata_collector.SCHEMA_PATH / "job_grid_density.schema.yml"
    ).endswith("/job_grid_density.schema.yml")


def test_written_metadata_without_site_is_valid_input(tmp_test_directory):
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "output_file": "table.ecsv"}
    )
    metadata_file = collector.write(tmp_test_directory / "table.yml")
    reread = metadata_collector.MetadataCollector(
        args_dict={"label": "test"}, metadata_file_name=metadata_file
    )
    assert reread.input_metadata[0]["ctao"]["instrument"]["site"] is None


@pytest.mark.parametrize(
    ("args", "parameter", "expected"),
    [
        (
            {"_application_description": "Submit a model parameter."},
            "array.location",
            "Submit a model",
        ),
        ({}, "array.location", "Array location: coordinate system"),
        ({}, None, None),
    ],
)
def test_fill_product_meta_description(args, parameter, expected):
    """The application description is preferred over the schema description."""
    collector = metadata_collector.MetadataCollector(
        args_dict={"label": "test", "output_file": "altitude-1.0.0.json", **args},
        model_parameter_name=parameter,
    )
    description = collector.top_level_meta["ctao"]["product"].get("description")
    assert description.startswith(expected) if expected else description is None


def test_write_sidecar_metadata_writes_checksum_and_cta_block(tmp_test_directory):
    data_file = Path(tmp_test_directory) / "summary.yml"
    data_file.write_text("value: 1\n", encoding="utf-8")
    args = {"label": "test", "_application_description": "Summarize a test."}

    sidecar = metadata_collector.write_sidecar_metadata(data_file, args_dict=args)

    assert Path(sidecar).name == "summary.meta.yml"

    metadata = yaml.safe_load(Path(sidecar).read_text(encoding="utf-8"))["ctao"]
    assert metadata["product"]["filename"] == "summary.yml"
    assert metadata["product"]["format"] == "yml"
    assert metadata["product"]["description"] == "Summarize a test."
    assert metadata["product"]["sha256"] == product_checksum.sha256_of_file(data_file)
    assert product_checksum.verify_sha256(data_file, expected=metadata["product"]["sha256"])


@pytest.mark.parametrize(
    ("site", "expected"),
    [(["North", "South"], ["North", "South"]), (["North"], "North")],
)
def test_instrument_site_list_in_metadata(args_dict_site, site, expected):
    args = {**args_dict_site, "site": site, "instrument": "MSTx-FlashCam"}
    collector = metadata_collector.MetadataCollector(args_dict=args)
    assert collector.get_site() == expected
    instrument = collector.get_top_level_metadata()["ctao"]["instrument"]
    assert instrument["site"] == expected
    assert instrument["id"] == "MSTx-FlashCam"
