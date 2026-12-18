#!/usr/bin/python3

import json
import logging
import uuid
from pathlib import Path

import astropy.units as u
import pytest
from astropy.io.registry.base import IORegistryError
from astropy.table import Table

import simtools.data_model.metadata_collector as metadata_collector
import simtools.data_model.model_data_writer as writer
from simtools.constants import SCHEMA_PATH
from simtools.data_model.product_checksum import (
    embedded_sha256,
    sha256_of_file,
    verify_sha256,
)
from simtools.io import ascii_handler
from simtools.io.output_paths import OutputPaths

logger = logging.getLogger()

test_file_2 = "test_file_2.ecsv"
ascii_format = "ascii.ecsv"


def test_write(tmp_test_directory, args_dict_site):
    # both none (no exception expected)
    w_1 = writer.ModelDataWriter(output_path=tmp_test_directory)
    result = w_1.write_data(metadata=None, product_data=None)
    assert result is None

    # metadata not none; no data and metadata file
    _metadata = metadata_collector.MetadataCollector(args_dict=args_dict_site)
    w_1.output_file = tmp_test_directory.join("test_file.ecsv")
    metadata_file = tmp_test_directory.join("test_file.meta.yml")
    w_1.write_data(metadata=_metadata, product_data=None)
    assert not metadata_file.exists()
    assert not Path(w_1.output_file).exists()

    # product_data not none - expect data file to be written; no metadata file
    empty_table = Table()
    w_1.write_data(metadata=None, product_data=empty_table)
    assert Path(w_1.output_file).exists()
    assert not metadata_file.exists()

    # both not none
    data = {"pixel": [25, 30, 28]}
    small_table = Table(data)
    w_1.output_file = tmp_test_directory.join(test_file_2)
    w_1.write_data(metadata=_metadata, product_data=small_table)
    assert Path(w_1.output_file).exists()
    assert (
        (Path(tmp_test_directory) / test_file_2).with_suffix(".integration_test.meta.yml").exists()
    )

    # check that table and metadata is good
    table = Table.read(w_1.output_file, format=ascii_format)
    assert "pixel" in table.colnames
    assert "ctao" in table.meta.keys()

    w_1.output_file_format = "not_an_astropy_format"
    with pytest.raises(IORegistryError):
        w_1.write_data(metadata=None, product_data=empty_table)

    # test json format
    dict_data = {"value": 5.5}
    w_1.output_file = tmp_test_directory.join("test_file.json")
    w_1.write_data(metadata=None, product_data=dict_data)
    assert Path(w_1.output_file).is_file()


def test_dump(args_dict, run_context):
    context = run_context.replace(
        args=args_dict,
        paths=OutputPaths(args_dict["output_path"], args_dict.get("model_path")),
    )
    empty_table = Table()

    output_file = "test_file.ecsv"
    writer.ModelDataWriter().write_product_data(
        output_file=output_file,
        metadata=None,
        product_data=empty_table,
        validate_schema_file=None,
        context=context,
    )

    assert Path(args_dict["output_path"]).joinpath(output_file).exists()

    # Test only that output validation is queried, as the validation itself is
    # tested in test_validate_and_transform (therefore: expect KeyError)
    args_dict["skip_output_validation"] = False
    context = context.replace(args=args_dict)
    with pytest.raises(KeyError):
        writer.ModelDataWriter().write_product_data(
            output_file=output_file,
            metadata=None,
            product_data=empty_table,
            validate_schema_file=SCHEMA_PATH / "input/MST_mirror_2f_measurements.schema.yml",
            context=context,
        )


def test_validate_and_transform():
    w_1 = writer.ModelDataWriter()
    with pytest.raises(TypeError):
        w_1.validate_and_transform(product_data_table=None, validate_schema_file=None)

    _table = Table(
        {
            "mirror_panel_id": ["1"],
            "mirror_curvature_radius": [100.0] * u.cm,
            "psf": [1.0] * u.cm,
            "psf_opt": [0.8] * u.cm,
        }
    )
    return_table = w_1.validate_and_transform(
        product_data_table=_table,
        validate_schema_file=SCHEMA_PATH / "input/MST_mirror_2f_measurements.schema.yml",
    )
    assert len(_table.columns) == len(return_table.columns)


def test_derive_data_format():
    assert writer.ModelDataWriter._derive_data_format("hdf5") == "hdf5"
    assert writer.ModelDataWriter._derive_data_format("ecsv") == ascii_format
    assert writer.ModelDataWriter._derive_data_format(ascii_format) == ascii_format
    assert writer.ModelDataWriter._derive_data_format(None) is None
    assert writer.ModelDataWriter._derive_data_format(None, output_file="file.ecsv") == ascii_format
    assert writer.ModelDataWriter._derive_data_format(None, output_file="file.hdf5") == "hdf5"


def test_write_data_ecsv_without_metadata_embeds_cta_block_and_checksum(tmp_test_directory):
    model_writer = writer.ModelDataWriter(output_path=tmp_test_directory)
    model_writer.output_file = Path(tmp_test_directory) / "table_no_meta.ecsv"
    model_writer.write_data(product_data=Table({"pixel": [25, 30, 28]}))

    table = Table.read(model_writer.output_file, format=ascii_format)
    product = table.meta["ctao"]["product"]
    assert product["format"] == "ecsv"
    assert product["sha256"] == embedded_sha256(model_writer.output_file)
    assert verify_sha256(model_writer.output_file)
    assert not (Path(tmp_test_directory) / "table_no_meta.meta.yml").exists()


def test_write_data_json_without_metadata_writes_sidecar_with_checksum(tmp_test_directory):
    model_writer = writer.ModelDataWriter(output_path=tmp_test_directory)
    model_writer.output_file = Path(tmp_test_directory) / "dict_no_meta.json"
    model_writer.write_data(product_data={"value": 5.5})

    sidecar = next(Path(tmp_test_directory).glob("dict_no_meta*.meta.yml"))
    product = ascii_handler.collect_data_from_file(sidecar)["ctao"]["product"]
    assert product["sha256"] == sha256_of_file(model_writer.output_file)
    assert verify_sha256(model_writer.output_file, expected=product["sha256"])


_POSITION_VALUE = {
    "authoritative": "utm",
    "ground": {
        "frame": "ground",
        "site": "North",
        "x": {"value": 1.0, "unit": "m"},
        "y": {"value": 2.0, "unit": "m"},
        "z": {"value": 3.0, "unit": "m"},
    },
    "utm": {
        "frame": "utm",
        "reference_point": "ground_level",
        "site": "North",
        "x": {"value": 1000.0, "unit": "m"},
        "y": {"value": -400.0, "unit": "m"},
        "z": {"value": 2100.0, "unit": "m"},
    },
}


def test_get_model_record_validates_value_and_sets_schema_version():
    record_writer = writer.ModelDataWriter()

    record = record_writer.get_model_record(
        "telescope.position", _POSITION_VALUE, "LSTN-01", "1.0.0"
    )

    assert record["parameter"] == "telescope.position"
    assert record["instrument"] == "LSTN-01"
    assert record["parameter_version"] == "1.0.0"
    assert record["schema_version"] == "1.0.0"
    assert record["value"] == _POSITION_VALUE
    assert "unique_id" not in record


def test_get_model_record_rejects_value_outside_descriptor():
    record_writer = writer.ModelDataWriter()

    with pytest.raises(ValueError, match=r"telescope\.position: invalid value"):
        record_writer.get_model_record(
            "telescope.position", {"authoritative": "other"}, "LSTN-01", "1.0.0"
        )


def test_get_model_record_rejects_unknown_path():
    with pytest.raises(KeyError, match="Unknown model parameter path"):
        writer.ModelDataWriter().get_model_record("telescope.unknown", 1, "LSTN-01", "1.0.0")


def test_write_model_record_writes_json_with_unique_id(tmp_test_directory, run_context):
    record = writer.ModelDataWriter.write_model_record(
        parameter="telescope.position",
        value=_POSITION_VALUE,
        instrument="LSTN-01",
        parameter_version="1.0.0",
        output_file="position-1.0.0.json",
        output_path=tmp_test_directory,
        context=run_context.replace(args={}),
    )

    written = json.loads((Path(tmp_test_directory) / "position-1.0.0.json").read_text("utf-8"))
    assert written["parameter"] == "telescope.position"
    assert written["schema_version"] == "1.0.0"
    assert written["value"] == _POSITION_VALUE
    assert uuid.UUID(record["unique_id"]).version == 7
    assert written["unique_id"] == record["unique_id"]


def test_get_model_record_adds_provenance_when_given():
    record = writer.ModelDataWriter().get_model_record(
        "telescope.position",
        _POSITION_VALUE,
        "LSTN-01",
        "1.0.0",
        provenance={"activity_id": "01a1d4ab-310b-770d-9c6c-63a507e80182"},
    )

    assert record["provenance"] == {"activity_id": "01a1d4ab-310b-770d-9c6c-63a507e80182"}
    assert "provenance" not in writer.ModelDataWriter().get_model_record(
        "telescope.position", _POSITION_VALUE, "LSTN-01", "1.0.0"
    )


def test_write_model_record_writes_provenance(tmp_test_directory, run_context):
    writer.ModelDataWriter.write_model_record(
        parameter="telescope.position",
        value=_POSITION_VALUE,
        instrument="LSTN-01",
        parameter_version="1.0.0",
        output_file="position-1.0.0.json",
        output_path=tmp_test_directory,
        context=run_context.replace(args={}),
        provenance={"activity_id": "01a1d4ab-310b-770d-9c6c-63a507e80182"},
    )

    written = json.loads((Path(tmp_test_directory) / "position-1.0.0.json").read_text("utf-8"))
    assert written["provenance"] == {"activity_id": "01a1d4ab-310b-770d-9c6c-63a507e80182"}
