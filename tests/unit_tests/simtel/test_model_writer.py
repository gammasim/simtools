"""Unit tests of model_writer (sim_telarray model configuration writer)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.simtel import model_writer


def test_get_model_writer_returns_sim_telarray_writer():
    model = SimpleNamespace(name="LSTN-01", configuration_writers={})
    context = SimpleNamespace(name="context")

    writer = model_writer.get_model_writer(model, context=context)

    assert isinstance(writer, model_writer.SimtelModelWriter)
    assert writer.model is model
    assert writer.context is context
    assert writer.single_mirror_list_file_paths == {}
    assert model_writer.get_model_writer(model) is writer


def test_get_model_writer_rejects_unknown_software():
    with pytest.raises(ValueError, match="Unknown model configuration writer 'unknown'"):
        model_writer.get_model_writer(
            SimpleNamespace(name="LSTN-01", configuration_writers={}), "unknown"
        )


def test_write_table_files_creates_destination_and_writes_texts(tmp_test_directory):
    destination = tmp_test_directory / "nested" / "config"

    model_writer.write_table_files({"camera.ecsv": "a b\n1 2\n"}, destination)

    assert (destination / "camera.ecsv").read_text(encoding="utf-8") == "a b\n1 2\n"


def test_write_table_files_without_tables_writes_nothing(tmp_test_directory):
    destination = Path(tmp_test_directory) / "no_tables"

    model_writer.write_table_files({}, destination)

    assert list(destination.iterdir()) == []
