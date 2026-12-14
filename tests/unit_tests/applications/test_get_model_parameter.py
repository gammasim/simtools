import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import simtools.applications.get_model_parameter as application
from simtools.data_model import product_checksum
from simtools.io.output_paths import OutputPaths
from simtools.runtime.context import RunContext

_POSITION = "telescope.position"


@pytest.fixture
def position_reader(mocker):
    """Model reader returning a minimal inline bundle with one position record."""
    bundle = SimpleNamespace(
        parameters={
            _POSITION: {
                "parameter_version": "1.0.0",
                "schema_version": "1.0.0",
                "value": {"authoritative": "utm", "easting": 1.0, "northing": 2.0},
            }
        }
    )
    reader = mocker.MagicMock()
    reader.bundle.return_value = bundle
    return reader


def _args(**overrides):
    args = {
        "parameter": _POSITION,
        "site": "North",
        "telescope": "LSTN-01",
        "model_version": "8.0.0",
        "parameter_version": None,
        "output_file": None,
    }
    args.update(overrides)
    return args


def test_parser_accepts_parameter_path_and_repository_source():
    args = application.APPLICATION.build_parser().parse_args(
        [
            "--parameter",
            _POSITION,
            "--model_version",
            "8.0.0",
            "--simulation_models_path",
            "models",
        ]
    )

    assert args.parameter == _POSITION
    assert args.simulation_models_path.name == "models"
    assert args.output_file is None


def test_production_table_name_prefers_telescope_then_site():
    assert application._production_table_name(_args()) == "LSTN-01"
    assert application._production_table_name(_args(telescope=None)) == "OBS-North"


def test_record_returns_path_record_of_telescope(position_reader):
    context = SimpleNamespace(args=_args(), model_reader=position_reader)

    record = application._record(context)

    assert record["parameter"] == _POSITION
    assert record["instrument"] == "LSTN-01"
    assert record["parameter_version"] == "1.0.0"
    assert record["schema_version"] == "1.0.0"
    assert record["value"]["authoritative"] == "utm"


def test_record_rejects_undefined_path(position_reader):
    context = SimpleNamespace(
        args=_args(parameter="telescope.optics.unknown"), model_reader=position_reader
    )

    with pytest.raises(ValueError, match=r"is not defined for LSTN-01"):
        application._record(context)


def test_record_rejects_other_parameter_version(position_reader):
    context = SimpleNamespace(args=_args(parameter_version="9.9.9"), model_reader=position_reader)

    with pytest.raises(ValueError, match=r"has version 1.0.0, not 9.9.9"):
        application._record(context)


def test_run_prints_record_without_output_file(position_reader, capsys):
    context = RunContext.from_arguments(_args(), model_reader=position_reader)

    application.run(context)

    assert _POSITION in capsys.readouterr().out


def test_run_writes_record_file_with_sidecar_metadata(tmp_test_directory, position_reader):
    output_path = Path(tmp_test_directory)
    context = RunContext.from_arguments(
        _args(output_file="position-1.0.0.json"),
        model_reader=position_reader,
        paths=OutputPaths(output_path=output_path),
    )

    application.run(context)

    record_file = output_path / "position-1.0.0.json"
    written = json.loads(record_file.read_text(encoding="utf-8"))
    assert written["parameter"] == _POSITION
    assert written["parameter_version"] == "1.0.0"
    sidecar = yaml.safe_load((output_path / "position-1.0.0.meta.yml").read_text(encoding="utf-8"))
    assert product_checksum.verify_sha256(
        record_file, expected=sidecar["ctao"]["product"]["sha256"]
    )


def test_run_exports_referenced_table(tmp_test_directory, position_reader):
    output_path = Path(tmp_test_directory)
    ecsv = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: a, datatype: float64}\na\n1.0\n"
    position_reader.bundle.return_value.parameters[_POSITION]["value"] = {"table": "t.ecsv"}
    position_reader.bundle.return_value.table_text = lambda path: ecsv
    context = RunContext.from_arguments(
        _args(output_file="table.ecsv", export_model_file_as_table=True),
        model_reader=position_reader,
        paths=OutputPaths(output_path=output_path),
    )

    application.run(context)

    assert (output_path / "table.ecsv").read_text(encoding="utf-8") == ecsv


def test_export_table_requires_output_file(position_reader):
    context = SimpleNamespace(
        args=_args(export_model_file_as_table=True), model_reader=position_reader
    )

    with pytest.raises(ValueError, match="requires --output_file"):
        application._export_table(context)
