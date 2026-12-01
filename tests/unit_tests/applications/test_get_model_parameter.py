import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from astropy.table import Table

import simtools.applications.get_model_parameter as application
from simtools.data_model import product_checksum
from simtools.io.output_paths import OutputPaths
from simtools.runtime.context import RunContext


def _export_context(output_path, telescope, output_file):
    """Build an application context for a file export test."""
    return SimpleNamespace(
        args={
            "parameter": "file_parameter",
            "site": "North",
            "telescope": telescope,
            "model_version": "6.0.2",
            "parameter_version": None,
            "output_file": output_file,
            "export_model_file": True,
            "export_model_file_as_table": False,
        },
        paths=SimpleNamespace(
            get_output_directory=lambda: output_path,
            get_output_file=lambda name: output_path / name,
        ),
    )


def _assert_exported_file(output_path, telescope, output_file, parameters):
    """Export a file parameter and check its content and destination."""
    result = application._export_parameter_file(
        _export_context(output_path, telescope, output_file),
        SimpleNamespace(export_model_file=lambda **kwargs: None),
        parameters,
    )
    expected_file = output_path / output_file
    assert result == [expected_file]
    assert expected_file.read_text(encoding="utf-8") == "data"


def test_parser_accepts_repository_source_and_file_export():
    args = application.APPLICATION.build_parser().parse_args(
        [
            "--parameter",
            "mirror_list",
            "--model_version",
            "6.0.2",
            "--simulation_models_path",
            "models",
            "--export_model_file",
        ]
    )

    assert args.simulation_models_path.name == "models"
    assert args.export_model_file is True
    assert args.output_file is None


def test_export_file_backed_parameter_uses_reader_and_override(tmp_test_directory):
    output_path = Path(str(tmp_test_directory)) / "output"
    source_path = output_path / "source.dat"
    source_path.parent.mkdir(exist_ok=True)
    source_path.write_text("data", encoding="utf-8")
    _assert_exported_file(
        output_path,
        "LSTN-01",
        "renamed.dat",
        {"file_parameter": {"file": True, "value": "source.dat"}},
    )


@pytest.mark.parametrize(
    ("source_filename", "instrument", "telescope", "output_file"),
    [
        (
            "source-LSTN-design.ecsv",
            "LSTN-design",
            "LSTN-design",
            "file_parameter/file_parameter-1.0.0.ecsv",
        ),
        ("source-LSTN-design.ecsv", None, "LSTN-design", "renamed.ecsv"),
        ("source-global.ecsv", None, "LSTN-01", "renamed.ecsv"),
    ],
    ids=["instrument", "telescope-fallback", "global"],
)
def test_export_ecsv_parameter_uses_exported_source_name(
    tmp_test_directory, source_filename, instrument, telescope, output_file
):
    output_path = Path(str(tmp_test_directory)) / "output"
    source_path = output_path / source_filename
    source_path.parent.mkdir(exist_ok=True)
    source_path.write_text("data", encoding="utf-8")
    parameter = {"file": True, "value": "source.ecsv"}
    if instrument is not None:
        parameter["instrument"] = instrument
    _assert_exported_file(output_path, telescope, output_file, {"file_parameter": parameter})


def test_export_non_file_parameter_is_rejected(tmp_test_directory):
    context = SimpleNamespace(
        args={
            "parameter": "scalar_parameter",
            "site": "North",
            "telescope": "LSTN-01",
            "model_version": "6.0.2",
            "parameter_version": None,
            "output_file": None,
            "export_model_file": True,
            "export_model_file_as_table": False,
        },
        paths=SimpleNamespace(get_output_directory=lambda: tmp_test_directory),
    )

    with pytest.raises(ValueError, match="does not reference a model file"):
        application._export_parameter_file(
            context,
            SimpleNamespace(),
            {"scalar_parameter": {"file": False, "value": 42}},
        )


def test_run_reads_parameter_from_configured_model_reader(capsys):
    context = SimpleNamespace(
        args={
            "parameter": "scalar_parameter",
            "site": "North",
            "telescope": "LSTN-01",
            "model_version": "6.0.2",
            "parameter_version": None,
            "output_file": None,
            "export_model_file": False,
            "export_model_file_as_table": False,
        },
        model_reader=SimpleNamespace(
            get_model_parameter=lambda **kwargs: {
                "scalar_parameter": {"parameter": "scalar_parameter", "value": 42}
            }
        ),
        logger=SimpleNamespace(info=lambda *args: None),
    )

    application.run(context)

    assert "scalar_parameter" in capsys.readouterr().out


def test_run_writes_parameter_file_with_sidecar_metadata(tmp_test_directory):
    output_path = Path(tmp_test_directory)
    args = {
        "parameter": "scalar_parameter",
        "site": "North",
        "telescope": "LSTN-01",
        "model_version": "6.0.2",
        "parameter_version": None,
        "output_file": "scalar_parameter-1.0.0.json",
        "export_model_file": False,
        "export_model_file_as_table": False,
    }
    context = RunContext.from_arguments(
        args,
        model_reader=SimpleNamespace(
            get_model_parameter=lambda **kwargs: {
                "scalar_parameter": {"parameter": "scalar_parameter", "value": 42}
            }
        ),
        paths=OutputPaths(output_path=output_path),
    )

    application.run(context)

    parameter_file = output_path / "scalar_parameter-1.0.0.json"
    assert json.loads(parameter_file.read_text(encoding="utf-8"))["value"] == 42
    sidecar = yaml.safe_load(
        (output_path / "scalar_parameter-1.0.0.meta.yml").read_text(encoding="utf-8")
    )
    assert product_checksum.verify_sha256(
        parameter_file, expected=sidecar["ctao"]["product"]["sha256"]
    )


@pytest.mark.parametrize(
    ("export_file", "export_table"), [(True, False), (False, True), (True, True)]
)
def test_run_writes_sidecars_for_exports(tmp_test_directory, export_file, export_table):
    output_path = Path(tmp_test_directory)
    args = {
        "parameter": "num_gains",
        "site": "North",
        "telescope": "LSTN-01",
        "model_version": "6.0.2",
        "parameter_version": None,
        "output_file": "export.dat",
        "export_model_file": export_file,
        "export_model_file_as_table": export_table,
    }

    def export_model_file(**kwargs):
        (output_path / "source.dat").write_text("data", encoding="utf-8")
        return Table({"value": [1]})

    context = RunContext.from_arguments(
        args,
        model_reader=SimpleNamespace(
            get_model_parameter=lambda **kwargs: {
                "num_gains": {"file": True, "value": "source.dat"}
            },
            export_model_file=export_model_file,
        ),
        paths=OutputPaths(output_path=output_path),
    )
    context = context.replace(logger=logging.getLogger(__name__))
    application.run(context)
    for filename in (["export.dat"] if export_file else []) + (
        ["export.ecsv"] if export_table else []
    ):
        output = output_path / filename
        metadata = yaml.safe_load(
            output.with_name(f"{output.name}.meta.yml").read_text(encoding="utf-8")
        )["ctao"]
        assert product_checksum.verify_sha256(output, expected=metadata["product"]["sha256"])
        assert metadata["product"]["data"]["model"]["name"] == "num_gains"
        assert metadata["product"]["data"]["model"]["version"]
