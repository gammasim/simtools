#!/usr/bin/python3

import copy
import gzip
import json
import logging
import re
import shutil
import struct
import time
from pathlib import Path
from unittest import mock
from unittest.mock import call

import numpy as np
import pytest
from zstandard import ZstdError

from simtools.chain import simulator as simulator_module
from simtools.chain.chain_spec import parse_chain
from simtools.chain.simulator import Simulator, add_dc_flasher_rate
from simtools.chain.stages import StageInputs
from simtools.corsika.corsika_config import CorsikaConfig
from simtools.io import table_handler
from simtools.model.model_parameter import InvalidModelParameterError
from simtools.sim_events import file_info
from simtools.sim_events.formats.readers import READERS
from simtools.sim_events.simulation_parameters import SimulationParameters
from simtools.sim_events.writer import TableSchemas
from simtools.utils.primary_particle import PrimaryParticle
from simtools.utils.run_seeds import RunSeeds, derive_seed
from tests.unit_tests.builders.obdeect_camera import (
    camera_parameters,
    camera_tables,
    read_table_stub,
    with_units,
)

logger = logging.getLogger()

INITIALIZE_RUN_LIST_ERROR_MSG = (
    "Error in initializing run list "
    "(missing 'run_number', 'run_number_offset' or 'number_of_runs')."
)


STDERR_DIAGNOSTIC = "stderr diagnostic"

TEXT_ENCODING = "utf-8"
STDOUT_LOG_SUFFIX = ".log.gz"


@pytest.fixture
def simulations_args_dict(corsika_config_data, model_version):
    """Return a dictionary with the simulation command line arguments."""
    args_dict = copy.deepcopy(corsika_config_data)
    args_dict["simulation_software"] = ["sim_telarray"]
    args_dict["model_version"] = model_version
    args_dict["label"] = "test-array-simulator"
    args_dict["array_layout_name"] = "test_layout"
    args_dict["site"] = "North"
    args_dict["keep_seeds"] = False
    args_dict["run_number"] = 1
    args_dict["run_number_offset"] = 0
    args_dict["showers_per_run"] = 10
    args_dict["extra_commands"] = None
    return args_dict


@pytest.fixture
def mock_array_model(model_version):
    """Create a mock ArrayModel for testing without model repository access."""
    array_model = mock.MagicMock()
    array_model.layout_name = "test_layout"
    array_model.site = "North"
    array_model.model_version = model_version
    array_model.site_model = mock.MagicMock()
    array_model.site_model._parameters = {"geomag_rotation": -4.533}

    def mock_get_parameter_value(par_name):
        return array_model.site_model._parameters.get(par_name)

    array_model.site_model.get_parameter_value.side_effect = mock_get_parameter_value
    array_model.pack_model_files.return_value = []

    return array_model


@pytest.fixture
def make_simulator(io_handler, run_context, simulations_args_dict, mock_array_model, mocker):
    """Return a factory creating a Simulator with the model repository and runner stubbed."""

    def _make(simulation_software, label, add_resources=False, **extra_args):
        args_dict = copy.deepcopy(simulations_args_dict)
        args_dict.update(label=label, **extra_args)
        if simulation_software is None:
            args_dict.pop("simulation_software", None)
        else:
            args_dict["simulation_software"] = simulation_software

        mocker.patch("simtools.chain.simulator.ArrayModel", return_value=mock_array_model)
        mocker.patch("simtools.corsika.corsika_config.CorsikaConfig")
        runner_service = mocker.patch("simtools.chain.simulator.runner_services.RunnerServices")
        runner_service.return_value.load_files.return_value = {}
        runner_service.return_value.get_file_name.side_effect = (
            lambda file_type, run_number=1, **kwargs: f"{file_type}_{run_number}.txt"
        )

        runner = mocker.patch("simtools.chain.simulator.ChainRunner")
        runner.return_value.prepare_run.return_value = str(
            io_handler.get_output_directory() / "test_run_script.sh"
        )
        runner.return_value.get_file_name.side_effect = lambda file_type, **kwargs: str(
            io_handler.get_output_directory() / f"{file_type}_{kwargs.get('run_number', 1)}.txt"
        )
        if add_resources:
            runner.return_value.get_resources.side_effect = lambda run_number: _resources_for_run(
                io_handler.get_output_directory() / f"sub_log_{run_number}.txt"
            )

        return Simulator(
            label=args_dict["label"],
            context=run_context.replace(args=args_dict, paths=io_handler),
        )

    return _make


def _resources_for_run(file_path):
    """Return the runtime resources of a run whose log file must exist."""
    if not file_path.exists():
        raise FileNotFoundError(f"Log file not found: {file_path}")
    return {"runtime": 6, "n_events": 100}


@pytest.fixture
def array_simulator(make_simulator):
    return make_simulator(["sim_telarray"], "test-array-simulator")


@pytest.fixture
def shower_simulator(make_simulator):
    return make_simulator(["corsika"], "test-shower-simulator", add_resources=True)


@pytest.fixture
def shower_array_simulator(make_simulator):
    return make_simulator(
        ["corsika", "sim_telarray"], "test-shower-array-simulator", sequential=True
    )


@pytest.fixture
def calibration_simulator(make_simulator):
    return make_simulator(
        ["corsika", "sim_telarray"],
        "test-calibration-shower-array-simulator",
        sequential=True,
        run_mode="pedestals_nsb_only",
    )


@pytest.mark.parametrize(
    ("software", "label"),
    [
        (["corsika"], "corsika"),
        (["sim_telarray"], "simtel"),
        (["corsika", "sim_telarray"], "combined"),
    ],
)
def test_init_simulator(make_simulator, software, label):
    simulator = make_simulator(software, f"test-{label}")
    runner_factory = simulator_module.ChainRunner
    chain, inputs = runner_factory.call_args.args

    assert chain is simulator.chain
    assert inputs.array_models == tuple(simulator.array_models)
    assert inputs.simulation_parameters == tuple(simulator.simulation_parameters)
    assert inputs.args["simulation_software"] == software
    assert inputs.context is simulator.context
    assert runner_factory.call_args.kwargs["label"] == f"test-{label}"
    assert simulator._simulation_runner is runner_factory.return_value


def test_simulation_software_of_fixtures(array_simulator, shower_simulator, shower_array_simulator):
    assert array_simulator.chain == parse_chain(["sim_telarray"])
    assert shower_simulator.chain == parse_chain(["corsika"])
    assert shower_array_simulator.chain == parse_chain(["corsika", "sim_telarray"])
    assert shower_array_simulator.chain.software == frozenset({"corsika", "sim_telarray"})


def test_simulation_software_default(make_simulator):
    """Without 'simulation_software' the chain is corsika followed by sim_telarray."""
    simulator = make_simulator(None, "test-default-chain")
    assert simulator.chain.stages == ("corsika", "sim_telarray")
    assert simulator.chain.stage_options("sim_telarray") == {"bypass_optics": "none"}


@pytest.mark.parametrize("single_stage", ["corsika", "sim_telarray"])
def test_simulation_software_single_stage(make_simulator, single_stage):
    simulator = make_simulator([single_stage], f"test-{single_stage}-chain")
    assert simulator.chain.stages == (single_stage,)
    assert simulator.chain.software == frozenset({single_stage})


def test_simulation_software_options_reach_stage_inputs(make_simulator, mocker):
    stage_inputs = mocker.patch("simtools.chain.simulator.StageInputs", wraps=StageInputs)

    simulator = make_simulator(["corsika", "sim_telarray:bypass_optics=none"], "test-chain-options")

    assert simulator.chain.stage_options("sim_telarray") == {"bypass_optics": "none"}
    assert stage_inputs.call_args.kwargs["chain"] is simulator.chain


def test_simulation_software_with_explicit_converters(make_simulator):
    items = [
        "corsika",
        "corsika_to_stream",
        "obdeect_atmosphere",
        "obdeect_optics",
        "stream_to_simtel",
        "sim_telarray:bypass_optics=camera_only",
    ]
    simulator = make_simulator(items, "explicit-converters")
    assert simulator.chain.stages == tuple(item.split(":")[0] for item in items)
    assert simulator.chain.stage_options("sim_telarray") == {"bypass_optics": "camera_only"}


def test_simulation_software_unknown_stage(make_simulator):
    with pytest.raises(ValueError, match="Unknown simulation stage 'no_such_stage'"):
        make_simulator(["corsika", "no_such_stage"], "test-unknown-stage")


def test_simulation_software_duplicate_stage(make_simulator):
    with pytest.raises(ValueError, match="Stage 'corsika' is listed twice"):
        make_simulator(["corsika", "corsika"], "test-duplicate-stage")


def test_get_files_returns_empty_list_for_unknown_type(array_simulator):
    assert array_simulator.get_files("unknown_file_type") == []


@pytest.mark.parametrize("write_hdata", [False, True])
def test_pack_for_register(
    array_simulator, mocker, model_version, caplog, tmp_test_directory, request, write_hdata
):
    array_simulator.context = array_simulator.context.replace(
        args={**array_simulator.context.args, "write_hdata": write_hdata}
    )
    source_dir = Path(str(tmp_test_directory)) / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    output_file = source_dir / f"output_file_{model_version}_simtel.zst"
    output_file.write_text("output", encoding=TEXT_ENCODING)
    log_file = source_dir / f"log_file_{model_version}_simtel.log.gz"
    with gzip.open(log_file, "wt", encoding=TEXT_ENCODING) as handle:
        handle.write("log")
    histogram_file = source_dir / f"hist_file_{model_version}_hist_log.zst"
    histogram_file.write_text("hist", encoding=TEXT_ENCODING)
    corsika_log_file = source_dir / f"corsika_{model_version}{STDOUT_LOG_SUFFIX}"
    with gzip.open(corsika_log_file, "wt", encoding=TEXT_ENCODING) as handle:
        handle.write("corsika")
    resource_file = source_dir / f"corsika_{model_version}.resources.json"
    resource_file.write_text("{}", encoding=TEXT_ENCODING)
    model_archive = source_dir / f"model_files_{model_version}.tar.gz"
    model_archive.write_text("model", encoding=TEXT_ENCODING)
    simtools_log_file = source_dir / "simtools.log"
    simtools_log_file.write_text("simtools", encoding=TEXT_ENCODING)

    stderr_files = []
    for stdout_file in (log_file, corsika_log_file):
        stderr_file = stdout_file.with_name(
            stdout_file.name.removesuffix(STDOUT_LOG_SUFFIX) + ".err.gz"
        )
        with gzip.open(stderr_file, "wt", encoding=TEXT_ENCODING) as handle:
            handle.write(STDERR_DIAGNOSTIC)
        stderr_files.append(stderr_file)

    files_by_type = {
        "sim_telarray_err": [str(stderr_files[0])],
        "corsika_err": [str(stderr_files[1])],
        "sim_telarray_output": [str(output_file)],
        "sim_telarray_log": [str(log_file)],
        "sim_telarray_histogram": [str(histogram_file)],
        "corsika_log": [str(corsika_log_file)],
        "corsika_resources": [str(resource_file)],
        "sim_telarray_event_data": [],
    }
    mocker.patch.object(
        array_simulator,
        "get_files",
        side_effect=lambda file_type: files_by_type.get(file_type, []),
    )
    array_simulator.array_models = [mocker.Mock(model_version=model_version)]
    array_simulator.array_models[0].pack_model_files.return_value = str(model_archive)
    simtools_logger = logging.getLogger("simtools")
    file_handler = logging.FileHandler(simtools_log_file)
    file_handler.setLevel(logging.CRITICAL)
    mocker.patch.object(simtools_logger, "handlers", [file_handler])
    request.addfinalizer(file_handler.close)

    directory_for_grid_upload = tmp_test_directory / "directory_for_grid_upload"
    with caplog.at_level(logging.INFO):
        array_simulator.pack_for_register(str(directory_for_grid_upload))

    assert "Packing output files for registering on the grid" in caplog.text
    assert "Grid output files grid placed in" in caplog.text
    for stderr_file in stderr_files:
        with gzip.open(
            directory_for_grid_upload / stderr_file.name, "rt", encoding=TEXT_ENCODING
        ) as handle:
            assert handle.read() == STDERR_DIAGNOSTIC
    with gzip.open(
        directory_for_grid_upload / log_file.name, "rt", encoding=TEXT_ENCODING
    ) as handle:
        assert handle.read() == "log"
    assert (directory_for_grid_upload / histogram_file.name).exists() is write_hdata
    with gzip.open(
        directory_for_grid_upload / corsika_log_file.name, "rt", encoding=TEXT_ENCODING
    ) as handle:
        assert handle.read() == "corsika"
    assert (directory_for_grid_upload / resource_file.name).read_text(
        encoding=TEXT_ENCODING
    ) == "{}"
    assert (directory_for_grid_upload / model_archive.name).read_text(
        encoding=TEXT_ENCODING
    ) == "model"
    assert not output_file.exists()
    assert (directory_for_grid_upload / output_file.name).read_text(
        encoding=TEXT_ENCODING
    ) == "output"
    with gzip.open(
        directory_for_grid_upload / "simtools.log.gz", "rt", encoding=TEXT_ENCODING
    ) as handle:
        assert handle.read() == "simtools"


def test_pack_for_register_copies_obdeect_logs_and_resources(
    array_simulator, mocker, tmp_test_directory
):
    source_dir = Path(str(tmp_test_directory)) / "obdeect_source"
    source_dir.mkdir(parents=True, exist_ok=True)
    stage_files = {
        "obdeect_optics_log": source_dir / "run000001.obdeect_optics.log",
        "obdeect_optics_resources": source_dir / "run000001.obdeect_optics.resources.json",
        "obdeect_camera_log": source_dir / "run000001.obdeect_camera.log",
        "obdeect_camera_resources": source_dir / "run000001.obdeect_camera.resources.json",
    }
    for path in stage_files.values():
        path.write_text("diagnostic", encoding=TEXT_ENCODING)
    mocker.patch.object(
        array_simulator,
        "get_files",
        side_effect=lambda file_type: [stage_files[file_type]] if file_type in stage_files else [],
    )
    array_simulator.array_models = [mocker.Mock(model_version="7.0.0")]
    array_simulator.array_models[0].pack_model_files.return_value = []
    directory_for_grid_upload = Path(str(tmp_test_directory)) / "upload"

    array_simulator.pack_for_register(str(directory_for_grid_upload))

    for path in stage_files.values():
        uploaded = directory_for_grid_upload / path.name
        assert uploaded.read_text(encoding=TEXT_ENCODING) == "diagnostic"


def test_initialize_from_tool_configuration_with_corsika_file(shower_simulator, mocker):
    corsika_file = "test_corsika.corsika.gz"
    shower_simulator.context = shower_simulator.context.replace(args={"corsika_file": corsika_file})

    mocker.patch("simtools.sim_events.file_info.get_corsika_run_number", return_value=42)

    shower_simulator.run_number = shower_simulator._initialize_from_tool_configuration()
    assert shower_simulator.run_number == 42
    file_info.get_corsika_run_number.assert_called_once_with(corsika_file, file_format="eventio")


def test_pack_for_register_with_multiple_versions(
    io_handler,
    simulations_args_dict,
    mocker,
    caplog,
    tmp_test_directory,
    model_version,
    run_context,
):
    args_dict = copy.deepcopy(simulations_args_dict)
    args_dict["simulation_software"] = ["corsika", "sim_telarray"]
    args_dict["label"] = "local-test-shower-array-simulator"
    args_dict["save_corsika_output"] = True
    model_versions = ["5.0.0", "6.0.1"]
    args_dict["model_version"] = model_versions

    mock_array_models = []
    for version in model_versions:
        mock_model = mocker.MagicMock()
        mock_model.model_version = version
        mock_model.pack_model_files.return_value = []
        mock_array_models.append(mock_model)

    mocker.patch("simtools.chain.simulator.ArrayModel", side_effect=mock_array_models)

    mock_corsika_config = mocker.MagicMock(CorsikaConfig, instance=True)
    mock_corsika_config.array_model = mocker.MagicMock()
    mock_corsika_config.get_config_parameter.side_effect = lambda param: {
        "VIEWCONE": [0, 10],
        "THETAP": [20, 20],
    }.get(param, [0, 0])
    mock_corsika_config.azimuth_angle = 0  # from args
    mock_corsika_config.zenith_angle = 20  # from args
    mock_corsika_config.array_model.site = "North"  # from args
    mock_corsika_config.array_model.layout_name = "test_layout"  # from args
    mock_corsika_config.array_model.model_version = model_versions[0]
    mock_corsika_config.run_mode = None
    mock_corsika_config.simulation_parameters = SimulationParameters(
        1, PrimaryParticle("common_name", "proton"), 20, 0, 10, 100, viewcone_max=10, zenith_min=20
    )
    mock_corsika_config.primary_particle.name = "proton"  # from args

    mocker.patch("simtools.corsika.corsika_config.CorsikaConfig", return_value=mock_corsika_config)
    mocker.patch("simtools.chain.simulator.ChainRunner")

    local_shower_array_simulator = Simulator(
        label=args_dict["label"], context=run_context.replace(args=args_dict, paths=io_handler)
    )

    file_patterns = {
        "output": "output_file_{}_simtel.zst",
        "log": "log_file_{}_simtel.log.gz",
        "corsika_log": "log_file_corsika_{}.log.gz",
        "corsika_output": "output_file_corsika_{}.corsika.zst",
        "histogram": "hist_file_{}_hist_log.zst",
    }

    def mock_get_files(file_type):
        if file_type == "sim_telarray_output":
            return [file_patterns["output"].format(v) for v in model_versions]
        if file_type == "sim_telarray_log":
            return [file_patterns["log"].format(v) for v in model_versions]
        if file_type == "corsika_log":
            return [file_patterns["corsika_log"].format(model_versions[0])]
        if file_type == "corsika_output":
            return [file_patterns["corsika_output"].format(model_versions[0])]
        if file_type == "sim_telarray_histogram":
            return [file_patterns["histogram"].format(v) for v in model_versions]
        if file_type == "sim_telarray_event_data":
            return []  # Empty since reduced_event_lists is not set
        return []

    mocker.patch.object(local_shower_array_simulator, "get_files", side_effect=mock_get_files)
    mocker.patch("shutil.move")
    mocker.patch("shutil.copy2")
    mocker.patch("pathlib.Path.is_file", return_value=True)
    mocker.patch("pathlib.Path.exists", return_value=True)
    mocker.patch.object(logging.getLogger("simtools"), "handlers", [])

    directory_for_grid_upload = tmp_test_directory / "directory_for_grid_upload"
    with caplog.at_level(logging.INFO):
        local_shower_array_simulator.pack_for_register(str(directory_for_grid_upload))

    assert "Packing output files for registering on the grid" in caplog.text
    assert "Grid output files grid placed in" in caplog.text

    for version in model_versions:
        output_file = file_patterns["output"].format(version)
        shutil.move.assert_any_call(
            output_file,
            directory_for_grid_upload / Path(output_file),
        )
        shutil.copy2.assert_any_call(
            file_patterns["log"].format(version),
            directory_for_grid_upload / Path(file_patterns["log"].format(version)),
        )

    corsika_output = file_patterns["corsika_output"].format(model_versions[0])
    shutil.move.assert_any_call(
        corsika_output,
        directory_for_grid_upload / Path(corsika_output),
    )


def test_single_stage_chain_passes_every_model_version(array_simulator, mocker):
    """A single-stage chain (sim_telarray from a CORSIKA file) runs one stage per model version."""
    models = [mocker.Mock(), mocker.Mock()]
    array_simulator.array_models = models
    array_simulator.simulation_parameters = [mocker.Mock(), mocker.Mock()]
    array_simulator.corsika_configurations = [None, None]
    chain_runner = mocker.patch("simtools.chain.simulator.ChainRunner")

    array_simulator._initialize_simulation_runner()

    inputs = chain_runner.call_args.args[1]
    assert inputs.array_models == tuple(models)
    assert len(inputs.simulation_parameters) == 2


@pytest.mark.parametrize(
    ("fixture_name", "expected_stages"),
    [
        ("shower_simulator", ("corsika",)),
        ("array_simulator", ("sim_telarray",)),
        ("shower_array_simulator", ("corsika", "sim_telarray")),
        ("calibration_simulator", ("corsika", "sim_telarray")),
    ],
)
def test_initialize_simulation_runner(fixture_name, expected_stages, request):
    """Test simulation runner initialization for different simulation chains."""
    simulator = request.getfixturevalue(fixture_name)
    simulation_runner = simulator._initialize_simulation_runner()
    assert simulation_runner is not None
    assert simulator.chain.stages == expected_stages


def test_reduced_event_lists_not_sim_telarray(shower_simulator, caplog):
    with caplog.at_level(logging.WARNING):
        shower_simulator.save_reduced_event_lists()
    assert (
        "Reduced event lists can only be saved for sim_telarray or obdeect camera simulations."
        in caplog.text
    )


def test_reduced_event_lists_obdeect_camera(array_simulator, mocker, tmp_test_directory):
    """Without sim_telarray, the reduced event data is read from the obdeect camera output and
    written next to it, registered in the file list."""
    camera_files = [
        Path(tmp_test_directory) / "gamma_run000001.camera.simtel.zst",
        Path(tmp_test_directory) / "gamma_run000002.camera.simtel.zst",
    ]
    array_simulator.file_list = {"obdeect_camera_output": camera_files}
    array_simulator.chain = parse_chain(
        ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
    )
    mock_write = mocker.patch.object(Simulator, "write_reduced_event_lists")

    array_simulator.save_reduced_event_lists()

    kwargs = mock_write.call_args.kwargs
    assert kwargs["input_files"] == camera_files
    assert len(kwargs["output_files"]) == 2
    assert all(str(f).endswith(".reduced_event_data.fits.zst") for f in kwargs["output_files"])
    assert all(f.parent == tmp_test_directory for f in kwargs["output_files"])
    assert array_simulator.file_list["sim_telarray_event_data"] == kwargs["output_files"]


def test_reduced_event_lists_obdeect_camera_file_info_from_corsika(array_simulator, mocker):
    """The obdeect run header lacks the simulated ranges: they come from the CORSIKA cards."""
    parameters = {
        "ESLOPE": -2.0,
        "ERANGE": [100.0, 3000.0],
        "VIEWCONE": [0.0, 10.0],
        "CSCAT": [5, 80000.0, 0.0],
    }
    corsika_config = mocker.Mock()
    corsika_config.get_config_parameter.side_effect = parameters.__getitem__
    array_simulator.corsika_configurations = [corsika_config]
    array_simulator.file_list = {"obdeect_camera_output": [Path("run1.camera.simtel.zst")]}
    array_simulator.chain = parse_chain(
        ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
    )
    mock_write = mocker.patch.object(Simulator, "write_reduced_event_lists")

    array_simulator.save_reduced_event_lists()

    assert mock_write.call_args.kwargs["context"].args["file_info_overrides"] == {
        "spectral_index": -2.0,
        "energy_min": 0.1,
        "energy_max": 3.0,
        "viewcone_min": 0.0,
        "viewcone_max": 10.0,
        "core_scatter_min": 0.0,
        "core_scatter_max": 800.0,
    }


@pytest.mark.parametrize("corsika_configurations", [None, [None], []])
def test_reduced_event_lists_obdeect_camera_without_corsika(
    array_simulator, mocker, corsika_configurations
):
    """Chains without CORSIKA configuration (e.g. telescope-only runs) keep the file values."""
    array_simulator.corsika_configurations = corsika_configurations
    array_simulator.file_list = {"obdeect_camera_output": [Path("run1.camera.simtel.zst")]}
    array_simulator.chain = parse_chain(
        ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
    )
    mock_write = mocker.patch.object(Simulator, "write_reduced_event_lists")

    array_simulator.save_reduced_event_lists()

    assert "file_info_overrides" not in mock_write.call_args.kwargs["context"].args


def _mock_reduced_event_table_writer(mocker):
    """Mock table writing while preserving the output-file contract."""
    fits_stream_writer = mocker.patch("simtools.chain.simulator.fits_stream_writer")

    def _touch_output(*_args, **kwargs):
        output_file = Path(kwargs["output_file"])
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.touch()

    fits_stream_writer.write_table_chunks.side_effect = _touch_output
    return fits_stream_writer


def test_reduced_event_lists_sim_telarray(array_simulator, mocker, tmp_test_directory):
    mock_output_files = ["output_file1.simtel.zst", "output_file2.simtel.zst"]
    mock_event_data_files = [
        tmp_test_directory / "output_file1.reduced_event_data.fits.zst",
        tmp_test_directory / "output_file2.reduced_event_data.fits.zst",
    ]
    mocker.patch.object(
        array_simulator,
        "get_files",
        side_effect=lambda file_type: (
            mock_output_files if file_type == "sim_telarray_output" else mock_event_data_files
        ),
    )

    mock_generator = mocker.MagicMock()
    mock_simtel_io_writer = mocker.patch(
        "simtools.sim_events.writer.EventDataWriter", return_value=mock_generator
    )
    mock_stream_writer = _mock_reduced_event_table_writer(mocker)

    array_simulator.save_reduced_event_lists()

    assert mock_simtel_io_writer.call_count == 2
    mock_simtel_io_writer.assert_any_call(["output_file1.simtel.zst"], file_format="eventio")
    mock_simtel_io_writer.assert_any_call(["output_file2.simtel.zst"], file_format="eventio")

    assert mock_stream_writer.write_table_chunks.call_count == 2
    output_files = {
        call.kwargs["output_file"] for call in mock_stream_writer.write_table_chunks.call_args_list
    }
    assert output_files == {
        Path(tmp_test_directory) / "output_file1.reduced_event_data.fits.zst",
        Path(tmp_test_directory) / "output_file2.reduced_event_data.fits.zst",
    }
    assert all(
        "metadata_documents" in call.kwargs
        for call in mock_stream_writer.write_table_chunks.call_args_list
    )


def test_write_reduced_event_lists_derives_output_files(mocker, tmp_test_directory):
    tmp_base = Path(str(tmp_test_directory))
    data_dir = tmp_base / "data"
    output_dir = tmp_base / "reduced"
    input_files = [
        str(data_dir / "output_file1.simtel.zst"),
        str(data_dir / "output_file2.simtel.gz"),
    ]
    output_path = str(output_dir)

    mock_generator = mocker.MagicMock()
    mock_simtel_io_writer = mocker.patch(
        "simtools.sim_events.writer.EventDataWriter", return_value=mock_generator
    )
    mock_stream_writer = _mock_reduced_event_table_writer(mocker)

    Simulator.write_reduced_event_lists(input_files=input_files, output_path=output_path)

    assert mock_simtel_io_writer.call_count == 2
    mock_simtel_io_writer.assert_any_call(
        [str(data_dir / "output_file1.simtel.zst")], file_format="eventio"
    )
    mock_simtel_io_writer.assert_any_call(
        [str(data_dir / "output_file2.simtel.gz")], file_format="eventio"
    )

    assert mock_stream_writer.write_table_chunks.call_count == 2
    output_files = {
        call.kwargs["output_file"] for call in mock_stream_writer.write_table_chunks.call_args_list
    }
    assert output_files == {
        output_dir / "output_file1.reduced_event_data.fits.zst",
        output_dir / "output_file2.reduced_event_data.fits.zst",
    }


def test_write_reduced_event_lists_passes_activity_id_to_fits_writer(
    mocker, tmp_test_directory, run_context
):
    """Pass the application activity ID to retained incomplete FITS filenames."""
    input_file = Path(tmp_test_directory) / "output_file.simtel.zst"
    activity_id = "019d85b6-1f98-715b-b92b-bfbcd06d7cd8"
    mocker.patch("simtools.sim_events.writer.EventDataWriter", return_value=mocker.MagicMock())
    mock_stream_writer = _mock_reduced_event_table_writer(mocker)

    Simulator.write_reduced_event_lists(
        input_files=[input_file],
        context=run_context.replace(args={"activity_id": activity_id, "tmpdir": "/worker/scratch"}),
    )

    assert mock_stream_writer.write_table_chunks.call_args.kwargs["activity_id"] == activity_id
    assert mock_stream_writer.write_table_chunks.call_args.kwargs["tmpdir"] == "/worker/scratch"


@pytest.mark.parametrize(
    ("metadata_args", "expected_writer_kwargs"),
    [
        (
            {"file_info_overrides": {"spectral_index": -2.0}},
            {"file_info_overrides": {"spectral_index": -2.0}},
        ),
        ({}, {}),
    ],
)
def test_write_reduced_event_list_batch_passes_file_info_overrides(
    mocker, tmp_test_directory, metadata_args, expected_writer_kwargs
):
    """The batch writer forwards FILE_INFO overrides from the job metadata to EventDataWriter."""
    input_files = [str(Path(tmp_test_directory) / "run1.camera.simtel.zst")]
    output_file = str(Path(tmp_test_directory) / "run1.reduced_event_data.fits.zst")
    mock_writer_class = mocker.patch(
        "simtools.sim_events.writer.EventDataWriter", return_value=mocker.MagicMock()
    )
    _mock_reduced_event_table_writer(mocker)

    simulator_module._write_reduced_event_list_batch((input_files, output_file, metadata_args, []))

    mock_writer_class.assert_called_once_with(
        input_files, file_format="eventio", **expected_writer_kwargs
    )


SYNTHETIC_READER_ERRORS = {
    "bad": EOFError("File seems to be truncated"),
    "checksum": ZstdError("zstd decompress error: Restored data doesn't match checksum"),
    "not-eventio": ValueError("File x is not an eventio file"),
    "short-buffer": ValueError("buffer is smaller than requested size"),
    "out-of-bounds": IndexError("Out of bounds on buffer access (axis 0)"),
    "short-struct": struct.error("unpack requires a buffer of 4 bytes"),
    "offline": OSError("read failed"),
    "bug": ValueError("unexpected value"),
    "index-bug": IndexError("list index out of range"),
}


class SyntheticEventReader:
    """Emit complete rows, with an optional failure partway through an input."""

    def __init__(self, file):
        self.file = file

    def iter_records(self, file_id):
        for name, schema in TableSchemas.schemas.items():
            if name == "SHOWERS" and self.file == "no-showers":
                continue
            row = {key: ("T" if dtype is str else 1) for key, (dtype, _) in schema.items()}
            if name == "SHOWERS" and self.file == "no-event":
                row["event_id"] = None
            row["file_id"] = file_id
            if name == "FILE_INFO":
                row["file_name"] = self.file
            yield name, row
        if self.file in SYNTHETIC_READER_ERRORS:
            raise SYNTHETIC_READER_ERRORS[self.file]

    def read_metadata(self):
        return {"file_name": self.file}


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("bad", "EOFError: File seems to be truncated"),
        ("checksum", "ZstdError: zstd decompress error: Restored data doesn't match checksum"),
        ("not-eventio", "ValueError: File x is not an eventio file"),
        ("short-buffer", "ValueError: buffer is smaller than requested size"),
        ("out-of-bounds", "IndexError: Out of bounds on buffer access (axis 0)"),
        ("short-struct", "error: unpack requires a buffer of 4 bytes"),
        ("no-showers", "Incomplete reduced event data: table 'SHOWERS' contains no rows."),
        (
            "no-event",
            (
                "Incomplete reduced event data: 1 'SHOWERS' row(s) without simulated event, "
                "first for shower_id=1."
            ),
        ),
    ],
)
def test_reduced_event_recovery_matches_clean_batch(
    tmp_test_directory, monkeypatch, run_context, bad, reason
):
    monkeypatch.setitem(READERS, "synthetic", SyntheticEventReader)
    output = Path(tmp_test_directory) / "events.fits.zst"
    reference = output.with_name("reference.fits.zst")
    args = {"simulation_file_format": "synthetic"}
    batch = (["first", bad, "last"], output, args)
    write = simulator_module._write_reduced_event_list_batch
    with pytest.raises(EOFError, match=f"{bad}.*{re.escape(reason)}"):
        write(batch, context=run_context)
    assert not output.exists()
    assert not Path(f"{output}.skipped.json").exists()
    write((["first", "last"], reference, args), context=run_context)
    args["skip_corrupt_files"] = True
    write(batch, context=run_context)
    assert not list(output.parent.glob(output.name + ".incomplete-*"))
    assert json.loads(Path(f"{output}.skipped.json").read_text()) == [
        {"file": bad, "reason": reason}
    ]
    tables = table_handler.read_tables(output, TableSchemas.schemas)
    expected = table_handler.read_tables(reference, TableSchemas.schemas)
    for name, table in tables.items():
        np.testing.assert_array_equal(table.as_array(), expected[name].as_array())
        assert list(table["file_id"]) == [0, 1]
    metadata = table_handler.read_metadata_document(output, "SIMULATION_METADATA")
    assert metadata == table_handler.read_metadata_document(reference, "SIMULATION_METADATA")
    assert metadata["statistics"] == {"simulated_events": 2, "triggered_events": 2}


@pytest.mark.parametrize(
    ("bad", "error", "message"),
    [
        ("offline", OSError, "read failed"),
        ("bug", ValueError, "unexpected value"),
        ("index-bug", IndexError, "list index out of range"),
    ],
)
def test_recovery_keeps_other_reader_errors_fatal(
    tmp_test_directory, monkeypatch, bad, error, message
):
    monkeypatch.setitem(READERS, "synthetic", SyntheticEventReader)
    output = Path(tmp_test_directory) / "events.fits.zst"
    args = {"simulation_file_format": "synthetic", "skip_corrupt_files": True}
    with pytest.raises(error, match=message) as raised:
        simulator_module._write_reduced_event_list_batch((["first", bad], output, args))
    assert bad in raised.value.__notes__[0]
    assert not Path(f"{output}.skipped.json").exists()


def test_write_with_recovery_records_multiple_corrupt_inputs(tmp_test_directory):
    inputs = ["bad-1.simtel.zst", "good.simtel.zst", "bad-2.simtel.zst"]
    output = Path(tmp_test_directory) / "events.fits.zst"
    attempts = []

    def write_batch(files):
        attempts.append(list(files))
        for filename in ("bad-1.simtel.zst", "bad-2.simtel.zst"):
            if filename in files:
                raise simulator_module.fits_stream_writer.CorruptInputError(filename, "truncated")

    simulator_module._write_with_recovery(inputs, output, write_batch, skip_corrupt=True)

    assert attempts == [inputs, inputs[1:], ["good.simtel.zst"]]
    assert json.loads(Path(f"{output}.skipped.json").read_text()) == [
        {"file": "bad-1.simtel.zst", "reason": "truncated"},
        {"file": "bad-2.simtel.zst", "reason": "truncated"},
    ]


@pytest.mark.parametrize("error", [OSError("read failed"), RuntimeError("bug")])
def test_write_with_recovery_propagates_unrelated_errors(tmp_test_directory, error):
    output = Path(tmp_test_directory) / "events.fits.zst"

    def write_batch(_files):
        raise error

    with pytest.raises(type(error), match=str(error)):
        simulator_module._write_with_recovery(
            ["input.simtel.zst"], output, write_batch, skip_corrupt=True
        )


def test_write_with_recovery_fails_when_all_inputs_are_corrupt(tmp_test_directory):
    inputs = ["bad-1.simtel.zst", "bad-2.simtel.zst"]
    output = Path(tmp_test_directory) / "events.fits.zst"

    def write_batch(files):
        raise simulator_module.fits_stream_writer.CorruptInputError(files[0], "truncated")

    with pytest.raises(ValueError, match="No readable inputs"):
        simulator_module._write_with_recovery(inputs, output, write_batch, skip_corrupt=True)

    assert json.loads(Path(f"{output}.skipped.json").read_text()) == [
        {"file": "bad-1.simtel.zst", "reason": "truncated"},
        {"file": "bad-2.simtel.zst", "reason": "truncated"},
    ]


def test_failed_retry_preserves_previous_product_and_report(tmp_test_directory, monkeypatch):
    monkeypatch.setitem(READERS, "synthetic", SyntheticEventReader)
    output = Path(tmp_test_directory) / "events.fits.zst"
    report = Path(f"{output}.skipped.json")
    output.write_bytes(b"previous")
    report.write_text("previous report")
    args = {"simulation_file_format": "synthetic", "skip_corrupt_files": True}

    with pytest.raises(ValueError, match="No readable inputs"):
        simulator_module._write_reduced_event_list_batch((["bad"], output, args))

    assert output.read_bytes() == b"previous"
    assert report.read_text() == "previous report"
    (pending,) = output.parent.glob(report.name + ".incomplete-*")
    assert json.loads(pending.read_text())[0]["file"] == "bad"


def test_write_with_recovery_removes_stale_report_when_no_input_is_skipped(tmp_test_directory):
    output = Path(tmp_test_directory) / "events.fits.zst"
    report = Path(f"{output}.skipped.json")
    report.write_text("stale")

    simulator_module._write_with_recovery(
        ["good.simtel.zst"], output, lambda _files: None, skip_corrupt=True
    )

    assert not report.exists()


def test_write_reduced_event_lists_warns_for_long_output_filename(
    mocker, tmp_test_directory, caplog
):
    input_file = Path(tmp_test_directory) / ("x" * 120 + ".simtel.zst")
    mocker.patch("simtools.chain.simulator.execute_jobs")

    with caplog.at_level(logging.WARNING):
        Simulator.write_reduced_event_lists(input_files=[input_file])

    assert "Generated sim_telarray_event_data file name exceeds DIRAC filename limit" in caplog.text


def test_write_reduced_event_lists_raises_for_mismatched_explicit_output_files(mocker):
    input_files = ["output_file1.simtel.zst", "output_file2.simtel.zst"]
    output_files = ["output_file1.reduced_event_data.fits.zst"]

    mock_simtel_io_writer = mocker.patch("simtools.sim_events.writer.EventDataWriter")
    mock_stream_writer = _mock_reduced_event_table_writer(mocker)

    with pytest.raises(ValueError, match="Length mismatch between input_files and output_files"):
        Simulator.write_reduced_event_lists(input_files=input_files, output_files=output_files)

    mock_simtel_io_writer.assert_not_called()
    mock_stream_writer.write_table_chunks.assert_not_called()


def test_write_reduced_event_lists_from_file_list_in_batches(mocker, tmp_test_directory):
    tmp_base = Path(str(tmp_test_directory))
    input_file_list = tmp_base / "simtel_files.txt"
    input_files = [f"input_file{index}.simtel.zst" for index in range(1, 6)]
    input_file_list.write_text("\n".join(input_files) + "\n", encoding=TEXT_ENCODING)
    output_dir = tmp_base / "reduced"

    mock_generator = mocker.MagicMock()
    mock_simtel_io_writer = mocker.patch(
        "simtools.sim_events.writer.EventDataWriter", return_value=mock_generator
    )
    mock_stream_writer = _mock_reduced_event_table_writer(mocker)

    Simulator.write_reduced_event_lists(
        input_file_list=input_file_list,
        files_per_reduced_event_file=2,
        output_path=output_dir,
    )

    assert mock_simtel_io_writer.call_args_list == [
        mocker.call(input_files[0:2], file_format="eventio"),
        mocker.call(input_files[2:4], file_format="eventio"),
        mocker.call(input_files[4:5], file_format="eventio"),
    ]
    assert [
        call.kwargs["output_file"] for call in mock_stream_writer.write_table_chunks.call_args_list
    ] == [
        output_dir / f"simtel_files.part{index:04d}.reduced_event_data.fits.zst"
        for index in range(1, 4)
    ]
    assert all(
        "metadata_documents" in call.kwargs
        for call in mock_stream_writer.write_table_chunks.call_args_list
    )


def test_write_reduced_event_lists_from_file_list_pattern(mocker, tmp_test_directory):
    """Process multiple matching input lists in one execution submission."""
    tmp_base = Path(str(tmp_test_directory))
    first_list = tmp_base / "first.txt"
    second_list = tmp_base / "second.txt"
    first_inputs = ["first_file1.simtel.zst", "first_file2.simtel.zst"]
    second_inputs = ["second_file1.simtel.zst"]
    first_list.write_text("\n".join(first_inputs) + "\n", encoding=TEXT_ENCODING)
    second_list.write_text("\n".join(second_inputs) + "\n", encoding=TEXT_ENCODING)
    output_dir = tmp_base / "reduced"

    mock_generator = mocker.MagicMock()
    mock_simtel_io_writer = mocker.patch(
        "simtools.sim_events.writer.EventDataWriter", return_value=mock_generator
    )
    mock_stream_writer = _mock_reduced_event_table_writer(mocker)

    Simulator.write_reduced_event_lists(
        input_file_list_pattern=str(tmp_base / "*.txt"),
        files_per_reduced_event_file=2,
        output_path=output_dir,
    )

    assert mock_simtel_io_writer.call_args_list == [
        mocker.call(first_inputs, file_format="eventio"),
        mocker.call(second_inputs, file_format="eventio"),
    ]
    assert [
        call.kwargs["output_file"] for call in mock_stream_writer.write_table_chunks.call_args_list
    ] == [
        output_dir / "first.part0001.reduced_event_data.fits.zst",
        output_dir / "second.part0001.reduced_event_data.fits.zst",
    ]


def test_write_reduced_event_lists_rejects_missing_file_list_pattern(tmp_test_directory):
    """Fail clearly when a file-list pattern matches no files."""
    with pytest.raises(FileNotFoundError, match="No files found"):
        Simulator.write_reduced_event_lists(
            input_file_list_pattern=str(Path(tmp_test_directory) / "missing-*.txt")
        )


def test_write_reduced_event_lists_parallelizes_output_batches(mocker):
    """Execute independent output batches through the shared execution facade."""
    mock_execute = mocker.patch("simtools.chain.simulator.execute_jobs")

    Simulator.write_reduced_event_lists(
        input_files=["input1.simtel.zst", "input2.simtel.zst"],
        max_workers=2,
    )

    mock_execute.assert_called_once()
    jobs, options = mock_execute.call_args.args
    assert options.max_workers == 2
    assert len(jobs) == 2
    assert all(job.output_paths for job in jobs)


def test_write_reduced_event_lists_submits_htcondor_without_waiting(
    mocker, tmp_test_directory, run_context
):
    """HTCondor reduced-event batches can be submitted without waiting."""
    mock_submit = mocker.patch("simtools.chain.simulator.submit_jobs")
    output_files = [
        Path(tmp_test_directory) / "part0001.fits.zst",
        Path(tmp_test_directory) / "part0002.fits.zst",
    ]

    Simulator.write_reduced_event_lists(
        input_files=["input1.simtel.zst", "input2.simtel.zst"],
        output_files=output_files,
        backend="htcondor",
        wait_for_completion=False,
        context=run_context.replace(args={"tmpdir": "/worker/scratch"}),
    )

    mock_submit.assert_called_once()
    assert len(mock_submit.call_args.args[0]) == 2
    assert all(job.item[2]["tmpdir"] == "/worker/scratch" for job in mock_submit.call_args.args[0])


@pytest.mark.parametrize("files_per_reduced_event_file", [0, -1])
def test_write_reduced_event_lists_rejects_invalid_batch_size(
    files_per_reduced_event_file,
):
    with pytest.raises(ValueError, match="must be greater than zero"):
        Simulator.write_reduced_event_lists(
            input_files=["input.simtel.zst"],
            files_per_reduced_event_file=files_per_reduced_event_file,
        )


@pytest.mark.parametrize(
    ("run_mode", "expected_devices"),
    [
        ("direct_injection", ["flat_fielding"]),
        ("pedestals_nsb_only", []),
        ("pedestals_flasher_dc", ["flat_fielding_dc"]),
        ("what_ever", []),
        (None, []),
    ],
)
def test_get_calibration_device_types(run_mode, expected_devices):
    assert Simulator._get_calibration_device_types(run_mode) == expected_devices


def _dc_simulator(
    mocker, run_context, run_mode="pedestals_flasher_dc", dc_rate=None, zenith_angle=20.0, **args
):
    simulator = Simulator.__new__(Simulator)
    simulator.context = run_context.replace(args={"flasher_dc_pixel_rate": dc_rate, **args})
    simulator.run_mode = run_mode
    simulator.logger = mocker.Mock()
    simulator.simulation_parameters = [mocker.Mock(zenith_angle=zenith_angle)]
    return simulator


def _set_calibration_values(calibration_model, dc_rate, relative_photons):
    """Return the DC rate and the relative photon map of a calibration model mock."""
    values = {
        "flasher_dc_pixel_rate": dc_rate,
        "flasher_dc_relative_photons_at_pixel": relative_photons,
    }
    calibration_model.get_parameter_value.side_effect = values.__getitem__


def _dc_models(mocker, nsb_rate, dc_rate=0.1, device_name="CAL01", **telescope_parameters):
    """Return (array_model, telescope_model, calibration_model) mocks for one telescope."""
    parameters = {
        "nsb_pixel_rate": nsb_rate,
        "nsb_offaxis": [0.0, 0.0, 0.0, 0.0, 0.0],
        "nsb_autoscale_airmass": None,
        "camera_pixels": 3,
        "mirror_degraded_reflection": 1.0,
        **telescope_parameters,
    }

    def get_parameter_value(name):
        if name not in parameters:
            raise InvalidModelParameterError(f"Parameter {name} not found")
        return parameters[name]

    telescope_model = mocker.Mock()
    telescope_model.get_calibration_device_name.return_value = device_name
    telescope_model.get_parameter_value.side_effect = get_parameter_value

    calibration_model = mocker.Mock()
    _set_calibration_values(calibration_model, dc_rate, [0.5, 1.0, 1.5])

    array_model = mocker.Mock()
    array_model.site_model.parameters = {}
    array_model.site_model.get_simulation_software_parameters.return_value = {}
    array_model.site_model.get_parameter_value.return_value = None
    array_model.telescope_models = {"LSTN-01": telescope_model}
    array_model.calibration_models = {"LSTN-01": {device_name: calibration_model}}
    return array_model, telescope_model, calibration_model


def test_apply_flasher_dc_pixel_rate_uses_model_values(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, calibration_model = _dc_models(mocker, nsb_rate=0.2)
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    calibration_model.get_parameter_value.assert_any_call("flasher_dc_relative_photons_at_pixel")
    telescope_model.overwrite_model_parameter.assert_called_once()
    par_name, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert par_name == "nsb_pixel_rate"
    # Relative map sorted by pixel_id -> [0.5, 1.0, 1.5]; rate 0.1 GHz.
    assert new_rate == pytest.approx([0.25, 0.3, 0.35])


def test_apply_flasher_dc_pixel_rate_cli_override(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context, dc_rate=0.5)
    array_model, telescope_model, calibration_model = _dc_models(mocker, nsb_rate=0.0)
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    assert call("flasher_dc_pixel_rate") not in calibration_model.get_parameter_value.call_args_list
    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.25, 0.5, 0.75])


def test_apply_flasher_dc_pixel_rate_list_nsb(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context, dc_rate=1.0)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=[0.1, 0.2, 0.3])
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.6, 1.2, 1.8])


def test_apply_flasher_dc_pixel_rate_compensates_nsb_scaling(mocker, run_context):
    # zenith 60 deg with autoscale [0.84, 0.29] gives 1.35; mirror degradation 0.8
    simulator = _dc_simulator(mocker, run_context, dc_rate=1.35 * 0.8, zenith_angle=60.0)
    array_model, telescope_model, _ = _dc_models(
        mocker,
        nsb_rate=0.0,
        nsb_autoscale_airmass=[0.84, 0.29],
        mirror_degraded_reflection=0.8,
    )
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.5, 1.0, 1.5], rel=1e-4)


def test_apply_flasher_dc_pixel_rate_compensates_camera_efficiencies(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context, dc_rate=0.2)
    array_model, telescope_model, _ = _dc_models(
        mocker,
        nsb_rate=0.0,
        camera_degraded_efficiency=0.5,
        pm_collection_efficiency=0.5,
    )
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.4, 0.8, 1.2])


@pytest.mark.parametrize("sky_map", [None, "", "none"])
def test_apply_flasher_dc_pixel_rate_accepts_inactive_sky_map(mocker, run_context, sky_map):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.2)
    array_model.site_model.get_parameter_value.return_value = sky_map
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    telescope_model.overwrite_model_parameter.assert_called_once()


def test_apply_flasher_dc_pixel_rate_rejects_active_sky_map(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.0)
    array_model.site_model.get_parameter_value.return_value = "sky-map.ecsv"
    simulator.array_models = [array_model]

    with pytest.raises(ValueError, match="cannot compensate an active 'nsb_sky_map'"):
        simulator._apply_flasher_dc_pixel_rate()
    telescope_model.overwrite_model_parameter.assert_not_called()


def test_apply_flasher_dc_pixel_rate_checks_camera_pixel_count(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.0, camera_pixels=4)
    simulator.array_models = [array_model]

    with pytest.raises(ValueError, match="map has 3 pixels, but the camera has 4"):
        simulator._apply_flasher_dc_pixel_rate()
    telescope_model.overwrite_model_parameter.assert_not_called()


@pytest.mark.parametrize(
    "relative_rate",
    [[1.0, np.nan, 1.0], [1.0, -1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
)
def test_apply_flasher_dc_pixel_rate_rejects_invalid_map_values(mocker, run_context, relative_rate):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, calibration_model = _dc_models(mocker, nsb_rate=0.0)
    _set_calibration_values(calibration_model, 0.1, relative_rate)
    simulator.array_models = [array_model]

    with pytest.raises(ValueError, match="DC relative pixel rates"):
        simulator._apply_flasher_dc_pixel_rate()
    telescope_model.overwrite_model_parameter.assert_not_called()


def test_apply_flasher_dc_pixel_rate_accepts_rounding_in_mean(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, calibration_model = _dc_models(mocker, nsb_rate=0.0)
    _set_calibration_values(calibration_model, 0.1, [0.5, 1.0, 1.500001])
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.05, 0.1, 0.1500001])


def test_apply_flasher_dc_pixel_rate_manual_nsb_scaling(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context, dc_rate=5.0, nsb_scaling_factor=5.0)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.0)
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.5, 1.0, 1.5])


def test_apply_flasher_dc_pixel_rate_respects_disabled_autoscaling(mocker, run_context):
    simulator = _dc_simulator(
        mocker, run_context, dc_rate=0.1, zenith_angle=60.0, disable_nsb_autoscaling=True
    )
    array_model, telescope_model, _ = _dc_models(
        mocker, nsb_rate=0.2, nsb_autoscale_airmass=[0.84, 0.29]
    )
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.25, 0.3, 0.35])


def test_apply_flasher_dc_pixel_rate_uses_site_scaling(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context, dc_rate=0.2)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.1)
    array_model.site_model.parameters = {"nsb_scaling_factor": {"value": 2.0}}
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    _, new_rate = telescope_model.overwrite_model_parameter.call_args.args
    assert new_rate == pytest.approx([0.15, 0.2, 0.25])


def test_apply_flasher_dc_pixel_rate_rejects_offaxis_function(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, _ = _dc_models(
        mocker, nsb_rate=0.2, nsb_offaxis=[1.0, 0.5, 1.0, 2.0, 0.0]
    )
    simulator.array_models = [array_model]

    with pytest.raises(ValueError, match="requires a constant 'nsb_offaxis'"):
        simulator._apply_flasher_dc_pixel_rate()
    telescope_model.overwrite_model_parameter.assert_not_called()


def test_apply_flasher_dc_pixel_rate_length_mismatch(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=[0.1, 0.2])
    simulator.array_models = [array_model]

    with pytest.raises(ValueError, match="NSB pixel rate has 2 entries"):
        simulator._apply_flasher_dc_pixel_rate()
    telescope_model.overwrite_model_parameter.assert_not_called()


def test_apply_flasher_dc_pixel_rate_missing_device(mocker, run_context):
    simulator = _dc_simulator(mocker, run_context)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.2, device_name=None)
    array_model.calibration_models = {"LSTN-01": {}}
    simulator.array_models = [array_model]

    with pytest.raises(ValueError, match="LSTN-01 has no 'flat_fielding_dc' calibration device"):
        simulator._apply_flasher_dc_pixel_rate()
    telescope_model.overwrite_model_parameter.assert_not_called()


@pytest.mark.parametrize("run_mode", ["pedestals", "direct_injection"])
def test_apply_flasher_dc_pixel_rate_noop_for_other_run_modes(mocker, run_context, run_mode):
    simulator = _dc_simulator(mocker, run_context, run_mode=run_mode)
    array_model, telescope_model, _ = _dc_models(mocker, nsb_rate=0.2)
    simulator.array_models = [array_model]

    simulator._apply_flasher_dc_pixel_rate()

    telescope_model.overwrite_model_parameter.assert_not_called()


def test_overwrite_flasher_photons_for_direct_injection(mocker, run_context):
    simulator = Simulator.__new__(Simulator)
    simulator.context = run_context.replace(args={"flasher_photons": 1234567})
    simulator.run_mode = "direct_injection"
    simulator.logger = mocker.Mock()

    calib_1 = mocker.Mock()
    calib_2 = mocker.Mock()
    array_model = mocker.Mock()
    array_model.calibration_models = {
        "TEL01": {"CAL01": calib_1},
        "TEL02": {"CAL02": calib_2},
    }
    simulator.array_models = [array_model]

    for calib in (calib_1, calib_2):
        calib.name = "CAL"
        calib.site = "North"
        calib.parameters = {
            "flasher_photons_at_pixel": {
                "value": 100000,
                "parameter": "flasher_photons_at_pixel",
            },
        }
        calib.get_parameter_value.side_effect = [100000, 1234567]

    simulator._overwrite_flasher_photons_for_direct_injection()

    expected_calls = [call("flasher_photons_at_pixel", 1234567)]
    assert calib_1.overwrite_model_parameter.call_args_list == expected_calls
    assert calib_2.overwrite_model_parameter.call_args_list == expected_calls


def test_overwrite_flasher_photons_for_direct_injection_noop_without_value(mocker, run_context):
    simulator = Simulator.__new__(Simulator)
    simulator.context = run_context.replace(args={"flasher_photons": None})
    simulator.run_mode = "direct_injection"
    simulator.logger = mocker.Mock()

    calib = mocker.Mock()
    array_model = mocker.Mock()
    array_model.calibration_models = {"TEL01": {"CAL01": calib}}
    simulator.array_models = [array_model]

    simulator._overwrite_flasher_photons_for_direct_injection()

    calib.overwrite_model_parameter.assert_not_called()


@pytest.fixture
def mock_direct_injection_init(mocker):
    def initialize(simulator, label=None, context=None):
        simulator.context = context
        simulator.run_number = context.args["run_number"]
        simulator.logger = logging.getLogger(__name__)

    return mocker.patch.object(Simulator, "__init__", autospec=True, side_effect=initialize)


def test_simulate_direct_injection_sequence_reloads_config_per_run(
    mocker, run_context, mock_direct_injection_init
):
    base_args = {
        "run_mode": "direct_injection",
        "run_number": 10,
        "number_of_events": [2, 1, 1],
        "flasher_photons": ["1e6", "2e6", "3e6"],
    }

    context = run_context.replace(args=base_args)

    mock_init = mock_direct_injection_init
    mock_simulate = mocker.patch.object(Simulator, "simulate")
    mock_validate = mocker.patch.object(Simulator, "validate_simulations")

    Simulator.simulate_direct_injection_sequence(label="test-label", context=context)

    assert mock_init.call_count == 3
    assert mock_simulate.call_count == 3
    assert mock_validate.call_count == 3

    run0_args = mock_init.call_args_list[0].kwargs["context"].args
    run1_args = mock_init.call_args_list[1].kwargs["context"].args
    run2_args = mock_init.call_args_list[2].kwargs["context"].args

    assert run0_args["run_number"] == 10
    assert run1_args["run_number"] == 11
    assert run2_args["run_number"] == 12
    assert run0_args["number_of_events"] == 2
    assert run1_args["number_of_events"] == 1
    assert run2_args["number_of_events"] == 1
    assert run0_args["flasher_photons"] == 1000000
    assert run1_args["flasher_photons"] == 2000000
    assert run2_args["flasher_photons"] == 3000000


def test_simulate_direct_injection_sequence_defaults_events_and_photons_when_missing(
    mocker, run_context, mock_direct_injection_init
):
    base_args = {
        "run_mode": "direct_injection",
        "run_number": 10,
        "number_of_events": None,
        "flasher_photons": None,
    }

    context = run_context.replace(args=base_args)

    mock_init = mock_direct_injection_init
    mocker.patch.object(Simulator, "simulate")
    mocker.patch.object(Simulator, "validate_simulations")

    Simulator.simulate_direct_injection_sequence(label="test-label", context=context)

    run_args = mock_init.call_args_list[0].kwargs["context"].args
    assert run_args["run_number"] == 10
    assert run_args["number_of_events"] == 1
    assert run_args.get("flasher_photons") is None


def test_simulate_direct_injection_sequence_expands_single_event_for_multiple_photon_runs(
    mocker, run_context, mock_direct_injection_init
):
    base_args = {
        "run_mode": "direct_injection",
        "run_number": 20,
        "number_of_events": [3],
        "flasher_photons": [100, 200],
    }

    context = run_context.replace(args=base_args)

    mock_init = mock_direct_injection_init
    mocker.patch.object(Simulator, "simulate")
    mocker.patch.object(Simulator, "validate_simulations")

    Simulator.simulate_direct_injection_sequence(label="test-label", context=context)

    run0_args = mock_init.call_args_list[0].kwargs["context"].args
    run1_args = mock_init.call_args_list[1].kwargs["context"].args
    assert run0_args["number_of_events"] == 3
    assert run1_args["number_of_events"] == 3


@pytest.mark.parametrize(
    ("number_of_events", "flasher_photons", "match"),
    [
        ([1, 2], [100, 200, 300], "Invalid number_of_events list length for direct_injection"),
        ([1, 2, 3], [100, 200], "Invalid flasher_photons list length for direct_injection"),
    ],
)
def test_simulate_direct_injection_sequence_raises_for_invalid_list_length(
    run_context, number_of_events, flasher_photons, match
):
    base_args = {
        "run_mode": "direct_injection",
        "run_number": 10,
        "number_of_events": number_of_events,
        "flasher_photons": flasher_photons,
    }

    context = run_context.replace(args=base_args)

    with pytest.raises(ValueError, match=match):
        Simulator.simulate_direct_injection_sequence(label="test-label", context=context)


def test_simulate_direct_injection_sequence_restores_config_after_failure(
    mocker, run_context, mock_direct_injection_init
):
    base_args = {
        "run_mode": "direct_injection",
        "run_number": 10,
        "number_of_events": 3,
        "flasher_photons": 100,
    }

    context = run_context.replace(args=base_args)

    mocker.patch.object(Simulator, "simulate", side_effect=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        Simulator.simulate_direct_injection_sequence(label="test-label", context=context)

    assert context.args == base_args


@pytest.mark.parametrize("max_workers", [True, 0, -1, 1.5, "2"])
def test_direct_injection_rejects_invalid_worker_counts(run_context, max_workers):
    context = run_context.replace(args={"max_workers": max_workers})
    with pytest.raises(ValueError, match="max_workers must be a positive integer"):
        Simulator.simulate_direct_injection_sequence(context=context)


def test_direct_injection_parallel_runs(run_context, caplog):
    completed = []

    class RecordingSimulator(Simulator):
        def __init__(self, label=None, context=None):
            self.context = context
            self.run_number = context.args["run_number"]
            self.logger = logging.getLogger(__name__)

        def simulate(self):
            completed.append((self.run_number, self.context.args["flasher_photons"]))

        def validate_simulations(self):
            completed.append((self.run_number, "validated"))

    context = run_context.replace(
        args={"run_number": 10, "flasher_photons": [100, 200], "max_workers": 4}
    )
    with caplog.at_level(logging.INFO):
        RecordingSimulator.simulate_direct_injection_sequence(context=context)

    assert sorted(completed, key=str) == sorted(
        [(10, 100), (10, "validated"), (11, 200), (11, "validated")], key=str
    )
    assert "Running 2 direct-injection runs with up to 2 workers" in caplog.text


def test_report(array_simulator, mocker, caplog):

    mock_corsika_config = mocker.Mock()
    mock_corsika_config.primary_particle = "gamma"
    mock_corsika_config.azimuth_angle = 180.0
    mock_corsika_config.zenith_angle = 20.0
    array_simulator.simulation_parameters = [mock_corsika_config]

    mock_resources_report = "Mean wall time/run [sec]: 123.45, #events/run: 1000"
    mocker.patch.object(
        array_simulator, "_make_resources_report", return_value=mock_resources_report
    )

    array_simulator.site = "North"
    array_simulator.model_version = "6.0.2"
    array_simulator.chain = parse_chain(["sim_telarray"])

    with caplog.at_level(logging.INFO):
        array_simulator.report()

    expected_production_msg = (
        "Production run complete for primary gamma showers "
        "from 180.0 azimuth and 20.0 zenith "
        "at North site, using 6.0.2 model."
    )
    assert expected_production_msg in caplog.text

    expected_computing_msg = f"Computing for sim_telarray simulations: {mock_resources_report}"
    assert expected_computing_msg in caplog.text


@pytest.mark.parametrize(
    ("resources", "expected"),
    [
        (
            {"runtime": 123.45, "n_events": 1000},
            "Mean wall time/run [sec]: 123.45, #events/run: 1000",
        ),
        ({"runtime": 67.89, "n_events": 0}, "Mean wall time/run [sec]: 67.89"),
        ({"runtime": 99.99}, "Mean wall time/run [sec]: 99.99"),
        ({"runtime": 0, "n_events": 500}, "Mean wall time/run [sec]: 0.0, #events/run: 500"),
    ],
)
def test_make_resources_report(array_simulator, mocker, resources, expected):
    mocker.patch.object(array_simulator, "get_files", return_value=["sub_out_file.txt"])
    mocker.patch.object(array_simulator._simulation_runner, "get_resources", return_value=resources)

    assert array_simulator._make_resources_report() == expected


def test_make_resources_report_without_runtime(array_simulator, mocker):
    mocker.patch.object(array_simulator, "get_files", return_value=["sub_out_file.txt"])
    mocker.patch.object(
        array_simulator._simulation_runner, "get_resources", return_value={"n_events": 500}
    )

    result = array_simulator._make_resources_report()
    assert "Mean wall time/run [sec]: nan" in result
    assert ", #events/run: 500" in result


def test_get_corsika_file(array_simulator):
    # Test case 1: sim_telarray with corsika_file in args
    array_simulator.chain = parse_chain(["sim_telarray"])
    array_simulator.context = array_simulator.context.replace(
        args={"corsika_file": "/path/to/corsika_file.corsika"}
    )

    result = array_simulator._get_corsika_file()
    assert result == "/path/to/corsika_file.corsika"

    # Test case 2: sim_telarray without corsika_file in args
    array_simulator.context = array_simulator.context.replace(args={})

    result = array_simulator._get_corsika_file()
    assert result is None

    # Test case 3: Non-sim_telarray simulation software
    array_simulator.chain = parse_chain(["corsika"])

    result = array_simulator._get_corsika_file()
    assert result is None

    # Test case 4: corsika_sim_telarray simulation software
    array_simulator.chain = parse_chain(["corsika", "sim_telarray"])

    result = array_simulator._get_corsika_file()
    assert result is None


def test_simulate_removes_output_of_earlier_run(array_simulator, mocker, tmp_test_directory):
    """sim_telarray appends to existing files: a rerun must start from none."""
    output = Path(tmp_test_directory) / "run.simtel.zst"
    histogram = Path(tmp_test_directory) / "run.hdata.zst"
    other = Path(tmp_test_directory) / "user_file.txt"
    for file in (output, histogram, other):
        file.write_text("earlier run", encoding="utf-8")

    array_simulator._simulation_runner = mocker.Mock()
    array_simulator.runner_service = mocker.Mock()
    array_simulator.file_list = {
        "sim_telarray_output": output,
        "sim_telarray_histogram": [histogram],
    }
    mocker.patch.object(array_simulator, "update_file_lists")
    mocker.patch(
        "simtools.job_execution.execution.run_command", return_value=mock.Mock(runtime=1.0)
    )

    array_simulator.simulate()

    assert not output.exists()
    assert not histogram.exists()
    assert other.exists()


def test_simulate(array_simulator, mocker):
    mock_simulation_runner = mocker.Mock()
    mock_simulation_runner.environment.return_value = {"SIM_TELARRAY_CONFIG_PATH": ""}
    array_simulator._simulation_runner = mock_simulation_runner

    mock_runner_service = mocker.Mock()
    array_simulator.runner_service = mock_runner_service

    array_simulator.run_number = 42
    array_simulator._extra_commands = ["echo test"]

    mock_runner_service.get_file_name.side_effect = lambda file_type, run_num: {
        "sub_script": f"script_{run_num}.sh",
        "sub_out": f"output_{run_num}.out",
        "sub_err": f"output_{run_num}.err",
    }[file_type]

    mocker.patch.object(array_simulator, "_get_corsika_file", return_value="/path/to/corsika.file")
    mocker.patch.object(array_simulator, "update_file_lists")
    mock_submit = mocker.patch(
        "simtools.job_execution.execution.run_command", return_value=mock.Mock(runtime=2.5)
    )

    array_simulator.simulate()

    # Verify the simulation runner prepared the run
    mock_simulation_runner.prepare_run.assert_called_once_with(
        run_number=42,
        sub_script="script_42.sh",
        input_file="/path/to/corsika.file",
        extra_commands=["echo test"],
    )

    # Verify the execution layer ran the command
    mock_submit.assert_called_once_with(
        command="script_42.sh",
        stdout="output_42.out",
        stderr="output_42.err",
        env={"SIM_TELARRAY_CONFIG_PATH": ""},
    )
    assert array_simulator._runtime == pytest.approx(2.5)


def test_simulate_records_seeds_of_run(array_simulator, mocker):
    def prepare_run(**_kwargs):
        derive_seed(6, "atmosphere", 42)
        derive_seed(6, "corsika0", 42)

    mock_simulation_runner = mocker.Mock()
    mock_simulation_runner.prepare_run.side_effect = prepare_run
    mock_simulation_runner.environment.return_value = {}
    array_simulator._simulation_runner = mock_simulation_runner
    array_simulator.runner_service = mocker.Mock()
    array_simulator.run_number = 42
    array_simulator.array_models = [
        mocker.Mock(model_version="6.0.2", run_seeds=RunSeeds(instrument=5, simulation=6)),
        mocker.Mock(model_version="7.0.0", run_seeds=RunSeeds(instrument=15, simulation=16)),
    ]
    mocker.patch.object(array_simulator, "_get_corsika_file", return_value="corsika.file")
    mocker.patch.object(array_simulator, "update_file_lists")
    mocker.patch("simtools.job_execution.execution.run_command", return_value=mocker.Mock())

    array_simulator.simulate()

    assert array_simulator.seed_record() == {
        "derived": {
            "atmosphere": derive_seed(6, "atmosphere", 42),
            "corsika0": derive_seed(6, "corsika0", 42),
        },
        "sim_telarray": {
            "6.0.2": {"instrument": 5, "simulation": 6},
            "7.0.0": {"instrument": 15, "simulation": 16},
        },
    }


def test_save_file_lists(array_simulator, mocker, tmp_test_directory, caplog):
    mock_io_handler = mocker.Mock()
    array_simulator.io_handler = mock_io_handler
    output_dir = Path(str(tmp_test_directory)) / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    mock_io_handler.get_output_directory.return_value = output_dir

    # Test case 1: Mixed file types with some files, some empty, some None
    array_simulator.file_list = {
        "simtel_output": ["/path/to/file1.simtel.gz", "/path/to/file2.simtel.gz"],
        "log": ["/path/to/logfile.log"],
        "corsika_log": [],  # Empty list
        "histogram": [None, "/path/to/hist.hist"],  # Contains None
        "empty_type": [],  # Empty
    }

    with caplog.at_level(logging.DEBUG):
        array_simulator.save_file_lists()

    simtel_file = output_dir / "simtel_output_files.txt"
    assert simtel_file.exists()
    content = simtel_file.read_text(encoding=TEXT_ENCODING)
    assert "/path/to/file1.simtel.gz\n/path/to/file2.simtel.gz\n" == content

    log_file = output_dir / "log_files.txt"
    assert log_file.exists()
    content = log_file.read_text(encoding=TEXT_ENCODING)
    assert "/path/to/logfile.log\n" == content

    corsika_log_file = output_dir / "corsika_log_files.txt"
    assert not corsika_log_file.exists()

    histogram_file = output_dir / "histogram_files.txt"
    assert not histogram_file.exists()

    empty_type_file = output_dir / "empty_type_files.txt"
    assert not empty_type_file.exists()

    assert "Saving list of simtel_output files to" in caplog.text
    assert "Saving list of log files to" in caplog.text
    assert "No files to save for corsika_log files." in caplog.text
    assert "No files to save for histogram files." in caplog.text
    assert "No files to save for empty_type files." in caplog.text

    # Test case 2: All files are None or empty
    caplog.clear()
    array_simulator.file_list = {"all_none": [None, None], "empty_list": [], "mixed_none": [None]}

    with caplog.at_level(logging.DEBUG):
        array_simulator.save_file_lists()

    all_none_file = output_dir / "all_none_files.txt"
    assert not all_none_file.exists()

    empty_list_file = output_dir / "empty_list_files.txt"
    assert not empty_list_file.exists()

    mixed_none_file = output_dir / "mixed_none_files.txt"
    assert not mixed_none_file.exists()

    assert "No files to save for all_none files." in caplog.text
    assert "No files to save for empty_list files." in caplog.text
    assert "No files to save for mixed_none files." in caplog.text

    # Test case 3: Valid files with Path objects (should convert to strings)

    caplog.clear()
    array_simulator.file_list = {
        "path_objects": [Path("/path/to/file1.path"), Path("/path/to/file2.path")]
    }

    with caplog.at_level(logging.INFO):
        array_simulator.save_file_lists()

    path_objects_file = output_dir / "path_objects_files.txt"
    assert path_objects_file.exists()
    content = path_objects_file.read_text(encoding=TEXT_ENCODING)
    assert "/path/to/file1.path\n/path/to/file2.path\n" == content
    assert "Saving list of path_objects files to" in caplog.text


def test_save_file_lists_with_single_paths_and_group_lists(
    array_simulator, mocker, tmp_test_directory
):
    """Single Path values (from load_files) and per-group lists (shower routing) can be mixed."""
    output_dir = Path(str(tmp_test_directory)) / "output_mixed"
    output_dir.mkdir(parents=True, exist_ok=True)
    mocker.patch.object(array_simulator.io_handler, "get_output_directory", return_value=output_dir)
    array_simulator.file_list = {
        "sub_out": Path("/path/to/sub_out.out"),
        "sim_telarray_output": [
            Path("/path/to/LST_output.simtel.zst"),
            Path("/path/to/MST_output.simtel.zst"),
        ],
        "sim_telarray_resources": Path("/path/to/resources.log.gz"),
    }

    array_simulator.save_file_lists()

    assert (output_dir / "sub_out_files.txt").read_text(encoding=TEXT_ENCODING) == (
        "/path/to/sub_out.out\n"
    )
    assert (output_dir / "sim_telarray_output_files.txt").read_text(encoding=TEXT_ENCODING) == (
        "/path/to/LST_output.simtel.zst\n/path/to/MST_output.simtel.zst\n"
    )
    assert (output_dir / "sim_telarray_resources_files.txt").read_text(encoding=TEXT_ENCODING) == (
        "/path/to/resources.log.gz\n"
    )


def test_update_file_lists_with_none_file_list(array_simulator, mocker):
    mock_runner_file_list = {
        "sim_telarray_output": ["output1.simtel.zst"],
        "sim_telarray_log": ["log1.log.gz"],
    }
    array_simulator.file_list = None
    array_simulator._simulation_runner.file_list = mock_runner_file_list

    array_simulator.update_file_lists()

    assert array_simulator.file_list == mock_runner_file_list


def test_update_file_lists_with_existing_file_list(array_simulator, mocker):
    existing_file_list = {
        "sim_telarray_output": ["existing_output.simtel.zst"],
        "corsika_log": ["existing_log.log"],
    }
    new_file_list = {
        "sim_telarray_output": ["new_output.simtel.zst"],
        "sim_telarray_log": ["new_log.log.gz"],
    }

    array_simulator.file_list = existing_file_list.copy()
    array_simulator._simulation_runner.file_list = new_file_list

    array_simulator.update_file_lists()

    assert array_simulator.file_list["sim_telarray_output"] == ["new_output.simtel.zst"]
    assert array_simulator.file_list["sim_telarray_log"] == ["new_log.log.gz"]
    assert array_simulator.file_list["corsika_log"] == ["existing_log.log"]


def test_validate_simulations_sim_telarray(array_simulator, mocker):
    mock_corsika_config = mocker.Mock()
    mock_corsika_config.shower_events = 1000
    mock_corsika_config.mc_events = 500
    mock_corsika_config.use_curved_atmosphere = False

    array_simulator.simulation_parameters = [mock_corsika_config]

    mock_simtel_validator = mocker.patch(
        "simtools.chain.simulator.simtel_output_validation.validate_sim_telarray"
    )
    mock_corsika_validator = mocker.patch(
        "simtools.chain.simulator.corsika_output_validation.validate_corsika_output"
    )

    mock_output_files = ["output_file1.simtel.zst", "output_file2.simtel.zst"]
    mock_log_files = ["log_file1.log.gz", "log_file2.log.gz"]

    mocker.patch.object(
        array_simulator,
        "get_files",
        side_effect=lambda file_type: {
            "sim_telarray_output": mock_output_files,
            "sim_telarray_log": mock_log_files,
        }.get(file_type, []),
    )

    array_simulator.validate_simulations()

    mock_simtel_validator.assert_called_once_with(
        data_files=mock_output_files,
        log_files=mock_log_files,
        array_models=array_simulator.array_models,
        expected_mc_events=500,
        expected_shower_events=1000,
        curved_atmo=False,
        allow_for_changes=["stars"],
    )
    mock_corsika_validator.assert_not_called()


def test_validate_simulations_obdeect_rejects_invalid_output(array_simulator, tmp_test_directory):
    output = Path(tmp_test_directory) / "camera.simtel"
    output.write_bytes(b"not eventio")
    array_simulator.file_list["obdeect_camera_output"] = [output]
    array_simulator.chain = parse_chain(
        ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
    )
    with pytest.raises(ValueError, match="Invalid obdeect camera output"):
        array_simulator.validate_simulations()


@pytest.mark.parametrize(("output_telescope_id", "valid"), [(1, True), (2, False)])
def test_validate_simulations_obdeect_checks_configured_telescope_mapping(
    array_simulator, tmp_test_directory, output_telescope_id, valid
):
    from obdeect.camera import _core

    from tests.unit_tests.builders.obdeect_camera import export_camera_model

    output = Path(tmp_test_directory) / "camera.simtel"
    config = {
        "telescopes": [{"telescope": output_telescope_id, "x": 0.0, "y": 0.0, "z": 0.0}],
        "groups": [],
        "pointing_azimuth": 0.0,
        "pointing_zenith": 0.0,
    }
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(11, 0, "", "", config)
        writer.write_telescope(export_camera_model(), output_telescope_id)
    finally:
        writer.close()

    array_simulator.array_models = [mock.Mock(telescope_models={"LSTN-01": mock.Mock()})]
    array_simulator.file_list["obdeect_camera_output"] = [output]
    array_simulator.chain = parse_chain(
        ["corsika_to_stream", "obdeect_atmosphere", "obdeect_optics", "obdeect_camera"]
    )

    if valid:
        array_simulator.validate_simulations()
        array_simulator.chain = parse_chain(["obdeect_camera"])
        array_simulator.context.args.update(run_mode="pedestals", number_of_events=2)
        with pytest.raises(ValueError, match=r"Expected 2 pedestal events.*found 0"):
            array_simulator.validate_simulations()
    else:
        with pytest.raises(ValueError, match=r"telescope IDs \[2\].*array mappings \[\[1\]\]"):
            array_simulator.validate_simulations()


@pytest.mark.parametrize(
    ("chain_items", "expected"),
    [
        (["sim_telarray"], ["stars"]),
        (["corsika", "sim_telarray:bypass_optics=none"], ["stars"]),
        (
            [
                "corsika",
                "obdeect_atmosphere",
                "obdeect_optics",
                "sim_telarray:bypass_optics=camera_entrance",
            ],
            ["stars", "atmospheric_transmission"],
        ),
    ],
)
def test_allowed_metadata_changes_follow_skipped_factors(array_simulator, chain_items, expected):
    array_simulator.chain = parse_chain(chain_items)

    assert array_simulator._allowed_metadata_changes() == expected


def test_validate_simulations_corsika(shower_simulator, mocker):
    mock_corsika_config = mocker.Mock()
    mock_corsika_config.shower_events = 2000
    mock_corsika_config.mc_events = 1000
    mock_corsika_config.use_curved_atmosphere = True

    shower_simulator.simulation_parameters = [mock_corsika_config]

    mock_simtel_validator = mocker.patch(
        "simtools.chain.simulator.simtel_output_validation.validate_sim_telarray"
    )
    mock_corsika_validator = mocker.patch(
        "simtools.chain.simulator.corsika_output_validation.validate_corsika_output"
    )

    mock_corsika_log_files = ["corsika_run_001.log"]

    mocker.patch.object(
        shower_simulator,
        "get_files",
        side_effect=lambda file_type: {
            "corsika_log": mock_corsika_log_files,
        }.get(file_type, []),
    )

    shower_simulator.validate_simulations()

    mock_corsika_validator.assert_called_once_with(
        data_files=[],
        log_files=mock_corsika_log_files,
        expected_shower_events=2000,
        curved_atmo=True,
    )
    mock_simtel_validator.assert_not_called()


@pytest.mark.parametrize(
    ("save_corsika_output", "expected_corsika_data_files"),
    [(False, None), (True, ["output_file.corsika.zst"])],
)
def test_validate_simulations_corsika_sim_telarray(
    shower_array_simulator,
    mocker,
    caplog,
    save_corsika_output,
    expected_corsika_data_files,
):
    mock_corsika_config = mocker.Mock()
    mock_corsika_config.shower_events = 1500
    mock_corsika_config.mc_events = 750
    mock_corsika_config.use_curved_atmosphere = False

    shower_array_simulator.simulation_parameters = [mock_corsika_config]

    mock_simtel_validator = mocker.patch(
        "simtools.chain.simulator.simtel_output_validation.validate_sim_telarray"
    )
    mock_corsika_validator = mocker.patch(
        "simtools.chain.simulator.corsika_output_validation.validate_corsika_output"
    )

    mock_simtel_output_files = ["output_file.simtel.zst"]
    mock_simtel_log_files = ["log_file.log.gz"]
    mock_corsika_log_files = ["corsika_run_001.log"]
    mock_corsika_output_files = ["output_file.corsika.zst"]

    mocker.patch.object(
        shower_array_simulator,
        "get_files",
        side_effect=lambda file_type: {
            "sim_telarray_output": mock_simtel_output_files,
            "sim_telarray_log": mock_simtel_log_files,
            "corsika_log": mock_corsika_log_files,
            "corsika_output": mock_corsika_output_files,
        }.get(file_type, []),
    )
    shower_array_simulator.context = shower_array_simulator.context.replace(
        args={"save_corsika_output": save_corsika_output}
    )

    with caplog.at_level(logging.INFO):
        shower_array_simulator.validate_simulations()

    assert "Validating simulations" in caplog.text
    assert "750 MC events and 1500 shower events" in caplog.text

    mock_simtel_validator.assert_called_once()
    mock_corsika_validator.assert_called_once_with(
        data_files=expected_corsika_data_files,
        log_files=mock_corsika_log_files,
        expected_shower_events=1500,
        curved_atmo=False,
    )


def test_validate_simulations_with_reduced_event_lists(array_simulator, mocker, caplog):
    mock_corsika_config = mocker.Mock()
    mock_corsika_config.shower_events = 1000
    mock_corsika_config.mc_events = 500
    mock_corsika_config.use_curved_atmosphere = False

    array_simulator.simulation_parameters = [mock_corsika_config]

    mocker.patch("simtools.chain.simulator.simtel_output_validation.validate_sim_telarray")
    mocker.patch("simtools.chain.simulator.corsika_output_validation.validate_corsika_output")
    mock_output_validator = mocker.patch("simtools.chain.simulator.validate_sim_events")

    mock_output_files = ["output_file.simtel.zst"]
    mock_log_files = ["log_file.log.gz"]
    mock_event_data_files = ["output_file.reduced_event_data.fits.zst"]

    mocker.patch.object(
        array_simulator,
        "get_files",
        side_effect=lambda file_type: {
            "sim_telarray_output": mock_output_files,
            "sim_telarray_log": mock_log_files,
            "sim_telarray_event_data": mock_event_data_files,
        }.get(file_type, []),
    )

    array_simulator.context = array_simulator.context.replace(args={"reduced_event_lists": True})

    with caplog.at_level(logging.INFO):
        array_simulator.validate_simulations()

    mock_output_validator.assert_called_once_with(
        data_files=mock_event_data_files,
        expected_mc_events=500,
    )


def test_telescope_only_does_not_create_shower_configuration(array_simulator, mocker):
    assert array_simulator.corsika_configurations is None
    assert array_simulator.simulation_parameters[0].shower_events == 10
    mocker.patch("simtools.corsika.corsika_config.CorsikaConfig", side_effect=AssertionError)
    array_simulator._initialize_array_models()


@pytest.mark.parametrize(
    "file_name",
    ["run.simtel", "run.simtel.gz", "run.corsika.zst", "run.iact.bz2", "run.example", "run"],
)
def test_reduced_filename_is_independent_of_input_format(file_name):
    assert Simulator._build_output_file_for_input_batch("output", [file_name]) == Path(
        "output/run.reduced_event_data.fits.zst"
    )


@pytest.mark.parametrize(
    ("run_mode", "software", "expected"),
    [
        ("direct_injection", ["light_emission", "sim_telarray"], ["corsika", "sim_telarray"]),
        ("direct_injection", None, ["corsika", "sim_telarray"]),
        ("full_simulation", ["light_emission", "sim_telarray"], ["light_emission", "sim_telarray"]),
        ("full_simulation", None, ["corsika", "sim_telarray"]),
    ],
)
def test_chain_software(mocker, run_context, run_mode, software, expected):
    simulator = Simulator.__new__(Simulator)
    args = {"run_mode": run_mode}
    if software is not None:
        args["simulation_software"] = software
    simulator.context = run_context.replace(args=args)
    simulator.run_mode = run_mode
    assert list(simulator._chain_software()) == expected


def test_stall_guard_returns_after_successful_attempt(tmp_test_directory):
    marker = Path(tmp_test_directory) / "done.txt"

    simulator_module._run_with_stall_guard(
        lambda files: marker.write_text(",".join(files)), ["a", "b"], stall_timeout=5, attempts=1
    )

    assert marker.read_text() == "a,b"


def test_stall_guard_propagates_child_exception():
    def write_batch(files):
        raise simulator_module.fits_stream_writer.CorruptInputError(files[0], "truncated")

    with pytest.raises(simulator_module.fits_stream_writer.CorruptInputError) as error:
        simulator_module._run_with_stall_guard(write_batch, ["bad"], stall_timeout=5, attempts=1)

    assert error.value.file == "bad"
    assert error.value.reason == "truncated"


def test_stall_guard_restarts_stalled_attempt(tmp_test_directory):
    marker = Path(tmp_test_directory) / "first-attempt"

    def write_batch(_files):
        if not marker.exists():
            marker.touch()
            time.sleep(60)

    simulator_module._run_with_stall_guard(
        write_batch, ["a"], stall_timeout=1, attempts=2, poll_interval=0.2
    )

    assert marker.exists()


def test_stall_guard_fails_when_every_attempt_stalls():
    with pytest.raises(TimeoutError, match="2 attempts"):
        simulator_module._run_with_stall_guard(
            lambda _files: time.sleep(60), ["a"], stall_timeout=1, attempts=2, poll_interval=0.2
        )


def test_write_reduced_event_list_batch_uses_stall_guard(monkeypatch, tmp_test_directory):
    calls = []
    monkeypatch.setattr(
        simulator_module, "_run_with_stall_guard", lambda *args, **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(simulator_module, "_write_with_recovery", lambda *a, **k: a[2](a[0]))
    simulator_module._write_reduced_event_list_batch(
        (["a"], Path(tmp_test_directory) / "out.fits.zst", {"read_stall_timeout": 30})
    )
    assert calls == [{"stall_timeout": 30, "attempts": 3}]


def test_add_dc_flasher_rate_scalar_nsb_broadcasts_to_map():
    result = add_dc_flasher_rate(0.2, 0.5, [0.5, 1.0, 1.5])

    assert isinstance(result, list)
    assert all(isinstance(value, float) for value in result)
    assert result == pytest.approx([0.45, 0.7, 0.95])


def test_add_dc_flasher_rate_list_nsb_per_pixel():
    result = add_dc_flasher_rate([0.1, 0.2, 0.3], 0.1, [1.0, 0.0, 2.0])

    assert result == pytest.approx([0.2, 0.2, 0.5])


def test_add_dc_flasher_rate_zero_rate_keeps_nsb():
    result = add_dc_flasher_rate([0.1, 0.2], 0.0, [1.0, 3.0])

    assert result == pytest.approx([0.1, 0.2])


def test_add_dc_flasher_rate_divides_dc_part_by_nsb_factor():
    result = add_dc_flasher_rate([0.1, 0.2], 0.4, [1.0, 2.0], nsb_factor=2.0)

    assert result == pytest.approx([0.3, 0.6])


def test_add_dc_flasher_rate_length_mismatch():
    with pytest.raises(ValueError, match="NSB pixel rate has 2 entries"):
        add_dc_flasher_rate([0.1, 0.2], 0.1, [1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("nsb", "dc_rate", "relative", "factor", "message"),
    [
        (0.0, 0.0, [1.0], 0.0, "greater than zero"),
        (0.0, -0.1, [1.0], 1.0, "DC flasher rate"),
        (0.0, float("nan"), [1.0], 1.0, "DC flasher rate"),
        (0.0, 0.1, [float("nan")], 1.0, "relative pixel rates"),
        (0.0, 0.1, [-1.0], 1.0, "relative pixel rates"),
        (-0.1, 0.1, [1.0], 1.0, "NSB pixel rates"),
    ],
)
def test_add_dc_flasher_rate_rejects_invalid_inputs(nsb, dc_rate, relative, factor, message):
    with pytest.raises(ValueError, match=message):
        add_dc_flasher_rate(nsb, dc_rate, relative, factor)


@pytest.fixture
def camera_run_context(run_context):
    reader = run_context.model_reader
    get_parameters = reader.get_model_parameters.side_effect

    def parameters_with_camera(site, array_element_name, collection, model_version, **kwargs):
        parameters = get_parameters(site, array_element_name, collection, model_version, **kwargs)
        if collection == "telescopes":
            parameters.pop("camera_filter", None)
            for name, entry in camera_parameters().items():
                parameters[name] = {**entry, "model_parameter_schema_version": "1.0.0"}
        return parameters

    reader.get_model_parameters.side_effect = parameters_with_camera
    tables = camera_tables()
    tables["nsb_spectrum_north_dummy.dat"] = with_units(
        {"wavelength": [350, 500], "differential_photon_rate": [1, 1]},
        {"wavelength": "nm", "differential_photon_rate": "1 / (nm cm2 ns sr)"},
    )
    reader.get_parameter_table.side_effect = read_table_stub(tables)
    return run_context


def test_camera_pedestals_without_shower_configuration(camera_run_context, simulations_args_dict):
    simulations_args_dict.update(
        simulation_software=["obdeect_camera"],
        run_mode="pedestals",
        number_of_events=10,
        sim_telarray_seed_file="seeds.txt",
        simulation_seed=[1, 2],
    )
    simulator = Simulator(context=camera_run_context.replace(args=simulations_args_dict))

    assert simulator.corsika_configurations is None
    assert simulator._simulation_runner.stages[0][0].pedestals.events == 10


@pytest.mark.parametrize(("event_type", "calibration_type"), [("calibration", 0), ("data", 1)])
def test_validate_pedestal_events_rejects_wrong_type(event_type, calibration_type):
    event = {"type": event_type, "calibration_type": calibration_type}
    with pytest.raises(ValueError, match="Expected pedestal calibration type 1"):
        simulator_module._validate_pedestal_events([event], "camera.simtel", 1, 1)


@pytest.mark.parametrize("calibration_type", [0, 1])
def test_validate_pedestal_events_requires_exact_count(calibration_type):
    events = [{"type": "calibration", "calibration_type": calibration_type}] * 2
    simulator_module._validate_pedestal_events(events, "camera.simtel", 2, calibration_type)
    with pytest.raises(ValueError, match=r"Expected 3 pedestal events.*found 2"):
        simulator_module._validate_pedestal_events(events, "camera.simtel", 3, calibration_type)
