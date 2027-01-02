"""Common fixtures for unit tests."""

import functools
import json
import logging
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import tarfile
import urllib.error
import zlib
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable

from simtools.chain.corsika_stage import CorsikaStage
from simtools.configuration.arguments import (
    OUTPUT_PATH_ARGUMENTS,
    OVERWRITE_MODEL_PARAMETERS,
    SITE,
    STANDARD_ARGUMENTS,
    TELESCOPE,
)
from simtools.configuration.commandline_parser import CommandLineParser
from simtools.corsika.corsika_config import CorsikaConfig
from simtools.io.output_paths import OutputPaths
from simtools.model.array_model import ArrayModel
from simtools.model.site_model import SiteModel
from simtools.model.telescope_model import TelescopeModel
from simtools.runtime.context import RunContext, SimulationSoftware
from simtools.visualization import visualize

logger = logging.getLogger()
_REPO_ROOT = Path(__file__).parent.parent.parent
_GITHUB_RAW_BASE = "https://raw.githubusercontent.com/gammasim/simtools/main/"


# Minimal 1x1 white-pixel PNG (67 bytes). Written instead of rendering
# when savefig() is called with a file path during unit tests.
def _build_stub_png():
    """Return bytes of a minimal valid 1x1 white-pixel PNG."""

    def chunk(name, data):
        crc = struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + name + data + crc

    return (
        b"\x89PNG\r\n\x1a\n"  # PNG signature
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))  # 1x1 RGB
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))  # one white pixel
        + chunk(b"IEND", b"")
    )


_STUB_PNG_BYTES = _build_stub_png()


def _local_urlretrieve(url, dest):
    """Serve local repo files instead of making real HTTP requests in unit tests."""
    if url.startswith(_GITHUB_RAW_BASE):
        local_path = _REPO_ROOT / url[len(_GITHUB_RAW_BASE) :]
        if local_path.exists():
            shutil.copy(local_path, dest)
            return dest, None
    raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)


@functools.lru_cache
def _load_model_source_json(file_name):
    model_source_dir = Path(__file__).parent / "resources" / "model_source"
    file_path = model_source_dir / file_name
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _apply_mock_param_defaults(parameters):
    return {
        name: {
            **param,
            "parameter_version": param.get("parameter_version", "1.0.0"),
            "model_parameter_schema_version": param.get("model_parameter_schema_version", "1.0.0"),
        }
        for name, param in parameters.items()
    }


@pytest.fixture
def command_runner(mocker):
    """Record execution-layer command calls without invoking external programs."""
    runner = mocker.patch("simtools.job_execution.execution.run_command")
    runner.commands = []
    runner.side_effect = lambda *args, **kwargs: runner.commands.append((args, kwargs))
    return runner


@pytest.fixture(autouse=True)
def restore_environment():
    """Undo environment changes of a test (e.g. a ``.env`` file loaded while parsing arguments)."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def reset_figure_output():
    """Reset process-wide figure output options set by application ``main()`` calls."""
    yield
    visualize.configure_figure_output({})


@pytest.fixture(autouse=True)
def block_container_engines(monkeypatch):
    """Block direct container-engine subprocesses in the test process."""
    original_popen = subprocess.Popen

    def checked_popen(args, *popen_args, **popen_kwargs):
        executable = popen_kwargs.get("executable") or (
            args[0] if isinstance(args, list | tuple) and args else args
        )
        if isinstance(executable, str | bytes | os.PathLike):
            name = Path(os.fsdecode(executable)).name
            if name in {"podman", "docker", "apptainer", "singularity"}:
                raise RuntimeError(f"Unit tests must mock container engine: {name}")
        return original_popen(args, *popen_args, **popen_kwargs)

    monkeypatch.setattr(subprocess, "Popen", checked_popen)


@pytest.fixture(autouse=True)
def mock_simulator_paths(request, tmp_test_directory):
    """Mock sim_telarray and corsika paths for unit tests.

    This fixture mocks the paths and executables to prevent FileNotFoundError
    when sim_telarray or corsika are not installed in the test environment.

    This fixture does NOT apply to:

    - test_settings.py (tests path validation behavior)
    - integration_tests (need full installations with CORSIKA and sim_telarray to run)
    """
    test_file_path = str(request.node.fspath)
    if "test_settings.py" in test_file_path or "integration_tests" in test_file_path:
        yield
        return

    # Create mock directories
    sim_telarray_dir = Path(tmp_test_directory) / "sim_telarray"
    corsika_dir = Path(tmp_test_directory) / "corsika"
    interaction_table_dir = Path(tmp_test_directory) / "corsika_interaction_tables"

    for directory in [sim_telarray_dir / "bin", corsika_dir, interaction_table_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # Define mock property paths
    mock_paths = {
        "sim_telarray_path": sim_telarray_dir,
        "corsika_path": corsika_dir,
        "sim_telarray_exe": sim_telarray_dir / "bin" / "sim_telarray",
        "sim_telarray_exe_debug_trace": sim_telarray_dir / "bin" / "sim_telarray_debug_trace",
        "corsika_exe": corsika_dir / "corsika_flat",
        "corsika_exe_curved": corsika_dir / "corsika_curved",
        "corsika_interaction_table_path": interaction_table_dir,
    }

    yield mock_paths


@pytest.fixture(scope="session", autouse=True)
def _set_matplotlib_backend():
    """Set matplotlib backend to Agg for testing (plotting without display server)."""
    plt.switch_backend("Agg")


@pytest.fixture(scope="session", autouse=True)
def _fast_figure_saves():
    """Skip matplotlib rendering in unit tests for speed.

    - savefig with file paths: writes a minimal PNG stub (skips rendering and encoding)
    - tight_layout: no-op (layout computation triggers full rendering for text-extent measurement)
    - colorbar: returns a MagicMock (colorbar creation triggers quad-mesh rendering)

    Non-file outputs (e.g. BytesIO) still render at reduced DPI so live previews work.
    Unit tests only check file existence and non-zero size; no test reads pixel content.
    """
    from unittest.mock import MagicMock

    import matplotlib.figure

    orig_savefig = matplotlib.figure.Figure.savefig

    def _stub_savefig(self, fname, *args, **kwargs):
        if isinstance(fname, (str, Path)):
            path = Path(fname)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_STUB_PNG_BYTES)
            return None
        kwargs["dpi"] = min(kwargs.get("dpi", 100), 30)
        kwargs.pop("bbox_inches", None)
        return orig_savefig(self, fname, *args, **kwargs)

    def _noop_tight_layout(self, *args, **kwargs):
        # tight_layout is skipped because it triggers expensive rendering work in tests.
        pass

    def _mock_colorbar(self, *args, **kwargs):
        return MagicMock()

    with mock.patch.object(matplotlib.figure.Figure, "savefig", _stub_savefig):
        with mock.patch.object(matplotlib.figure.Figure, "tight_layout", _noop_tight_layout):
            with mock.patch.object(matplotlib.figure.Figure, "colorbar", _mock_colorbar):
                yield


@pytest.fixture(scope="session", autouse=True)
def _mock_urlretrieve_for_unit_tests():
    """Prevent real HTTP calls in unit tests by serving local repo files."""
    with mock.patch("urllib.request.urlretrieve", side_effect=_local_urlretrieve):
        yield


@pytest.fixture(scope="session", autouse=True)
def _warm_erfa_tables():
    """Pre-initialise ERFA/IERS tables so the first coordinate-transform test is not penalised.

    The first astropy AltAz to ICRS transform in a fresh process must load ERFA tables from
    disk (~0.2 s).  Running a dummy transform here during session set-up amortises that
    cost before any test measures it. IERS auto-download is disabled so no network call
    is made.
    """
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    prev = iers.conf.auto_download
    iers.conf.auto_download = False
    try:
        loc = EarthLocation(lat=28.76 * u.deg, lon=-17.89 * u.deg, height=2200 * u.m)
        t = Time("2017-09-16 00:00:00", scale="utc")
        altaz = AltAz(az=180 * u.deg, alt=45 * u.deg, location=loc, obstime=t)
        SkyCoord(altaz).icrs
    finally:
        iers.conf.auto_download = prev


@pytest.fixture
def tmp_test_directory(tmpdir_factory):
    """Sets temporary test directories. Some tests depend on this structure."""

    tmp_test_dir = tmpdir_factory.mktemp("test-data")
    tmp_sub_dirs = ["resources", "output", "sim_telarray", "model", "application-plots"]
    for sub_dir in tmp_sub_dirs:
        tmp_sub_dir = tmp_test_dir / sub_dir
        tmp_sub_dir.mkdir()

    return tmp_test_dir


@pytest.fixture
def data_path():
    return "./data/"


@pytest.fixture
def run_context(tmp_test_directory, mock_model_reader):
    """Return an explicit run context backed by generated model data."""
    mock_model_reader.source_config = None
    for name in ("output", "model", "corsika", "corsika-tables", "sim_telarray"):
        (Path(tmp_test_directory) / name).mkdir(exist_ok=True)
    sim_telarray_bin = Path(tmp_test_directory) / "sim_telarray" / "bin"
    sim_telarray_bin.mkdir(exist_ok=True)
    sim_telarray_executable = sim_telarray_bin / "sim_telarray"
    sim_telarray_executable.touch()
    sim_telarray_executable.chmod(0o755)
    context = RunContext.from_arguments(
        {},
        model_reader=mock_model_reader,
        paths=OutputPaths(
            output_path=Path(tmp_test_directory) / "output",
            model_path=Path(tmp_test_directory) / "model",
        ),
    )
    return context.replace(
        software=SimulationSoftware(
            corsika_root=Path(tmp_test_directory) / "corsika",
            corsika_interaction_table_root=Path(tmp_test_directory) / "corsika-tables",
            sim_telarray_root=Path(tmp_test_directory) / "sim_telarray",
            sim_telarray_executable_name="sim_telarray",
        )
    )


@pytest.fixture
def _mock_settings_env_vars(monkeypatch, tmp_test_directory):
    """Provide isolated runtime environment values without process-global settings."""
    for name in tuple(os.environ):
        if name.startswith("SIMTOOLS_"):
            monkeypatch.delenv(name, raising=False)
    sim_telarray = Path(tmp_test_directory) / "sim_telarray"
    monkeypatch.setenv("SIMTOOLS_SIM_TELARRAY_PATH", str(sim_telarray))


@pytest.fixture
def output_paths(tmp_test_directory, test_resources_path):
    """Return output paths rooted in the temporary test directory."""
    return OutputPaths(
        output_path=Path(tmp_test_directory) / "output",
        model_path=Path(tmp_test_directory) / "model",
    )


@pytest.fixture
def io_handler(output_paths):
    """Return the explicit output path service for older fixture consumers."""
    return output_paths


@pytest.fixture
def args_dict(tmp_test_directory):
    """Minimal configuration from command line."""
    parser = CommandLineParser()
    parser.add_argument_definitions((*OUTPUT_PATH_ARGUMENTS, *STANDARD_ARGUMENTS))
    return vars(
        parser.parse_args(
            (
                "--output_path",
                str(tmp_test_directory),
            )
        )
    )


@pytest.fixture
def args_dict_site(tmp_test_directory):
    "Configuration include site and telescopes."
    parser = CommandLineParser()
    parser.add_argument_definitions(
        (*OUTPUT_PATH_ARGUMENTS, OVERWRITE_MODEL_PARAMETERS, SITE, TELESCOPE, *STANDARD_ARGUMENTS)
    )
    return vars(
        parser.parse_args(
            (
                "--output_path",
                str(tmp_test_directory),
                "--site",
                "South",
                "--telescope",
                "MSTS-07",
                "--label",
                "integration_test",
            )
        )
    )


# Array element configuration for mock model repository
_ARRAY_ELEMENT_COUNTS = {"LSTN": 4, "LSTS": 4, "MSTN": 5, "MSTS": 11, "SSTS": 5}
_ARRAY_ELEMENT_TYPES = list(_ARRAY_ELEMENT_COUNTS.keys())
_TELESCOPE_TYPE_TO_DESIGN_MODEL = {"LST": "LSTN-design", "MST": "MSTN-design", "SST": "SSTS-design"}


def _format_elements(prefix, count=None):
    """Format array element names (e.g., 'LSTN-01', 'LSTN-02')."""
    if count is None:
        count = _ARRAY_ELEMENT_COUNTS[prefix]
    return [f"{prefix}-{idx:02d}" for idx in range(1, count + 1)]


def _format_all_array_elements():
    """Format all available array elements."""
    return list(
        chain.from_iterable(_format_elements(elem_type) for elem_type in _ARRAY_ELEMENT_TYPES)
    )


def _get_design_model_for_element(array_element_name):
    """Get design model for given array element."""
    if not array_element_name or array_element_name.endswith("-design"):
        return array_element_name
    for prefix, design_model in _TELESCOPE_TYPE_TO_DESIGN_MODEL.items():
        if prefix in array_element_name:
            return design_model
    return None


def _get_site_params(site, site_specific_params_north, site_specific_params_south):
    """Get site-specific parameters based on site name."""
    return site_specific_params_north if site == "North" else site_specific_params_south


def _mock_get_model_parameters_impl(
    site,
    array_element_name,
    collection,
    model_version,
    mock_parameters,
    site_specific_params_north,
    site_specific_params_south,
):
    """Implementation of mock_get_model_parameters."""
    params = dict(mock_parameters)

    # Add SSTS-specific parameters if needed
    if array_element_name and "SSTS" in array_element_name:
        params.update(
            {
                "effective_focal_length": {
                    "value": 2.15191,
                    "parameter_version": "1.0.0",
                    "type": "float64",
                    "unit": "m",
                    "file": False,
                    "model_parameter_schema_version": "1.0.0",
                },
                "mirror_focal_length": {
                    "value": 2.15,
                    "parameter_version": "1.0.0",
                    "type": "float64",
                    "unit": "m",
                    "file": False,
                    "model_parameter_schema_version": "1.0.0",
                },
            }
        )

    # Apply site-specific overrides
    site_params = _get_site_params(site, site_specific_params_north, site_specific_params_south)
    params.update(site_params)
    return params


def _mock_get_model_parameter_impl(
    parameter,
    site,
    array_element_name,
    parameter_version,
    model_version,
    mock_parameters,
    site_specific_params_north,
    site_specific_params_south,
):
    """Implementation of mock_get_model_parameter."""
    if model_version is not None and isinstance(model_version, list):
        raise ValueError("Only one model version can be passed to get_model_parameter, not a list.")

    params = dict(mock_parameters)
    site_params = _get_site_params(site, site_specific_params_north, site_specific_params_south)
    params.update(site_params)

    if parameter in params:
        param_data = params[parameter]
        if parameter_version is None or param_data.get("parameter_version") == parameter_version:
            return param_data

    raise ValueError(f"Parameter {parameter} with version {parameter_version} not found")


def _mock_export_model_files(*args, **kwargs):
    """Mock export_model_files (no file I/O)."""
    return {}


def _mock_get_array_elements_of_type(array_element_type, all_elements):
    """Filter array elements by type prefix."""
    return [elem for elem in all_elements if elem.startswith(array_element_type)]


@pytest.fixture
def mock_model_reader():
    """
    Mock source-neutral model reader for unit tests.

    Provides common mock behaviors without external model sources.
    Returns a MagicMock configured with typical model-reader methods.
    """
    # Load mock data from JSON files
    mock_parameters = _apply_mock_param_defaults(_load_model_source_json("mock_parameters.json"))
    mock_sim_config_params = _apply_mock_param_defaults(
        _load_model_source_json("mock_sim_config_params.json")
    )
    site_specific_params_north = _apply_mock_param_defaults(
        _load_model_source_json("site_params_north.json")
    )
    site_specific_params_south = _apply_mock_param_defaults(
        _load_model_source_json("site_params_south.json")
    )

    # Create closures for mock functions with captured data
    def mock_get_model_parameters(site, array_element_name, collection, model_version, **kwargs):
        return _mock_get_model_parameters_impl(
            site,
            array_element_name,
            collection,
            model_version,
            mock_parameters,
            site_specific_params_north,
            site_specific_params_south,
        )

    def mock_get_model_parameter(
        parameter, site, array_element_name, parameter_version=None, model_version=None, **kwargs
    ):
        return _mock_get_model_parameter_impl(
            parameter,
            site,
            array_element_name,
            parameter_version,
            model_version,
            mock_parameters,
            site_specific_params_north,
            site_specific_params_south,
        )

    def mock_get_design_model(
        model_version, array_element_name=None, collection="telescopes", **kwargs
    ):
        return _get_design_model_for_element(array_element_name)

    # Pre-format all array elements
    all_array_elements = _format_all_array_elements()

    def mock_get_array_elements_of_type(
        array_element_type, model_version=None, collection=None, **kwargs
    ):
        return _mock_get_array_elements_of_type(array_element_type, all_array_elements)

    # Configure the source-neutral reader
    model_source = MagicMock()
    model_source.is_configured.return_value = True
    model_source.get_design_model.side_effect = mock_get_design_model
    model_source.get_model_parameters.side_effect = mock_get_model_parameters
    model_source.get_model_parameter.side_effect = mock_get_model_parameter
    model_source.get_model_parameters_for_all_model_versions.return_value = {}
    model_source.get_model_versions.return_value = ["6.0.2", "5.0.0"]
    model_source.get_array_elements.return_value = _format_elements("LSTN", 1) + list(
        chain.from_iterable(_format_elements(t) for t in ["LSTS", "MSTN", "MSTS", "SSTS"])
    )
    model_source.get_simulation_configuration_parameters.return_value = mock_sim_config_params
    model_source.get_array_elements_of_type.side_effect = mock_get_array_elements_of_type
    model_source.export_model_files.side_effect = _mock_export_model_files
    model_source.export_model_file.return_value = None
    return model_source


@pytest.fixture
def model_version():
    """Simulation model version used in tests."""
    return "6.0.2"


@pytest.fixture
def model_version_prod5():
    """Simulation model version used in tests."""
    return "5.0.0"


@pytest.fixture
def array_model_north(run_context, model_version):
    """Array model for North site."""
    return ArrayModel(
        label="test-lst-array",
        site="North",
        layout_name="test_layout",
        model_version=model_version,
        context=run_context,
    )


@pytest.fixture
def array_model_south(run_context, model_version):
    """Array model for South site."""
    return ArrayModel(
        label="test-lst-array",
        site="South",
        layout_name="test_layout",
        model_version=model_version,
        context=run_context,
    )


@pytest.fixture
def site_model_south(model_version, run_context):
    """Site model for South site."""
    return SiteModel(
        site="South",
        label="site-south",
        model_version=model_version,
        context=run_context,
    )


@pytest.fixture
def site_model_north(model_version, run_context):
    """Site model for North site."""
    return SiteModel(
        site="North",
        label="site-north",
        model_version=model_version,
        context=run_context,
    )


@pytest.fixture
def transmission_profile():
    """Atmospheric profile for transmission tests."""
    return "".join(
        f"{h} {1.2e-3 * math.exp(-h / 8)} {1000 * math.exp(-h / 8)} "
        f"{2.8e-4 * math.exp(-h / 8)} 270 800 0.0\n"
        for h in range(100)
    )


@pytest.fixture
def transmission_parameters():
    """Build the single-mirror telescope used for transmission tests."""

    def record(value, unit=None, file=False):
        return {
            "value": value,
            "unit": unit,
            "type": "float64",
            "file": file,
            "parameter_version": "1.0.0",
            "model_parameter_schema_version": "1.0.0",
        }

    def build(directory, telescope_transmission):
        (directory / "mirrors.dat").write_text("0.0 0.0 120.0 0.0 0 0.0\n", encoding="utf-8")
        records = {
            "array_element_position_utm": record([1.0, 2.0, 2050.0], "m"),
            "telescope_transmission": record(telescope_transmission),
            "camera_body_diameter": record(0.0, "cm"),
            "camera_body_shape": record(2),
            "camera_depth": record(0.0, "cm"),
            "camera_transmission": record(1.0),
            "focal_length": record(1600.0, "cm"),
            "mirror_class": record(0),
            "mirror_offset": record(0.0, "cm"),
            "dish_shape_length": record(3200.0, "cm"),
            "parabolic_dish": record(False),
            "mirror_focal_length": record(0.0, "cm"),
            "mirror_list": record("mirrors.dat", file=True),
            "focus_offset": record([0.0, 0.0, 0.0, 0.0], ["cm", "deg", "null", "null"]),
            "mirror_reflection_random_angle": record([0.0, 0.0, 0.0], ["deg", None, "deg"]),
        }
        for name, item in records.items():
            item["parameter"] = name
        return records

    return build


@pytest.fixture
def telescope_model_lst(model_version, run_context):
    """Telescope model LST North."""
    return TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=model_version,
        label="test-telescope-model-lst",
        context=run_context,
    )


@pytest.fixture
def telescope_model_mst(model_version, run_context):
    """Telescope model MST FlashCam."""
    return TelescopeModel(
        site="South",
        telescope_name="MSTx-FlashCam",
        model_version=model_version,
        label="test-telescope-model-mst",
        context=run_context,
    )


@pytest.fixture
def telescope_model_sst(model_version, run_context):
    """Telescope model SST South."""
    return TelescopeModel(
        site="South",
        telescope_name="SSTS-design",
        model_version=model_version,
        label="test-telescope-model-sst",
        context=run_context,
    )


@pytest.fixture
def corsika_config_data(model_version):
    """Corsika configuration data (as given by CorsikaConfig)."""
    return {
        "showers_per_run": 100,
        "run_number_offset": 0,
        "run_number": 1,
        "event_number_first_shower": 1,
        "zenith_angle": 20 * u.deg,
        "azimuth_angle": 0.0 * u.deg,
        "view_cone": (0.0 * u.deg, 10.0 * u.deg),
        "energy_range": (10.0 * u.GeV, 10.0 * u.TeV),
        "eslope": -2,
        "core_scatter": (10, 1400.0 * u.m),
        "primary": "proton",
        "primary_id_type": "common_name",
        "correct_for_b_field_alignment": True,
        "model_version": model_version,
    }


@pytest.fixture
def corsika_config_mock_array_model(corsika_config_data, model_version, run_context):
    """Corsika configuration object (using array model South)."""
    array_model = mock.MagicMock()
    array_model.layout_name = "test_layout"
    array_model.corsika_config.primary = "proton"
    array_model.site_model = mock.MagicMock()
    array_model.site_model._parameters = {
        "geomag_rotation": -4.533,
        "geomag_horizontal": 20.0,
        "geomag_vertical": -23.0,
        "corsika_observation_level": 2200.0,
    }
    array_model.model_version = model_version

    # Define get_parameter_value() to behave as expected
    def mock_get_parameter_value(par_name):
        return array_model.site_model._parameters[par_name]

    # Set the mock behavior
    array_model.site_model.get_parameter_value.side_effect = mock_get_parameter_value

    def mock_get_parameter_value_with_unit(par_name):
        if par_name == "corsika_observation_level":
            return 2200.0 * u.m
        # Other parameters use the mock's return_value, as set by individual tests
        return mock.DEFAULT

    array_model.site_model.get_parameter_value_with_unit.side_effect = (
        mock_get_parameter_value_with_unit
    )
    # Site model writer: supplies the atmospheric profile file name for the SITE PARAMETERS block
    # and absorbs the atmospheric transmission export (no file I/O in these unit tests)
    site_model_writer = mock.MagicMock()
    site_model_writer.get_atmospheric_profile_file_name.return_value = "atmprof_south.dat"
    array_model.site_model.configuration_writers = {"sim_telarray": site_model_writer}
    # Array model writer: nothing exported yet (NSB settings may be set on first export)
    array_model.configuration_writers = {
        "sim_telarray": mock.MagicMock(
            telescope_model_files_exported=False,
            array_model_file_exported=False,
            nsb_settings=None,
        )
    }

    corsika_params_from_repository = {
        "corsika_iact_max_bunches": {"value": 1000000, "unit": None},
        "corsika_cherenkov_photon_bunch_size": {"value": 5.0, "unit": None},
        "corsika_cherenkov_photon_wavelength_range": {
            "value": [240.0, 1000.0],
            "unit": "nm",
        },
        "corsika_first_interaction_height": {"value": 0.0, "unit": "cm"},
        "corsika_particle_kinetic_energy_cutoff": {
            "value": [0.3, 0.1, 0.020, 0.020],
            "unit": "GeV",
        },
        "corsika_longitudinal_shower_development": {"value": 20.0, "unit": "g/cm2"},
        "corsika_iact_split_auto": {"value": 15000000, "unit": None},
        "corsika_starting_grammage": {"value": 0.0, "unit": "g/cm2"},
        "corsika_iact_io_buffer": {"value": 800, "unit": "MB"},
    }

    run_context = run_context.replace(args=corsika_config_data)
    array_model.context = run_context
    array_model.site_model.get_simulation_software_parameters.return_value = (
        corsika_params_from_repository
    )
    corsika_config = CorsikaConfig(
        array_model=array_model, run_number=1, label="test-corsika-config", context=run_context
    )

    corsika_config.array_model.site = "South"
    return corsika_config


@pytest.fixture
def corsika_stage_mock_array_model(corsika_config_mock_array_model, run_context):
    corsika_root = Path(run_context.software.corsika_root)
    corsika_executable = corsika_root / "corsika"
    curved_executable = corsika_root / "corsika_curved"
    for executable in (corsika_executable, curved_executable):
        executable.touch()
        executable.chmod(0o755)
    from simtools.corsika.build_options import CorsikaBuildVariant

    software = SimpleNamespace(
        corsika_root=corsika_root,
        corsika_path=corsika_root,
        corsika_build_variants=(
            CorsikaBuildVariant("corsika", "config", "flat", "qgs3", "urqmd"),
            CorsikaBuildVariant("corsika_curved", "config", "curved", "qgs3", "urqmd"),
        ),
        corsika_flat_executable=corsika_executable,
        corsika_interaction_models=("qgs3", "urqmd"),
        sim_telarray_path=Path(run_context.software.sim_telarray_root),
        he_interaction="qgs3",
        le_interaction="urqmd",
    )
    run_context = run_context.replace(software=software)
    return CorsikaStage(
        corsika_config_mock_array_model,
        label="test-corsika-runner",
        context=run_context,
    )


@pytest.fixture
def file_has_text():
    """Check if a file contains a specific text."""

    def wrapper(file, text):
        try:
            with (
                open(file, "rb", 0) as string_file,
                mmap.mmap(string_file.fileno(), 0, access=mmap.ACCESS_READ) as text_file_input,
            ):
                re_search_1 = re.compile(f"{text}".encode())
                search_result_1 = re_search_1.search(text_file_input)
                if search_result_1 is None:
                    return False

                return True
        except FileNotFoundError:
            return False
        except ValueError:
            return False

    return wrapper


@pytest.fixture
def safe_tar_open():
    """Fixture returning a context manager to open tar files safely in tests.

    Archives are created/read from controlled test inputs; no extraction to filesystem occurs.
    """

    @contextmanager
    def _open(path, mode):
        with tarfile.open(path, mode) as tar:  # NOSONAR
            yield tar

    return _open


@pytest.fixture
def simple_test_file(tmp_test_directory):
    """Create a simple test file with known content."""
    test_file_path = Path(tmp_test_directory) / "test_file.txt"
    test_file_path.write_text("This is a simple test file.\nContains multiple lines.\nEnd of file.")
    return str(test_file_path)


@pytest.fixture
def simtel_spe_test_file(tmp_test_directory):
    """Create a minimal sim_telarray single-photoelectron table."""
    test_file_path = Path(tmp_test_directory) / "spe.dat"
    test_file_path.write_text(
        "# Norm_spe processing of single-p.e. response.\n0.0 0.1 0.2\n1.0 0.2 0.3\n2.0 0.3 0.4\n",
        encoding="utf-8",
    )
    return test_file_path


@pytest.fixture
def simtel_mirror_list_test_file(tmp_test_directory):
    """Create a minimal sim_telarray mirror-list table."""
    test_file_path = Path(tmp_test_directory) / "mirror_list.dat"
    test_file_path.write_text(
        "1022.49 -462.00 100.0 2800.0 1 0.0 #% id=198\n",
        encoding="utf-8",
    )
    return test_file_path


@pytest.fixture
def make_git_repository():
    """Return a factory creating a one-commit Git repository from a mapping of file contents."""

    def _make(root, files):
        root = Path(root)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        for relative, content in files.items():
            file_path = root / relative
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(content)
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
        subprocess.run(
            ["git", "-C", str(root), *identity, "commit", "-qm", "fixture"],
            check=True,
        )
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
        return root, commit.strip()

    return _make


@pytest.fixture
def write_optics():
    """Write east and north ray-tracing scans using convertible units."""

    def write(path, offsets, scale=1.0, *, on_axis=True):
        points = [(0.0, 0.0)] if on_axis else []
        points.extend((x, 0.0) for x in offsets)
        points.extend((0.0, y) for y in offsets)
        x, y = np.array(points).reshape(-1, 2).T
        angle = np.hypot(x, y)
        table = QTable(
            {
                "off_x": (x * u.deg).to(u.arcmin),
                "off_y": y * u.deg,
                "psf_cm": (scale * (10.0 + 2.0 * angle) * u.cm).to(u.mm),
                "eff_area": (100.0 - 10.0 * angle) * u.m**2,
                "eff_flen": ((1000.0 + angle) * u.cm).to(u.m),
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write(path, format="ascii.ecsv", overwrite=True)
        return path

    return write
