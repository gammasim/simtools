"""Common fixtures for unit tests."""

import importlib
import io
import logging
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
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import pytest
from astropy import units as u
from astropy.table import QTable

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
from simtools.model.site_model import SiteModel
from simtools.model.telescope_model import TelescopeModel
from simtools.model_repository.bundle import Bundle
from simtools.runners.corsika_stage import CorsikaStage
from simtools.runtime.context import RunContext, SimulationSoftware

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


def _obdeect_has_bundle_api():
    """Return whether the installed obdeect provides the model-bundle API simtools uses."""
    try:
        importlib.import_module("obdeect.camera.bundle")
        ray_tracing = importlib.import_module("obdeect.ray_tracing")
    except ImportError:
        return False
    return hasattr(ray_tracing, "optical_model_from_bundle")


OBDEECT_BUNDLE_API = _obdeect_has_bundle_api()
OBDEECT_BUNDLE_MODULES = (
    "applications/test_derive_flasher_dc_relative_photons.py",
    "camera/backends/obdeect/test_backend.py",
    "camera/backends/test_interface.py",
    "ray_tracing/backends/test_obdeect.py",
    "runners/test_camera_stage.py",
    "runners/test_flasher_dc_photons.py",
    "simulation_software/test_flasher_stream.py",
)
OBDEECT_SKIP_REASON = "installed obdeect lacks the model-bundle API (obdeect.camera.bundle)"


def pytest_ignore_collect(collection_path, config):  # pylint: disable=unused-argument
    """Do not collect modules that import the obdeect model-bundle API when it is missing."""
    if OBDEECT_BUNDLE_API:
        return None
    return str(collection_path).endswith(OBDEECT_BUNDLE_MODULES) or None


def pytest_report_header(config):  # pylint: disable=unused-argument
    """State in the report header when obdeect-dependent tests are not run."""
    if OBDEECT_BUNDLE_API:
        return None
    return f"obdeect tests not run: {OBDEECT_SKIP_REASON}"


def pytest_collection_modifyitems(config, items):  # pylint: disable=unused-argument
    """Skip tests marked requires_obdeect_bundle when the obdeect bundle API is missing."""
    if OBDEECT_BUNDLE_API:
        return
    skip = pytest.mark.skip(reason=OBDEECT_SKIP_REASON)
    for item in items:
        if "requires_obdeect_bundle" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def command_runner(mocker):
    """Record execution-layer command calls without invoking external programs."""
    runner = mocker.patch("simtools.job_execution.execution.run_command")
    runner.commands = []
    runner.side_effect = lambda *args, **kwargs: runner.commands.append((args, kwargs))
    return runner


@pytest.fixture(autouse=True)
def _no_stray_mock_directory():
    """Fail the test that writes to a path derived from a mock object."""
    yield
    stray = Path.cwd() / "MagicMock"
    if stray.exists():
        shutil.rmtree(stray, ignore_errors=True)
        pytest.fail("Test created a 'MagicMock' directory (path derived from a mock object)")


@pytest.fixture(autouse=True)
def restore_environment():
    """Undo environment changes of a test (e.g. a ``.env`` file loaded while parsing arguments)."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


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
def run_context(tmp_test_directory, model_repository):
    """Return an explicit run context backed by the unit-test simulation model."""
    for name in ("output", "model", "corsika", "corsika-tables", "sim_telarray"):
        (Path(tmp_test_directory) / name).mkdir(exist_ok=True)
    sim_telarray_bin = Path(tmp_test_directory) / "sim_telarray" / "bin"
    sim_telarray_bin.mkdir(exist_ok=True)
    sim_telarray_executable = sim_telarray_bin / "sim_telarray"
    sim_telarray_executable.touch()
    sim_telarray_executable.chmod(0o755)
    context = RunContext.from_arguments(
        {},
        model_reader=model_repository,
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


_TEST_MODEL_VERSION = "8.0.0"


def _quantity(value, unit):
    """Return a model quantity record value."""
    return {"value": value, "unit": unit}


def _test_record(owner, value):
    """Return a model record of a value."""
    return {
        "value": value,
        "parameter_version": "1.0.0",
        "owner": owner,
        "schema_version": "1.0.0",
    }


def _test_bundle(name, parameters, design=None, assets=None):
    """Return an in-memory bundle of the given records and text assets."""
    assets = {} if assets is None else assets
    return Bundle(
        model_version=_TEST_MODEL_VERSION,
        instrument=name,
        parameters={path: _test_record(name, value) for path, value in parameters.items()},
        read_asset=lambda relative: assets[relative].encode("utf-8"),
        design=design,
    )


_TEST_SITE_PARAMETERS = {
    "OBS-North": {
        "array.location": {
            "coordinate_system": {"value": "EPSG:32628"},
            "frame": "site",
            "observation_level": _quantity(2156.0, "m"),
            "reference_point": {
                "altitude": _quantity(2177.0, "m"),
                "frame": "site",
                "latitude": _quantity(28.7621661, "deg"),
                "longitude": _quantity(-17.8920302, "deg"),
                "utm_east": _quantity(217608.975, "m"),
                "utm_north": _quantity(3185067.275, "m"),
            },
        },
    },
    "OBS-South": {
        "array.location": {
            "coordinate_system": {"value": "EPSG:32719"},
            "frame": "site",
            "observation_level": _quantity(2200.0, "m"),
            "reference_point": {
                "altitude": _quantity(2177.0, "m"),
                "frame": "site",
                "latitude": _quantity(-25.8948, "deg"),
                "longitude": _quantity(-70.3131, "deg"),
                "utm_east": _quantity(400000.0, "m"),
                "utm_north": _quantity(7135000.0, "m"),
            },
        },
        "conditions.geomagnetic_field": {
            "frame": "site",
            "horizontal": _quantity(20.0, "uT"),
            "vertical": _quantity(-23.0, "uT"),
            "direction": _quantity(-4.533, "deg"),
        },
    },
}

_TEST_GLOBAL_PARAMETERS = {
    "physics.cherenkov_photon_wavelength_range": {
        "minimum": _quantity(240.0, "nm"),
        "maximum": _quantity(1000.0, "nm"),
    },
    "physics.first_interaction_height": _quantity(0.0, "cm"),
    "physics.particle_kinetic_energy_cutoff": {
        "hadrons": _quantity(0.3, "GeV"),
        "muons": _quantity(0.1, "GeV"),
        "electrons": _quantity(0.020, "GeV"),
        "photons": _quantity(0.020, "GeV"),
    },
    "physics.starting_grammage": _quantity(0.0, "g/cm2"),
    "software.corsika.cherenkov_photon_bunch_size": {"value": 5.0, "unit": None},
    "software.corsika.iact_io_buffer": _quantity(800, "MB"),
    "software.corsika.iact_max_bunches": {"value": 1000000, "unit": None},
    "software.corsika.iact_split_auto": {"value": 15000000, "unit": None},
    "software.corsika.longitudinal_shower_development": _quantity(20.0, "g/cm2"),
}

_TEST_ELEMENT_SITES = {
    "LSTN-01": "OBS-North",
    "MSTx-FlashCam": "OBS-South",
    "SSTS-design": "OBS-South",
}


def ecsv_text(columns):
    """
    Return the ECSV text of a small table.

    Parameters
    ----------
    columns : dict
        ``{name: (unit or None, values)}``.
    """
    table = QTable()
    for name, (unit, values) in columns.items():
        table[name] = u.Quantity(values, unit) if unit else list(values)
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue()


_TEST_SITE_ASSETS = {
    "atmosphere_profile.ecsv": ecsv_text(
        {
            "altitude": ("km", [0.0, 5.0, 10.0]),
            "density": ("g / cm3", [1.2e-3, 7.4e-4, 4.1e-4]),
            "thickness": ("g / cm2", [1030.0, 560.0, 260.0]),
            "refractive_index": (None, [2.8e-4, 1.7e-4, 9.0e-5]),
            "temperature": ("K", [290.0, 255.0, 223.0]),
            "pressure": ("mbar", [1013.0, 540.0, 265.0]),
            "water_vapor_partial_pressure": (None, [0.0, 0.0, 0.0]),
        }
    ),
    "atmosphere_transmission.ecsv": ecsv_text(
        {
            "wavelength": ("nm", [300.0, 400.0, 600.0]),
            "altitude": ("km", [2.2, 2.2, 2.2]),
            "extinction": (None, [0.2, 0.1, 0.05]),
        }
    ),
    "night_sky_spectrum.ecsv": ecsv_text(
        {
            "wavelength": ("nm", [300.0, 450.0, 650.0]),
            "differential_photon_rate": ("1 / (nm cm2 ns sr)", [0.0002, 0.0003, 0.0004]),
        }
    ),
}

_TEST_SITE_DEFAULT_RECORDS = {
    "conditions.atmosphere.profile": {"table": "atmosphere_profile.ecsv"},
    "conditions.atmosphere.transmission": {"table": "atmosphere_transmission.ecsv"},
    "conditions.night_sky.reference_brightness": _quantity(2.0e-4, "1 / (ns sr cm2)"),
    "conditions.night_sky.scaling": {"value": 1.0, "unit": None},
    "conditions.night_sky.spectrum": {"table": "night_sky_spectrum.ecsv"},
}


class _TestModelRepository:
    """In-memory model repository for unit tests: a few inline records, no model files."""

    def __init__(self):
        self._assets = {}
        self._bundles = {
            name: _test_bundle(name, parameters)
            for name, parameters in _TEST_SITE_PARAMETERS.items()
        }
        self._bundles["global"] = _test_bundle("global", _TEST_GLOBAL_PARAMETERS)
        self._assets = {}
        for site in _TEST_SITE_PARAMETERS:
            for path, value in _TEST_SITE_DEFAULT_RECORDS.items():
                self.set_record(site, path, value, assets=_TEST_SITE_ASSETS)
        self._bundles["LSTN-design"] = _test_bundle("LSTN-design", {})
        self._bundles["LSTN-01"] = _test_bundle("LSTN-01", {}, design="LSTN-design")
        self._bundles["MSTx-FlashCam"] = _test_bundle("MSTx-FlashCam", {})
        self._bundles["SSTS-design"] = _test_bundle("SSTS-design", {})

    source_config = None

    def model_versions(self):
        """Return the model versions of the test repository."""
        return [_TEST_MODEL_VERSION]

    def site_of(self, model_version, element):
        """Return the site table of a telescope."""
        return _TEST_ELEMENT_SITES[element]

    def bundle(self, model_version, name):
        """Return the in-memory bundle of an element, site or global table."""
        return self._bundles.get(name, _test_bundle(name, {}))

    def set_record(self, name, path, value, assets=None):
        """
        Add or replace one record of an element, site or global table.

        Parameters
        ----------
        name : str
            Production table name (e.g. ``OBS-North``, ``LSTN-01``, ``global``).
        path : str
            Parameter path.
        value : object
            Record value. A table reference is a string key of ``assets``.
        assets : dict, optional
            ``{key: ECSV text}`` of the tables the value refers to.
        """
        bundle = self._bundles.get(name) or _test_bundle(name, {})
        records = {**bundle.parameters, path: _test_record(name, value)}
        self._assets.setdefault(name, {}).update(assets or {})
        self._bundles[name] = Bundle(
            model_version=_TEST_MODEL_VERSION,
            instrument=name,
            parameters=records,
            read_asset=lambda relative, _name=name: self._assets[_name][relative].encode("utf-8"),
            design=bundle.design,
        )

    def production_table(self, model_version, name):
        """Return the production table (design and records) of a table name."""
        bundle = self.bundle(model_version, name)
        return {"design": bundle.design, "parameters": dict(bundle.parameters)}

    def production_table_names(self, model_version):
        """Return the production table names of the test repository."""
        return sorted(self._bundles) if model_version == _TEST_MODEL_VERSION else []


@pytest.fixture
def make_ecsv():
    """Return the helper that builds the ECSV text of a small table."""
    return ecsv_text


@pytest.fixture
def model_repository():
    """Return the in-memory test model repository (no simulation-model files)."""
    return _TestModelRepository()


@pytest.fixture
def model_version():
    """Simulation model version used in tests."""
    return _TEST_MODEL_VERSION


@pytest.fixture
def array_model_north(model_version):
    """Array model for North site (mocked)."""
    return MagicMock(site="North", layout_name="test_layout", model_version=model_version)


@pytest.fixture
def array_model_south(model_version):
    """Array model for South site (mocked)."""
    return MagicMock(site="South", layout_name="test_layout", model_version=model_version)


@pytest.fixture
def site_model_south(model_version, run_context):
    """Site model for South site."""
    return SiteModel(
        site="South", label="site-south", model_version=model_version, context=run_context
    )


@pytest.fixture
def site_model_north(model_version, run_context):
    """Site model for North site."""
    return SiteModel(
        site="North", label="site-north", model_version=model_version, context=run_context
    )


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
def corsika_config_mock_array_model(
    corsika_config_data, model_version, run_context, site_model_south, monkeypatch, tmp_path
):
    """Corsika configuration object with the real South site model of the test repository."""
    array_model = mock.MagicMock()
    array_model.get_config_directory.return_value = tmp_path / "model_config"
    array_model.layout_name = "test_layout"
    array_model.corsika_config.primary = "proton"
    array_model.site_model = site_model_south
    array_model.model_version = model_version
    array_model.configuration_writers = {
        "sim_telarray": mock.MagicMock(
            telescope_model_files_exported=False,
            array_model_file_exported=False,
            nsb_settings=None,
        )
    }

    run_context = run_context.replace(args=corsika_config_data)
    array_model.context = run_context
    corsika_config = CorsikaConfig(
        array_model=array_model, run_number=1, label="test-corsika-config", context=run_context
    )

    corsika_config.array_model.site = "South"
    monkeypatch.setattr(
        "simtools.simtel.simulator_array.get_model_writer",
        lambda model, *args, **kwargs: model.configuration_writers["sim_telarray"],
    )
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
