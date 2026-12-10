"""Simulation-model fixtures for integration tests of model-dependent modules.

Tests moved here from the unit-test suite need real model values from the configured
simulation-model repository. The fixtures skip when no repository is configured.
"""

from pathlib import Path

import pytest

from simtools.application.model_reader import create_model_reader_from_configuration
from simtools.io.output_paths import OutputPaths
from simtools.model.telescope_model import TelescopeModel
from simtools.runtime.context import RunContext, SimulationSoftware
from simtools.testing import options


def _model_source_configuration(request, simtools_root_path):
    """Return the configured filesystem or Git model source."""
    configured = options.get_mirrored_option(request.config, "simulation_models_path")
    if configured:
        path = Path(configured)
        path = path if path.is_absolute() else Path(simtools_root_path) / path
        return {"simulation_models_path": path} if path.is_dir() else None

    git_path = options.get_mirrored_option(request.config, "simulation_models_git_path")
    if git_path:
        git_path = Path(git_path)
        git_path = git_path if git_path.is_absolute() else Path(simtools_root_path) / git_path
        return {
            "simulation_models_git_path": git_path,
            "simulation_models_git_revision": options.get_mirrored_option(
                request.config, "simulation_models_git_revision"
            )
            or "HEAD",
        }

    path = Path(simtools_root_path).parent / "simulation-models"
    return {"simulation_models_path": path} if path.is_dir() else None


@pytest.fixture
def model_version():
    """Simulation model version used in tests."""
    return "8.0.0"


@pytest.fixture
def model_repository(request, simtools_root_path):
    """Return the configured simulation-model repository."""
    configuration = _model_source_configuration(request, simtools_root_path)
    if configuration is None:
        pytest.skip("No simulation-model repository is configured")
    return create_model_reader_from_configuration(configuration)


@pytest.fixture
def run_context(tmp_test_directory, model_repository):
    """Return an explicit run context backed by the configured simulation model."""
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


__all__ = [
    "model_repository",
    "model_version",
    "run_context",
    "telescope_model_lst",
    "telescope_model_mst",
    "telescope_model_sst",
]
