"""Fixtures of the simulation-software tests."""

import os
from pathlib import Path

import pytest

from simtools.io.output_paths import OutputPaths
from simtools.model.telescope_model import TelescopeModel
from simtools.model_repository.repository import ModelRepository
from simtools.runtime.context import RunContext

MODELS_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"


@pytest.fixture
def canonical_telescope(tmp_test_directory):
    """LSTN-01 of model version 7.0.0 of the simulation model repository (optics are compiled)."""
    models_path = os.environ.get(MODELS_ENV)
    if not models_path:
        pytest.skip(f"requires {MODELS_ENV} (simulation model repository)")
    directory = Path(tmp_test_directory) / "model"
    directory.mkdir(exist_ok=True)
    context = RunContext.from_arguments(
        {},
        model_reader=ModelRepository.from_files(models_path),
        paths=OutputPaths(output_path=Path(tmp_test_directory) / "output", model_path=directory),
    )
    return TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version="7.0.0",
        label="canonical-telescope",
        context=context,
    )
