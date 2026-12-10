"""Bundles read from the simulation-model storage (requires real model data).

Requires ``SIMTOOLS_SIMULATION_MODELS_PATH`` (checkout directory or ``simulation-models``
directory).
"""

import os

import pytest

from simtools.model_repository.repository import ModelRepository

MODEL_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"

pytestmark = pytest.mark.skipif(
    not os.environ.get(MODEL_PATH_ENV),
    reason=f"requires {MODEL_PATH_ENV}",
)


@pytest.fixture
def model_repository():
    """Return the simulation-model repository configured in the environment."""
    return ModelRepository.from_files(os.environ[MODEL_PATH_ENV])


def test_repository_bundle_reads_assets_from_storage(model_repository):
    bundle = model_repository.bundle("8.0.0", "LSTN-01")

    assert bundle.instrument == "LSTN-01"
    assert bundle.design == "LSTN-design"
    assert len(bundle.table("telescope.optics.primary.segmented.facets")) > 0
