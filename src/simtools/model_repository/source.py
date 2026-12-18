"""Simulation model source configured from the environment.

Environment variables (one source at most):

- ``SIMTOOLS_SIMULATION_MODELS_PATH``: checkout directory (or ``simulation-models`` directory).
- ``SIMTOOLS_SIMULATION_MODELS_GIT_PATH``: local Git repository, read at
  ``SIMTOOLS_SIMULATION_MODELS_GIT_REVISION`` (default: the model-repository revision of the
  dependency catalog).
"""

import functools
import os

from simtools.model_repository import dependency_versions
from simtools.model_repository.repository import ModelRepository

MODELS_PATH = "SIMTOOLS_SIMULATION_MODELS_PATH"
MODELS_GIT_PATH = "SIMTOOLS_SIMULATION_MODELS_GIT_PATH"
MODELS_GIT_REVISION = "SIMTOOLS_SIMULATION_MODELS_GIT_REVISION"


def source_config_from_environment():
    """Return the serializable source selection from the environment, or None if unset."""
    path = os.getenv(MODELS_PATH)
    git_path = os.getenv(MODELS_GIT_PATH)
    if path and git_path:
        raise ValueError(f"{MODELS_PATH} and {MODELS_GIT_PATH} cannot be set together.")
    if path:
        return {"path": path}
    if git_path:
        revision = os.getenv(MODELS_GIT_REVISION) or dependency_versions.model_repository_revision(
            dependency_versions.load_dependency_catalog()
        )
        if not revision:
            raise ValueError(f"{MODELS_GIT_REVISION} is required with {MODELS_GIT_PATH}.")
        return {"repository": git_path, "revision": revision}
    return None


def repository_from_source_config(source_config):
    """Return the repository of a source selection (cached per selection)."""
    if "path" in source_config:
        return _repository(source_config["path"], None, None)
    return _repository(None, source_config["repository"], source_config["revision"])


def repository_from_environment():
    """Return the repository configured in the environment.

    Raises
    ------
    ValueError
        If no source, or more than one source, is configured.
    """
    source_config = source_config_from_environment()
    if source_config is None:
        raise ValueError(f"No simulation model configured: set {MODELS_PATH} or {MODELS_GIT_PATH}.")
    return repository_from_source_config(source_config)


@functools.cache
def _repository(path, git_path, revision):
    """Return the repository of the given source settings (cached per settings)."""
    if path:
        return ModelRepository.from_files(path)
    return ModelRepository.from_git(git_path, revision)
