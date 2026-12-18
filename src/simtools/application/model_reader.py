"""Construct the simulation-model repository for applications.

Source selection, in order:

1. A filesystem path (``simulation_models_path``) or a local Git repository
   (``simulation_models_git_path`` with an optional revision) given explicitly (CLI or
   configuration file). Both cannot be given together.
2. Otherwise the environment: ``SIMTOOLS_SIMULATION_MODELS_PATH`` or
   ``SIMTOOLS_SIMULATION_MODELS_GIT_PATH`` (see ``simtools.model_repository.source``).
"""

import os

from simtools.model_repository import dependency_versions, source
from simtools.model_repository.repository import ModelRepository


def create_model_reader(
    simulation_models_path=None,
    simulation_models_git_path=None,
    simulation_models_git_revision=None,
):
    """Create the simulation-model repository from explicit or environment settings.

    Parameters
    ----------
    simulation_models_path : str or Path, optional
        Root of a checked-out simulation-model repository.
    simulation_models_git_path : str or Path, optional
        Local normal, bare, or mirror Git repository.
    simulation_models_git_revision : str, optional
        Git tag, ref, or commit. The model-repository catalog ref is used when
        the Git path is set and this value is omitted.

    Returns
    -------
    ModelRepository
        Repository backed by the selected source.

    Raises
    ------
    ValueError
        If both a filesystem and a Git source are given, if no revision is available for
        a Git source, or if no source is configured at all.
    """
    if simulation_models_path and simulation_models_git_path:
        raise ValueError(
            "Filesystem and Git simulation-model sources cannot be configured together."
        )

    if simulation_models_path:
        return ModelRepository.from_files(simulation_models_path)

    if simulation_models_git_path:
        revision = simulation_models_git_revision or dependency_versions.model_repository_revision(
            dependency_versions.load_dependency_catalog()
        )
        if not revision:
            raise ValueError("A Git simulation-model revision is required.")
        return ModelRepository.from_git(simulation_models_git_path, revision)

    environment_git_path = os.getenv(source.MODELS_GIT_PATH)
    if (
        simulation_models_git_revision
        and environment_git_path
        and not os.getenv(source.MODELS_PATH)
    ):
        return ModelRepository.from_git(environment_git_path, simulation_models_git_revision)

    return source.repository_from_environment()


def create_model_reader_from_configuration(configuration):
    """Create the simulation-model repository from an application or test configuration.

    Parameters
    ----------
    configuration : dict
        Mapping that may contain ``simulation_models_path``, ``simulation_models_git_path``
        and ``simulation_models_git_revision``.

    Returns
    -------
    ModelRepository
        Repository selected by the supplied source options or the environment.
    """
    return create_model_reader(
        simulation_models_path=configuration.get("simulation_models_path"),
        simulation_models_git_path=configuration.get("simulation_models_git_path"),
        simulation_models_git_revision=configuration.get("simulation_models_git_revision"),
    )


def create_model_reader_from_source_config(source_config):
    """Recreate the simulation-model repository from a worker-serializable source configuration.

    Parameters
    ----------
    source_config : dict
        Configuration returned by ``ModelRepository.source_config``.

    Returns
    -------
    ModelRepository
        Repository backed by the configured source.
    """
    return source.repository_from_source_config(source_config)
