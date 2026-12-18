"""Tests for the application model-repository factory."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from simtools.application.model_reader import (
    create_model_reader,
    create_model_reader_from_configuration,
    create_model_reader_from_source_config,
)
from simtools.model_repository import source
from simtools.model_repository.repository import ModelRepository


@pytest.fixture
def model_path(tmp_test_directory):
    """Return a minimal simulation-model checkout generated in the test directory."""
    root = Path(tmp_test_directory) / "models"
    (root / "simulation-models" / "model_parameters").mkdir(parents=True)
    productions = root / "simulation-models" / "productions" / "8.0.0"
    productions.mkdir(parents=True)
    table = {"production_table_name": "LSTN-01", "model_version": "8.0.0", "parameters": {}}
    (productions / "LSTN-01.json").write_text(json.dumps(table), encoding="utf-8")
    return root


def test_create_model_reader_uses_filesystem_path(model_path):
    """A repository path selects the filesystem source."""
    reader = create_model_reader(simulation_models_path=model_path)

    assert isinstance(reader, ModelRepository)
    assert reader.source_config == {"path": str(model_path.resolve())}


def test_create_model_reader_uses_environment_path(monkeypatch, model_path):
    """Without explicit arguments the environment path is used."""
    monkeypatch.setenv(source.MODELS_PATH, str(model_path))
    monkeypatch.delenv(source.MODELS_GIT_PATH, raising=False)

    reader = create_model_reader()

    assert reader.source_config == {"path": str(model_path.resolve())}


def test_create_model_reader_without_any_source_raises(monkeypatch):
    """Without arguments or environment settings no repository can be created."""
    monkeypatch.delenv(source.MODELS_PATH, raising=False)
    monkeypatch.delenv(source.MODELS_GIT_PATH, raising=False)

    with pytest.raises(ValueError, match="No simulation model configured"):
        create_model_reader()


def test_create_model_reader_rejects_conflicting_environment_sources(monkeypatch):
    """Filesystem and Git environment sources cannot be set together."""
    monkeypatch.setenv(source.MODELS_PATH, "/models")
    monkeypatch.setenv(source.MODELS_GIT_PATH, "/models.git")

    with pytest.raises(ValueError, match="cannot be set together"):
        create_model_reader()


def test_create_model_reader_selects_git_source(mocker, tmp_test_directory):
    """A Git path with an explicit revision selects the Git source."""
    git_path = Path(tmp_test_directory) / "models.git"
    from_git = mocker.patch.object(ModelRepository, "from_git", return_value="repository")

    reader = create_model_reader(
        simulation_models_git_path=git_path, simulation_models_git_revision="v1"
    )

    assert reader == "repository"
    from_git.assert_called_once_with(git_path, "v1")


def test_create_model_reader_uses_passed_revision_with_environment_git_path(monkeypatch, mocker):
    """A passed revision takes precedence over the environment revision."""
    from_git = mocker.patch.object(ModelRepository, "from_git", return_value="repository")
    monkeypatch.delenv(source.MODELS_PATH, raising=False)
    monkeypatch.setenv(source.MODELS_GIT_PATH, "/models.git")
    monkeypatch.setenv(source.MODELS_GIT_REVISION, "environment-revision")

    assert create_model_reader(simulation_models_git_revision="a" * 40) == "repository"

    from_git.assert_called_once_with("/models.git", "a" * 40)


def test_create_model_reader_uses_catalog_git_revision(mocker, tmp_test_directory):
    """Without a revision the model-repository catalog revision is used."""
    git_path = Path(tmp_test_directory) / "models.git"
    mocker.patch(
        "simtools.application.model_reader.dependency_versions.load_dependency_catalog",
        return_value={},
    )
    mocker.patch(
        "simtools.application.model_reader.dependency_versions.model_repository_revision",
        return_value="8.0.0",
    )
    from_git = mocker.patch.object(ModelRepository, "from_git", return_value="repository")

    create_model_reader(simulation_models_git_path=git_path)

    from_git.assert_called_once_with(git_path, "8.0.0")


def test_create_model_reader_rejects_catalog_without_git_revision(mocker, tmp_test_directory):
    """A Git source needs a revision from the argument or the catalog."""
    mocker.patch(
        "simtools.application.model_reader.dependency_versions.load_dependency_catalog",
        return_value={},
    )
    mocker.patch(
        "simtools.application.model_reader.dependency_versions.model_repository_revision",
        return_value=None,
    )

    with pytest.raises(ValueError, match="revision is required"):
        create_model_reader(simulation_models_git_path=Path(tmp_test_directory))


def test_create_model_reader_rejects_two_repository_sources(tmp_test_directory, model_path):
    """Filesystem and Git sources cannot be given together."""
    with pytest.raises(ValueError, match="cannot be configured together"):
        create_model_reader(
            simulation_models_path=model_path,
            simulation_models_git_path=Path(tmp_test_directory),
        )


def test_create_model_reader_from_configuration_forwards_source_options(mocker):
    """Configuration keys are forwarded to the factory."""
    create = mocker.patch(
        "simtools.application.model_reader.create_model_reader", return_value="repository"
    )

    reader = create_model_reader_from_configuration(
        {
            "simulation_models_path": "/models",
            "simulation_models_git_path": None,
            "simulation_models_git_revision": None,
        }
    )

    assert reader == "repository"
    create.assert_called_once_with(
        simulation_models_path="/models",
        simulation_models_git_path=None,
        simulation_models_git_revision=None,
    )


def test_create_model_reader_from_source_config_uses_filesystem_path(model_path):
    """A serialized filesystem source is reopened."""
    reader = create_model_reader_from_source_config({"path": str(model_path)})

    assert isinstance(reader, ModelRepository)
    assert reader.source_config == {"path": str(model_path.resolve())}


def test_create_model_reader_from_source_config_reopens_git_revision(mocker):
    """A serialized Git source is reopened at its revision."""
    from_git = mocker.patch.object(ModelRepository, "from_git", return_value=Mock())

    create_model_reader_from_source_config({"repository": "/models.git", "revision": "v1"})

    from_git.assert_called_once_with("/models.git", "v1")
