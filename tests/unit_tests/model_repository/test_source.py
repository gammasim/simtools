"""Unit tests for the simulation model source configured from the environment."""

import json
from pathlib import Path

import pytest

from simtools.model_repository import dependency_versions, source
from simtools.model_repository.repository import ModelRepository


@pytest.fixture
def clean_environment(monkeypatch):
    """Unset all simulation-model source variables."""
    for name in (source.MODELS_PATH, source.MODELS_GIT_PATH, source.MODELS_GIT_REVISION):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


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


def test_source_config_is_none_without_environment(clean_environment):
    assert source.source_config_from_environment() is None


def test_source_config_from_path(clean_environment, tmp_test_directory):
    clean_environment.setenv(source.MODELS_PATH, str(tmp_test_directory))

    assert source.source_config_from_environment() == {"path": str(tmp_test_directory)}


def test_source_config_from_git_uses_catalog_revision_by_default(
    clean_environment, tmp_test_directory
):
    clean_environment.setenv(source.MODELS_GIT_PATH, str(tmp_test_directory))
    expected_revision = dependency_versions.model_repository_revision(
        dependency_versions.load_dependency_catalog()
    )

    assert source.source_config_from_environment() == {
        "repository": str(tmp_test_directory),
        "revision": expected_revision,
    }


def test_source_config_from_git_with_explicit_revision(clean_environment, tmp_test_directory):
    clean_environment.setenv(source.MODELS_GIT_PATH, str(tmp_test_directory))
    clean_environment.setenv(source.MODELS_GIT_REVISION, "abc123")

    assert source.source_config_from_environment() == {
        "repository": str(tmp_test_directory),
        "revision": "abc123",
    }


def test_source_config_rejects_path_and_git_together(clean_environment, tmp_test_directory):
    clean_environment.setenv(source.MODELS_PATH, str(tmp_test_directory))
    clean_environment.setenv(source.MODELS_GIT_PATH, str(tmp_test_directory))

    with pytest.raises(ValueError, match="cannot be set together"):
        source.source_config_from_environment()


def test_repository_from_source_config_reads_directory(model_path):
    repository = source.repository_from_source_config({"path": str(model_path)})

    assert isinstance(repository, ModelRepository)
    assert repository.model_versions() == ["8.0.0"]


def test_repository_from_source_config_is_cached(model_path):
    first = source.repository_from_source_config({"path": str(model_path)})
    second = source.repository_from_source_config({"path": str(model_path)})

    assert first is second


def test_repository_from_source_config_reads_git(tmp_test_directory, make_git_repository):
    git_root, commit = make_git_repository(
        Path(tmp_test_directory) / "git-models",
        {"simulation-models/productions/1.0.0/global.json": b"{}"},
    )
    source_config = {"repository": str(git_root), "revision": commit}

    repository = source.repository_from_source_config(source_config)

    assert repository.source_config == source_config
    assert repository.model_versions() == ["1.0.0"]


def test_repository_from_environment(clean_environment, model_path):
    clean_environment.setenv(source.MODELS_PATH, str(model_path))

    repository = source.repository_from_environment()

    assert repository.model_versions() == ["8.0.0"]


def test_repository_from_environment_requires_configuration(clean_environment):
    with pytest.raises(ValueError, match="No simulation model configured"):
        source.repository_from_environment()
