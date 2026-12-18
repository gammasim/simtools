"""Unit tests for selecting the simulation model repository of a model or application."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.model_repository import reader, source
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


def test_explicit_reader_takes_precedence(model_repository, run_context):
    context = SimpleNamespace(model_reader=object())

    assert reader.resolve_model_reader(model_reader=model_repository, context=context) is (
        model_repository
    )


def test_context_reader_is_used_without_explicit_reader(model_repository):
    context = SimpleNamespace(model_reader=model_repository)

    assert reader.resolve_model_reader(context=context) is model_repository


def test_context_without_reader_falls_back_to_environment(clean_environment, model_path):
    clean_environment.setenv(source.MODELS_PATH, str(model_path))
    context = SimpleNamespace(model_reader=None)

    resolved = reader.resolve_model_reader(context=context)

    assert isinstance(resolved, ModelRepository)
    assert resolved.source_config == {"path": str(model_path.resolve())}


def test_environment_path_selects_filesystem_repository(clean_environment, model_path):
    clean_environment.setenv(source.MODELS_PATH, str(model_path))

    resolved = reader.resolve_model_reader()

    assert resolved.model_versions() == ["8.0.0"]


def test_resolve_model_reader_returns_none_without_configuration(clean_environment):
    assert reader.resolve_model_reader() is None
