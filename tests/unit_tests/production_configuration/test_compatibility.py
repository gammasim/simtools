"""Production validation uses the target image's catalog, not the host's."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simtools.job_execution.job import ExecutionOptions, JobSpec
from simtools.model_repository import compatibility as models
from simtools.production_configuration import compatibility as production

TARGET_VERSION = "0.37.0"
DEFAULT_VERSION = "v0.17.1"
VALIDATE = "validate_release"
INCOMPATIBLE = "incompatible models"
PYTHON = "python"

CATALOG = {models.MODEL_KEY: {"default-ref": DEFAULT_VERSION, "compatible-versions": ">=0.17.1"}}
TARGET = {production.TARGET_KEY: TARGET_VERSION, production.CATALOG_KEY: CATALOG}
MODELS_PATH = "simulation_models_path"
IMAGE = "old.sif"


def test_image_contract(monkeypatch, tmp_test_directory):
    monkeypatch.setattr(production.version, "is_development_build", False)
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps(TARGET)))
    monkeypatch.setattr(production.subprocess, "run", run)
    validate = Mock(return_value={models.STATUS_KEY: "compatible"})
    monkeypatch.setattr(production, VALIDATE, validate)
    args = {MODELS_PATH: str(tmp_test_directory)}
    assert production.preview(args, IMAGE)[production.TARGET_KEY] == TARGET_VERSION
    validate.assert_called_once_with(str(tmp_test_directory), CATALOG, None, False)
    assert run.call_args.args[0][:4] == ["apptainer", "exec", "--cleanenv", IMAGE]


def test_local_git_source_uses_catalog_default(monkeypatch, tmp_test_directory):
    monkeypatch.setattr(production.version, "is_development_build", False)
    catalog = Path(tmp_test_directory) / "dependency_versions.yml"
    catalog.write_text("unused")
    monkeypatch.setattr(production, "_bundled_catalog_path", lambda: catalog)
    monkeypatch.setattr(
        production.dependency_versions, "load_dependency_catalog", lambda _: CATALOG
    )
    validate = Mock(return_value={})
    monkeypatch.setattr(production, VALIDATE, validate)
    production.preview({production.GIT_PATH_KEY: str(tmp_test_directory)})
    validate.assert_called_once_with(str(tmp_test_directory), CATALOG, DEFAULT_VERSION, False)
    with pytest.raises(ValueError, match="explicit simulation-model source"):
        production.preview({})


def test_submission_checks_before_returning_jobs(monkeypatch):
    preview = Mock()
    monkeypatch.setattr(production, "preview", preview)
    jobs = [JobSpec("job", 0, command=(PYTHON,))]
    assert production.prepare_jobs(jobs, {}, ExecutionOptions()) is jobs
    preview.assert_called_once_with({}, None)
    preview.side_effect = ValueError(INCOMPATIBLE)
    with pytest.raises(ValueError, match=INCOMPATIBLE):
        production.prepare_jobs(jobs, {}, ExecutionOptions())
    assert production.prepare_jobs([], {}, ExecutionOptions()) == []


def test_mixed_images_rejected():
    jobs = [JobSpec("job", 0, command=(PYTHON,), resources={"container_image": IMAGE})]
    with pytest.raises(ValueError, match="different target images"):
        production.prepare_jobs(jobs, {}, ExecutionOptions())


@pytest.mark.parametrize("installed", [False, True])
def test_bundled_catalog_ignores_working_directory(monkeypatch, tmp_test_directory, installed):
    root = Path(tmp_test_directory)
    module = root / "source" / "src" / "simtools" / "dependency_versions.py"
    monkeypatch.setattr(production.dependency_versions, "__file__", str(module))
    monkeypatch.setattr(production.sys, "prefix", str(root / "env"))
    expected = root / "source" / production.dependency_versions.DEPENDENCY_VERSIONS_FILENAME
    if installed:
        expected = root / "env" / "simtools" / expected.name
    expected.parent.mkdir(parents=True)
    expected.write_text("catalog")
    assert production._bundled_catalog_path() == expected
    expected.unlink()
    with pytest.raises(RuntimeError, match="no bundled dependency catalog"):
        production._bundled_catalog_path()


def test_development_build_allows_nonrelease_model_branch(monkeypatch, tmp_test_directory):
    monkeypatch.setattr(production.version, "is_development_build", True)
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps(TARGET)))
    monkeypatch.setattr(production.subprocess, "run", run)
    validate = Mock(return_value={models.STATUS_KEY: models.DEVELOPMENT_STATUS})
    monkeypatch.setattr(production, VALIDATE, validate)
    assert (
        production.preview({MODELS_PATH: str(tmp_test_directory)}, IMAGE)[production.TARGET_KEY]
        == TARGET_VERSION
    )
    validate.assert_called_once_with(str(tmp_test_directory), CATALOG, None, True)


def test_runtime_software_reads_component_image_tags(monkeypatch):
    target = TARGET | {
        production.CATALOG_KEY: CATALOG | {"obdeect": {"version": "0.20.1"}},
        production.COMPONENTS_KEY: {
            "SIMTOOLS_CORSIKA_IMAGE": "ghcr.io/gammasim/corsika7:v78050-avx2-gl1",
            "SIMTOOLS_SIMTEL_IMAGE": "registry:5000/sim_telarray:v2025-11-30-rc-gl1",
        },
    }
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps(target)))
    monkeypatch.setattr(production.subprocess, "run", run)
    assert production.runtime_software(Path("images") / IMAGE) == {
        production.IMAGE_KEY: IMAGE,
        "simtools": TARGET_VERSION,
        "corsika": "v78050-avx2-gl1",
        "sim_telarray": "v2025-11-30-rc-gl1",
        "obdeect": "0.20.1",
    }


def test_runtime_software_without_components_or_obdeect(monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps(TARGET)))
    monkeypatch.setattr(production.subprocess, "run", run)
    software = production.runtime_software(IMAGE)
    assert software["corsika"] is None
    assert software["sim_telarray"] is None
    assert software["obdeect"] is None


def test_runtime_software_of_host_reads_environment(monkeypatch):
    monkeypatch.setenv("SIMTOOLS_CORSIKA_IMAGE", "corsika7:v1")
    monkeypatch.delenv("SIMTOOLS_SIMTEL_IMAGE", raising=False)
    software = production.runtime_software()
    assert software[production.IMAGE_KEY] is None
    assert software["simtools"] == production.__version__
    assert software["corsika"] == "v1"
    assert software["sim_telarray"] is None


def test_image_tag_without_tag_is_none():
    assert production._image_tag("ghcr.io/gammasim/corsika7") is None
    assert production._image_tag("localhost:5000/corsika7") is None
    assert production._image_tag(None) is None
