"""Byte-identical model bundles against the reference bundles of each production release.

Requires ``SIMTOOLS_SIMULATION_MODELS_PATH`` (checkout directory or ``simulation-models``
directory) and ``SIMTOOLS_REFERENCE_BUNDLE_ROOT`` (``<root>/<model_version>/<name>/`` holding
reference bundles, one directory per model version).
"""

import os
from pathlib import Path

import pytest

from simtools.model_repository.repository import ModelRepository

MODEL_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"
BUNDLE_ROOT_ENV = "SIMTOOLS_REFERENCE_BUNDLE_ROOT"
TELESCOPE_MODEL_VERSION = "8.0.0"
TELESCOPE = "LSTN-01"

pytestmark = pytest.mark.skipif(
    not (os.environ.get(MODEL_PATH_ENV) and os.environ.get(BUNDLE_ROOT_ENV)),
    reason=f"requires {MODEL_PATH_ENV} and {BUNDLE_ROOT_ENV}",
)


def _reference_versions():
    """Return the model versions that have reference bundles."""
    root = os.environ.get(BUNDLE_ROOT_ENV)
    if not root:
        return []
    return sorted(path.name for path in Path(root).iterdir() if path.is_dir())


def _tree_bytes(root):
    """Return ``{relative posix path: bytes}`` of all files below root."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _assert_same_tree(actual_root, expected_root):
    actual = _tree_bytes(actual_root)
    expected = _tree_bytes(expected_root)
    assert sorted(actual) == sorted(expected)
    differing = [name for name in expected if actual[name] != expected[name]]
    assert differing == []


@pytest.fixture(scope="module")
def repository():
    return ModelRepository.from_files(os.environ[MODEL_PATH_ENV])


@pytest.fixture(scope="module")
def bundle_root():
    return Path(os.environ[BUNDLE_ROOT_ENV])


@pytest.mark.parametrize("model_version", _reference_versions() or ["8.0.0"])
def test_all_production_tables_match_reference_bundles(
    repository, bundle_root, model_version, tmp_path
):
    reference_root = bundle_root / model_version
    names = repository.production_table_names(model_version)
    assert sorted(path.name for path in reference_root.iterdir() if path.is_dir()) == names

    for name in names:
        repository.write_bundle(model_version, name, tmp_path / name)
        _assert_same_tree(tmp_path / name, reference_root / name)


def test_telescope_bundles_match_reference(repository, bundle_root, tmp_path):
    targets = repository.write_telescope_bundles(TELESCOPE_MODEL_VERSION, TELESCOPE, tmp_path)

    assert targets["site"].name == "OBS-North"
    for target in targets.values():
        _assert_same_tree(target, bundle_root / TELESCOPE_MODEL_VERSION / target.name)
