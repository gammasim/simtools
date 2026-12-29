"""Tests for simtools.build_catalog.export."""

import json

import pytest

from simtools.build_catalog import export
from simtools.model_repository import dependency_versions


def _load_catalog(simtools_root_path):
    return dependency_versions.load_dependency_catalog(
        simtools_root_path / "dependency_versions.yml"
    )


def test_validate_dependency_catalog_accepts_valid_revisions(simtools_root_path):
    """Test optional Git revisions are accepted for the model and the test resources."""
    catalog = _load_catalog(simtools_root_path)
    revision = "a" * 40
    catalog["model-repository"]["git-revision"] = revision
    catalog["simtools-tests"]["revision"] = revision

    validated = dependency_versions.validate_dependency_catalog(catalog)

    assert dependency_versions.model_repository_revision(validated) == revision
    assert export.dependency_catalog_environment(validated)["SIMTOOLS_TESTS_REVISION"] == revision


def test_export_dependency_configuration_returns_github_outputs(simtools_root_path):
    output = export.export_dependency_configuration(
        simtools_root_path / "pyproject.toml", "github-output"
    )

    catalog = _load_catalog(simtools_root_path)

    assert "production_matrix=" in output
    assert f"python_version={catalog['python']}" in output


def test_export_dependency_configuration_returns_environment_values(simtools_root_path):
    """Test env output contains catalog-managed runtime values only."""
    output = export.export_dependency_configuration(output_format="env")
    catalog = _load_catalog(simtools_root_path)
    test_resources = catalog["simtools-tests"]
    model_revision = dependency_versions.model_repository_revision(catalog)
    expected = [
        f"SIMTOOLS_SIMULATION_MODELS_GIT_REVISION={model_revision}",
        f"SIMTOOLS_TESTS_REF={test_resources['ref']}",
        f"SIMTOOLS_TESTS_RESOURCE_VERSION={test_resources['resource-version']}",
        f"SIMTOOLS_TESTS_REPOSITORY={test_resources['repository']}",
        f"SIMTOOLS_TESTS_URL={test_resources['source-url']}",
    ]

    assert output.splitlines() == expected


def test_export_dependency_configuration_returns_python_requirements(simtools_root_path):
    requirements = export.export_dependency_configuration(
        simtools_root_path / "pyproject.toml", "python-requirements", ["tests"]
    )

    assert "astropy" in requirements.splitlines()
    assert "pytest" in requirements.splitlines()


def test_project_requirements_rejects_unknown_extra(tmp_test_directory):
    """Test unknown optional dependency groups produce an actionable error."""
    project_file = tmp_test_directory / "pyproject.toml"
    project_file.write_text(
        '[project]\ndependencies = []\n[project.optional-dependencies]\ntests = ["pytest"]\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Available groups: tests"):
        export.project_requirements(project_file, ["missing"])


@pytest.mark.parametrize("output_format", ["catalog", "summary"])
def test_export_dependency_configuration_returns_json(simtools_root_path, output_format):
    """Test JSON export formats return parseable serialized data."""
    output = export.export_dependency_configuration(output_format=output_format)

    assert json.loads(output)


def test_export_dependency_configuration_rejects_unknown_format(simtools_root_path):
    """Test unsupported exports are rejected clearly."""
    with pytest.raises(ValueError, match="Unsupported"):
        export.export_dependency_configuration(simtools_root_path / "pyproject.toml", "unknown")
