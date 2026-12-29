"""Export of dependency catalog values for CI, container builds, and Python requirements."""

import json
import tomllib
from pathlib import Path

from simtools.build_catalog import images
from simtools.model_repository import dependency_versions


def dependency_catalog_environment(catalog):
    """Return catalog-managed runtime values as environment assignments.

    Parameters
    ----------
    catalog : dict
        Validated dependency version catalog.

    Returns
    -------
    dict
        Environment variable names and values for model repository and test-resource
        configuration. Local paths and credentials are intentionally omitted.
    """
    test_resources = catalog["simtools-tests"]
    environment = {
        "SIMTOOLS_SIMULATION_MODELS_GIT_REVISION": dependency_versions.model_repository_revision(
            catalog
        ),
        "SIMTOOLS_TESTS_REF": test_resources["ref"],
        "SIMTOOLS_TESTS_RESOURCE_VERSION": test_resources["resource-version"],
        "SIMTOOLS_TESTS_REPOSITORY": test_resources["repository"],
        "SIMTOOLS_TESTS_URL": test_resources["source-url"],
    }
    if test_resources.get("revision"):
        environment["SIMTOOLS_TESTS_REVISION"] = test_resources["revision"]
    return environment


def project_requirements(pyproject_path, extras):
    """Return project requirements, optionally including named extras."""
    with Path(pyproject_path).open("rb") as file:
        project = tomllib.load(file)["project"]
    requirements = list(project["dependencies"])
    optional = project.get("optional-dependencies", {})
    for extra in extras:
        try:
            requirements.extend(optional[extra])
        except KeyError as exc:
            available = ", ".join(sorted(optional)) or "none"
            raise ValueError(
                f"Unknown optional-dependency group: {extra}. Available groups: {available}"
            ) from exc
    return requirements


def export_dependency_configuration(pyproject_path=None, output_format="catalog", extras=None):
    """Return dependency configuration in a selected export format.

    Parameters
    ----------
    pyproject_path : str or Path, optional
        Explicit project file, required for ``python-requirements`` output.
        The repository is searched when omitted for that output format.
    output_format : str, optional
        One of ``catalog``, ``env``, ``github-output``, ``python-requirements``, or ``summary``.
    extras : list of str, optional
        Optional dependency groups included in ``python-requirements`` output.

    Returns
    -------
    str
        Serialized dependency configuration, including a trailing newline.
    """
    project_file = Path(pyproject_path) if pyproject_path else None
    catalog_file = (
        project_file.with_name(dependency_versions.DEPENDENCY_VERSIONS_FILENAME)
        if project_file
        else dependency_versions.find_dependency_versions()
    )
    catalog = dependency_versions.load_dependency_catalog(catalog_file)
    env_template = catalog_file.parent / ".env_template"
    if env_template.is_file():
        dependency_versions.validate_env_template(env_template)
    extras = extras or []
    if output_format == "python-requirements":
        project_file = project_file or dependency_versions.find_pyproject()
        return "\n".join(project_requirements(project_file, extras)) + "\n"
    if output_format == "catalog":
        return json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    if output_format == "summary":
        return json.dumps(images.dependency_catalog_summary(catalog), sort_keys=True) + "\n"
    if output_format == "env":
        return "".join(
            f"{key}={value}\n" for key, value in dependency_catalog_environment(catalog).items()
        )
    if output_format == "github-output":
        output = {
            **images.dependency_catalog_summary(catalog),
            **images.build_workflow_matrices(catalog),
        }
        return "".join(f"{key}={_github_output_value(value)}\n" for key, value in output.items())
    raise ValueError(f"Unsupported dependency export format: {output_format}")


def _github_output_value(value):
    """Serialize a GitHub Actions output value."""
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"))
    return value
