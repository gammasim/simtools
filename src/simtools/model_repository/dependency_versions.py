"""Read, validate, and export the simtools dependency version catalog."""

import os
import re
import sys
from copy import deepcopy
from functools import cache
from pathlib import Path

import yaml

from simtools import version as versioning
from simtools.model_repository import catalog_identifiers as identifiers
from simtools.model_repository.compatibility import MODEL_KEY, RANGE_KEY, get_contract

DEPENDENCY_VERSIONS_FILENAME = "dependency_versions.yml"


PYPROJECT_FILENAME = "pyproject.toml"


CURRENT_SCHEMA_VERSION = "0.10.0"


SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


SIMTOOLS_TESTS_REPOSITORY_PATTERN = re.compile(r"^[^/]+/[^/]+$")


SOURCE_REF_PATTERN = re.compile(
    r"^(?![-/.])(?!HEAD$)(?!.*[\x00-\x20\x7f~^:?*\[\\])(?!.*\.\.)(?!.*//)"
    r"(?!.*@\{)(?!.*(?:/\.|\.lock(?:/|$)))(?!.*[./]$).+$"
)


CORSIKA_INTERACTION_TABLES_LABEL = "CORSIKA interaction tables"


IMAGE_REGISTRY_PATTERN = re.compile(r"^[a-z0-9.-]+(/[a-z0-9._-]+)*$")


IMAGE_TAG_SUFFIX_PATTERN = re.compile(r"^(-\w[A-Za-z0-9_.]*)?$", re.ASCII)


@cache
def _current_schema():
    """Return the schema document of the supported catalog version."""
    path = Path(__file__).parents[1] / "schemas" / "dependency_versions.schema.yml"
    for document in yaml.safe_load_all(path.read_text(encoding="utf-8")):
        if document["schema_version"] == CURRENT_SCHEMA_VERSION:
            return document
    raise ValueError(f"Missing dependency catalog schema version {CURRENT_SCHEMA_VERSION}")


def model_repository_revision(catalog):
    """Return the configured simulation-model repository ref or revision."""
    model = catalog[MODEL_KEY]
    return model.get("git-revision") or model.get("default-ref")


def find_dependency_versions(start_path=None):
    """Find the dependency catalog matching the running simtools installation.

    Parameters
    ----------
    start_path : str or Path, optional
        Explicit search directory, taking precedence over bundled catalogs.
        By default, bundled catalogs take precedence over the working directory.
        SIMTOOLS_DEPENDENCY_VERSIONS overrides either lookup order.

    Returns
    -------
    pathlib.Path
        Path to the matching ``dependency_versions.yml`` file.

    Raises
    ------
    FileNotFoundError
        If an explicit environment override is missing or no catalog can be found.
    """
    configured_path = os.getenv("SIMTOOLS_DEPENDENCY_VERSIONS")
    if configured_path:
        catalog = Path(configured_path)
        if not catalog.is_file():
            raise FileNotFoundError(f"Configured dependency catalog does not exist: {catalog}")
        return catalog
    bundled = [
        Path(__file__).resolve().parents[3] / DEPENDENCY_VERSIONS_FILENAME,
        Path(sys.prefix) / "simtools" / DEPENDENCY_VERSIONS_FILENAME,
    ]
    start = Path(start_path or Path.cwd()).resolve()
    searched = [parent / DEPENDENCY_VERSIONS_FILENAME for parent in (start, *start.parents)]
    candidates = bundled + searched if start_path is None else searched + bundled
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find {DEPENDENCY_VERSIONS_FILENAME}.")


def find_pyproject(start_path=None):
    """Find the nearest ``pyproject.toml`` file."""
    configured_path = os.getenv("SIMTOOLS_PYPROJECT")
    candidates = [Path(configured_path)] if configured_path else []
    start = Path(start_path or Path.cwd()).resolve()
    candidates.extend(parent / PYPROJECT_FILENAME for parent in (start, *start.parents))
    candidates.append(Path(__file__).resolve().parents[3] / PYPROJECT_FILENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find {PYPROJECT_FILENAME}.")


@cache
def _load_dependency_catalog_from_file(catalog_file, validate):
    """Load and optionally validate one catalog file for the process lifetime."""
    catalog = yaml.safe_load(Path(catalog_file).read_text(encoding="utf-8"))
    if not isinstance(catalog, dict):
        raise ValueError(f"Dependency catalog must contain a mapping: {catalog_file}")
    return validate_dependency_catalog(catalog) if validate else catalog


def load_dependency_catalog(catalog_path=None, validate=True):
    """Load the dependency version catalog from YAML.

    Parameters
    ----------
    catalog_path : str or Path, optional
        Explicit catalog file. The repository is searched when omitted.
    validate : bool, optional
        Validate the catalog structure when True.

    Returns
    -------
    dict
        Dependency version catalog.
    """
    catalog_file = (Path(catalog_path) if catalog_path else find_dependency_versions()).resolve()
    return deepcopy(_load_dependency_catalog_from_file(str(catalog_file), validate))


def validate_dependency_catalog(catalog):
    """Validate required dependency catalog values.

    Parameters
    ----------
    catalog : dict
        Dependency version catalog.

    Returns
    -------
    dict
        The validated catalog.

    Raises
    ------
    ValueError
        If a required value is missing or invalid.
    """
    schema_version = catalog.get("schema_version")
    missing = sorted(set(_current_schema()["required"]) - catalog.keys())
    if missing:
        raise ValueError(f"Missing dependency catalog keys: {', '.join(missing)}")
    if schema_version != CURRENT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported dependency catalog schema version: {schema_version}")
    unknown = sorted(catalog.keys() - _current_schema()["properties"].keys())
    if unknown:
        raise ValueError(f"Unknown dependency catalog keys: {', '.join(unknown)}")
    _validate_optional_digest(catalog["base-image"].get("runtime-digest"), "runtime base image")
    _validate_optional_digest(catalog["base-image"].get("build-digest"), "build base image")
    _validate_images(catalog["images"])
    _validate_image_components(catalog)
    _validate_production_combinations(catalog)
    return catalog


def _validate_images(images):
    """Validate the registry and tag suffix that name catalog-managed images."""
    if not isinstance(images, dict):
        raise ValueError("Image catalog section must be a mapping: images")
    unknown = sorted(set(images) - {"registry", "tag-suffix"})
    if unknown:
        raise ValueError(f"Unknown image catalog keys: {', '.join(unknown)}")
    registry = images.get("registry")
    if not isinstance(registry, str) or IMAGE_REGISTRY_PATTERN.fullmatch(registry) is None:
        raise ValueError(f"Invalid image registry: {registry!r}")
    suffix = images.get("tag-suffix", "")
    if not isinstance(suffix, str) or IMAGE_TAG_SUFFIX_PATTERN.fullmatch(suffix) is None:
        raise ValueError(f"Invalid image tag suffix: {suffix!r}")


def _validate_image_components(catalog):
    """Validate source refs, image identifiers, and digests of the catalog components."""
    interaction_tables = catalog["corsika-interaction-tables"]
    _validate_source_ref(interaction_tables["ref"], CORSIKA_INTERACTION_TABLES_LABEL)
    _validate_source_url(interaction_tables.get("source-url"), CORSIKA_INTERACTION_TABLES_LABEL)
    _validate_optional_revision(
        interaction_tables.get("revision"), CORSIKA_INTERACTION_TABLES_LABEL
    )
    for component in catalog["corsika"]:
        _validate_source_ref(component["source-ref"], "CORSIKA source")
        identifiers.corsika_build_id(component)
        for variant, digest in component.get("image-digests", {}).items():
            _validate_digest(digest, f"CORSIKA {component['source-ref']} {variant}")
    for component in catalog["sim_telarray"]:
        _validate_source_ref(component["source-ref"], "sim_telarray")
        identifiers.simtel_build_id(component)
        _validate_optional_digest(component.get("image-digest"), "sim_telarray image")
    _validate_model_and_test_components(catalog)


def _validate_model_and_test_components(catalog):
    """Validate model-repository and simtools-tests catalog values."""
    model = catalog[MODEL_KEY]
    if not _is_valid_source_ref(model["default-ref"]):
        raise ValueError("Invalid simulation-model source ref.")
    _validate_model_constraint(catalog)
    if model.get("repository-url") is not None:
        _validate_source_url(model["repository-url"], "simulation-model repository")
    if model.get("git-revision") is not None:
        _validate_revision(model["git-revision"], "simulation-model repository")
    _validate_simtools_tests(catalog["simtools-tests"])


def _validate_model_constraint(catalog):
    """Validate the compatible-versions range and the default release it must contain."""
    if RANGE_KEY not in catalog[MODEL_KEY]:
        raise ValueError("Missing simulation-model compatible-versions.")
    get_contract(catalog)


def _validate_simtools_tests(test_resources):
    """Validate the simtools-tests repository configuration."""
    repository = test_resources.get("repository")
    if not isinstance(repository, str) or not SIMTOOLS_TESTS_REPOSITORY_PATTERN.fullmatch(
        repository
    ):
        raise ValueError("simtools-tests repository must use the owner/name format.")
    _validate_source_url(test_resources.get("source-url"), "simtools-tests")
    _validate_source_ref(test_resources.get("ref"), "simtools-tests")
    _validate_optional_revision(test_resources.get("revision"), "simtools-tests")
    if not versioning.is_valid_release_tag(test_resources.get("resource-version")):
        raise ValueError("simtools-tests resource version must be a release tag starting with 'v'.")


def _validate_production_combinations(catalog):
    """Validate every production combination against catalogued components."""
    corsika_versions = {component["source-ref"] for component in catalog["corsika"]}
    simtel_versions = {component["source-ref"] for component in catalog["sim_telarray"]}
    cpu_variants = set(catalog["cpu-variants"])
    for combination in catalog["production-combinations"]:
        if combination["corsika"] not in corsika_versions:
            raise ValueError("Unknown CORSIKA production combination.")
        if combination["sim_telarray"] not in simtel_versions:
            raise ValueError("Unknown sim_telarray production combination.")
        invalid_variants = set(combination.get("cpu-variants", cpu_variants)) - cpu_variants
        if invalid_variants:
            raise ValueError("Unknown CPU variant in production combination.")


def _validate_digest(value, label):
    """Validate an OCI SHA-256 digest."""
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid SHA-256 digest for {label}: {value}")


def _validate_revision(value, label):
    """Validate a Git commit revision."""
    if not versioning.is_valid_revision(value):
        raise ValueError(f"Invalid Git revision for {label}: {value}")


def _validate_optional_digest(value, label):
    """Validate an OCI SHA-256 digest when one is declared."""
    if value is not None:
        _validate_digest(value, label)


def _validate_optional_revision(value, label):
    """Validate a Git commit revision when one is declared."""
    if value is not None:
        _validate_revision(value, label)


def _is_valid_source_ref(value):
    """Return whether a Git branch or tag name is safe to use as a source ref."""
    return isinstance(value, str) and SOURCE_REF_PATTERN.fullmatch(value) is not None


def _validate_source_ref(value, label):
    """Validate a human-readable Git tag or branch name."""
    if not _is_valid_source_ref(value):
        raise ValueError(f"Invalid source ref for {label}: {value!r}")


def _validate_source_url(value, label):
    """Validate a source URL that may be cloned by a build workflow."""
    if not isinstance(value, str) or not value.startswith("https://"):
        raise ValueError(f"{label} source URL must use HTTPS.")


def validate_env_template(template_path):
    """Validate non-secret runtime defaults against the dependency catalog.

    Parameters
    ----------
    template_path : str or Path
        Environment template to validate.

    Raises
    ------
    ValueError
        If catalog-managed versions are duplicated in the template.
    """
    values = {}
    for line in Path(template_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", maxsplit=1)
        values[key] = value
    version_keys = {"SIMTOOLS_TESTS_RESOURCE_VERSION"}
    configured_versions = sorted(version_keys & values.keys())
    if configured_versions:
        raise ValueError(
            ".env_template must not define catalog-managed versions: "
            + ", ".join(configured_versions)
        )
