"""Read, validate, and export the simtools dependency version catalog."""

import json
import os
import re
import sys
import tomllib
from copy import deepcopy
from functools import cache
from pathlib import Path

import yaml

from simtools import version as versioning
from simtools.model_repository.compatibility import MODEL_KEY, RANGE_KEY, get_contract

DEPENDENCY_VERSIONS_FILENAME = "dependency_versions.yml"
PYPROJECT_FILENAME = "pyproject.toml"
CURRENT_SCHEMA_VERSION = "0.10.0"
SHA256_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
SIMTOOLS_TESTS_REPOSITORY_PATTERN = re.compile(r"^[^/]+/[^/]+$")
CORSIKA_TAG_PATTERN = re.compile(r"^v\d+\.\d+$")
SOURCE_REF_PATTERN = re.compile(
    r"^(?![-/.])(?!HEAD$)(?!.*[\x00-\x20\x7f~^:?*\[\\])(?!.*\.\.)(?!.*//)"
    r"(?!.*@\{)(?!.*(?:/\.|\.lock(?:/|$)))(?!.*[./]$).+$"
)
IMAGE_TAG_PATTERN = re.compile(r"^\w[\w.-]{0,127}$", re.ASCII)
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


def _corsika_build_id(component):
    """Return the CORSIKA build identifier of a component (explicit or derived from its tag)."""
    if "build-id" in component:
        build_id = component["build-id"]
        if not isinstance(build_id, str) or re.fullmatch(r"\d+", build_id, re.ASCII) is None:
            raise ValueError(f"CORSIKA build ID must contain only digits: {build_id!r}")
        return build_id
    tag = component.get("source-ref")
    if CORSIKA_TAG_PATTERN.fullmatch(tag or "") is None:
        raise ValueError("CORSIKA tag must have the form v<major>.<minor> to derive its build ID.")
    return tag.removeprefix("v").replace(".", "")


def corsika_source_tag_for_build_id(build_id, catalog=None):
    """Return the CORSIKA source tag matching a build identifier."""
    if catalog is None:
        catalog = load_dependency_catalog()
    matches = [
        component["source-ref"]
        for component in catalog.get("corsika", [])
        if str(_corsika_build_id(component)) == str(build_id)
    ]
    if len(matches) > 1:
        raise ValueError(f"Multiple CORSIKA source tags match build ID {build_id!r}: {matches}")
    return matches[0] if matches else None


def _safe_build_id(source_ref, build_id=None):
    """Return an OCI-safe identifier while preserving readable ref fragments."""
    if build_id is None:
        build_id = re.sub(r"[^\w.-]+", "-", source_ref or "", flags=re.ASCII).strip("-")
    if not isinstance(build_id, str) or IMAGE_TAG_PATTERN.fullmatch(build_id) is None:
        raise ValueError(
            "sim_telarray build-id must be a valid OCI image tag when its source ref "
            f"is not safe for image names: {build_id!r}"
        )
    return build_id


def _simtel_build_id(component):
    """Return the safe image and artifact identifier for a sim_telarray record."""
    source_ref = component.get("source-ref")
    build_id = component.get("build-id")
    if build_id is None and IMAGE_TAG_PATTERN.fullmatch(source_ref or ""):
        build_id = source_ref
    if build_id is None:
        raise ValueError(
            "sim_telarray source refs that are not valid OCI image tags require build-id: "
            f"{source_ref!r}"
        )
    return _safe_build_id(source_ref, build_id)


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
    _validate_source_ref(
        catalog["corsika-interaction-tables"]["ref"], CORSIKA_INTERACTION_TABLES_LABEL
    )
    for component in catalog["corsika"]:
        _validate_source_ref(component["source-ref"], "CORSIKA source")
        _corsika_build_id(component)
        for variant, digest in component.get("image-digests", {}).items():
            _validate_digest(digest, f"CORSIKA {component['source-ref']} {variant}")
    for component in catalog["sim_telarray"]:
        _validate_source_ref(component["source-ref"], "sim_telarray")
        _simtel_build_id(component)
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


def build_workflow_matrices(catalog):
    """Build the GitHub Actions production image matrix from the dependency catalog."""
    return {"production_matrix": _production_matrix(catalog)}


def _production_matrix(catalog):
    """Build one production image matrix entry per combination and CPU variant."""
    variants = catalog["cpu-variants"]
    corsika_components = {item["source-ref"]: item for item in catalog["corsika"]}
    simtel_components = {item["source-ref"]: item for item in catalog["sim_telarray"]}
    images = _image_settings(catalog)
    return [
        _production_matrix_entry(
            corsika_components, simtel_components, combination, variant, images
        )
        for combination in catalog["production-combinations"]
        for variant in combination.get("cpu-variants", variants)
    ]


def _image_settings(catalog):
    """Return the image registry and tag suffix used for component images."""
    return catalog["images"]["registry"], catalog["images"].get("tag-suffix", "")


def _production_matrix_entry(corsika_components, simtel_components, combination, variant, images):
    """Build one production image matrix entry.

    ``images`` is the (registry, tag suffix) pair. Build IDs and tags in the entry do not
    include the suffix; only image references do.
    """
    registry, suffix = images
    corsika = corsika_components[combination["corsika"]]
    simtel = simtel_components[combination["sim_telarray"]]
    return {
        "corsika_tag": corsika["source-ref"],
        "corsika_build_id": _corsika_build_id(corsika),
        "corsika_image": _image_reference(
            f"{registry}/corsika7",
            f"v{_corsika_build_id(corsika)}-{variant}{suffix}",
            corsika.get("image-digests", {}).get(variant),
        ),
        "simtel_tag": simtel["source-ref"],
        "simtel_build_id": _simtel_build_id(simtel),
        "simtel_image": _image_reference(
            f"{registry}/sim_telarray",
            f"{_simtel_build_id(simtel)}{suffix}",
            simtel.get("image-digest"),
        ),
        "avx_flag": variant,
    }


def _image_reference(name, tag, digest=None):
    """Return a digest reference when declared, otherwise a version tag."""
    return f"{name}@{digest}" if digest else f"{name}:{tag}"


def dependency_catalog_summary(catalog):
    """Return stable scalar build values used by Docker workflows."""
    base = catalog["base-image"]
    default_corsika = catalog["corsika"][0]
    default_simtel = catalog["sim_telarray"][0]
    test_resources = catalog["simtools-tests"]
    registry, suffix = _image_settings(catalog)
    return {
        "python_version": catalog["python"],
        "apptainer_version": catalog["apptainer"],
        "base_image": _image_reference(
            base["name"], base["runtime-version"], base.get("runtime-digest")
        ),
        "almalinux_version": base["runtime-version"].removesuffix("-minimal"),
        "corsika_tables_ref": catalog["corsika-interaction-tables"]["ref"],
        "corsika_tables_revision": catalog["corsika-interaction-tables"].get("revision", ""),
        "corsika_tables_source_url": catalog["corsika-interaction-tables"].get("source-url", ""),
        "model_repository": catalog[MODEL_KEY].get("repository-url", ""),
        "model_repository_revision": model_repository_revision(catalog),
        "simtools_tests_repository": test_resources["repository"],
        "simtools_tests_url": test_resources["source-url"],
        "simtools_tests_ref": test_resources["ref"],
        "simtools_tests_resource_version": test_resources["resource-version"],
        "simtools_tests_revision": test_resources.get("revision", ""),
        "dev_corsika_image": _image_reference(
            f"{registry}/corsika7",
            f"v{_corsika_build_id(default_corsika)}-generic{suffix}",
            default_corsika.get("image-digests", {}).get("generic"),
        ),
        "dev_simtel_image": _image_reference(
            f"{registry}/sim_telarray",
            f"{_simtel_build_id(default_simtel)}{suffix}",
            default_simtel.get("image-digest"),
        ),
    }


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
        "SIMTOOLS_SIMULATION_MODELS_GIT_REVISION": model_repository_revision(catalog),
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
        project_file.with_name(DEPENDENCY_VERSIONS_FILENAME)
        if project_file
        else find_dependency_versions()
    )
    catalog = load_dependency_catalog(catalog_file)
    env_template = catalog_file.parent / ".env_template"
    if env_template.is_file():
        validate_env_template(env_template)
    extras = extras or []
    if output_format == "python-requirements":
        project_file = project_file or find_pyproject()
        return "\n".join(project_requirements(project_file, extras)) + "\n"
    if output_format == "catalog":
        return json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    if output_format == "summary":
        return json.dumps(dependency_catalog_summary(catalog), sort_keys=True) + "\n"
    if output_format == "env":
        return "".join(
            f"{key}={value}\n" for key, value in dependency_catalog_environment(catalog).items()
        )
    if output_format == "github-output":
        output = {**dependency_catalog_summary(catalog), **build_workflow_matrices(catalog)}
        return "".join(f"{key}={_github_output_value(value)}\n" for key, value in output.items())
    raise ValueError(f"Unsupported dependency export format: {output_format}")


def _github_output_value(value):
    """Serialize a GitHub Actions output value."""
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"))
    return value
