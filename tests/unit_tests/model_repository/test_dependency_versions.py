"""Tests for the dependency version catalog helpers."""

import copy
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from simtools.model_repository import dependency_versions


def _load_catalog(simtools_root_path):
    return dependency_versions.load_dependency_catalog(
        simtools_root_path / "dependency_versions.yml"
    )


def _schema_document():
    """Return the current dependency catalog schema document."""
    schema_path = (
        Path(dependency_versions.__file__).resolve().parents[1]
        / "schemas"
        / "dependency_versions.schema.yml"
    )
    documents = yaml.safe_load_all(schema_path.read_text(encoding="utf-8"))
    return next(
        document
        for document in documents
        if document["schema_version"] == dependency_versions.CURRENT_SCHEMA_VERSION
    )


def test_corsika_build_id_is_derived_from_source_ref(simtools_root_path):
    """Derive the CORSIKA build ID from the source ref and use it in production images."""
    catalog = _load_catalog(simtools_root_path)
    combination = catalog["production-combinations"][0]
    corsika = next(
        item for item in catalog["corsika"] if item["source-ref"] == combination["corsika"]
    )
    build_id = corsika["source-ref"].removeprefix("v").replace(".", "")
    variant = combination.get("cpu-variants", catalog["cpu-variants"])[0]
    production = next(
        item
        for item in dependency_versions.build_workflow_matrices(catalog)["production_matrix"]
        if item["corsika_tag"] == corsika["source-ref"] and item["avx_flag"] == variant
    )

    assert "build-id" not in corsika
    assert production["corsika_build_id"] == build_id
    assert production["corsika_image"].endswith(
        f":v{build_id}-{variant}{catalog['images']['tag-suffix']}"
    )


def test_corsika_build_id_is_derived_without_a_fixed_length():
    """Derive the build ID directly from the source ref."""
    build_id = dependency_versions._corsika_build_id(  # pylint: disable=protected-access
        {"source-ref": "v8.10000"}
    )
    assert build_id == "810000"


@pytest.mark.parametrize("build_id", ["latest", "\u0661\u0662", "12\u0663"])
def test_corsika_build_id_rejects_non_numeric_explicit_value(build_id):
    """Reject explicit CORSIKA build IDs that cannot be used in image names."""
    with pytest.raises(ValueError, match="must contain only digits"):
        dependency_versions._corsika_build_id({"build-id": build_id})  # pylint: disable=protected-access


@pytest.mark.parametrize("build_id", ["v2025-11-30-rc", "_build.01", "a" * 128])
def test_simtel_build_id_accepts_ascii_image_tags(build_id):
    """Allow ASCII letters, digits, underscores, dots, and hyphens in OCI tags."""
    assert dependency_versions._simtel_build_id({"source-ref": build_id}) == build_id  # pylint: disable=protected-access


@pytest.mark.parametrize("build_id", ["\u00e9build", "build\u00e9", "\u0661", "a" * 129])
def test_simtel_build_id_rejects_invalid_explicit_image_tags(build_id):
    """Reject Unicode characters and overlong OCI image identifiers."""
    with pytest.raises(ValueError, match="valid OCI image tag"):
        dependency_versions._simtel_build_id(  # pylint: disable=protected-access
            {"source-ref": "main", "build-id": build_id}
        )


def test_safe_build_id_replaces_unicode_characters():
    """Sanitize source refs into ASCII image identifiers."""
    assert dependency_versions._safe_build_id("release/\u00e9build") == "release-build"  # pylint: disable=protected-access


@pytest.mark.parametrize(
    "source_ref", ["topic/.hidden", "topic/main.lock/next", "topic/\x01next", "HEAD"]
)
def test_source_ref_rejects_invalid_git_components(source_ref):
    """Reject invalid Git ref components and control characters."""
    with pytest.raises(ValueError, match="Invalid source ref"):
        dependency_versions._validate_source_ref(source_ref, "source")  # pylint: disable=protected-access


def test_simtel_branch_ref_requires_a_safe_build_id():
    """Require a separate image identifier for a branch ref containing a slash."""
    with pytest.raises(ValueError, match="require build-id"):
        dependency_versions._simtel_build_id(  # pylint: disable=protected-access
            {"source-ref": "release/2025"}
        )


def test_catalog_with_branch_refs_builds_matrices_and_summary(simtools_root_path):
    """Use branch names for source checkouts and safe identifiers for images."""
    catalog = _load_catalog(simtools_root_path)
    catalog["corsika"][0]["source-ref"] = "v7.8010"
    catalog["corsika"][0]["build-id"] = "78010"
    catalog["production-combinations"] = [{"corsika": "v7.8010", "sim_telarray": "release/2025"}]
    catalog["sim_telarray"][0]["source-ref"] = "release/2025"
    catalog["sim_telarray"][0]["build-id"] = "release-2025"
    catalog["simtools-tests"]["ref"] = "release/3"

    catalog = dependency_versions.validate_dependency_catalog(catalog)
    matrix = dependency_versions.build_workflow_matrices(catalog)
    assert matrix["production_matrix"][0]["simtel_tag"] == "release/2025"
    assert matrix["production_matrix"][0]["simtel_build_id"] == "release-2025"
    assert matrix["production_matrix"][0]["simtel_image"].endswith(":release-2025-gl1")
    assert dependency_versions.dependency_catalog_summary(catalog)["dev_simtel_image"].endswith(
        ":release-2025-gl1"
    )


def test_load_dependency_catalog_and_build_matrices(simtools_root_path, monkeypatch):
    """Image catalogs export the production matrix only."""
    monkeypatch.chdir(simtools_root_path)
    catalog = dependency_versions.load_dependency_catalog()
    matrices = dependency_versions.build_workflow_matrices(catalog)

    variants = catalog["cpu-variants"]
    assert set(matrices) == {"production_matrix"}
    assert len(matrices["production_matrix"]) == sum(
        len(combination.get("cpu-variants", variants))
        for combination in catalog["production-combinations"]
    )
    assert all(
        item["corsika_image"].startswith("ghcr.io/gammasim/corsika7:v")
        for item in matrices["production_matrix"]
    )


def test_catalog_summary_uses_version_tags_without_digests(simtools_root_path):
    """Test optional digests do not affect the current catalog references."""
    catalog = _load_catalog(simtools_root_path)
    summary = dependency_versions.dependency_catalog_summary(catalog)

    base = catalog["base-image"]
    corsika = catalog["corsika"][0]

    assert summary["base_image"] == f"{base['name']}:{base['runtime-version']}"
    assert summary["corsika_tables_ref"] == catalog["corsika-interaction-tables"]["ref"]
    assert summary["corsika_tables_revision"] == ""
    assert (
        summary["corsika_tables_source_url"] == catalog["corsika-interaction-tables"]["source-url"]
    )
    build_id = corsika["source-ref"].removeprefix("v").replace(".", "")
    assert summary["dev_corsika_image"] == (
        f"ghcr.io/gammasim/corsika7:v{build_id}-generic{catalog['images']['tag-suffix']}"
    )
    assert summary["model_repository_revision"] == dependency_versions.model_repository_revision(
        catalog
    )
    assert summary["simtools_tests_repository"] == catalog["simtools-tests"]["repository"]
    assert summary["simtools_tests_ref"] == catalog["simtools-tests"]["ref"]
    assert (
        summary["simtools_tests_resource_version"] == catalog["simtools-tests"]["resource-version"]
    )
    assert summary["simtools_tests_revision"] == ""
    assert summary["simtools_tests_url"] == catalog["simtools-tests"]["source-url"]
    assert set(summary) == {
        "python_version",
        "apptainer_version",
        "base_image",
        "almalinux_version",
        "corsika_tables_ref",
        "corsika_tables_revision",
        "corsika_tables_source_url",
        "model_repository",
        "model_repository_revision",
        "simtools_tests_repository",
        "simtools_tests_url",
        "simtools_tests_ref",
        "simtools_tests_resource_version",
        "simtools_tests_revision",
        "dev_corsika_image",
        "dev_simtel_image",
    }


def test_env_template_matches_catalog(simtools_root_path):
    """Test the documented environment defaults match the catalog."""
    assert dependency_versions.validate_env_template(simtools_root_path / ".env_template") is None


@pytest.mark.parametrize(
    ("mutator", "error"),
    [
        (lambda data: data.pop("python"), "Missing dependency catalog keys"),
        (
            lambda data: data.update({"schema_version": "9.9.9"}),
            "Unsupported dependency catalog schema version",
        ),
        (
            lambda data: data.update({"schema_version": "0.9.0"}),
            "Unsupported dependency catalog schema version",
        ),
        (
            lambda data: data["base-image"].update({"runtime-digest": "latest"}),
            "Invalid SHA-256 digest",
        ),
        (
            lambda data: data["corsika"][0].update({"source-ref": "bad ref"}),
            "Invalid source ref",
        ),
        (
            lambda data: data["sim_telarray"][0].update({"source-ref": "bad ref"}),
            "Invalid source ref",
        ),
        (
            lambda data: data["corsika-interaction-tables"].update({"ref": "bad ref"}),
            "Invalid source ref",
        ),
        (
            lambda data: data["corsika"][0].update({"build-id": "latest"}),
            "must contain only digits",
        ),
        (
            lambda data: data["corsika"][0].update({"image-digests": {"generic": "latest"}}),
            "Invalid SHA-256 digest",
        ),
        (
            lambda data: data["sim_telarray"][0].update({"image-digest": "latest"}),
            "Invalid SHA-256 digest",
        ),
        (
            lambda data: data.pop("images"),
            "Missing dependency catalog keys: images",
        ),
        (
            lambda data: data["model-repository"].update({"default-ref": "bad ref"}),
            "source ref",
        ),
        (
            lambda data: data["model-repository"].pop("compatible-versions"),
            "Missing simulation-model compatible-versions",
        ),
        (
            lambda data: data["model-repository"].update({"git-revision": "short"}),
            "Invalid Git revision",
        ),
        (
            lambda data: data["production-combinations"][0].update({"cpu-variants": ["unknown"]}),
            "Unknown CPU variant",
        ),
        (
            lambda data: data["simtools-tests"].pop("repository"),
            "owner/name",
        ),
        (
            lambda data: data["simtools-tests"].pop("source-url"),
            "HTTPS",
        ),
        (
            lambda data: data["simtools-tests"].pop("ref"),
            "Invalid source ref",
        ),
        (
            lambda data: data["simtools-tests"].pop("resource-version"),
            "resource version",
        ),
        (
            lambda data: data["simtools-tests"].update({"repository": "foo"}),
            "owner/name",
        ),
        (
            lambda data: data["simtools-tests"].update({"source-url": "ftp://example.com"}),
            "HTTPS",
        ),
        (
            lambda data: data["simtools-tests"].update({"ref": "bad ref"}),
            "Invalid source ref",
        ),
        (
            lambda data: data["simtools-tests"].update({"revision": "short"}),
            "Invalid Git revision",
        ),
    ],
)
def test_validate_dependency_catalog_rejects_invalid_values(simtools_root_path, mutator, error):
    """Test catalog validation rejects invalid optional and required values."""
    catalog = _load_catalog(simtools_root_path)
    invalid = copy.deepcopy(catalog)
    mutator(invalid)

    with pytest.raises(ValueError, match=error):
        dependency_versions.validate_dependency_catalog(invalid)


def test_load_dependency_catalog_rejects_non_mapping(tmp_test_directory):
    """Test a catalog without a top-level mapping fails clearly."""
    project_file = tmp_test_directory / "dependency_versions.yml"
    project_file.write_text("[]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        dependency_versions.load_dependency_catalog(project_file)


def test_load_dependency_catalog_caches_file_parsing(
    simtools_root_path, tmp_test_directory, mocker
):
    """Repeated catalog reads reuse the parsed catalog without sharing mutations."""
    catalog_file = tmp_test_directory / "dependency_versions.yml"
    catalog_file.write_text(yaml.safe_dump(_load_catalog(simtools_root_path)), encoding="utf-8")
    safe_load = mocker.spy(dependency_versions.yaml, "safe_load")

    first = dependency_versions.load_dependency_catalog(catalog_file, validate=False)
    first["python"] = "changed"
    second = dependency_versions.load_dependency_catalog(catalog_file, validate=False)

    assert second["python"] == "3.14"
    assert safe_load.call_count == 1


def test_find_pyproject_from_environment(monkeypatch, simtools_root_path):
    project_file = simtools_root_path / "pyproject.toml"
    monkeypatch.setenv("SIMTOOLS_PYPROJECT", str(project_file))

    assert dependency_versions.find_pyproject("/") == project_file


def test_find_dependency_versions_from_environment(monkeypatch, tmp_test_directory):
    """Test an explicit catalog-file environment setting wins."""
    catalog_file = tmp_test_directory / "dependency_versions.yml"
    catalog_file.write_text("schema_version: 0.10.0\n", encoding="utf-8")
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_VERSIONS", str(catalog_file))

    assert dependency_versions.find_dependency_versions("/") == catalog_file


def test_find_dependency_versions_raises_when_missing(mocker, tmp_test_directory):
    """Test catalog discovery reports a clear error when no file is available."""
    mocker.patch("simtools.model_repository.dependency_versions.Path.is_file", return_value=False)

    with pytest.raises(FileNotFoundError, match="Could not find"):
        dependency_versions.find_dependency_versions(tmp_test_directory)


def test_find_dependency_versions_falls_back_to_installed_catalog(monkeypatch, tmp_test_directory):
    """Test installed applications can use the root catalog installed as data."""
    installed_catalog = Path(str(tmp_test_directory)) / "simtools" / "dependency_versions.yml"
    installed_catalog.parent.mkdir()
    installed_catalog.write_text("schema_version: 0.10.0\n", encoding="utf-8")
    monkeypatch.delenv("SIMTOOLS_DEPENDENCY_VERSIONS", raising=False)
    monkeypatch.setattr(
        dependency_versions,
        "__file__",
        str(
            tmp_test_directory / "src" / "simtools" / "model_repository" / "dependency_versions.py"
        ),
    )
    monkeypatch.setattr(dependency_versions.sys, "prefix", str(tmp_test_directory))

    assert dependency_versions.find_dependency_versions(tmp_test_directory) == installed_catalog


def test_validate_dependency_catalog_accepts_valid_revisions(simtools_root_path):
    """Test optional Git revisions are accepted for the model and the test resources."""
    catalog = _load_catalog(simtools_root_path)
    revision = "a" * 40
    catalog["model-repository"]["git-revision"] = revision
    catalog["simtools-tests"]["revision"] = revision

    validated = dependency_versions.validate_dependency_catalog(catalog)

    assert dependency_versions.model_repository_revision(validated) == revision
    assert (
        dependency_versions.dependency_catalog_environment(validated)["SIMTOOLS_TESTS_REVISION"]
        == revision
    )


def test_build_workflow_matrices_uses_optional_image_digests(simtools_root_path):
    """Test optional immutable image references are propagated to production matrices."""
    catalog = _load_catalog(simtools_root_path)
    digest = "sha256:" + "a" * 64
    catalog["corsika"][0]["image-digests"] = {"generic": digest}
    catalog["sim_telarray"][0]["image-digest"] = digest

    dependency_versions.validate_dependency_catalog(catalog)
    matrix = dependency_versions.build_workflow_matrices(catalog)["production_matrix"]

    assert matrix[0]["corsika_image"] == f"ghcr.io/gammasim/corsika7@{digest}"
    assert matrix[0]["simtel_image"] == f"ghcr.io/gammasim/sim_telarray@{digest}"


def test_production_matrix_uses_global_cpu_variants_by_default(simtools_root_path):
    """Test production combinations inherit the catalog CPU variants."""
    catalog = _load_catalog(simtools_root_path)
    expected = dependency_versions.build_workflow_matrices(catalog)["production_matrix"]
    catalog["production-combinations"][0].pop("cpu-variants", None)

    matrix = dependency_versions.build_workflow_matrices(catalog)["production_matrix"]

    assert matrix == expected


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("corsika", "unknown", "Unknown CORSIKA"),
        ("sim_telarray", "unknown", "Unknown sim_telarray"),
    ],
)
def test_validate_dependency_catalog_rejects_unknown_production_components(
    simtools_root_path, field, value, error
):
    """Test production combinations must use catalogued component versions."""
    catalog = _load_catalog(simtools_root_path)
    catalog["production-combinations"][0][field] = value

    with pytest.raises(ValueError, match=error):
        dependency_versions.validate_dependency_catalog(catalog)


def test_export_dependency_configuration_returns_github_outputs(simtools_root_path):
    output = dependency_versions.export_dependency_configuration(
        simtools_root_path / "pyproject.toml", "github-output"
    )

    catalog = _load_catalog(simtools_root_path)

    assert "production_matrix=" in output
    assert f"python_version={catalog['python']}" in output


def test_export_dependency_configuration_returns_environment_values(simtools_root_path):
    """Test env output contains catalog-managed runtime values only."""
    output = dependency_versions.export_dependency_configuration(output_format="env")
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
    requirements = dependency_versions.export_dependency_configuration(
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
        dependency_versions.project_requirements(project_file, ["missing"])


@pytest.mark.parametrize("output_format", ["catalog", "summary"])
def test_export_dependency_configuration_returns_json(simtools_root_path, output_format):
    """Test JSON export formats return parseable serialized data."""
    output = dependency_versions.export_dependency_configuration(output_format=output_format)

    assert json.loads(output)


def test_export_dependency_configuration_rejects_unknown_format(simtools_root_path):
    """Test unsupported exports are rejected clearly."""
    with pytest.raises(ValueError, match="Unsupported"):
        dependency_versions.export_dependency_configuration(
            simtools_root_path / "pyproject.toml", "unknown"
        )


def test_catalog_matches_yaml_schema(simtools_root_path):
    """Test the YAML catalog conforms to the current project schema."""
    catalog = _load_catalog(simtools_root_path)

    jsonschema.validate(catalog, _schema_document())
    assert catalog["schema_version"] == dependency_versions.CURRENT_SCHEMA_VERSION


def test_default_catalog_prefers_running_installation(monkeypatch, tmp_test_directory):
    root = Path(tmp_test_directory)
    host = root / "host"
    host.mkdir()
    (host / "dependency_versions.yml").write_text("schema_version: host\n")
    package = (
        root / "installation" / "src" / "simtools" / "model_repository" / "dependency_versions.py"
    )
    package.parent.mkdir(parents=True)
    monkeypatch.setattr(dependency_versions, "__file__", str(package))
    monkeypatch.setattr(dependency_versions.sys, "prefix", str(root / "env"))
    monkeypatch.delenv("SIMTOOLS_DEPENDENCY_VERSIONS", raising=False)
    monkeypatch.chdir(host)
    installed = root / "env" / "simtools" / "dependency_versions.yml"
    installed.parent.mkdir(parents=True)
    installed.write_text("schema_version: installed\n")
    assert dependency_versions.find_dependency_versions() == installed
    assert dependency_versions.find_dependency_versions(host) == host / "dependency_versions.yml"
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_VERSIONS", str(host / "dependency_versions.yml"))
    assert dependency_versions.find_dependency_versions() == host / "dependency_versions.yml"


def test_missing_catalog_override_does_not_fall_back(monkeypatch, tmp_test_directory):
    missing = Path(tmp_test_directory) / "missing.yml"
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_VERSIONS", str(missing))
    with pytest.raises(FileNotFoundError, match="Configured dependency catalog does not exist"):
        dependency_versions.find_dependency_versions()


def test_default_catalog_falls_back_to_working_directory(monkeypatch, tmp_test_directory):
    root = Path(tmp_test_directory)
    package = (
        root / "installation" / "src" / "simtools" / "model_repository" / "dependency_versions.py"
    )
    monkeypatch.setattr(dependency_versions, "__file__", str(package))
    monkeypatch.setattr(dependency_versions.sys, "prefix", str(root / "env"))
    monkeypatch.delenv("SIMTOOLS_DEPENDENCY_VERSIONS", raising=False)
    monkeypatch.chdir(root)
    catalog = root / "dependency_versions.yml"
    catalog.write_text("schema_version: working-directory\n")
    assert dependency_versions.find_dependency_versions() == catalog


def test_current_schema_document_is_selected():
    """The validator uses the schema document of the current catalog version."""
    schema = dependency_versions._current_schema()  # pylint: disable=protected-access
    assert schema["schema_version"] == dependency_versions.CURRENT_SCHEMA_VERSION
    assert "images" in schema["required"]
    assert "sim_telarray" in schema["required"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda data: data.update({"archives": {"autoconf": {"version": "2.71"}}}),
        lambda data: data["corsika"][0].update({"source-url": "https://example.test/c.git"}),
        lambda data: data["corsika"][0].update({"source-snapshot-digest": "sha256:" + "a" * 64}),
        lambda data: data["sim_telarray"][0].update({"hessio-ref": "v2025-12-01-rc"}),
        lambda data: data["images"].pop("registry"),
        lambda data: data["images"].update({"tag-suffix": "gl1"}),
    ],
)
def test_image_catalog_schema_rejects_retired_fields(simtools_root_path, mutator):
    """The current schema rejects source fields and invalid image settings."""
    catalog = _load_catalog(simtools_root_path)
    mutator(catalog)

    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(catalog, _schema_document())


def test_image_catalog_references_follow_images_section(simtools_root_path):
    """Image references combine the configured registry, component tags, and tag suffix."""
    catalog = _load_catalog(simtools_root_path)
    production = dependency_versions.build_workflow_matrices(catalog)["production_matrix"]
    entry = next(
        item
        for item in production
        if item["corsika_tag"] == "v7.8050" and item["avx_flag"] == "avx2"
    )

    assert entry["corsika_image"] == "ghcr.io/gammasim/corsika7:v78050-avx2-gl1"
    assert entry["simtel_image"] == "ghcr.io/gammasim/sim_telarray:v2025-11-30-rc-gl1"
    assert entry["corsika_build_id"] == "78050"
    assert entry["simtel_tag"] == "v2025-11-30-rc"
    assert entry["simtel_build_id"] == "v2025-11-30-rc"


@pytest.mark.parametrize(
    ("registry", "suffix", "corsika_image", "simtel_image"),
    [
        (
            "registry.example.org/images",
            "",
            "registry.example.org/images/corsika7:v78050-generic",
            "registry.example.org/images/sim_telarray:v2025-11-30-rc",
        ),
        (
            "ghcr.io/gammasim",
            "-rc2",
            "ghcr.io/gammasim/corsika7:v78050-generic-rc2",
            "ghcr.io/gammasim/sim_telarray:v2025-11-30-rc-rc2",
        ),
    ],
)
def test_image_catalog_registry_and_suffix_are_configurable(
    simtools_root_path, registry, suffix, corsika_image, simtel_image
):
    """Use the catalog registry and tag suffix for every component image."""
    catalog = _load_catalog(simtools_root_path)
    catalog["images"] = {"registry": registry, "tag-suffix": suffix}

    entry = dependency_versions.build_workflow_matrices(catalog)["production_matrix"][0]
    summary = dependency_versions.dependency_catalog_summary(catalog)

    assert entry["corsika_image"] == corsika_image
    assert entry["simtel_image"] == simtel_image
    assert summary["dev_corsika_image"] == corsika_image
    assert summary["dev_simtel_image"] == simtel_image


@pytest.mark.parametrize(
    ("images", "error"),
    [
        ({"tag-suffix": "-gl1"}, "Invalid image registry"),
        ({"registry": "GHCR.io/Gammasim"}, "Invalid image registry"),
        ({"registry": "ghcr.io/gammasim", "tag-suffix": "gl1"}, "Invalid image tag suffix"),
        ({"registry": "ghcr.io/gammasim", "tag-suffix": "-gl 1"}, "Invalid image tag suffix"),
        ({"registry": "ghcr.io/gammasim", "extra": "value"}, "Unknown image catalog keys: extra"),
        ("ghcr.io/gammasim", "must be a mapping"),
    ],
)
def test_validate_dependency_catalog_rejects_invalid_images(simtools_root_path, images, error):
    """Reject image registries and tag suffixes that cannot name OCI images."""
    catalog = _load_catalog(simtools_root_path)
    catalog["images"] = images

    with pytest.raises(ValueError, match=error):
        dependency_versions.validate_dependency_catalog(catalog)


def test_image_catalog_schema_accepts_default_suffix(simtools_root_path):
    """An empty tag suffix is valid and is the schema default."""
    catalog = _load_catalog(simtools_root_path)
    catalog["images"] = {"registry": "ghcr.io/gammasim"}
    jsonschema.validate(catalog, _schema_document())
    entry = dependency_versions.build_workflow_matrices(catalog)["production_matrix"][0]
    assert entry["corsika_image"] == "ghcr.io/gammasim/corsika7:v78050-generic"


def test_required_catalog_keys_come_from_the_current_schema(simtools_root_path):
    """Missing required keys are reported from the current schema."""
    catalog = _load_catalog(simtools_root_path)
    for key in ("images", "sim_telarray", "simtools-tests"):
        broken = copy.deepcopy(catalog)
        broken.pop(key)
        with pytest.raises(ValueError, match=f"Missing dependency catalog keys: {key}"):
            dependency_versions.validate_dependency_catalog(broken)


@pytest.mark.parametrize("suffix", ["-\u00e9", "-gl\u0661", "gl1", "-", "-gl 1"])
def test_image_tag_suffix_rejects_non_ascii_and_malformed(suffix):
    """The tag suffix pattern accepts only ASCII characters, as the schema does."""
    assert dependency_versions.IMAGE_TAG_SUFFIX_PATTERN.fullmatch(suffix) is None


@pytest.mark.parametrize("suffix", ["", "-gl1", "-r2.1_a"])
def test_image_tag_suffix_accepts_ascii(suffix):
    """Valid ASCII suffixes pass."""
    assert dependency_versions.IMAGE_TAG_SUFFIX_PATTERN.fullmatch(suffix) is not None


def test_current_catalog_validates_and_uses_sim_telarray_key(simtools_root_path):
    """The current catalog uses the sim_telarray key and validates."""
    catalog = _load_catalog(simtools_root_path)
    assert catalog["schema_version"] == "0.10.0"
    assert "sim-telarray" not in catalog
    validated = dependency_versions.validate_dependency_catalog(copy.deepcopy(catalog))
    assert validated["sim_telarray"] == catalog["sim_telarray"]
    assert validated["obdeect"] == catalog["obdeect"]
