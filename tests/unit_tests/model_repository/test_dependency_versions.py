"""Tests for simtools.model_repository.dependency_versions."""

import copy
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


@pytest.mark.parametrize(
    "source_ref", ["topic/.hidden", "topic/main.lock/next", "topic/\x01next", "HEAD"]
)
def test_source_ref_rejects_invalid_git_components(source_ref):
    """Reject invalid Git ref components and control characters."""
    with pytest.raises(ValueError, match="Invalid source ref"):
        dependency_versions._validate_source_ref(source_ref, "source")  # pylint: disable=protected-access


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
            lambda data: data["corsika-interaction-tables"].update({"revision": "short"}),
            "Invalid Git revision for CORSIKA interaction tables",
        ),
        (
            lambda data: data["corsika-interaction-tables"].update({"source-url": "http://x"}),
            "CORSIKA interaction tables source URL must use HTTPS",
        ),
        (
            lambda data: data.update({"model-database": data["model-repository"]}),
            "Unknown dependency catalog keys: model-database",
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
