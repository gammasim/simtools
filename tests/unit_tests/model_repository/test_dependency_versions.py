"""Tests for the dependency version catalog helpers."""

import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import jsonschema
import pytest
import yaml

from simtools.model_repository import dependency_versions


def _load_catalog(simtools_root_path):
    return dependency_versions.load_dependency_catalog(
        simtools_root_path / "dependency_versions.yml"
    )


def _model_revision(catalog):
    return catalog["model-repository"].get(
        "default-ref",
        catalog["model-repository"].get(
            "default-tag", catalog["model-repository"].get("default-version")
        ),
    )


def _as_schema_before_0_10(catalog):
    """Return a catalog using the sim-telarray key that schemas before 0.10.0 declare."""
    renamed = {
        ("sim-telarray" if key == "sim_telarray" else key): value for key, value in catalog.items()
    }
    renamed["production-combinations"] = [
        {
            ("sim-telarray" if key == "sim_telarray" else key): value
            for key, value in combination.items()
        }
        for combination in catalog["production-combinations"]
    ]
    return renamed


def _legacy_catalog(schema_version="0.2.0"):
    """Return a minimal catalog using the pre-tag dependency fields (schema before 0.10.0)."""
    catalog = {
        "schema_version": schema_version,
        "python": "3.14",
        "apptainer": "1.5.0",
        "cpu-variants": ["generic"],
        "base-image": {"name": "almalinux", "runtime-version": "9-minimal", "build-version": "9"},
        "corsika-interaction-tables": {"version": "v1.0.0"},
        "archives": {"autoconf": {"version": "2.71"}, "gsl": {"version": "2.8"}},
        "model-repository": {"name": "CTAO-Simulation-Model", "default-version": "v0.1.0"},
        "production-combinations": [{"corsika": "78010", "sim_telarray": "v1.0.0"}],
        "corsika": [
            {
                "version": "78010",
                "source-ref": "v7.8010",
                "source-url": "https://example.test/c.git",
                "config-version": "v0.1.0",
                "config-source-url": "https://example.test/cc.git",
                "opt-patch-version": "v0.1.0",
                "opt-patch-source-url": "https://example.test/op.git",
            }
        ],
        "sim_telarray": [
            {
                "version": "v1.0.0",
                "source-url": "https://example.test/s.git",
                "hessio-version": "v1.0.0",
                "hessio-source-url": "https://example.test/h.git",
                "stdtools-version": "v1.0.0",
                "stdtools-source-url": "https://example.test/st.git",
            }
        ],
    }
    if schema_version == "0.1.0":
        catalog["model-repository"]["default-version"] = "0.16.0"
    else:
        catalog["simtools-tests"] = {
            "repository": "owner/tests",
            "source-url": "https://example.test/tests.git",
            "version": "v0.1.0",
        }
    return _as_schema_before_0_10(catalog)


def _readable_catalog(schema_version="0.6.0"):
    """Return a small catalog with readable refs and no Git pins."""
    catalog = _legacy_catalog(schema_version)
    catalog["corsika-interaction-tables"] = {
        "ref": "v1.0.0",
        "source-url": "https://example.test/tables.git",
    }
    catalog["model-repository"] = {
        "name": "CTAO-Simulation-Model",
        "default-ref": "v0.1.0",
        "repository-url": "https://example.test/models.git",
    }
    tests = catalog["simtools-tests"]
    tests["ref"] = "main"
    tests["resource-version"] = tests.pop("version")
    corsika = catalog["corsika"][0]
    corsika.pop("version")
    corsika["config-ref"] = corsika.pop("config-version")
    corsika["opt-patch-ref"] = corsika.pop("opt-patch-version")
    simtel = catalog["sim-telarray"][0]
    simtel["source-ref"] = simtel.pop("version")
    simtel["hessio-ref"] = simtel.pop("hessio-version")
    simtel["stdtools-ref"] = simtel.pop("stdtools-version")
    catalog["production-combinations"][0]["corsika"] = "v7.8010"
    return catalog


def test_catalog_derives_corsika_build_id_from_tag(simtools_root_path):
    """Use source tags for selection and derive the legacy build ID."""
    catalog = _load_catalog(simtools_root_path)
    combination = catalog["production-combinations"][0]
    corsika = next(
        item for item in catalog["corsika"] if item["source-ref"] == combination["corsika"]
    )
    build_id = corsika["source-ref"].removeprefix("v").replace(".", "")
    variant = combination.get("cpu-variants", catalog["cpu-variants"])[0]
    matrices = dependency_versions.build_workflow_matrices(catalog)
    production = next(
        item
        for item in matrices["production_matrix"]
        if item["corsika_tag"] == corsika["source-ref"] and item["avx_flag"] == variant
    )

    assert "build-id" not in corsika
    assert production["corsika_tag"] == corsika["source-ref"]
    assert production["corsika_build_id"] == build_id
    assert production["corsika_image"].endswith(
        f":v{build_id}-{variant}{catalog['images']['tag-suffix']}"
    )


def test_corsika_build_id_is_derived_without_a_fixed_length():
    """Derive the legacy build ID directly from the source tag."""
    assert dependency_versions._corsika_build_id({"tag": "v8.10000"}) == "810000"  # pylint: disable=protected-access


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


@pytest.mark.parametrize("component", ["hessio", "stdtools"])
def test_catalog_rejects_refs_without_a_usable_artifact_identifier(component):
    """Fail catalog validation when a valid Git ref cannot produce an ASCII artifact ID."""
    catalog = _readable_catalog()
    catalog["sim-telarray"][0][f"{component}-ref"] = "\u00e9"

    with pytest.raises(ValueError, match="valid OCI image tag"):
        dependency_versions.validate_dependency_catalog(catalog)


def test_simtel_branch_ref_requires_a_safe_build_id():
    """Require a separate image identifier for a branch ref containing a slash."""
    with pytest.raises(ValueError, match="require build-id"):
        dependency_versions._simtel_build_id(  # pylint: disable=protected-access
            {"source-ref": "release/2025"}
        )


def test_catalog_reads_legacy_corsika_fields():
    """Keep schema 0.2 CORSIKA records readable during migration."""
    catalog = _legacy_catalog()
    validated = dependency_versions.validate_dependency_catalog(catalog)
    assert validated["sim_telarray"] == catalog["sim-telarray"]
    assert validated["production-combinations"][0]["sim_telarray"] == "v1.0.0"


def test_legacy_catalog_fields_are_preserved_in_workflow_and_summary():
    """Use legacy names when producing matrices and summary exports."""
    catalog = dependency_versions.validate_dependency_catalog(_legacy_catalog())

    matrices = dependency_versions.build_workflow_matrices(catalog)
    summary = dependency_versions.dependency_catalog_summary(catalog)

    assert matrices["corsika_matrix"][0]["corsika_config_tag"] == "v0.1.0"
    assert matrices["simtel_matrix"][0]["hessio_tag"] == "v1.0.0"
    assert summary["corsika_tables_ref"] == "v1.0.0"
    assert summary["simtools_tests_ref"] == "v0.1.0"


def test_legacy_catalog_rejects_invalid_model_release_tag():
    """Report the release-tag validation error for pre-0.5 catalogs."""
    catalog = _legacy_catalog()
    catalog["model-repository"]["default-version"] = "not-a-release-tag"

    with pytest.raises(ValueError, match="Invalid simulation-model release tags"):
        dependency_versions.validate_dependency_catalog(catalog)


def test_schema_0_5_requires_source_revisions():
    """Keep required pins for catalogs declaring schema 0.5."""
    catalog = _readable_catalog("0.5.0")
    catalog["corsika-interaction-tables"]["revision"] = "a" * 40

    with pytest.raises(ValueError, match="Invalid Git revision"):
        dependency_versions.validate_dependency_catalog(catalog)


def test_schema_0_6_accepts_branch_refs_without_revisions():
    """Use branch names for source checkouts and safe identifiers for images."""
    catalog = _readable_catalog()
    corsika = catalog["corsika"][0]
    corsika["source-ref"] = "release/7.8"
    corsika["build-id"] = "78010"
    catalog["production-combinations"][0]["corsika"] = "release/7.8"
    catalog["sim-telarray"][0]["source-ref"] = "release/2025"
    catalog["sim-telarray"][0]["build-id"] = "release-2025"
    for combination in catalog["production-combinations"]:
        combination["sim-telarray"] = "release/2025"
    catalog["model-repository"]["default-ref"] = "main"
    catalog["simtools-tests"]["ref"] = "release/3"

    catalog = dependency_versions.validate_dependency_catalog(catalog)
    matrix = dependency_versions.build_workflow_matrices(catalog)
    assert matrix["simtel_matrix"][0]["simtel_tag"] == "release/2025"
    assert matrix["simtel_matrix"][0]["simtel_build_id"] == "release-2025"
    assert matrix["production_matrix"][0]["simtel_image"].endswith(":release-2025")
    assert dependency_versions.dependency_catalog_summary(catalog)["dev_simtel_image"].endswith(
        ":release-2025"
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


def test_source_build_matrices_use_platform_entries():
    """Catalogs that pin component sources export platform-specific build matrices."""
    catalog = dependency_versions.validate_dependency_catalog(_readable_catalog())
    catalog["cpu-variants"] = ["generic", "avx2"]
    matrices = dependency_versions.build_workflow_matrices(catalog)

    assert len(matrices["corsika_matrix"]) == 2
    assert len(matrices["corsika_build_matrix"]) == 3
    assert {item["avx_flag"] for item in matrices["corsika_build_matrix"]} == {"generic", "avx2"}
    assert len(matrices["corsika_source_matrix"]) == 1
    assert matrices["corsika_source_matrix"][0]["corsika_config_tag"] == "v0.1.0"
    assert len(matrices["simtel_matrix"]) == 1
    assert len(matrices["simtel_build_matrix"]) == 2
    assert {item["arch"] for item in matrices["simtel_build_matrix"]} == {"amd64", "arm64"}
    assert {
        item["runner"] for item in matrices["simtel_build_matrix"] if item["arch"] == "arm64"
    } == {"ubuntu-24.04-arm"}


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
            lambda data: (
                data.update(
                    {
                        "schema_version": "0.2.0",
                        "archives": {"autoconf": {"version": "2.71"}},
                        "sim-telarray": data.pop("sim_telarray"),
                    }
                ),
                data.pop("simtools-tests"),
            ),
            "Missing dependency catalog keys: simtools-tests",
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


def test_load_dependency_catalog_caches_file_parsing(tmp_test_directory, mocker):
    """Repeated catalog reads reuse the parsed catalog without sharing mutations."""
    catalog_file = tmp_test_directory / "dependency_versions.yml"
    catalog_file.write_text(yaml.safe_dump(_legacy_catalog()), encoding="utf-8")
    safe_load = mocker.spy(dependency_versions.yaml, "safe_load")

    first = dependency_versions.load_dependency_catalog(catalog_file)
    first["python"] = "changed"
    second = dependency_versions.load_dependency_catalog(catalog_file)

    assert second["python"] == "3.14"
    assert safe_load.call_count == 1


def test_find_pyproject_from_environment(monkeypatch, simtools_root_path):
    project_file = simtools_root_path / "pyproject.toml"
    monkeypatch.setenv("SIMTOOLS_PYPROJECT", str(project_file))

    assert dependency_versions.find_pyproject("/") == project_file


def test_find_dependency_versions_from_environment(monkeypatch, tmp_test_directory):
    """Test an explicit catalog-file environment setting wins."""
    catalog_file = tmp_test_directory / "dependency_versions.yml"
    catalog_file.write_text("schema_version: 0.1.0\n", encoding="utf-8")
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
    installed_catalog.write_text("schema_version: 0.1.0\n", encoding="utf-8")
    monkeypatch.delenv("SIMTOOLS_DEPENDENCY_VERSIONS", raising=False)
    monkeypatch.setattr(
        dependency_versions,
        "__file__",
        str(tmp_test_directory / "src" / "simtools" / "dependency_versions.py"),
    )
    monkeypatch.setattr(dependency_versions.sys, "prefix", str(tmp_test_directory))

    assert dependency_versions.find_dependency_versions(tmp_test_directory) == installed_catalog


def test_validate_dependency_catalog_preserves_schema_0_1_contract(simtools_root_path):
    """Test catalogs using the original schema remain accepted."""
    catalog = _legacy_catalog("0.1.0")

    assert dependency_versions.validate_dependency_catalog(catalog)["sim_telarray"]


def test_validate_dependency_catalog_accepts_valid_revisions():
    """Test schema 0.5 catalogs accept their pinned source revisions."""
    catalog = _readable_catalog("0.5.0")
    revision = "a" * 40
    catalog["corsika-interaction-tables"]["revision"] = revision
    catalog["simtools-tests"]["revision"] = revision
    catalog["corsika"][0].update(
        {"source-revision": revision, "config-revision": revision, "opt-patch-revision": revision}
    )
    catalog["sim-telarray"][0].update(
        {"revision": revision, "hessio-revision": revision, "stdtools-revision": revision}
    )
    validated = dependency_versions.validate_dependency_catalog(catalog)
    assert validated["corsika"][0]["source-revision"] == revision
    assert validated["sim_telarray"][0]["revision"] == revision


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


def test_build_workflow_matrices_selects_private_source_snapshots():
    """Use a deterministic private snapshot only when every source is pinned."""
    catalog = _readable_catalog("0.8.0")
    catalog["model-repository"]["compatible-versions"] = ">=0.1.0"
    revision = "a" * 40
    catalog["corsika"][0].update(
        {
            "source-revision": revision,
            "config-revision": revision,
            "opt-patch-revision": revision,
        }
    )
    catalog["sim-telarray"][0].update(
        {"revision": revision, "hessio-revision": revision, "stdtools-revision": revision}
    )
    digest = "sha256:" + "b" * 64
    catalog["corsika"][0]["source-snapshot-digest"] = digest
    catalog["sim-telarray"][0]["source-snapshot-digest"] = digest

    catalog = dependency_versions.validate_dependency_catalog(catalog)
    matrices = dependency_versions.build_workflow_matrices(catalog)

    assert matrices["corsika_source_matrix"][0]["corsika_source_snapshot"] == (
        f"ghcr.io/gammasim/corsika7-build-inputs@{digest}"
    )
    assert matrices["simtel_matrix"][0]["simtel_source_snapshot"] == (
        f"ghcr.io/gammasim/simtel-array-build-inputs@{digest}"
    )
    assert (
        dependency_versions._source_snapshot_image(  # pylint: disable=protected-access
            "corsika7-build-inputs", "", (revision, revision, revision)
        )
        == ""
    )
    assert (
        dependency_versions._source_snapshot_image(  # pylint: disable=protected-access
            "corsika7-build-inputs", digest, (revision, "", revision)
        )
        == ""
    )
    summary = dependency_versions.dependency_catalog_summary(catalog)
    assert (
        summary["default_corsika_source_snapshot"]
        == matrices["corsika_source_matrix"][0]["corsika_source_snapshot"]
    )
    assert (
        summary["default_simtel_source_snapshot"]
        == matrices["simtel_matrix"][0]["simtel_source_snapshot"]
    )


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


def test_dependency_catalog_environment_supports_schema_0_1(simtools_root_path):
    """Test the legacy catalog environment excludes simtools-tests settings."""
    catalog = dependency_versions.validate_dependency_catalog(_legacy_catalog("0.1.0"))

    environment = dependency_versions.dependency_catalog_environment(catalog)

    assert environment == {
        "SIMTOOLS_SIMULATION_MODELS_GIT_REVISION": _model_revision(catalog),
    }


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
    """Test the YAML catalog conforms to the project schema."""
    import jsonschema

    catalog = _load_catalog(simtools_root_path)
    schema_path = simtools_root_path / "src/simtools/schemas/dependency_versions.schema.yml"
    schemas = list(yaml.safe_load_all(schema_path.read_text(encoding="utf-8")))
    schemas_by_version = {item["schema_version"]: item for item in schemas}
    for schema_version in dependency_versions._readable_ref_schemas():
        source_ref_pattern = schemas_by_version[schema_version]["definitions"]["source-ref"][
            "pattern"
        ]
        assert source_ref_pattern == dependency_versions.SOURCE_REF_PATTERN.pattern
    schema = schemas_by_version[catalog["schema_version"]]

    jsonschema.validate(catalog, schema)
    assert {item["schema_version"] for item in schemas} == {
        "0.1.0",
        "0.2.0",
        "0.3.0",
        "0.4.0",
        "0.5.0",
        "0.6.0",
        "0.7.0",
        "0.8.0",
        "0.9.0",
        "0.10.0",
    }
    assert "simtools-tests" not in schemas_by_version["0.1.0"]["required"]
    assert "simtools-tests" in schemas_by_version["0.2.0"]["required"]
    assert catalog["schema_version"] in schemas_by_version
    legacy_schema = next(schema for schema in schemas if "simtools-tests" not in schema["required"])
    tagged_schema = next(schema for schema in schemas if "simtools-tests" in schema["required"])
    assert "simtools-tests" not in legacy_schema["required"]
    assert "simtools-tests" in tagged_schema["required"]
    assert "default-ref" in schema["properties"]["model-repository"]["required"]
    assert "resource-version" in schema["properties"]["simtools-tests"]["required"]
    assert "source-revision" not in schema["definitions"]["corsika"]["required"]
    assert "revision" not in schema["definitions"]["simtel"]["required"]
    assert "source-revision" in schemas_by_version["0.5.0"]["definitions"]["corsika"]["required"]


def test_catalog_refs_drive_unpinned_builds():
    """Build matrices and runtime settings use readable refs without Git pins."""
    catalog = dependency_versions.validate_dependency_catalog(_readable_catalog())
    matrix = dependency_versions.build_workflow_matrices(catalog)
    assert matrix["corsika_source_matrix"][0]["corsika_tag"] == "v7.8010"
    assert matrix["corsika_source_matrix"][0]["corsika_source_revision"] == ""
    assert matrix["simtel_matrix"][0]["simtel_tag"] == "v1.0.0"
    assert matrix["simtel_matrix"][0]["simtel_revision"] == ""
    environment = dependency_versions.dependency_catalog_environment(catalog)
    assert environment["SIMTOOLS_SIMULATION_MODELS_GIT_REVISION"] == "v0.1.0"
    assert environment["SIMTOOLS_TESTS_REF"] == "main"
    assert "SIMTOOLS_TESTS_REVISION" not in environment


@pytest.mark.parametrize("revision", ["a" * 40, "short"])
def test_catalog_optional_test_revision(revision):
    """Validate optional test pins and export them only when supplied."""
    catalog = _readable_catalog()
    catalog["simtools-tests"]["revision"] = revision
    if revision == "short":
        with pytest.raises(ValueError, match="Invalid Git revision"):
            dependency_versions.validate_dependency_catalog(catalog)
    else:
        validated = dependency_versions.validate_dependency_catalog(catalog)
        assert (
            dependency_versions.dependency_catalog_environment(validated)["SIMTOOLS_TESTS_REVISION"]
            == revision
        )


@pytest.mark.parametrize("source_catalog", [False, True])
def test_default_catalog_prefers_running_installation(
    monkeypatch, tmp_test_directory, source_catalog
):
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
    expected = installed
    if source_catalog:
        expected = root / "installation" / "dependency_versions.yml"
        expected.write_text("schema_version: source\n")
    assert dependency_versions.find_dependency_versions() == expected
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


def test_historical_model_database_key_is_normalized_without_mutation():
    catalog = _legacy_catalog()
    catalog[dependency_versions.LEGACY_MODEL_KEY] = catalog.pop(dependency_versions.MODEL_KEY)
    normalized = dependency_versions.validate_dependency_catalog(catalog)
    assert dependency_versions.MODEL_KEY in normalized
    assert dependency_versions.LEGACY_MODEL_KEY in catalog
    assert dependency_versions.LEGACY_MODEL_KEY not in normalized


@pytest.mark.parametrize(
    ("mutator", "error"),
    [
        (
            lambda data: data["archives"]["gsl"].update({"sha256": "invalid"}),
            "Invalid SHA-256 checksum",
        ),
        (
            lambda data: data["corsika"][0].update({"source-revision": "short"}),
            "Invalid Git revision",
        ),
        (
            lambda data: data["sim-telarray"][0].update({"revision": "short"}),
            "Invalid Git revision",
        ),
        (
            lambda data: data["corsika"][0].update(
                {"source-snapshot-digest": "sha256:" + "a" * 64}
            ),
            "requires all source revisions",
        ),
        (
            lambda data: data["sim-telarray"][0].update(
                {"source-snapshot-digest": "sha256:" + "a" * 64}
            ),
            "requires all source revisions",
        ),
    ],
)
def test_legacy_catalog_rejects_invalid_pins(mutator, error):
    """Keep validating source pins and checksums in catalogs before schema 0.9.0."""
    catalog = _readable_catalog()
    mutator(catalog)

    with pytest.raises(ValueError, match=error):
        dependency_versions.validate_dependency_catalog(catalog)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.8.0", False),
        ("0.9.0", True),
        ("0.10.0", True),
        ("latest", False),
        (None, False),
    ],
)
def test_uses_image_catalog_follows_the_schema(version, expected):
    """Select the image catalog format from the required keys of the version's schema."""
    assert dependency_versions._uses_image_catalog(version) is expected  # pylint: disable=protected-access


def _schema_documents():
    """Return the dependency catalog schema documents keyed by schema version."""
    schema_path = (
        Path(dependency_versions.__file__).resolve().parents[1]
        / "schemas"
        / "dependency_versions.schema.yml"
    )
    documents = yaml.safe_load_all(schema_path.read_text(encoding="utf-8"))
    return {document["schema_version"]: document for document in documents}


def test_image_catalog_references_follow_images_section(simtools_root_path):
    """Image references combine the configured registry, component tags, and tag suffix."""
    catalog = _load_catalog(simtools_root_path)
    production = dependency_versions.build_workflow_matrices(catalog)["production_matrix"]
    entry = next(
        item
        for item in production
        if item["corsika_tag"] == "v7.8010" and item["avx_flag"] == "avx2"
    )

    assert entry["corsika_image"] == "ghcr.io/gammasim/corsika7:v78010-avx2-gl1"
    assert entry["simtel_image"] == "ghcr.io/gammasim/sim_telarray:v2025-11-30-rc-gl1"
    assert entry["corsika_build_id"] == "78010"
    assert entry["simtel_tag"] == "v2025-11-30-rc"
    assert entry["simtel_build_id"] == "v2025-11-30-rc"


@pytest.mark.parametrize(
    ("registry", "suffix", "corsika_image", "simtel_image"),
    [
        (
            "registry.example.org/images",
            "",
            "registry.example.org/images/corsika7:v78010-generic",
            "registry.example.org/images/sim_telarray:v2025-11-30-rc",
        ),
        (
            "ghcr.io/gammasim",
            "-rc2",
            "ghcr.io/gammasim/corsika7:v78010-generic-rc2",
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


def test_image_catalog_summary_omits_source_build_values(simtools_root_path):
    """Image catalogs do not export values used only by retired source-build workflows."""
    summary = dependency_versions.dependency_catalog_summary(_load_catalog(simtools_root_path))

    assert summary["dev_simtel_image"] == "ghcr.io/gammasim/sim_telarray:v2025-11-30-rc-gl1"
    for key in (
        "build_base_image",
        "autoconf_version",
        "autoconf_sha256",
        "gsl_version",
        "gsl_sha256",
        "default_corsika_source_snapshot",
        "default_simtel_source_snapshot",
    ):
        assert key not in summary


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
        jsonschema.validate(catalog, _schema_documents()["0.10.0"])


def test_image_catalog_schema_accepts_default_suffix(simtools_root_path):
    """An empty tag suffix is valid and is the schema default."""
    catalog = _load_catalog(simtools_root_path)
    catalog["images"] = {"registry": "ghcr.io/gammasim"}

    jsonschema.validate(catalog, _schema_documents()["0.10.0"])
    entry = dependency_versions.build_workflow_matrices(catalog)["production_matrix"][0]
    assert entry["corsika_image"] == "ghcr.io/gammasim/corsika7:v78010-generic"


def test_required_catalog_keys_come_from_the_schema():
    """Required top-level keys are read from the schema of the catalog version."""
    required = dependency_versions._required_catalog_keys  # pylint: disable=protected-access
    assert "images" in required("0.10.0")
    assert "sim_telarray" in required("0.10.0")
    assert "sim-telarray" in required("0.9.0")
    assert "archives" not in required("0.9.0")
    assert "archives" in required("0.8.0")
    assert "simtools-tests" not in required("0.1.0")
    # An unknown version falls back to the newest schema.
    assert required("9.9.9") == required("0.10.0")
    assert required(None) == required("0.10.0")


@pytest.mark.parametrize("suffix", ["-\u00e9", "-gl\u0661", "gl1", "-", "-gl 1"])
def test_image_tag_suffix_rejects_non_ascii_and_malformed(suffix):
    """The tag suffix pattern accepts only ASCII characters, as the schema does."""
    assert dependency_versions.IMAGE_TAG_SUFFIX_PATTERN.fullmatch(suffix) is None


@pytest.mark.parametrize("suffix", ["", "-gl1", "-r2.1_a"])
def test_image_tag_suffix_accepts_ascii(suffix):
    """Valid ASCII suffixes pass."""
    assert dependency_versions.IMAGE_TAG_SUFFIX_PATTERN.fullmatch(suffix) is not None


def test_legacy_catalog_uses_original_sim_telarray_key():
    """Schema 0.2 catalogs declare sim-telarray on disk and are normalized for consumers."""
    catalog = _legacy_catalog("0.2.0")
    assert "sim-telarray" in catalog
    validated = dependency_versions.validate_dependency_catalog(catalog)
    assert "sim-telarray" not in validated
    assert validated["sim_telarray"][0]["version"] == "v1.0.0"
    assert validated["production-combinations"][0]["sim_telarray"] == "v1.0.0"


def test_current_catalog_uses_sim_telarray_key(simtools_root_path):
    catalog = _load_catalog(simtools_root_path)
    assert catalog["schema_version"] == "0.10.0"
    assert "sim-telarray" not in catalog
    assert "sim_telarray" in catalog
    assert all(
        "sim-telarray" not in combination for combination in catalog["production-combinations"]
    )


def test_schema_0_10_0_validates_sim_telarray_catalog(simtools_root_path):
    catalog = _load_catalog(simtools_root_path)
    validated = dependency_versions.validate_dependency_catalog(copy.deepcopy(catalog))
    assert validated["sim_telarray"] == catalog["sim_telarray"]
    assert validated["obdeect"] == catalog["obdeect"]
    assert "sim-telarray" not in validated


def test_schema_0_9_0_catalog_with_sim_telarray_key_is_normalized(simtools_root_path):
    """Catalogs of schema 0.9.0 declare sim-telarray; consumers receive sim_telarray."""
    legacy = copy.deepcopy(_load_catalog(simtools_root_path))
    legacy["schema_version"] = "0.9.0"
    legacy["sim-telarray"] = legacy.pop("sim_telarray")
    for combination in legacy["production-combinations"]:
        combination["sim-telarray"] = combination.pop("sim_telarray")
    original = copy.deepcopy(legacy)

    validated = dependency_versions.validate_dependency_catalog(legacy)

    assert validated["schema_version"] == "0.9.0"
    assert "sim-telarray" not in validated
    assert validated["sim_telarray"][0]["source-ref"]
    assert all(
        "sim_telarray" in combination and "sim-telarray" not in combination
        for combination in validated["production-combinations"]
    )
    assert legacy == original


def test_schema_0_9_0_catalog_requires_sim_telarray_spelling(simtools_root_path):
    """A 0.9.0 catalog with the current key does not satisfy its own schema."""
    catalog = copy.deepcopy(_load_catalog(simtools_root_path))
    catalog["schema_version"] = "0.9.0"
    with pytest.raises(ValueError, match="Missing dependency catalog keys: sim-telarray"):
        dependency_versions.validate_dependency_catalog(catalog)


def test_schema_documents_use_sim_telarray_from_0_10_0():
    for version, schema in _schema_documents().items():
        if tuple(map(int, version.split("."))) >= (0, 10, 0):
            assert "sim_telarray" in schema["required"]
            assert "sim-telarray" not in schema["required"]
        else:
            assert "sim-telarray" in schema["required"]


def test_legacy_catalog_still_requires_production_combinations():
    catalog = _legacy_catalog("0.2.0")
    catalog.pop("production-combinations")
    with pytest.raises(
        ValueError, match="Missing dependency catalog keys: production-combinations"
    ):
        dependency_versions.validate_dependency_catalog(catalog)


_LEGACY_DEFAULT = "v0.17.1"
_CATALOG = {dependency_versions.LEGACY_MODEL_KEY: {"default-tag": _LEGACY_DEFAULT}}
_INVALID_CONTRACT = "Invalid|nonempty|not a supported stable release"


def test_release_in_repository_with_different_owner(monkeypatch, tmp_test_directory):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    source = str(Path(tmp_test_directory).resolve())
    git = ["git", "-C", source]
    subprocess.run([*git, "init"], check=True, capture_output=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "model fixture",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run([*git, "tag", _LEGACY_DEFAULT], check=True, capture_output=True)
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    untrusted = subprocess.run([*git, "tag", "--points-at", "HEAD"], capture_output=True)
    assert untrusted.returncode != 0
    assert b"dubious ownership" in untrusted.stderr

    result = dependency_versions.validate_release(tmp_test_directory, _CATALOG)
    assert result[dependency_versions.STATUS_KEY] == "compatible"
    assert result[dependency_versions.VERSION_KEY] == "0.17.1"


@pytest.mark.parametrize(("tag", "accepted"), [(_LEGACY_DEFAULT, True), ("v0.17.2", False)])
def test_historical_release_constraint(monkeypatch, tmp_test_directory, tag, accepted):
    monkeypatch.setattr(
        dependency_versions.subprocess, "run", Mock(return_value=SimpleNamespace(stdout=tag))
    )
    if accepted:
        result = dependency_versions.validate_release(tmp_test_directory, _CATALOG)
        assert result[dependency_versions.VERSION_KEY] == "0.17.1"
        assert result[dependency_versions.STATUS_KEY] == "compatible"
    else:
        with pytest.raises(ValueError, match=r"Allowed ==0\.17\.1"):
            dependency_versions.validate_release(tmp_test_directory, _CATALOG)


@pytest.mark.parametrize("default", ["main", "v0.18.0rc1", "v0.18.0.dev1"])
def test_unreleased_default(default):
    with pytest.raises(ValueError, match=_INVALID_CONTRACT):
        dependency_versions.get_contract({dependency_versions.MODEL_KEY: {"default-ref": default}})


@pytest.mark.parametrize("tags", ["main", "v0.17.1\nv0.17.2", ""])
@pytest.mark.parametrize("development", [False, True])
def test_unknown_version(monkeypatch, tmp_test_directory, tags, development):
    monkeypatch.setattr(
        dependency_versions.subprocess, "run", Mock(return_value=SimpleNamespace(stdout=tags))
    )
    if development:
        result = dependency_versions.validate_release(
            tmp_test_directory, _CATALOG, development=True
        )
        assert result[dependency_versions.STATUS_KEY] == dependency_versions.DEVELOPMENT_STATUS
    else:
        with pytest.raises(ValueError, match="Tags at selected revision") as error:
            dependency_versions.validate_release(tmp_test_directory, _CATALOG)
        found_tags = ", ".join(tags.splitlines()) if tags else "none"
        assert f"Tags at selected revision: {found_tags}." in str(error.value)
        assert "Required: exactly one stable release tag. Allowed ==0.17.1" in str(error.value)
