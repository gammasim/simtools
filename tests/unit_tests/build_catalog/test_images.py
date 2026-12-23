"""Tests for simtools.build_catalog.images."""

from pathlib import Path

import jsonschema
import pytest
import yaml

from simtools.build_catalog import images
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
        for item in images.build_workflow_matrices(catalog)["production_matrix"]
        if item["corsika_tag"] == corsika["source-ref"] and item["avx_flag"] == variant
    )

    assert "build-id" not in corsika
    assert production["corsika_build_id"] == build_id
    assert production["corsika_image"].endswith(
        f":v{build_id}-{variant}{catalog['images']['tag-suffix']}"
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
    matrix = images.build_workflow_matrices(catalog)
    assert matrix["production_matrix"][0]["simtel_tag"] == "release/2025"
    assert matrix["production_matrix"][0]["simtel_build_id"] == "release-2025"
    assert matrix["production_matrix"][0]["simtel_image"].endswith(":release-2025-gl1")
    assert images.dependency_catalog_summary(catalog)["dev_simtel_image"].endswith(
        ":release-2025-gl1"
    )


def test_load_dependency_catalog_and_build_matrices(simtools_root_path, monkeypatch):
    """Image catalogs export the production matrix only."""
    monkeypatch.chdir(simtools_root_path)
    catalog = dependency_versions.load_dependency_catalog()
    matrices = images.build_workflow_matrices(catalog)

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
    summary = images.dependency_catalog_summary(catalog)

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


def test_build_workflow_matrices_uses_optional_image_digests(simtools_root_path):
    """Test optional immutable image references are propagated to production matrices."""
    catalog = _load_catalog(simtools_root_path)
    digest = "sha256:" + "a" * 64
    catalog["corsika"][0]["image-digests"] = {"generic": digest}
    catalog["sim_telarray"][0]["image-digest"] = digest

    dependency_versions.validate_dependency_catalog(catalog)
    matrix = images.build_workflow_matrices(catalog)["production_matrix"]

    assert matrix[0]["corsika_image"] == f"ghcr.io/gammasim/corsika7@{digest}"
    assert matrix[0]["simtel_image"] == f"ghcr.io/gammasim/sim_telarray@{digest}"


def test_production_matrix_uses_global_cpu_variants_by_default(simtools_root_path):
    """Test production combinations inherit the catalog CPU variants."""
    catalog = _load_catalog(simtools_root_path)
    expected = images.build_workflow_matrices(catalog)["production_matrix"]
    catalog["production-combinations"][0].pop("cpu-variants", None)

    matrix = images.build_workflow_matrices(catalog)["production_matrix"]

    assert matrix == expected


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

    entry = images.build_workflow_matrices(catalog)["production_matrix"][0]
    summary = images.dependency_catalog_summary(catalog)

    assert entry["corsika_image"] == corsika_image
    assert entry["simtel_image"] == simtel_image
    assert summary["dev_corsika_image"] == corsika_image
    assert summary["dev_simtel_image"] == simtel_image


def test_image_catalog_schema_accepts_default_suffix(simtools_root_path):
    """An empty tag suffix is valid and is the schema default."""
    catalog = _load_catalog(simtools_root_path)
    catalog["images"] = {"registry": "ghcr.io/gammasim"}
    jsonschema.validate(catalog, _schema_document())
    entry = images.build_workflow_matrices(catalog)["production_matrix"][0]
    assert entry["corsika_image"] == "ghcr.io/gammasim/corsika7:v78050-generic"
