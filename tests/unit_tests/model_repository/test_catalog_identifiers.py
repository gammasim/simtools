"""Tests for simtools.model_repository.catalog_identifiers."""

import pytest

from simtools.build_catalog import images
from simtools.model_repository import catalog_identifiers as identifiers
from simtools.model_repository import dependency_versions


def _load_catalog(simtools_root_path):
    return dependency_versions.load_dependency_catalog(
        simtools_root_path / "dependency_versions.yml"
    )


def test_corsika_build_id_is_derived_without_a_fixed_length():
    """Derive the build ID directly from the source ref."""
    build_id = identifiers.corsika_build_id(  # pylint: disable=protected-access
        {"source-ref": "v8.10000"}
    )
    assert build_id == "810000"


@pytest.mark.parametrize("build_id", ["latest", "\u0661\u0662", "12\u0663"])
def test_corsika_build_id_rejects_non_numeric_explicit_value(build_id):
    """Reject explicit CORSIKA build IDs that cannot be used in image names."""
    with pytest.raises(ValueError, match="must contain only digits"):
        identifiers.corsika_build_id({"build-id": build_id})  # pylint: disable=protected-access


@pytest.mark.parametrize("build_id", ["v2025-11-30-rc", "_build.01", "a" * 128])
def test_simtel_build_id_accepts_ascii_image_tags(build_id):
    """Allow ASCII letters, digits, underscores, dots, and hyphens in OCI tags."""
    assert identifiers.simtel_build_id({"source-ref": build_id}) == build_id  # pylint: disable=protected-access


@pytest.mark.parametrize("build_id", ["\u00e9build", "build\u00e9", "\u0661", "a" * 129])
def test_simtel_build_id_rejects_invalid_explicit_image_tags(build_id):
    """Reject Unicode characters and overlong OCI image identifiers."""
    with pytest.raises(ValueError, match="valid OCI image tag"):
        identifiers.simtel_build_id(  # pylint: disable=protected-access
            {"source-ref": "main", "build-id": build_id}
        )


def test_safe_build_id_replaces_unicode_characters():
    """Sanitize source refs into ASCII image identifiers."""
    assert identifiers.safe_build_id("release/\u00e9build") == "release-build"  # pylint: disable=protected-access


def test_simtel_branch_ref_requires_a_safe_build_id():
    """Require a separate image identifier for a branch ref containing a slash."""
    with pytest.raises(ValueError, match="require build-id"):
        identifiers.simtel_build_id(  # pylint: disable=protected-access
            {"source-ref": "release/2025"}
        )


def test_image_catalog_references_follow_images_section(simtools_root_path):
    """Image references combine the configured registry, component tags, and tag suffix."""
    catalog = _load_catalog(simtools_root_path)
    production = images.build_workflow_matrices(catalog)["production_matrix"]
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
