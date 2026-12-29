"""Image references, production image matrix, and build summary of the dependency catalog."""

from simtools.model_repository import catalog_identifiers as identifiers
from simtools.model_repository import dependency_versions
from simtools.model_repository.compatibility import MODEL_KEY


def corsika_source_tag_for_build_id(build_id, catalog=None):
    """Return the CORSIKA source tag matching a build identifier."""
    if catalog is None:
        catalog = dependency_versions.load_dependency_catalog()
    matches = [
        component["source-ref"]
        for component in catalog.get("corsika", [])
        if str(identifiers.corsika_build_id(component)) == str(build_id)
    ]
    if len(matches) > 1:
        raise ValueError(f"Multiple CORSIKA source tags match build ID {build_id!r}: {matches}")
    return matches[0] if matches else None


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
        "corsika_build_id": identifiers.corsika_build_id(corsika),
        "corsika_image": _image_reference(
            f"{registry}/corsika7",
            f"v{identifiers.corsika_build_id(corsika)}-{variant}{suffix}",
            corsika.get("image-digests", {}).get(variant),
        ),
        "simtel_tag": simtel["source-ref"],
        "simtel_build_id": identifiers.simtel_build_id(simtel),
        "simtel_image": _image_reference(
            f"{registry}/sim_telarray",
            f"{identifiers.simtel_build_id(simtel)}{suffix}",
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
        "model_repository_revision": dependency_versions.model_repository_revision(catalog),
        "simtools_tests_repository": test_resources["repository"],
        "simtools_tests_url": test_resources["source-url"],
        "simtools_tests_ref": test_resources["ref"],
        "simtools_tests_resource_version": test_resources["resource-version"],
        "simtools_tests_revision": test_resources.get("revision", ""),
        "dev_corsika_image": _image_reference(
            f"{registry}/corsika7",
            f"v{identifiers.corsika_build_id(default_corsika)}-generic{suffix}",
            default_corsika.get("image-digests", {}).get("generic"),
        ),
        "dev_simtel_image": _image_reference(
            f"{registry}/sim_telarray",
            f"{identifiers.simtel_build_id(default_simtel)}{suffix}",
            default_simtel.get("image-digest"),
        ),
    }
