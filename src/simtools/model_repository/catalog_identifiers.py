"""Identifiers of catalog components: CORSIKA build IDs and sim_telarray image tags."""

import re

CORSIKA_TAG_PATTERN = re.compile(r"^v\d+\.\d+$")


IMAGE_TAG_PATTERN = re.compile(r"^\w[\w.-]{0,127}$", re.ASCII)


def corsika_build_id(component):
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


def safe_build_id(source_ref, build_id=None):
    """Return an OCI-safe identifier while preserving readable ref fragments."""
    if build_id is None:
        build_id = re.sub(r"[^\w.-]+", "-", source_ref or "", flags=re.ASCII).strip("-")
    if not isinstance(build_id, str) or IMAGE_TAG_PATTERN.fullmatch(build_id) is None:
        raise ValueError(
            "sim_telarray build-id must be a valid OCI image tag when its source ref "
            f"is not safe for image names: {build_id!r}"
        )
    return build_id


def simtel_build_id(component):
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
    return safe_build_id(source_ref, build_id)
