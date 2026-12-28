"""Tests for ci/dependency_pins.py (loaded from its path; it is not part of the package)."""

import importlib.util
import os
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

SCRIPT_PATH = Path(__file__).parents[3] / "ci" / "dependency_pins.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("dependency_pins", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dependency_pins = _load_module()


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Remove CI branch and companion variables so no companion ref resolves by accident."""
    names = ["GITHUB_HEAD_REF", "GITHUB_REF_NAME", "GITHUB_REF_TYPE", "CI_COMMIT_BRANCH"]
    names += ["CI_MERGE_REQUEST_SOURCE_BRANCH_NAME"]
    names += [name for name in os.environ if name.startswith("COMPANION_")]
    for name in names:
        monkeypatch.delenv(name, raising=False)


def _write_catalog(directory, **versions):
    """Write a catalog with one section per package; a None version omits the key."""
    lines = ["python: '3.14'", "simtools-tests:", "  resource-version: v1.0.0"]
    for package, version in versions.items():
        lines += [f"{package}:", f"  source-url: https://example.invalid/{package}.git"]
        if version is not None:
            lines.append(f"  version: {version}")
    catalog = directory / "dependency_versions.yml"
    catalog.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return catalog


def _write_pyproject(directory, *dependencies):
    pyproject = directory / "pyproject.toml"
    entries = ", ".join(f'"{dependency}"' for dependency in dependencies)
    pyproject.write_text(f"[project]\ndependencies = [{entries}]\n", encoding="utf-8")
    return pyproject


def test_pinned_versions_reads_sections_with_version(tmp_test_directory):
    catalog = _write_catalog(tmp_test_directory, obdeect="0.18.0", numpy="2.0", other=None)
    assert dependency_pins.pinned_versions(catalog) == {
        "obdeect": Version("0.18.0"),
        "numpy": Version("2.0"),
    }


def test_pinned_versions_requires_a_pin(tmp_test_directory):
    catalog = _write_catalog(tmp_test_directory, obdeect=None)
    with pytest.raises(ValueError, match="pins no package"):
        dependency_pins.pinned_versions(catalog)


def test_pyproject_requirements_groups_by_name(tmp_test_directory):
    pyproject = _write_pyproject(tmp_test_directory, "numpy", "obdeect==0.18", "obdeect>=0.1")
    requirements = dependency_pins.pyproject_requirements(pyproject)
    assert [str(entry) for entry in requirements["obdeect"]] == ["obdeect==0.18", "obdeect>=0.1"]
    assert [str(entry) for entry in requirements["numpy"]] == ["numpy"]


@pytest.mark.parametrize("requirement", ["obdeect==0.18", "obdeect==0.18.0"])
def test_pyproject_error_accepts_exact_pin(requirement):
    error = dependency_pins.pyproject_error(
        "obdeect", [Requirement(requirement)], Version("0.18.0")
    )
    assert error is None


@pytest.mark.parametrize(
    "requirement",
    ["obdeect>=0.18", "obdeect~=0.18.0", "obdeect==0.19.2", "obdeect", "obdeect==0.18,<1"],
)
def test_pyproject_error_rejects_other_specifiers(requirement):
    error = dependency_pins.pyproject_error(
        "obdeect", [Requirement(requirement)], Version("0.18.0")
    )
    assert "Set the requirement to 'obdeect==0.18.0'" in error


@pytest.mark.parametrize("count", [0, 2])
def test_pyproject_error_requires_single_entry(count):
    requirements = [Requirement("obdeect==0.18.0")] * count
    error = dependency_pins.pyproject_error("obdeect", requirements, Version("0.18.0"))
    assert f"exactly once in project.dependencies (found {count})" in error


def test_installed_error_accepts_matching_version():
    assert dependency_pins.installed_error("obdeect", "0.18", Version("0.18.0")) is None


def test_installed_error_reports_mismatch():
    error = dependency_pins.installed_error("obdeect", "0.19.2", Version("0.18.0"))
    assert "Installed obdeect 0.19.2 differs from obdeect 0.18.0" in error


def test_installed_error_reports_missing_package():
    error = dependency_pins.installed_error("obdeect", None, Version("0.18.0"))
    assert error.startswith("obdeect is not installed")


def test_installed_version():
    assert dependency_pins.installed_version("pytest") == metadata.version("pytest")
    assert dependency_pins.installed_version("not-an-installed-package") is None


def test_companion_ref(monkeypatch):
    assert dependency_pins.companion_ref("pytest") == (None, None)
    assert dependency_pins.companion_ref("obdeect") == (None, None)
    monkeypatch.setenv("COMPANION_OBDEECT_REF", "obdeect-19")
    assert dependency_pins.companion_ref("obdeect") == ("obdeect-19", "override")


def test_main_check_pyproject(tmp_test_directory, capsys):
    catalog = _write_catalog(tmp_test_directory, obdeect="0.18.0", numpy="2.0")
    pyproject = _write_pyproject(tmp_test_directory, "obdeect==0.18", "numpy==2.0.0")
    args = ["--catalog", str(catalog), "check-pyproject", "--pyproject", str(pyproject)]
    assert dependency_pins.main(args) == 0

    _write_pyproject(tmp_test_directory, "obdeect>=0.18")
    assert dependency_pins.main(args) == 1
    errors = capsys.readouterr().err
    assert "requires 'obdeect>=0.18'" in errors
    assert "must list numpy exactly once" in errors


def test_main_check_installed_matches_catalog(tmp_test_directory, capsys):
    catalog = _write_catalog(tmp_test_directory, pytest=metadata.version("pytest"))
    assert dependency_pins.main(["--catalog", str(catalog), "check-installed"]) == 0
    assert "pytest" in capsys.readouterr().out


def test_main_check_installed_reports_mismatch(tmp_test_directory, capsys):
    catalog = _write_catalog(tmp_test_directory, pytest="999.0.0")
    assert dependency_pins.main(["--catalog", str(catalog), "check-installed"]) == 1
    assert "differs from pytest 999.0.0" in capsys.readouterr().err


def test_main_check_installed_skips_companion_ref(tmp_test_directory, monkeypatch, capsys):
    monkeypatch.setenv("COMPANION_OBDEECT_REF", "obdeect-19")
    catalog = _write_catalog(tmp_test_directory, obdeect="999.0.0")
    assert dependency_pins.main(["--catalog", str(catalog), "check-installed"]) == 0
    assert "from ref 'obdeect-19' (override)" in capsys.readouterr().out


def test_main_reports_invalid_catalog(tmp_test_directory, capsys):
    catalog = _write_catalog(tmp_test_directory, obdeect=None)
    assert dependency_pins.main(["--catalog", str(catalog), "check-installed"]) == 2
    assert capsys.readouterr().err.startswith("error:")
