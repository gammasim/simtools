"""Tests for simtools.runtime.installed_software."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from astropy import units as u

from simtools.runtime import (
    installed_software,
)


def _write_interaction_table_manifest(table_path):
    """Create a compact manifest fixture for dependency validation tests."""
    table_path = Path(str(table_path))
    groups = {
        "common": [{"path": "common.dat", "size": 5}],
        "electromagnetic": {"egs4": [{"path": "egs.dat", "size": 3}]},
        "low_energy": {"urqmd": [{"path": "urqmd.dat", "size": 4}]},
        "high_energy": {
            "qgs3": [
                {"path": "qgsdat-III", "size": 6},
                {"path": "sectnu-III", "size": 7},
            ],
            "epos": [{"path": "epos.iniev", "size": 8}],
        },
    }
    manifest = {"schema_version": "1.0.0", "files": groups}
    for entries in (
        groups["common"],
        groups["electromagnetic"]["egs4"],
        groups["low_energy"]["urqmd"],
        groups["high_energy"]["qgs3"],
        groups["high_energy"]["epos"],
    ):
        for entry in entries:
            content = b"x" * entry["size"]
            (table_path / entry["path"]).write_bytes(content)
            entry["sha256"] = hashlib.sha256(content).hexdigest()
    (table_path / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")


def _dependency_context(run_context, **software_values):
    """Return a run context with the selected software settings."""
    software = SimpleNamespace(
        **{
            "sim_telarray_exe": None,
            "corsika_exe": None,
            "corsika_exe_curved": None,
            "corsika_interaction_table_path": None,
            "corsika_interaction_models": ("qgs3", "urqmd"),
            "corsika_path": None,
            "sim_telarray_path": None,
            **software_values,
        }
    )
    return run_context.replace(args={}, software=software)


def _mock_corsika_config(run_context, table_path):
    """Return a context with valid CORSIKA dependency values."""
    table_path = Path(str(table_path))
    return _dependency_context(
        run_context,
        sim_telarray_exe=table_path / "sim_telarray",
        corsika_exe=table_path / "corsika",
        corsika_exe_curved=table_path / "corsika_curved",
        corsika_interaction_table_path=table_path,
        corsika_interaction_models=("qgs3", "urqmd"),
        corsika_path=table_path,
        sim_telarray_path=table_path,
    )


def test_validate_simulation_dependencies_accepts_manifest(tmp_test_directory, run_context):
    """A hydrated manifest and all selected files satisfy CORSIKA validation."""
    _write_interaction_table_manifest(tmp_test_directory)
    context = _mock_corsika_config(run_context, tmp_test_directory)

    installed_software.validate_simulation_dependencies({"corsika"}, context=context)


def test_validate_simulation_dependencies_accepts_manifest_without_digests(
    tmp_test_directory, run_context
):
    _write_interaction_table_manifest(tmp_test_directory)
    manifest_path = tmp_test_directory / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    for group in manifest["files"].values():
        for entries in group.values() if isinstance(group, dict) else [group]:
            for entry in entries:
                entry.pop("sha256")
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    context = _mock_corsika_config(run_context, tmp_test_directory)
    installed_software.validate_simulation_dependencies("corsika", context=context)
    (Path(tmp_test_directory) / "common.dat").write_bytes(b"x")
    with pytest.raises(ValueError, match="size mismatch"):
        installed_software.validate_simulation_dependencies("corsika", context=context)


def test_validate_simulation_dependencies_uses_curved_corsika_executable(
    tmp_test_directory, run_context
):
    """Curved simulations validate the executable selected by their zenith angle."""
    _write_interaction_table_manifest(tmp_test_directory)
    context = _mock_corsika_config(run_context, tmp_test_directory)
    context = context.replace(
        args={
            "zenith_angle": 70 * u.deg,
            "curved_atmosphere_min_zenith_angle": 65 * u.deg,
        }
    )
    context.software.corsika_exe_curved = None

    with pytest.raises(ValueError, match=r"CORSIKA \(curved\): not configured"):
        installed_software.validate_simulation_dependencies({"corsika"}, context=context)


def test_validate_simulation_dependencies_uses_flat_corsika_executable(
    tmp_test_directory, run_context
):
    """Flat simulations do not require the curved CORSIKA executable."""
    _write_interaction_table_manifest(tmp_test_directory)
    context = _mock_corsika_config(run_context, tmp_test_directory)
    context = context.replace(
        args={
            "zenith_angle": 20 * u.deg,
            "curved_atmosphere_min_zenith_angle": 65 * u.deg,
        }
    )
    context.software.corsika_exe_curved = None

    installed_software.validate_simulation_dependencies({"corsika"}, context=context)


def test_validate_simulation_dependencies_uses_displaced_primary_zenith(
    tmp_test_directory, run_context
):
    """A 64 deg pointing with a 2 deg offset away from zenith needs curved CORSIKA."""
    _write_interaction_table_manifest(tmp_test_directory)
    context = _mock_corsika_config(run_context, tmp_test_directory)
    context = context.replace(
        args={
            "zenith_angle": 64 * u.deg,
            "source_offset": 2 * u.deg,
            "source_position_angle": 180 * u.deg,
            "curved_atmosphere_min_zenith_angle": 65 * u.deg,
        }
    )
    context.software.corsika_exe_curved = None

    with pytest.raises(ValueError, match=r"CORSIKA \(curved\): not configured"):
        installed_software.validate_simulation_dependencies({"corsika"}, context=context)


def test_validate_simulation_dependencies_rejects_missing_and_unhydrated_tables(
    tmp_test_directory, run_context
):
    """Validation reports missing files, size mismatches, and LFS pointers."""
    _write_interaction_table_manifest(tmp_test_directory)
    table_path = Path(str(tmp_test_directory))
    context = _mock_corsika_config(run_context, table_path)
    (table_path / "common.dat").unlink()
    (table_path / "egs.dat").write_bytes(b"x")
    (table_path / "qgsdat-III").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")

    with pytest.raises(ValueError, match=r"missing file.*common.dat") as error:
        installed_software.validate_simulation_dependencies({"corsika"}, context=context)

    message = str(error.value)
    assert "size mismatch" in message
    assert "Git LFS pointer" in message


def test_validate_simulation_dependencies_rejects_unknown_model_group(
    tmp_test_directory, run_context
):
    """A model absent from the manifest fails before any table is used."""
    _write_interaction_table_manifest(tmp_test_directory)
    context = _mock_corsika_config(run_context, tmp_test_directory)
    context.software.corsika_interaction_models = ("qgs2", "urqmd")

    with pytest.raises(ValueError, match=r"files\.high_energy\.qgs2"):
        installed_software.validate_simulation_dependencies({"corsika"}, context=context)


def test_validate_simulation_dependencies_only_checks_selected_software(run_context):
    """sim_telarray-only validation does not access CORSIKA settings."""
    context = _dependency_context(run_context, sim_telarray_exe="sim_telarray")

    installed_software.validate_simulation_dependencies({"sim_telarray"}, context=context)


def test_validate_simulation_dependencies_requires_both_for_combined_chain(run_context):
    """Chains with CORSIKA and sim_telarray report an unavailable sim_telarray executable."""
    context = _dependency_context(run_context)

    with pytest.raises(ValueError, match="sim_telarray: not configured"):
        installed_software.validate_simulation_dependencies(
            {"corsika", "sim_telarray"}, context=context
        )


def test_validate_simulation_dependencies_rejects_unknown_software():
    """Unknown simulation software is rejected explicitly."""
    with pytest.raises(ValueError, match=r"Unknown simulation software: unknown$"):
        installed_software.validate_simulation_dependencies({"corsika", "unknown"})


def test_validate_simulation_dependencies_accepts_installed_obdeect(run_context, mocker):
    """obdeect-only validation needs only the importable obdeect package."""
    find_spec = mocker.patch(
        "importlib.util.find_spec",
        return_value=SimpleNamespace(origin="/site-packages/obdeect/__init__.py"),
    )
    context = _dependency_context(run_context)

    installed_software.validate_simulation_dependencies(["obdeect"], context=context)

    find_spec.assert_called_once_with("obdeect")


def test_validate_simulation_dependencies_reports_missing_obdeect(run_context, mocker):
    """A missing obdeect package is reported together with other missing software."""
    mocker.patch("importlib.util.find_spec", return_value=None)
    context = _dependency_context(run_context)

    with pytest.raises(ValueError, match="obdeect: the obdeect package is not installed") as error:
        installed_software.validate_simulation_dependencies(
            {"obdeect", "sim_telarray"}, context=context
        )

    assert "sim_telarray: not configured" in str(error.value)


def test_validate_simulation_dependencies_skips_obdeect_when_not_in_chain(run_context, mocker):
    """The obdeect package is not looked up for chains that do not use it."""
    find_spec = mocker.patch("importlib.util.find_spec")
    context = _dependency_context(run_context, sim_telarray_exe="sim_telarray")

    installed_software.validate_simulation_dependencies({"sim_telarray"}, context=context)

    find_spec.assert_not_called()


@pytest.mark.parametrize("error_type", [FileNotFoundError, PermissionError, TypeError, ValueError])
def test_collect_dependency_error_reports_access_errors(error_type):
    """Dependency access errors are collected with their dependency name."""
    errors = []

    def raise_error():
        raise error_type("bad")

    installed_software._collect_dependency_error(errors, "test", raise_error)

    assert errors == ["test: bad"]


def test_validate_simulation_dependencies_checks_python_package(run_context, monkeypatch):
    """Software installed as a Python package is checked by its catalog ``package``."""
    context = _dependency_context(run_context)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    with pytest.raises(ValueError, match="obdeect: the obdeect package is not installed"):
        installed_software.validate_simulation_dependencies({"obdeect"}, context=context)
