"""Tests for simtools.runtime.corsika_interaction_tables."""

import hashlib
from pathlib import Path

import pytest
import yaml

from simtools.runtime import (
    corsika_interaction_tables,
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


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ([], "manifest root is not a mapping"),
        ({"schema_version": "invalid"}, "invalid schema_version"),
        ({"schema_version": "2.0", "files": {}}, "unsupported schema_version"),
        ({"schema_version": "1.0", "files": []}, "manifest.files is not a mapping"),
        ({"schema_version": "1.0", "files": {}}, "missing category group"),
    ],
)
def test_validate_table_manifest_structure_rejects_invalid_manifests(
    manifest, message, tmp_test_directory
):
    """Malformed manifests produce actionable structure errors."""
    with pytest.raises(ValueError, match=message):
        corsika_interaction_tables._validate_table_manifest_structure(
            manifest, Path(tmp_test_directory) / "manifest.yaml"
        )


@pytest.mark.parametrize(
    ("manifest", "category", "model", "message"),
    [
        ({"files": {"common": {}}}, "common", None, "manifest group is not a list"),
        (
            {"files": {"high_energy": {}}},
            "high_energy",
            "qgs3",
            "manifest model group is missing",
        ),
        (
            {"files": {"high_energy": {"qgs3": {}}}},
            "high_energy",
            "qgs3",
            "manifest group is not a list",
        ),
    ],
)
def test_manifest_entries_rejects_invalid_groups(manifest, category, model, message):
    """Selected manifest groups must exist and contain lists."""
    with pytest.raises(ValueError, match=message):
        corsika_interaction_tables._manifest_entries(manifest, category, model)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (None, "invalid manifest table entry"),
        ({"path": "nested/file", "size": 1}, "invalid manifest table path"),
        ({"path": "file", "size": -1}, "invalid manifest table size"),
        ({"path": "file", "size": "1"}, "invalid manifest table size"),
        ({"path": "file", "size": 1, "sha256": "invalid"}, "missing or invalid SHA-256 digest"),
    ],
)
def test_validate_table_entry_rejects_invalid_entries(entry, message, tmp_test_directory):
    """Manifest entries must contain safe filenames and non-negative sizes."""
    assert message in corsika_interaction_tables._validate_table_entry(
        entry, Path(tmp_test_directory)
    )


def test_validate_table_file_reports_unreadable_file(tmp_test_directory, mocker):
    """Unreadable table files are reported before content validation."""
    table_file = Path(tmp_test_directory) / "table.dat"
    table_file.write_bytes(b"x")
    mocker.patch("os.access", return_value=False)

    assert "file is not readable" in corsika_interaction_tables._validate_table_file(table_file, 1)


def test_validate_table_file_detects_same_size_content_change(tmp_test_directory):
    table_file = Path(tmp_test_directory) / "table.dat"
    table_file.write_bytes(b"other")

    assert "SHA-256 mismatch" in corsika_interaction_tables._validate_table_file(
        table_file,
        expected_size=5,
        expected_sha256="2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
    )


def test_validate_table_file_accepts_matching_sha256(tmp_test_directory):
    table_file = Path(tmp_test_directory) / "table.dat"
    table_file.write_bytes(b"hello")

    assert (
        corsika_interaction_tables._validate_table_file(
            table_file,
            expected_size=5,
            expected_sha256="2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        )
        is None
    )


def test_is_git_lfs_pointer_handles_read_errors(mocker):
    """An unreadable file is not mistaken for an LFS pointer."""
    path = mocker.Mock()
    path.open.side_effect = OSError("cannot open")

    assert corsika_interaction_tables._is_git_lfs_pointer(path) is False


def test_validate_corsika_interaction_tables_reports_manifest_read_error(tmp_test_directory):
    """A missing manifest is reported as a table validation error."""
    with pytest.raises(ValueError, match="cannot read manifest"):
        corsika_interaction_tables.validate_corsika_interaction_tables(
            Path(tmp_test_directory) / "missing"
        )


def test_stage_corsika_interaction_tables_copies_selected_files_with_verified_checksums(
    tmp_test_directory,
):
    from simtools.runtime import corsika_interaction_tables

    source = Path(tmp_test_directory) / "source"
    destination = Path(tmp_test_directory) / "staged"
    source.mkdir()
    _write_interaction_table_manifest(source)

    result = corsika_interaction_tables.stage_corsika_interaction_tables(
        source, destination, "qgs3", "urqmd"
    )

    assert result == destination
    assert {path.name for path in destination.iterdir()} == {
        "common.dat",
        "egs.dat",
        "urqmd.dat",
        "qgsdat-III",
        "sectnu-III",
        "manifest.yaml",
    }
    assert (destination / "qgsdat-III").read_bytes() == (source / "qgsdat-III").read_bytes()


def test_stage_corsika_interaction_tables_rejects_source_that_does_not_match_manifest(
    tmp_test_directory,
):
    from simtools.runtime import corsika_interaction_tables

    source = Path(tmp_test_directory) / "source"
    destination = Path(tmp_test_directory) / "staged"
    source.mkdir()
    _write_interaction_table_manifest(source)
    (source / "common.dat").write_bytes(b"other")

    with pytest.raises(ValueError, match=r"SHA-256 mismatch.*common.dat"):
        corsika_interaction_tables.stage_corsika_interaction_tables(
            source, destination, "qgs3", "urqmd"
        )

    assert not (destination / "common.dat").exists()
