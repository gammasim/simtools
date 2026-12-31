"""Tests for simtools.runtime.provenance."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from simtools.runtime import provenance
from simtools.version import __version__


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


def test_direct_dependency_manifest_includes_installed_distributions(mocker):
    """Installed direct dependencies are included in the manifest."""
    mocker.patch.object(
        provenance.metadata,
        "requires",
        return_value=["astropy", 'pytest; extra == "tests"'],
    )
    mocker.patch.object(
        provenance,
        "_distribution_version",
        side_effect=lambda name: {"astropy": "8.0.0"}.get(name),
    )

    assert provenance.get_direct_python_dependency_versions() == {
        "astropy": "8.0.0",
    }


def test_direct_dependency_manifest_includes_installed_extras(mocker, tmp_test_directory):
    """Installed optional dependencies are recorded; extras not installed are not."""
    mocker.patch.object(
        provenance.metadata,
        "requires",
        return_value=["astropy", 'tracer>=0.2; extra == "tracing"', 'pytest; extra == "tests"'],
    )
    versions = {"astropy": "8.0.0", "tracer": "0.2.0"}
    mocker.patch.object(provenance, "_distribution_version", side_effect=versions.get)
    assert provenance.get_direct_python_dependency_versions() == versions

    project = Path(tmp_test_directory) / "pyproject.toml"
    project.write_text(
        '[project]\ndependencies = ["astropy"]\n'
        '[project.optional-dependencies]\ntracing = ["tracer>=0.2"]\ntests = ["pytest"]\n',
        encoding="utf-8",
    )
    assert provenance._project_dependency_versions(project) == versions


def test_export_build_info(mocker, tmp_test_directory, run_context):
    context = _dependency_context(run_context)
    mock_write = mocker.patch("simtools.io.ascii_handler.write_data_to_file")
    mocker.patch(
        "simtools.runtime.software_versions.get_build_options",
        return_value={"corsika_build_id": "78010"},
    )
    mocker.patch(
        "simtools.runtime.provenance.get_dependency_manifest",
        return_value={"schema_version": "0.1.0"},
    )

    output_file = Path(str(tmp_test_directory)) / "build_info.yml"
    provenance.export_build_info(output_file, run_time=None, context=context)

    mock_write.assert_called_once()
    call_args = mock_write.call_args
    assert call_args[1]["data"]["corsika_build_id"] == "78010"
    assert call_args[1]["data"]["simtools"] == __version__


def test_get_dependency_manifest_reads_configured_file(monkeypatch, tmp_test_directory):
    manifest_path = tmp_test_directory / "manifest.json"
    manifest_path.write_text('{"schema_version": "0.1.0"}', encoding="utf-8")
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_MANIFEST", str(manifest_path))

    assert provenance.get_dependency_manifest() == {"schema_version": "0.1.0"}


def test_get_dependency_manifest_invalid_json(monkeypatch, tmp_test_directory):
    manifest_path = tmp_test_directory / "manifest.json"
    manifest_path.write_text("not-json", encoding="utf-8")
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_MANIFEST", str(manifest_path))

    with pytest.raises(ValueError, match="Invalid dependency manifest"):
        provenance.get_dependency_manifest()


def test_get_dependency_manifest_from_container(mocker):
    run = mocker.patch("subprocess.run")
    run.return_value.returncode = 0
    run.return_value.stdout = '{"schema_version": "0.1.0"}'

    manifest = provenance.get_dependency_manifest(["apptainer", "exec", "image.sif"])

    assert manifest["schema_version"] == "0.1.0"
    assert run.call_args.args[0][-2:] == [
        "cat",
        "/opt/simtools/provenance/dependency-manifest.json",
    ]


def test_get_dependency_manifest_container_missing(mocker):
    run = mocker.patch("subprocess.run")
    run.return_value.returncode = 1
    run.return_value.stderr = "missing"

    with pytest.raises(FileNotFoundError, match="not found in container"):
        provenance.get_dependency_manifest(["docker", "run"])


def test_build_dependency_manifest(mocker, monkeypatch, simtools_root_path):
    mocker.patch(
        "simtools.runtime.software_versions.get_build_options",
        return_value={"corsika_build_id": "78010"},
    )
    mocker.patch(
        "simtools.runtime.provenance.get_direct_python_dependency_versions",
        return_value={"astropy": "8.0.0"},
    )
    mocker.patch("simtools.runtime.provenance._distribution_version", return_value="26.1.2")
    monkeypatch.setenv("SIMTOOLS_CONTAINER_BUILD", "1")
    monkeypatch.setenv("SIMTOOLS_GIT_REVISION", "b" * 40)

    manifest = provenance.build_dependency_manifest()

    assert manifest["source"] == "container-build"
    assert manifest["simtools"]["revision"] == "b" * 40
    assert manifest["runtime"]["direct_python_dependencies"] == {"astropy": "8.0.0"}
    assert "model_source" not in manifest["runtime"]

    import jsonschema

    schema_path = simtools_root_path / "src/simtools/schemas/dependency_manifest.schema.yml"
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(manifest, schema)


def test_manifest_digest_is_independent_of_dictionary_order(mocker):
    first = {"b": 2, "a": 1}
    second = {"a": 1, "b": 2}
    mocker.patch("simtools.runtime.provenance.get_dependency_manifest", return_value=first)
    first_digest = provenance.get_dependency_manifest_digest()
    mocker.patch("simtools.runtime.provenance.get_dependency_manifest", return_value=second)

    assert provenance.canonical_manifest_bytes(first) == provenance.canonical_manifest_bytes(second)
    assert provenance.get_dependency_manifest_digest() == first_digest


def test_write_dependency_manifest(mocker, tmp_test_directory):
    manifest = {"schema_version": "0.1.0", "value": "test"}
    mocker.patch("simtools.runtime.provenance.build_dependency_manifest", return_value=manifest)
    output = Path(str(tmp_test_directory)) / "dependency-manifest.json"

    provenance.write_dependency_manifest(output)

    assert json.loads(output.read_text(encoding="utf-8")) == manifest
    assert Path(str(output)).with_suffix(".json.sha256").is_file()


def test_write_development_dependency_manifest(mocker, monkeypatch, tmp_test_directory):
    project_file = tmp_test_directory / "pyproject.toml"
    project_file.write_text('[project]\ndependencies = ["astropy>=7", "numpy"]\n', encoding="utf-8")
    corsika_options = tmp_test_directory / "corsika_build_opts.yml"
    corsika_options.write_text("corsika_version: '78010'\nbuild_date: ignored\n", encoding="utf-8")
    simtel_options = tmp_test_directory / "simtel_build_opts.yml"
    simtel_options.write_text("simtel_version: v2025-11-30-rc\n", encoding="utf-8")
    mocker.patch(
        "simtools.runtime.provenance._distribution_version",
        side_effect=lambda package: {"pip": "26.1.2", "astropy": "8.0.0", "numpy": "2.5.0"}.get(
            package
        ),
    )
    monkeypatch.setenv("SIMTOOLS_GIT_REVISION", "a" * 40)
    monkeypatch.setenv("SIMTOOLS_BASE_IMAGE", "alma:9")
    output = tmp_test_directory / "dependency-manifest.json"

    provenance.write_development_dependency_manifest(
        output, project_file, [corsika_options, simtel_options]
    )

    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["simtools"] == {"revision": "a" * 40, "version": "not-installed"}
    assert manifest["runtime"]["direct_python_dependencies"] == {
        "astropy": "8.0.0",
        "numpy": "2.5.0",
    }
    assert manifest["build_options"] == {
        "corsika_build_id": "78010",
        "simtel_tag": "v2025-11-30-rc",
    }
    assert manifest["container"] == {"base_image": "alma:9"}
    assert Path(str(output)).with_suffix(".json.sha256").is_file()


MANIFEST = {
    "simtools": {"version": "0.41.0"},
    "build_options": {"corsika_source_tag": "v7.8050", "simtel_tag": "v2025-11-30-rc"},
    "runtime": {"direct_python_dependencies": {"obdeect": "0.20.1"}},
}


def test_software_versions_of_reads_each_registered_package():
    assert provenance.software_versions_of(MANIFEST) == {
        "corsika7": "v7.8050",
        "corsika8": provenance.NOT_INSTALLED,
        "sim_telarray": "v2025-11-30-rc",
        "obdeect": "0.20.1",
    }
    assert set(provenance.software_versions_of({"runtime": None}).values()) == {
        provenance.NOT_INSTALLED
    }


def test_runtime_software_of_image_reads_its_manifest(mocker):
    run = mocker.patch("subprocess.run")
    run.return_value.returncode = 0
    run.return_value.stdout = json.dumps(MANIFEST)

    software = provenance.runtime_software(Path("images") / "prod.sif")

    assert run.call_args.args[0][:4] == ["apptainer", "exec", "--cleanenv", "images/prod.sif"]
    assert software[provenance.IMAGE_KEY] == "prod.sif"
    assert software["simtools"] == "0.41.0"
    assert software["corsika7"] == "v7.8050"


def test_runtime_software_of_host_reads_configured_manifest(monkeypatch, tmp_test_directory):
    manifest_path = tmp_test_directory / "manifest.json"
    manifest_path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    monkeypatch.setenv("SIMTOOLS_DEPENDENCY_MANIFEST", str(manifest_path))

    software = provenance.runtime_software()

    assert software[provenance.IMAGE_KEY] is None
    assert software["obdeect"] == "0.20.1"
