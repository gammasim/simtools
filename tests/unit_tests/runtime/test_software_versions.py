"""Tests for simtools.runtime.software_versions."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from simtools.runtime import software_versions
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


def test_get_version_string(mocker, run_context):
    mocker.patch(
        "simtools.runtime.software_versions.get_sim_telarray_version", return_value="2024.271.0"
    )
    mocker.patch("simtools.runtime.software_versions.get_corsika_version", return_value="7.7550")
    mocker.patch(
        "simtools.runtime.software_versions.get_build_options",
        return_value={"simtel_tag": "master", "corsika_build_id": "78010"},
    )
    context = _dependency_context(run_context)
    result = software_versions.get_version_string(run_time=["docker"], context=context)
    assert "sim_telarray version: 2024.271.0" in result
    assert "CORSIKA version: 7.7550" in result
    assert "Build options: {'simtel_tag': 'master', 'corsika_build_id': '78010'}" in result
    assert "Runtime environment: ['docker']" in result


def test_get_version_string_without_software_versions(mocker, run_context):
    mock_simtel = mocker.patch("simtools.runtime.software_versions.get_sim_telarray_version")
    mock_corsika = mocker.patch("simtools.runtime.software_versions.get_corsika_version")
    mock_build_options = mocker.patch(
        "simtools.runtime.software_versions.get_build_options",
        return_value={"simtel_tag": "master", "corsika_build_id": "78010"},
    )
    context = _dependency_context(run_context)

    result = software_versions.get_version_string(
        run_time=["docker"], include_software_versions=False, context=context
    )

    mock_simtel.assert_not_called()
    mock_corsika.assert_not_called()
    mock_build_options.assert_not_called()
    assert "sim_telarray version: None" in result
    assert "CORSIKA version: None" in result
    assert "Build options: None" in result


def test_get_software_version_simtools():
    assert software_versions.get_software_version("simtools") == __version__


def test_get_software_version_unknown():
    with pytest.raises(ValueError, match="Unknown software: unknown_package"):
        software_versions.get_software_version("unknown_package")


def test_get_sim_telarray_version_simple(mocker, run_context):
    context = _dependency_context(run_context, sim_telarray_exe="sim_telarray")
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.stdout = "Release: 2024.271.0 from 2024-09-27\n"
    version = software_versions.get_sim_telarray_version(context=context)
    assert version == "2024.271.0"


def test_get_corsika_version_simple(mocker, run_context):

    class PathMock:
        def __truediv__(self, other):
            return f"/mocked/path/{other}"

        def __fspath__(self):
            return "/mocked/path"

    context = _dependency_context(run_context, corsika_path=PathMock(), corsika_exe="corsika")
    mock_popen = mocker.patch("subprocess.Popen")
    process_mock = mocker.Mock()
    process_mock.stdout = ["NUMBER OF VERSION :  7.7550\n"]
    mock_popen.return_value = process_mock
    process_mock.terminate = mocker.Mock()
    version = software_versions.get_corsika_version(context=context)
    assert version == "7.7550"


def test_get_sim_telarray_version_no_release(mocker, run_context):
    context = _dependency_context(run_context, sim_telarray_exe="sim_telarray")
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.stdout = "No version info here"
    with pytest.raises(ValueError, match="sim_telarray release not found"):
        software_versions.get_sim_telarray_version(context=context)


def test_get_corsika_version_typeerror(run_context):
    context = _dependency_context(run_context)
    version = software_versions.get_corsika_version(context=context)
    assert version is None


def test_get_corsika_version_no_version_but_build_opts(mocker, run_context):

    class PathMock:
        def __truediv__(self, other):
            return f"/mocked/path/{other}"

        def __fspath__(self):
            return "/mocked/path"

    context = _dependency_context(run_context, corsika_path=PathMock(), corsika_exe="corsika")
    mock_popen = mocker.patch("subprocess.Popen")
    process_mock = mocker.Mock()
    process_mock.stdout = ["DATA CARDS FOR RUN STEERING ARE EXPECTED FROM STANDARD INPUT\n"]
    mock_popen.return_value = process_mock
    process_mock.terminate = mocker.Mock()
    mocker.patch(
        "simtools.runtime.software_versions.get_build_options",
        return_value={"corsika_build_id": "99999"},
    )
    version = software_versions.get_corsika_version(context=context)
    assert version == "99999"


def test_get_corsika_version_no_build_opts(mocker, run_context):

    class PathMock:
        def __truediv__(self, other):
            return f"/mocked/path/{other}"

        def __fspath__(self):
            return "/mocked/path"

    context = _dependency_context(run_context, corsika_path=PathMock(), corsika_exe="corsika")
    mock_popen = mocker.patch("subprocess.Popen")
    process_mock = mocker.Mock()
    process_mock.stdout = ["DATA CARDS FOR RUN STEERING ARE EXPECTED FROM STANDARD INPUT\n"]
    mock_popen.return_value = process_mock
    process_mock.terminate = mocker.Mock()
    mocker.patch(
        "simtools.runtime.software_versions.get_build_options", side_effect=FileNotFoundError
    )
    version = software_versions.get_corsika_version(context=context)
    assert version is None


def test_get_build_options_merges_the_files_of_both_packages(run_context, tmp_test_directory):
    corsika_path = Path(tmp_test_directory) / "software" / "corsika"
    sim_telarray_path = Path(tmp_test_directory) / "software" / "sim_telarray"
    corsika_path.mkdir(parents=True)
    sim_telarray_path.mkdir()
    context = _dependency_context(
        run_context, corsika_path=corsika_path, sim_telarray_path=sim_telarray_path
    )
    # A file outside the package directories is not read.
    (corsika_path.parent / "build_opts.yml").write_text("simtel_tag: other\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="No build option file found"):
        software_versions.get_build_options(context=context)

    (corsika_path / "build_opts.yml").write_text("corsika_build_id: '78050'\n", encoding="utf-8")
    assert software_versions.get_build_options(context=context) == {"corsika_build_id": "78050"}

    (sim_telarray_path / "build_opts.yml").write_text("simtel_tag: v1\n", encoding="utf-8")
    assert software_versions.get_build_options(context=context) == {
        "corsika_build_id": "78050",
        "simtel_tag": "v1",
    }


def test__get_build_options_from_file_yaml_error(mocker):
    mocker.patch("yaml.safe_load", side_effect=yaml.YAMLError("bad yaml"))
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "bad: yaml"
    with pytest.raises(ValueError, match=r"Error parsing build_opts.yml from container"):
        software_versions._get_build_options_from_file(
            "/mocked/path/build_opts.yml", run_time=["docker"]
        )


def test__get_build_options_from_file_subprocess_error(mocker):
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.returncode = 1
    mock_run.return_value.stderr = "file not found"
    with pytest.raises(FileNotFoundError, match="No build option file found in container"):
        software_versions._get_build_options_from_file(
            "/mocked/path/build_opts.yml", run_time=["docker"]
        )


def test_get_sim_telarray_version_with_run_time(mocker, run_context):
    context = _dependency_context(run_context, sim_telarray_exe="sim_telarray")
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.stdout = "Release: 2024.271.0 from 2024-09-27\n"
    mock_run.return_value.stderr = ""
    run_time = ["docker"]
    version = software_versions.get_sim_telarray_version(run_time=run_time, context=context)
    assert version == "2024.271.0"
    mock_run.assert_called_once_with(
        ["docker", "sim_telarray", "--version"], capture_output=True, text=True, check=False
    )


def test_get_corsika_version_with_run_time(mocker, run_context):

    class PathMock:
        def __truediv__(self, other):
            return f"/mocked/path/{other}"

    context = _dependency_context(run_context, corsika_exe=PathMock() / "corsika")
    mock_popen = mocker.patch("subprocess.Popen")
    process_mock = mocker.Mock()
    process_mock.stdout = ["NUMBER OF VERSION :  7.7550\n"]
    process_mock.terminate = mocker.Mock()
    mock_popen.return_value = process_mock
    run_time = ["docker"]
    version = software_versions.get_corsika_version(run_time=run_time, context=context)
    assert version == "7.7550"
    mock_popen.assert_called_once_with(
        ["docker", "/mocked/path/corsika"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE,
        text=True,
    )


def test_get_package_path_from_environment(mocker, run_context):
    context = _dependency_context(run_context)
    mock_load_env = mocker.patch("simtools.utils.general.load_environment_variables")
    mock_load_env.return_value = {"corsika_path": "/env/corsika"}
    result = software_versions._get_package_path("corsika", context=context)
    assert result == Path("/env/corsika")


def test_get_package_path_not_found(mocker, run_context):
    context = _dependency_context(run_context)
    mock_load_env = mocker.patch("simtools.utils.general.load_environment_variables")
    mock_load_env.return_value = {}
    result = software_versions._get_package_path("corsika", context=context)
    assert result is None
