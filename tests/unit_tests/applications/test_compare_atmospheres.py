"""Tests for the atmosphere comparison application."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import pytest
from astropy.table import QTable

from simtools.applications import compare_atmospheres

_NORTH = "North"
_SOUTH = "South"
_MODEL_VERSION = "8.0.0"
_PROFILE_VERSION = "1.0.0"
_TRANSMISSION_VERSION = "1.0.0"
_PARAMETER_VERSION = "parameter_version"
_ATMOSPHERES = "atmospheres"
_TRANSMISSION_DIFFERENCE = "transmission_difference"
_COMMON_WAVELENGTH_COUNT = "common_wavelength_count"
_PROFILE_VERSION_KEY = "profile_version"
_TRANSMISSION_VERSION_KEY = "transmission_version"
_RELATIVE_DIFFERENCE_LIMIT = "relative_difference_limit"
_FALLBACK_TO_CANDIDATE = "fallback_to_candidate"
_SUMMARY_FILE = "atmosphere_summary.json"
_CHARACTERIZE = "characterize_atmospheres"
_PROFILE = "environment.atmosphere.profile"
_TRANSMISSION = "environment.atmosphere.transmission"


def _inline_table():
    """Return a small atmospheric table used as the model-repository content."""
    table = QTable({"wavelength": [300.0, 400.0] * u.nm, "value": [0.5, 0.6]})
    table["wavelength"].info.description = "wavelength"
    table["value"].info.description = "value"
    return table


class _SiteAtmosphereBundle:
    """Minimal model bundle holding the atmosphere profile and transmission parameters."""

    def __init__(self):
        self.design = None
        self.parameters = {
            _PROFILE: {"parameter_version": _PROFILE_VERSION, "schema_version": "1.0.0"},
            _TRANSMISSION: {"parameter_version": _TRANSMISSION_VERSION, "schema_version": "1.0.0"},
        }
        self._tables = {_PROFILE: _inline_table(), _TRANSMISSION: _inline_table()}

    def has(self, path):
        return path in self.parameters

    def value(self, path):
        return self.parameters[path].get("value")

    def table(self, path, field="table"):
        return self._tables[path]

    def parameter_version(self, path):
        return self.parameters[path]["parameter_version"]


@pytest.fixture
def model_repository(mocker):
    """Model repository with inline site atmosphere parameters (no model data files)."""
    reader = mocker.MagicMock()
    reader.bundle.return_value = _SiteAtmosphereBundle()
    return reader


def _start_context(mocker, tmp_test_directory, atmosphere, model_reader=None):
    context = SimpleNamespace(
        args={
            "atmosphere": [atmosphere],
            "model_version": _MODEL_VERSION,
            _RELATIVE_DIFFERENCE_LIMIT: 35.0,
            _FALLBACK_TO_CANDIDATE: False,
        },
        model_reader=model_reader,
        paths=Mock(),
    )
    context.paths.get_output_directory.return_value = tmp_test_directory
    mocker.patch.object(compare_atmospheres.APPLICATION.__class__, "start", return_value=context)
    return context


def _patch_characterize(mocker):
    return mocker.patch.object(
        compare_atmospheres,
        _CHARACTERIZE,
        return_value={_ATMOSPHERES: [{_TRANSMISSION_DIFFERENCE: {_COMMON_WAVELENGTH_COUNT: 2}}]},
    )


def _write_ecsv(tmp_test_directory, name, parameter_version=None):
    """Write a small ECSV table; the version (if given) is stored in its metadata."""
    table = QTable({"wavelength": [300.0, 400.0] * u.nm, "value": [0.5, 0.6]})
    table["wavelength"].info.description = "wavelength"
    table["value"].info.description = "value"
    if parameter_version is not None:
        table.meta[_PARAMETER_VERSION] = parameter_version
    path = Path(tmp_test_directory) / name
    table.write(path, format="ascii.ecsv", overwrite=True)
    return path


def test_main_reads_each_parameter_and_runs_comparison(
    mocker, tmp_test_directory, model_repository
):
    _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, _PROFILE_VERSION, _TRANSMISSION_VERSION],
        model_repository,
    )
    characterize = _patch_characterize(mocker)

    compare_atmospheres.main()

    inputs = characterize.call_args.args[0]
    assert inputs[0]["site"] == _NORTH
    assert inputs[0][_PROFILE_VERSION_KEY] == _PROFILE_VERSION
    assert inputs[0][_TRANSMISSION_VERSION_KEY] == _TRANSMISSION_VERSION
    assert len(inputs[0]["transmission"]) > 0
    assert characterize.call_args.args[1] == tmp_test_directory
    assert math.isclose(characterize.call_args.kwargs[_RELATIVE_DIFFERENCE_LIMIT], 35.0)


def test_main_rejects_parameter_version_not_in_model(mocker, tmp_test_directory, model_repository):
    _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, "9.9.9", _TRANSMISSION_VERSION],
        model_repository,
    )
    _patch_characterize(mocker)

    with pytest.raises(ValueError, match=r"has parameter version 1.0.0, not 9.9.9"):
        compare_atmospheres.main()


def test_main_rejects_multiple_model_versions(mocker, tmp_test_directory, model_repository):
    context = _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, _PROFILE_VERSION, _TRANSMISSION_VERSION],
        model_repository,
    )
    context.args["model_version"] = ["8.0.0", "7.0.0"]
    _patch_characterize(mocker)

    with pytest.raises(ValueError, match=r"exactly one model version"):
        compare_atmospheres.main()


def test_main_mixes_ecsv_files_and_versions(mocker, tmp_test_directory, model_repository):
    profile_file = _write_ecsv(tmp_test_directory, "profile.ecsv", _PROFILE_VERSION)
    _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, str(profile_file), _TRANSMISSION_VERSION],
        model_repository,
    )
    characterize = _patch_characterize(mocker)

    compare_atmospheres.main()

    inputs = characterize.call_args.args[0]
    assert inputs[0][_PROFILE_VERSION_KEY] == _PROFILE_VERSION
    assert inputs[0][_TRANSMISSION_VERSION_KEY] == _TRANSMISSION_VERSION
    assert inputs[0]["profile"]["wavelength"][0].value == pytest.approx(300.0)
    assert inputs[0]["label"] == f"{_NORTH} reference"


def test_main_labels_reference_and_candidates_per_site(
    mocker, tmp_test_directory, model_repository
):
    context = _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, _PROFILE_VERSION, _TRANSMISSION_VERSION],
        model_repository,
    )
    context.args["atmosphere"].extend(
        [
            [_NORTH, _PROFILE_VERSION, _TRANSMISSION_VERSION],
            [_SOUTH, _PROFILE_VERSION, _TRANSMISSION_VERSION],
        ]
    )
    characterize = _patch_characterize(mocker)

    compare_atmospheres.main()

    labels = [item["label"] for item in characterize.call_args.args[0]]
    assert labels == [f"{_NORTH} reference", f"{_NORTH} candidate", f"{_SOUTH} reference"]


def test_main_with_only_ecsv_files_needs_no_model_reader(mocker, tmp_test_directory):
    profile_file = _write_ecsv(tmp_test_directory, "profile.ecsv", _PROFILE_VERSION)
    transmission_file = _write_ecsv(tmp_test_directory, "transmission.ecsv", _TRANSMISSION_VERSION)
    _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, str(profile_file), str(transmission_file)],
    )
    characterize = _patch_characterize(mocker)

    compare_atmospheres.main()

    atmosphere = characterize.call_args.args[0][0]
    assert atmosphere[_PROFILE_VERSION_KEY] == _PROFILE_VERSION
    assert atmosphere[_TRANSMISSION_VERSION_KEY] == _TRANSMISSION_VERSION


def test_main_raises_for_missing_ecsv_file(mocker, tmp_test_directory, model_repository):
    missing = Path(tmp_test_directory) / "missing.ecsv"
    _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, _PROFILE_VERSION, str(missing)],
        model_repository,
    )
    with pytest.raises(FileNotFoundError, match="Atmosphere table not found"):
        compare_atmospheres.main()


def test_main_falls_back_to_candidate_when_reference_file_is_missing(
    mocker, tmp_test_directory, caplog, model_repository
):
    candidate_files = [
        _write_ecsv(tmp_test_directory, "candidate-profile.ecsv", _PROFILE_VERSION),
        _write_ecsv(tmp_test_directory, "candidate-trans.ecsv", _TRANSMISSION_VERSION),
    ]
    missing_profile = Path(tmp_test_directory) / "missing-profile.ecsv"
    context = _start_context(
        mocker,
        tmp_test_directory,
        [_NORTH, str(missing_profile), _TRANSMISSION_VERSION],
        model_repository,
    )
    context.args["atmosphere"].append([_NORTH, *map(str, candidate_files)])
    context.args[_FALLBACK_TO_CANDIDATE] = True
    characterize = _patch_characterize(mocker)

    compare_atmospheres.main()

    atmospheres = characterize.call_args.args[0]
    assert len(atmospheres) == 1
    assert atmospheres[0]["label"] == f"{_NORTH} candidate"
    summary = json.loads((Path(tmp_test_directory) / _SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary[_FALLBACK_TO_CANDIDATE] == 1
    assert "missing-profile.ecsv" in summary["warnings"][0]
    assert "candidate atmosphere only" in caplog.text


def test_candidate_common_wavelength_count_uses_minimum_comparison_count():
    summary = {
        _ATMOSPHERES: [
            {_TRANSMISSION_DIFFERENCE: {_COMMON_WAVELENGTH_COUNT: 8}},
            {_TRANSMISSION_DIFFERENCE: {_COMMON_WAVELENGTH_COUNT: 4}},
            {_TRANSMISSION_DIFFERENCE: {_COMMON_WAVELENGTH_COUNT: 2}},
        ]
    }

    assert compare_atmospheres._candidate_common_wavelength_count(summary) == 2

    summary[_ATMOSPHERES][-1][_TRANSMISSION_DIFFERENCE] = None
    assert compare_atmospheres._candidate_common_wavelength_count(summary) == 0
