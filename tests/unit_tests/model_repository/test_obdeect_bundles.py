"""Tests for the resolved bundles that simtools writes as inputs of the obdeect backends."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.model_repository import obdeect_bundles as bundles
from simtools.model_repository.bundle import BUNDLE_FORMAT, BUNDLE_FORMAT_VERSION, Bundle


def _write_model(directory, values):
    """Write a bundle directory with one resolved record per path."""
    directory.mkdir(parents=True, exist_ok=True)
    parameters = {
        path: {
            "value": value,
            "parameter_version": "1.0.0",
            "owner": "global",
            "schema_version": "1.0.0",
        }
        for path, value in values.items()
    }
    document = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_version": "7.0.0",
        "instrument": directory.name,
        "parameters": parameters,
    }
    (directory / "model.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


def test_telescope_bounding_sphere_is_returned_in_metres(tmp_test_directory):
    telescope = _write_model(
        Path(tmp_test_directory) / "telescope",
        {"telescope.optics.bounding_sphere": {"value": 1250.0, "unit": "cm"}},
    )

    assert bundles.telescope_bounding_sphere_m(telescope) == pytest.approx(12.5)


def test_telescope_bounding_sphere_accepts_metres(tmp_test_directory):
    telescope = _write_model(
        Path(tmp_test_directory) / "telescope",
        {"telescope.optics.bounding_sphere": {"value": 9.15, "unit": "m"}},
    )

    assert bundles.telescope_bounding_sphere_m(telescope) == pytest.approx(9.15)


def test_write_telescope_bundles_returns_telescope_and_site(tmp_test_directory, mocker):
    telescope_dir = Path(tmp_test_directory) / "LSTN-01"
    site_dir = Path(tmp_test_directory) / "OBS-North"
    repository = mocker.Mock()
    repository.write_telescope_bundles.return_value = {
        "telescope": telescope_dir,
        "site": site_dir,
        "global": Path(tmp_test_directory) / "global",
    }
    mocker.patch.object(bundles.source, "repository_from_environment", return_value=repository)

    telescope, site = bundles.write_telescope_bundles(8.0, "LSTN-01", tmp_test_directory)

    repository.write_telescope_bundles.assert_called_once_with(
        "8.0", "LSTN-01", Path(tmp_test_directory)
    )
    assert telescope == telescope_dir
    assert site == site_dir


def _model_bundle(instrument, parameters):
    return Bundle(
        model_version="7.0.0",
        instrument=instrument,
        parameters=parameters,
        read_asset=lambda relative: b"",
    )


def _record(value, owner):
    return {"value": value, "parameter_version": "1.0.0", "owner": owner, "schema_version": "1.0.0"}


def _telescope_model(tmp_test_directory, name="LSTN-01"):
    """Return a model stub whose in-memory bundles include an overridden table."""
    table_file = Path(tmp_test_directory) / "override.ecsv"
    table_file.write_text("# %ECSV 1.0\n", encoding="utf-8")
    telescope = _model_bundle(
        name,
        {
            "telescope.optics.bounding_sphere": _record({"value": 4.0, "unit": "m"}, name),
            "telescope.camera.pixels.layout": _record({"table": str(table_file)}, name),
        },
    )
    return SimpleNamespace(
        name=name,
        model_version="7.0.0",
        bundles={
            "instrument": telescope,
            "site": _model_bundle("OBS-North", {}),
            "global": _model_bundle("global", {}),
        },
    )


def test_write_telescope_bundles_writes_bundles_of_the_model(tmp_test_directory, mocker):
    mocker.patch.object(
        bundles.source,
        "repository_from_environment",
        side_effect=AssertionError("the environment repository must not be used"),
    )
    model = _telescope_model(tmp_test_directory)

    telescope, site = bundles.write_telescope_bundles(
        "7.0.0", "LSTN-01", Path(tmp_test_directory) / "out", model=model
    )

    assert telescope.name == "LSTN-01"
    assert site.name == "OBS-North"
    assert (Path(tmp_test_directory) / "out" / "global" / "model.json").is_file()
    assert bundles.telescope_bounding_sphere_m(telescope) == pytest.approx(4.0)
    assert Bundle.from_directory(telescope).value("telescope.camera.pixels.layout")["table"] == (
        "assets/LSTN-01/telescope.camera.pixels.layout/override.ecsv"
    )


def test_write_telescope_bundles_rejects_model_of_other_telescope(tmp_test_directory):
    model = _telescope_model(tmp_test_directory, name="LSTN-02")

    with pytest.raises(ValueError, match="does not match the requested telescope LSTN-01"):
        bundles.write_telescope_bundles(
            "7.0.0", "LSTN-01", Path(tmp_test_directory) / "out", model=model
        )
