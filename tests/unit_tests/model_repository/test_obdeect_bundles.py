"""Tests for the resolved bundles that simtools writes as inputs of the obdeect backends."""

import json
from pathlib import Path

import pytest

from simtools.model_repository import obdeect_bundles as bundles


def _write_model(directory, parameters):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(json.dumps({"parameters": parameters}), encoding="utf-8")
    return directory


def test_site_nsb_scaling_reads_the_site_factor(tmp_test_directory):
    site = _write_model(
        Path(tmp_test_directory) / "site",
        {"conditions.night_sky.scaling": {"value": {"value": 1.7}}},
    )

    assert bundles.site_nsb_scaling(site) == pytest.approx(1.7)


def test_telescope_bounding_sphere_is_returned_in_metres(tmp_test_directory):
    telescope = _write_model(
        Path(tmp_test_directory) / "telescope",
        {"telescope.optics.bounding_sphere": {"value": {"value": 1250.0, "unit": "cm"}}},
    )

    assert bundles.telescope_bounding_sphere_m(telescope) == pytest.approx(12.5)


def test_telescope_bounding_sphere_accepts_metres(tmp_test_directory):
    telescope = _write_model(
        Path(tmp_test_directory) / "telescope",
        {"telescope.optics.bounding_sphere": {"value": {"value": 9.15, "unit": "m"}}},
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
