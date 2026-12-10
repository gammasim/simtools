"""Unit tests of export_telescope (conversion of model bundles to sim_telarray)."""

from pathlib import Path

import pytest

from simtools.model import model_export
from tests.unit_tests.builders.model_export import (
    telescope_parameters,
    write_bundle,
)


def test_telescope_bundle_maps_to_sim_telarray_entries(bundles):
    telescope, site, global_dir = bundles
    parameters, tables = model_export.to_sim_telarray_parameters(telescope, site, global_dir)

    diameter = parameters["camera_body_diameter"]
    assert diameter["value"] == pytest.approx(348.0)
    assert diameter["unit"] == "cm"
    assert diameter["instrument"] == "LSTN-design"
    assert diameter["file"] is False
    assert set(diameter) == {
        "file",
        "instrument",
        "model_parameter_schema_version",
        "parameter",
        "parameter_version",
        "schema_version",
        "site",
        "type",
        "unique_id",
        "unit",
        "value",
    }
    assert parameters["fadc_mhz"]["value"] == pytest.approx(1024.0)
    assert parameters["camera_pixels"]["value"] == 1855
    assert parameters["default_trigger"]["value"] == "AnalogSum"
    assert parameters["mirror_class"]["value"] == 0
    assert parameters["camera_pixels"]["site"] == "North"
    assert parameters["camera_body_diameter"]["site"] == "North"
    assert tables == {}


def test_airmass_scaling_is_written_for_every_telescope(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    airmass = parameters["nsb_autoscale_airmass"]
    assert airmass["value"] == [pytest.approx(0.84), pytest.approx(0.29)]
    assert airmass["instrument"] == "OBS-North"


def test_sct_telescope_gets_the_site_airmass_scaling(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    directory = Path(tmp_test_directory) / "SCTS-01"
    write_bundle(directory, "SCTS-01", telescope_parameters())
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["nsb_autoscale_airmass"]["value"] == [
        pytest.approx(0.84),
        pytest.approx(0.29),
    ]
    assert parameters["nsb_autoscale_airmass"]["instrument"] == "OBS-North"
