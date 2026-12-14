"""Unit tests of export_telescope (conversion of model bundles to sim_telarray)."""

from pathlib import Path

import pytest

from simtools.model import export_common, export_telescope, model_export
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
    assert diameter["owner"] == "LSTN-design"
    assert diameter["file"] is False
    assert set(diameter) == {"file", "owner", "parameter_version", "path", "type", "unit", "value"}
    assert diameter["path"] == "telescope.camera.body"
    assert parameters["fadc_mhz"]["value"] == pytest.approx(1024.0)
    assert parameters["camera_pixels"]["value"] == 1855
    assert parameters["default_trigger"]["value"] == "AnalogSum"
    assert parameters["mirror_class"]["value"] == 0
    assert tables == {}


def test_airmass_scaling_is_written_for_every_telescope(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    airmass = parameters["nsb_autoscale_airmass"]
    assert airmass["value"] == [pytest.approx(0.84), pytest.approx(0.29)]
    assert airmass["owner"] == "OBS-North"


def test_sct_telescope_gets_the_site_airmass_scaling(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    directory = Path(tmp_test_directory) / "SCTS-01"
    write_bundle(directory, "SCTS-01", telescope_parameters())
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["nsb_autoscale_airmass"]["value"] == [
        pytest.approx(0.84),
        pytest.approx(0.29),
    ]
    assert parameters["nsb_autoscale_airmass"]["owner"] == "OBS-North"


class _PrimaryStub:
    """Bundle stand-in for a primary mirror with the given selection and a facet table."""

    def __init__(self, selected):
        self._selected = selected

    def has(self, path):
        return path in {
            "telescope.optics.primary.type",
            "telescope.optics.primary.segmented.facets",
        }

    def value(self, path):
        if path == "telescope.optics.primary.type":
            return {"selected": self._selected}
        raise KeyError(path)

    def record(self, path):
        return {"owner": "SSTS-design", "parameter_version": "1.0.0"}

    def table_text(self, path, field):
        raise AssertionError("facets must not be read for an aspheric primary mirror")


def test_aspheric_primary_writes_no_mirror_list_and_reads_no_facets():
    out = export_common.Output()

    export_telescope._convert_primary(_PrimaryStub("aspheric"), out)

    assert out.parameters["mirror_list"]["value"] is None


def test_primary_selection_is_read_from_model():
    assert export_telescope.primary_selection(_PrimaryStub("aspheric")) == "aspheric"


class _SecondaryStub:
    """Bundle stub with the given records present."""

    def __init__(self, values):
        self._values = values

    def has(self, path):
        return path in self._values

    def value(self, path, default=None):
        return self._values.get(path, default)

    def record(self, path):
        return {"owner": "SSTS-design", "parameter_version": "1.0.0"}


def test_dual_mirror_without_secondary_segmentation_writes_none():
    out = export_common.Output()
    bundle = _SecondaryStub({"telescope.optics.type": {"selected": "dual_mirror"}})

    export_telescope._convert_secondary(bundle, out)

    assert out.parameters["secondary_mirror_segmentation"]["value"] is None


def test_single_mirror_without_secondary_segmentation_writes_no_segmentation():
    out = export_common.Output()
    bundle = _SecondaryStub({"telescope.optics.type": {"selected": "single_mirror"}})

    export_telescope._convert_secondary(bundle, out)

    assert "secondary_mirror_segmentation" not in out.parameters
