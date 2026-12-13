#!/usr/bin/python3

"""Unit tests for the site model (records from the shared in-memory model repository)."""

import astropy.units as u
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.model.site_model import SiteModel


def _layouts(*layouts):
    return {"value": [{"name": name, "elements": elements} for name, elements in layouts]}


@pytest.fixture
def north_site(model_version, run_context, model_repository):
    """North site model with an array layout and geomagnetic field records."""
    model_repository.set_record(
        "OBS-North", "array.layout", _layouts(("Large", ["LSTN-01"]), ("Mixed", ["LSTN-01"]))
    )
    model_repository.set_record(
        "OBS-North",
        "conditions.geomagnetic_field",
        {
            "frame": "site",
            "horizontal": {"unit": "uT", "value": 21.0},
            "vertical": {"unit": "uT", "value": -22.0},
            "direction": {"unit": "deg", "value": -5.0},
        },
    )
    return SiteModel(site="North", model_version=model_version, context=run_context)


def test_site_name_and_model_version(north_site, model_version):
    assert north_site.site == "North"
    assert north_site.model_version == model_version


def test_get_reference_point(north_site):
    reference_point = north_site.get_reference_point()

    assert_quantity_allclose(reference_point["center_altitude"], 2177.0 * u.m)
    assert_quantity_allclose(reference_point["center_northing"], 3185067.275 * u.m)
    assert_quantity_allclose(reference_point["center_easting"], 217608.975 * u.m)
    assert reference_point["epsg_code"] == "EPSG:32628"


def test_get_corsika_site_parameters(north_site):
    parameters = north_site.get_corsika_site_parameters()

    assert_quantity_allclose(parameters["observation_level"], 2156.0 * u.m)
    assert_quantity_allclose(parameters["geomagnetic_horizontal"], 21.0 * u.uT)
    assert_quantity_allclose(parameters["geomagnetic_vertical"], -22.0 * u.uT)
    assert_quantity_allclose(parameters["geomagnetic_direction"], -5.0 * u.deg)


def test_get_list_of_array_layouts(north_site):
    assert north_site.get_list_of_array_layouts() == ["Large", "Mixed"]


def test_get_array_elements_for_layout_is_case_insensitive(north_site):
    assert north_site.get_array_elements_for_layout("large") == ["LSTN-01"]
    assert north_site.get_array_elements_for_layout("Mixed") == ["LSTN-01"]


def test_get_array_elements_for_layout_single_telescope(north_site):
    assert north_site.get_array_elements_for_layout("LSTN-01") == ["LSTN-01"]


@pytest.mark.parametrize(
    ("layout_name", "message"),
    [
        ("LSTS-01", "Array layout 'LSTS-01' not found in 'North' site model."),
        ("LSTN-design", "Array layout 'LSTN-design' not found in 'North' site model."),
        ("ILLN-01", "Array layout 'ILLN-01' not found in 'North' site model."),
        ("no-such-layout", "Array layout 'no-such-layout' not found in 'North' site model."),
    ],
)
def test_get_array_elements_for_layout_rejects_unknown_names(north_site, layout_name, message):
    with pytest.raises(ValueError, match=message):
        north_site.get_array_elements_for_layout(layout_name)


def test_get_array_elements_of_type(north_site):
    assert north_site.get_array_elements_of_type("LSTN") == ["LSTN-01"]


def test_get_array_elements_of_type_excludes_other_sites_and_unknown_types(north_site):
    assert north_site.get_array_elements_of_type("LSTS") == []
    assert north_site.get_array_elements_of_type("MSTN") == []
    assert north_site.get_array_elements_of_type("XYZ") == []


def test_get_nsb_integrated_flux(model_version, run_context, model_repository, make_ecsv):
    spectrum = make_ecsv(
        {
            "wavelength": ("nm", [300.0, 400.0, 500.0]),
            "differential_photon_rate": ("1/(nm cm2 ns sr)", [1.0, 1.0, 1.0]),
        }
    )
    model_repository.set_record(
        "OBS-North",
        "conditions.night_sky.spectrum",
        {"table": "nsb_spectrum.ecsv"},
        assets={"nsb_spectrum.ecsv": spectrum},
    )
    site = SiteModel(site="North", model_version=model_version, context=run_context)

    # Constant rate of 1 over 300-500 nm; the default window is 300-650 nm.
    assert site.get_nsb_integrated_flux() == pytest.approx(200.0)
    assert site.get_nsb_integrated_flux(
        wavelength_min=300 * u.nm, wavelength_max=400 * u.nm
    ) == pytest.approx(100.0)
