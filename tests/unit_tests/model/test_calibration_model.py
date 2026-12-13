"""Unit tests for the emission spectrum and DC illumination of light-source models."""

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.model.calibration_model import (
    DC_ILLUMINATION_PATH,
    DC_RELATIVE_PHOTONS_FIELD,
    dc_pixel_rate,
    dc_relative_photons,
    emission_wavelength,
    emission_wavelength_fwhm,
)
from simtools.model.model_parameter import InvalidModelParameterError


class _LightSource:
    """Light-source model stand-in with an emission spectrum record."""

    name = "ILLN-design"

    def __init__(self, value, table=None):
        self._value = value
        self._table = table

    def value(self, path):
        assert path == "light_source.emission.spectrum"
        return self._value

    def quantity(self, path, field=None):
        node = self._value[field]
        return node["value"] * u.Unit(node["unit"])

    def table(self, path):
        return self._table


def _spectrum(wavelengths_nm):
    table = Table({"wavelength": wavelengths_nm, "relative_intensity": [1.0] * len(wavelengths_nm)})
    table["wavelength"].unit = u.nm
    return table


def test_monochromatic_emission_wavelength():
    model = _LightSource(
        {"type": "monochromatic", "wavelength": {"value": 355.0, "unit": "nm"}},
    )
    assert emission_wavelength(model).to_value(u.nm) == pytest.approx(355.0)


def test_single_wavelength_table_is_accepted():
    model = _LightSource({"table": "spectrum.ecsv"}, _spectrum([400.0]))
    assert emission_wavelength(model).to_value(u.nm) == pytest.approx(400.0)


def test_multi_wavelength_table_is_rejected():
    model = _LightSource({"table": "spectrum.ecsv"}, _spectrum([300.0, 400.0]))
    with pytest.raises(InvalidModelParameterError, match="2 wavelengths"):
        emission_wavelength(model)


def test_gaussian_emission_wavelength_and_fwhm():
    model = _LightSource(
        {
            "type": "gaussian",
            "wavelength": {"value": 365.0, "unit": "nm"},
            "fwhm": {"value": 10.0, "unit": "nm"},
        }
    )
    assert emission_wavelength(model).to_value(u.nm) == pytest.approx(365.0)
    assert emission_wavelength_fwhm(model).to_value(u.nm) == pytest.approx(10.0)


@pytest.mark.parametrize(
    "value",
    [
        {"type": "monochromatic", "wavelength": {"value": 355.0, "unit": "nm"}},
        {"table": "spectrum.ecsv"},
    ],
)
def test_emission_wavelength_fwhm_is_zero_without_gaussian_spectrum(value):
    assert emission_wavelength_fwhm(_LightSource(value)).to_value(u.nm) == pytest.approx(
        0.0, abs=1e-12
    )


class _DcSource:
    """DC light-source model stand-in with a dc_illumination record."""

    name = "MSFx-FlashCam-DC"

    def __init__(self, pixel_ids, relative_photons):
        self._table = Table({"pixel_id": pixel_ids, "relative_photons": relative_photons})

    def quantity(self, path, field):
        assert (path, field) == (DC_ILLUMINATION_PATH, "pixel_rate")
        return 0.1 * u.GHz

    def table(self, path, field):
        assert (path, field) == (DC_ILLUMINATION_PATH, DC_RELATIVE_PHOTONS_FIELD)
        return self._table


def test_dc_pixel_rate():
    assert dc_pixel_rate(_DcSource([0], [1.0])).to_value(u.GHz) == pytest.approx(0.1)


def test_dc_relative_photons_are_indexed_by_pixel_id():
    model = _DcSource([2, 0, 3], [1.5, 0.5, 1.0])
    assert dc_relative_photons(model) == pytest.approx([0.5, 0.0, 1.5, 1.0])


def test_dc_relative_photons_of_empty_table():
    assert len(dc_relative_photons(_DcSource([], []))) == 0


@pytest.mark.parametrize("pixel_ids", [[0, 0], [-1, 0]])
def test_dc_relative_photons_reject_invalid_pixel_ids(pixel_ids):
    with pytest.raises(InvalidModelParameterError, match="unique non-negative pixel IDs"):
        dc_relative_photons(_DcSource(pixel_ids, [1.0, 1.0]))
