"""Unit tests for the emission wavelength of light-source models."""

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.model.calibration_model import emission_wavelength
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
