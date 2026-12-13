"""Tests for the sim_telarray light-emission configuration writer."""

import logging
from types import SimpleNamespace

import astropy.units as u
import pytest

from simtools.simtel.light_emission_config_writer import LightEmissionConfigWriter

SPECTRUM_PATH = "light_source.emission.spectrum"


class _LightSource:
    """Light-source model stand-in with an emission spectrum record."""

    def __init__(self, spectrum):
        self.spectrum = spectrum

    def value(self, path):
        assert path == SPECTRUM_PATH
        return self.spectrum

    def quantity(self, path, field):
        assert path == SPECTRUM_PATH
        node = self.spectrum[field]
        return node["value"] * u.Unit(node["unit"])


def _writer(spectrum, source_type):
    simulation = SimpleNamespace(
        calibration_model=_LightSource(spectrum),
        light_emission_config={"light_source_type": source_type},
    )
    writer = LightEmissionConfigWriter(simulation)
    writer.add_flasher_command_options = lambda: ["--flasher"]
    writer.add_illuminator_command_options = lambda: ["--illuminator"]
    return writer


def _gaussian(fwhm_nm):
    return {
        "type": "gaussian",
        "wavelength": {"value": 365.0, "unit": "nm"},
        "fwhm": {"value": fwhm_nm, "unit": "nm"},
    }


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [("flat_fielding", ["--flasher"]), ("illuminator", ["--illuminator"])],
)
def test_light_source_command_warns_when_spectral_width_is_ignored(source_type, expected, caplog):
    with caplog.at_level(logging.WARNING):
        assert _writer(_gaussian(10.0), source_type).get_light_source_command() == expected
    assert "fwhm" in caplog.text
    assert "ignored" in caplog.text


@pytest.mark.parametrize(
    "spectrum",
    [_gaussian(0.0), {"type": "monochromatic", "wavelength": {"value": 400.0, "unit": "nm"}}],
)
def test_light_source_command_without_spectral_width_does_not_warn(spectrum, caplog):
    with caplog.at_level(logging.WARNING):
        _writer(spectrum, "flat_fielding").get_light_source_command()
    assert caplog.text == ""


def test_light_source_command_rejects_unknown_source_type():
    with pytest.raises(ValueError, match="Unknown light_source_type 'laser'"):
        _writer(_gaussian(0.0), "laser").get_light_source_command()
