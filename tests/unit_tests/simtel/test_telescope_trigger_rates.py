import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.tests.helper import assert_quantity_allclose
from ctao_cr_spectra.definitions import IRFDOC_ELECTRON_SPECTRUM, IRFDOC_PROTON_SPECTRUM
from ctao_cr_spectra.spectral import LogParabola, PowerLaw

from simtools.histogram.histogram import Histogram
from simtools.simtel.telescope_trigger_rates import (
    NoTriggeredEventsError,
    _calculate_trigger_rate_error,
    _calculate_trigger_rates,
    _integrate_energy_spectrum,
    _load_spectrum_from_file,
    get_cosmic_ray_spectrum,
    telescope_trigger_rates,
    telescope_trigger_rates_with_errors,
)
from tests.unit_tests.builders.tables import write_reduced_event_file

TELESCOPE = "LSTN-01"


def _args(event_data_file, **kwargs):
    return {
        "telescope": TELESCOPE,
        "site": "North",
        "model_version": "6.0.2",
        "event_data_file": str(event_data_file),
        "plot_histograms": False,
    } | kwargs


def _proton_rate_in_bin(energy_bin):
    """Return the proton rate in a 0.1 decade energy bin of the generated event files."""
    e_min, e_max = 10 ** (np.array([energy_bin, energy_bin + 1]) / 10) * u.TeV
    solid_angle = 2 * np.pi * (1 - np.cos(np.deg2rad(10.0))) * u.sr
    flux = IRFDOC_PROTON_SPECTRUM.integrate_energy(e_min, e_max)
    return (flux * np.pi * (1000 * u.m) ** 2 * solid_angle).to(u.Hz)


def test_telescope_trigger_rates_with_errors(tmp_test_directory, run_context):
    event_file = write_reduced_event_file(
        Path(tmp_test_directory) / "events.fits.zst", simulated=[100, 40, 9], triggered=[50, 0, 9]
    )

    rate, error = telescope_trigger_rates_with_errors(_args(event_file), context=run_context)[
        TELESCOPE
    ]

    # Efficiencies 0.5 +- 0.05 (binomial), 0 (no contribution), 1 +- 1 / (9 + 1).
    first, last = _proton_rate_in_bin(0), _proton_rate_in_bin(2)
    assert_quantity_allclose(rate, 0.5 * first + last, rtol=1e-6)
    assert_quantity_allclose(error, np.hypot(0.05 * first, 0.1 * last), rtol=1e-6)


def test_telescope_trigger_rates_plots_histograms(tmp_test_directory, run_context):
    event_file = write_reduced_event_file(
        Path(tmp_test_directory) / "events.fits.zst", simulated=[4, 4], triggered=[1, 2]
    )
    config_file = Path(tmp_test_directory) / "telescopes.yml"
    config_file.write_text(
        yaml.dump({"telescope_configs": {"array1": [TELESCOPE]}}), encoding="utf-8"
    )
    args = {
        "telescope_config_file": config_file,
        "event_data_file": str(event_file),
        "plot_histograms": True,
    }

    rates = telescope_trigger_rates(args, context=run_context)

    assert list(rates) == ["array1"]
    expected = 0.25 * _proton_rate_in_bin(0) + 0.5 * _proton_rate_in_bin(1)
    assert_quantity_allclose(rates["array1"], expected, rtol=1e-6)
    output_directory = Path(run_context.paths.get_output_directory())
    assert list(output_directory.glob("*trigger_rates*array1*"))


def test_telescope_trigger_rates_uses_cr_spectrum_file(tmp_test_directory, run_context):
    event_file = write_reduced_event_file(
        Path(tmp_test_directory) / "events.fits.zst", simulated=[4], triggered=[2]
    )
    results = []
    for normalization in (1.0e-5, 2.0e-5):
        spectrum_file = Path(tmp_test_directory) / f"spectrum_{normalization}.yml"
        config = {
            "type": "PowerLaw",
            "normalization": normalization,
            "normalization_unit": "1 / (cm2 s TeV sr)",
            "index": -2.7,
        }
        spectrum_file.write_text(yaml.dump(config), encoding="utf-8")
        args = _args(event_file, cr_spectrum=spectrum_file)
        results.append(telescope_trigger_rates_with_errors(args, context=run_context)[TELESCOPE])

    (rate, error), (doubled_rate, doubled_error) = results
    assert_quantity_allclose(doubled_rate, 2 * rate)
    assert_quantity_allclose(doubled_error, 2 * error)


@pytest.mark.parametrize("primary_particle", [None, "gamma", "typo"])
def test_get_cosmic_ray_spectrum_rejects_unknown_particle(primary_particle):
    with pytest.raises(ValueError, match="No default cosmic-ray spectrum"):
        get_cosmic_ray_spectrum(primary_particle=primary_particle)


def test_get_cosmic_ray_spectrum_known_particle():
    assert get_cosmic_ray_spectrum(primary_particle="proton") is IRFDOC_PROTON_SPECTRUM
    assert get_cosmic_ray_spectrum(primary_particle="electron") is IRFDOC_ELECTRON_SPECTRUM


def test_get_cosmic_ray_spectrum_from_file(tmp_test_directory):
    spectrum_file = tmp_test_directory / "spectrum.yml"
    config = {
        "type": "PowerLaw",
        "normalization": 9.8e-6,
        "normalization_unit": "1 / (cm2 s TeV sr)",
        "index": -2.7,
    }
    spectrum_file.write_text(yaml.dump(config), encoding="utf-8")

    result = get_cosmic_ray_spectrum(primary_particle="proton", cr_spectrum_file=spectrum_file)
    assert isinstance(result, PowerLaw)
    assert result.index == pytest.approx(-2.7)


def test_load_spectrum_from_file_power_law(tmp_test_directory):
    spectrum_file = tmp_test_directory / "pl.yml"
    config = {
        "type": "PowerLaw",
        "normalization": 9.8e-6,
        "normalization_unit": "1 / (cm2 s TeV sr)",
        "index": -2.62,
        "e_ref": 1.0,
        "e_ref_unit": "TeV",
    }
    spectrum_file.write_text(yaml.dump(config), encoding="utf-8")

    spectrum = _load_spectrum_from_file(spectrum_file)
    assert isinstance(spectrum, PowerLaw)
    assert spectrum.index == pytest.approx(-2.62)
    assert spectrum.e_ref.value == pytest.approx(1.0)


def test_load_spectrum_from_file_unknown_type_raises(tmp_test_directory):
    spectrum_file = tmp_test_directory / "bad.yml"
    config = {
        "type": "BrokenPowerLaw",
        "normalization": 1.0,
        "normalization_unit": "1 / (cm2 s TeV sr)",
    }
    spectrum_file.write_text(yaml.dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported spectrum type"):
        _load_spectrum_from_file(spectrum_file)


def test_integrate_energy_spectrum_power_law():
    spectrum = PowerLaw(
        normalization=9.8e-6 / (u.cm**2 * u.s * u.TeV * u.sr),
        index=-2.62,
        e_ref=1.0 * u.TeV,
    )
    result = _integrate_energy_spectrum(spectrum, 1.0 * u.TeV, 2.0 * u.TeV)
    expected = spectrum.integrate_energy(1.0 * u.TeV, 2.0 * u.TeV)
    assert result.decompose().value == pytest.approx(expected.decompose().value, rel=1e-6)


def test_integrate_energy_spectrum_log_parabola():
    spectrum = LogParabola(
        normalization=3.23e-11 / (u.cm**2 * u.s * u.TeV * u.sr),
        a=-2.47,
        b=-0.24,
    )
    result = _integrate_energy_spectrum(spectrum, 1.0 * u.TeV, 2.0 * u.TeV)
    assert result.value > 0
    # Cross-check that units reduce to flux * energy (per cm2 s sr)
    assert result.unit.is_equivalent(u.cm**-2 * u.s**-1 * u.sr**-1)


def test_calculate_trigger_rates_raises_without_triggered_events():
    histograms = MagicMock()
    histograms.histograms = {}

    with pytest.raises(NoTriggeredEventsError, match="No triggered events for array array"):
        _calculate_trigger_rates(histograms, "array")


def test_calculate_trigger_rate_error_propagates_binomial_efficiency_errors():
    edges = np.array([1.0, 10.0, 100.0, 1000.0])

    def histogram(values):
        return Histogram.from_edges([edges], np.array(values, dtype=float))

    simulated = histogram([100, 400, 0])
    triggered = histogram([50, 0, 0])
    histograms = SimpleNamespace(
        histograms={
            "energy_mc": simulated,
            "energy": triggered,
            "energy_eff": triggered.efficiency(simulated),
        }
    )

    error = _calculate_trigger_rate_error(histograms, np.array([10.0, 20.0, 30.0]) * u.Hz)

    # Only the first bin contributes: sqrt(0.5 * 0.5 / 100) * 10 Hz = 0.5 Hz.
    assert error.unit == u.Hz
    assert math.isclose(error.value, 0.5, rel_tol=1e-12)
