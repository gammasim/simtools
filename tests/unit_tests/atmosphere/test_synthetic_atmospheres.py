"""Tests for the synthetic aerosol, volcanic and cloud-layer transmission tables."""

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.atmosphere import synthetic_atmospheres as synthetic

_ALTITUDES = (2.2, 4.5, 5.0, 5.5, 100.0)


@pytest.fixture
def transmission():
    rows = [(wl, h, 0.01 * h) for wl in (300.0, 500.0, 550.0) for h in _ALTITUDES]
    # A short wavelength without the upper levels, as in the model tables.
    rows += [(200.0, 2.2, 1.0), (200.0, 4.5, 2.0)]
    table = Table(rows=rows, names=("wavelength", "altitude", "extinction"))
    table["wavelength"].unit = u.nm
    table["altitude"].unit = u.km
    return table


def test_aerosol_optical_depth():
    depth = synthetic.aerosol_optical_depth(np.array([550.0, 275.0]) * u.nm, 0.02)
    assert np.allclose(depth, [0.02, 0.02 * 2**1.39], rtol=1e-9, atol=1e-12)


def test_transmission_to_top_skips_incomplete_wavelengths(transmission):
    wavelength, values = synthetic.transmission_to_top(transmission)
    assert np.allclose(wavelength, [300.0, 500.0, 550.0])
    assert np.allclose(values, np.exp(-1.0))


def test_characterize_synthetic_atmospheres(transmission, tmp_test_directory):
    output = Path(tmp_test_directory)

    result = synthetic.characterize_synthetic_atmospheres(transmission, output)

    aerosol, layer = result["aerosol_volcanic"], result["layer"]
    assert np.isclose(aerosol["volcanic_delta_v_mag"], 0.065, atol=1e-12)
    assert 0 < aerosol["added_optical_depth_min"] < aerosol["added_optical_depth_max"]
    assert np.isclose(layer["difference_below"], 0.0, atol=1e-12)
    assert np.isclose(layer["difference_above"], 0.3, atol=1e-12)
    assert np.isclose(layer["difference_max_abs_error"], 0.0, atol=1e-12)
    assert layer["altitude"] == {"value": 5.0, "unit": "km"}
    variants = Table.read(output / synthetic.VARIANTS_FILE, format="ascii.ecsv")
    assert variants.colnames == ["wavelength", "reference", "aerosol_volcanic", "layer"]
    assert np.allclose(variants["layer"], variants["reference"] * np.exp(-0.3))
    for name in ("aerosol_volcanic", "layer"):
        assert (output / f"synthetic_transmission_{name}.ecsv").is_file()
    # The input table is unchanged.
    assert np.allclose(transmission["extinction"][:5], [0.01 * h for h in _ALTITUDES])


def test_layer_needs_sample_wavelength(transmission, tmp_test_directory):
    table = transmission[~np.isclose(transmission["wavelength"], 500.0)]
    with pytest.raises(ValueError, match="no wavelength"):
        synthetic.characterize_synthetic_atmospheres(table, tmp_test_directory)


def test_layer_needs_sample_altitudes(transmission, tmp_test_directory):
    table = transmission[
        ~(np.isclose(transmission["wavelength"], 500.0) & (transmission["altitude"] > 5.0))
    ]
    with pytest.raises(ValueError, match="covers"):
        synthetic.characterize_synthetic_atmospheres(table, tmp_test_directory)
