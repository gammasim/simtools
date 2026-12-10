"""Tests for the camera-window transmittance derivation."""

from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.camera.window_transmittance import (
    derive_transmittance,
    load_refractive_index,
    surface_reflectance,
)


def _filter(wavelength=(300.0, 400.0, 700.0), transmission=(0.5, 0.9, 0.92)):
    return Table({"wavelength": np.array(wavelength) * u.nm, "transmission": transmission})


def _index(wavelength, index):
    return Table({"wavelength": np.array(wavelength) * u.nm, "refractive_index": index})


def test_surface_reflectance():
    assert surface_reflectance(1.0) == pytest.approx(0.0)
    assert surface_reflectance(1.49) == pytest.approx(0.0387252, abs=1e-6)


def test_single_row_index_is_constant_at_all_wavelengths():
    table, clipped, index = derive_transmittance(_filter(), _index([589.3], [1.49]))
    two_surfaces = (1.0 - surface_reflectance(1.49)) ** 2
    assert np.allclose(index, 1.49)
    assert np.allclose(table["transmittance"], np.array([0.5, 0.9, 0.92]) / two_surfaces)
    assert table["wavelength"].unit == u.nm
    assert table["wavelength"].description
    assert table["transmittance"].description
    assert clipped == 0


def test_index_is_interpolated_and_held_outside_the_table():
    _, _, index = derive_transmittance(_filter(), _index([350.0, 500.0], [1.52, 1.50]))
    assert index[0] == pytest.approx(1.52)  # below the table
    assert index[1] == pytest.approx(1.52 + (1.50 - 1.52) * 50.0 / 150.0)
    assert index[2] == pytest.approx(1.50)  # above the table


def test_values_above_one_are_clipped_and_counted():
    table, clipped, _ = derive_transmittance(
        _filter(transmission=(0.5, 0.97, 0.99)), _index([589.3], [1.49])
    )
    assert clipped == 2
    assert table["transmittance"].max() == pytest.approx(1.0)


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError, match="requires the columns"):
        derive_transmittance(Table({"wavelength": [1.0] * u.nm}), _index([589.3], [1.49]))
    with pytest.raises(ValueError, match="strictly increasing"):
        derive_transmittance(_filter(wavelength=(400.0, 400.0, 500.0)), _index([589.3], [1.49]))
    with pytest.raises(ValueError, match="outside"):
        derive_transmittance(_filter(transmission=(0.5, 1.2, 0.9)), _index([589.3], [1.49]))
    with pytest.raises(ValueError, match="outside"):
        derive_transmittance(_filter(), _index([589.3], [0.9]))
    with pytest.raises(ValueError, match="needs a unit"):
        derive_transmittance(
            Table({"wavelength": [400.0, 500.0], "transmission": [0.9, 0.9]}),
            _index([589.3], [1.49]),
        )


def test_refractive_index_file_replaces_the_model_parameter(tmp_path):
    path = tmp_path / "index.ecsv"
    _index([589.3], [1.49]).write(path, format="ascii.ecsv")
    telescope = SimpleNamespace(name="LSTN-design", parameters={}, config_file_directory=tmp_path)
    table, source = load_refractive_index(telescope, {"refractive_index_file": path})
    assert source == "file index.ecsv"
    assert table["refractive_index"][0] == pytest.approx(1.49)


def test_refractive_index_from_model_and_missing_table(tmp_path):
    _index([589.3], [1.5]).write(tmp_path / "model-index.ecsv", format="ascii.ecsv")
    telescope = SimpleNamespace(
        name="LSTN-design",
        parameters={
            "camera_window_refractive_index": {
                "value": "model-index.ecsv",
                "parameter_version": "1.0.0",
            }
        },
        config_file_directory=tmp_path,
    )
    table, source = load_refractive_index(telescope, {})
    assert source == "model parameter, version 1.0.0"
    assert table["refractive_index"][0] == pytest.approx(1.5)
    telescope.parameters = {}
    with pytest.raises(ValueError, match="--refractive_index_file"):
        load_refractive_index(telescope, {})
