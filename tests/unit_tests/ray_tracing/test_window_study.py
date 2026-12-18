"""Tests for the camera-window study helpers."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table
from obdeect.ray_tracing import DETECTED  # pylint: disable=no-name-in-module

from simtools.model_repository.bundle import Bundle
from simtools.ray_tracing.window_study import (
    _angle_check,
    _compile_models,
    _offsets,
    _reference_filter,
    _window_geometries,
    _window_transmission,
    evaluate_window_study,
)


def test_offsets_include_the_camera_edge():
    assert np.allclose(_offsets(1.0, 0.4), [0.0, 0.4, 0.8, 1.0])
    assert np.allclose(_offsets(1.0, 1.0), [0.0, 1.0])
    with pytest.raises(ValueError, match="positive finite"):
        _offsets(1.0, 0)


def test_window_transmission_uses_incident_light_weights():
    trace = {
        "window_incident_weight": np.array([1.0, 3.0, np.nan]),
        "window_transmission": np.array([0.9, 0.5, np.nan]),
    }
    value, hits = _window_transmission(trace)
    assert value == pytest.approx(0.6)
    assert hits == 2
    trace["window_transmission"][1] = np.nan
    with pytest.raises(ValueError, match="interrupted"):
        _window_transmission(trace)


FILTER = "telescope.camera.window.filter.transmission"
WINDOW_MODEL = "telescope.camera.window.model"
GEOMETRY = "telescope.camera.window.traced.geometry"
INDEX = "telescope.camera.window.traced.refractive_index"
TRANSMITTANCE = "telescope.camera.window.traced.internal_transmittance"

SPHERICAL_WINDOW = {
    "shape": "sphere",
    "radius_of_curvature": {"value": 350, "unit": "cm"},
    "thickness": {"value": 0.5, "unit": "cm"},
    "aperture_diameter": {"value": 100, "unit": "cm"},
    "outer_diameter": {"value": 120, "unit": "cm"},
    "flange_offset": {"value": 2.0, "unit": "cm"},
    "opaque_rim": True,
}


def _ecsv(table):
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue().encode("utf-8")


def _bundle(instrument, values, assets=None):
    """Bundle with records of the given values (all at version 1.0.0)."""
    assets = assets or {}
    parameters = {
        path: {
            "value": value,
            "parameter_version": "1.0.0",
            "owner": instrument,
            "schema_version": "1.0.0",
        }
        for path, value in values.items()
    }
    return Bundle("8.0.0", instrument, parameters, read_asset=assets.__getitem__)


class _Telescope:
    """Telescope model reading the records of its instrument bundle."""

    name = "LSTN-01"
    model_version = "8.0.0"

    def __init__(self, window=None):
        filter_table = Table({"wavelength": [300, 500] * u.nm, "transmission": [0.8, 1.0]})
        values = {
            WINDOW_MODEL: {"selected": "filter"},
            FILTER: {"table": "assets/filter.ecsv"},
            GEOMETRY: dict(SPHERICAL_WINDOW if window is None else window),
            INDEX: {"table": "assets/index.ecsv"},
            TRANSMITTANCE: {"table": "assets/transmittance.ecsv"},
            "telescope.optics.design": {"selected": "single_mirror"},
            "telescope.optics.primary.segmented.dish": {"shape": "parabolic"},
        }
        assets = {
            "assets/filter.ecsv": _ecsv(filter_table),
            "assets/index.ecsv": b"",
            "assets/transmittance.ecsv": b"",
        }
        self.bundles = {
            "instrument": _bundle(self.name, values, assets),
            "site": _bundle("OBS-North", {}),
            "global": _bundle("global", {}),
        }

    def has(self, path):
        return self.bundles["instrument"].has(path)

    def value(self, path):
        return self.bundles["instrument"].value(path)

    def table(self, path):
        return self.bundles["instrument"].table(path)

    def parameter_version(self, path):
        return self.bundles["instrument"].parameter_version(path)


class _OpticalModel:
    """Optical model that detects every photon at a fixed position."""

    sampling_area_m2 = 10.0

    def __init__(self, bundle_directory, traced):
        self.bundle_directory = bundle_directory
        self.traced = traced
        self.document = {"sampling": {"radius_m": 1.0}}
        self.sha256 = "0" * 64

    def star_photons(self, count, seed, towards_source, wavelength_nm):
        del seed, wavelength_nm
        return {"count": count, "direction": towards_source}

    def trace(self, photons, seed, apply_responses, outputs):
        del seed, apply_responses
        count = photons["count"]
        offset = 0.01 * photons["direction"][0]
        result = {
            "status": np.full(count, DETECTED),
            "position_m": np.column_stack(
                (np.full(count, offset), np.zeros(count), np.zeros(count))
            ),
            "weight": np.ones(count),
            "direction": np.tile([0.0, 0.0, 1.0], (count, 1)),
        }
        if self.traced:
            result["window_incident_weight"] = np.ones(count)
            result["window_transmission"] = np.full(count, 0.9)
        return {name: result[name] for name in outputs}


@pytest.fixture
def optical_models(mocker):
    """Compile fake optical models from the written window bundles."""

    def compile_bundle(telescope_bundle, site_bundle, **options):
        del site_bundle, options
        document = json.loads((Path(telescope_bundle) / "model.json").read_text())
        selected = document["parameters"][WINDOW_MODEL]["value"]["selected"]
        model = _OpticalModel(telescope_bundle, selected == "traced")
        model.geometry = document["parameters"][GEOMETRY]["value"]
        return model

    return mocker.patch(
        "simtools.ray_tracing.window_study.optical_model_from_bundle", side_effect=compile_bundle
    )


def test_reference_filter_reads_spectral_table():
    telescope = _Telescope()
    assert _reference_filter(telescope, 400) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="outside"):
        _reference_filter(telescope, 600)
    del telescope.bundles["instrument"].parameters[FILTER]
    with pytest.raises(ValueError, match="required"):
        _reference_filter(telescope, 400)


def test_window_geometries_of_the_study():
    spherical, flat = _window_geometries(_Telescope())
    assert spherical["opaque_rim"] is False
    assert spherical["flat_rim"] is True
    assert flat["shape"] == "flat"
    assert "radius_of_curvature" not in flat
    assert "flat_rim" not in flat
    with pytest.raises(ValueError, match="requires spherical input geometry"):
        _window_geometries(_Telescope({**SPHERICAL_WINDOW, "shape": "flat"}))
    telescope = _Telescope()
    del telescope.bundles["instrument"].parameters[INDEX]
    with pytest.raises(ValueError, match=f"requires {INDEX}"):
        _window_geometries(telescope)


def test_paired_models_select_the_window_and_keep_the_telescope(optical_models):
    telescope = _Telescope()
    models = _compile_models(telescope, 20, 1)
    assert optical_models.call_count == 3
    assert not models["reference"].traced
    assert models["flat"].traced
    assert models["spherical"].traced
    assert models["flat"].geometry["shape"] == "flat"
    assert models["spherical"].geometry["flat_rim"] is True
    assert models["reference"].geometry == SPHERICAL_WINDOW
    assert telescope.value(WINDOW_MODEL) == {"selected": "filter"}
    assert telescope.value(GEOMETRY) == SPHERICAL_WINDOW


def test_paired_models_need_the_same_sampling(optical_models):
    def compile_bundle(telescope_bundle, site_bundle, **options):
        del site_bundle, options
        model = _OpticalModel(telescope_bundle, traced=False)
        model.document = {"sampling": {"radius_m": float(optical_models.call_count)}}
        return model

    optical_models.side_effect = compile_bundle
    with pytest.raises(ValueError, match="same sampling domain"):
        _compile_models(_Telescope(), 20, 1)


def test_evaluate_window_study_writes_the_products(optical_models, tmp_test_directory):
    telescope = _Telescope()
    telescope.mirrors = SimpleNamespace(
        mirror_table=Table(
            {
                "x": [0.0, 100.0, 0.0] * u.cm,
                "y": [0.0, 0.0, 200.0] * u.cm,
                "diameter": [120.0, 120.0, 120.0] * u.cm,
            }
        )
    )
    telescope.camera = SimpleNamespace(
        pixels={"x": [0], "y": [0], "pix_on": [True], "orientation": 0},
        focal_length=850.0,
        get_pixel_diameter=lambda: 5.0,
        get_pixel_shape=lambda: 2,
    )
    settings = {
        "number_of_photons": 100,
        "wavelength_nm": 400,
        "camera_azimuth_deg": 0,
        "zenith_angle": 20 * u.deg,
        "offset_step": 0.1 * u.deg,
        "instrument_seed": 1,
        "simulation_seed": 1,
    }
    directory = Path(tmp_test_directory)
    evaluate_window_study(telescope, settings, directory)
    assert optical_models.call_count == 3
    results = Table.read(directory / "camera_window_optics.ecsv")
    assert len(results) >= 4
    assert set(results["case"]) == {"reference", "flat", "spherical"}
    traced = results[results["case"] != "reference"]
    assert np.allclose(traced["window_transmission"], 0.9)
    assert "d80_difference_vs_flat_deg" in results.colnames
    assert len(results.meta["panel_ray_angle_range_deg"]) == 2
    assert results.meta["reference_filter_version"] == "1.0.0"
    assert set(results.meta["window_parameter_versions"]) == {GEOMETRY, INDEX, TRANSMITTANCE}
    summary = Table.read(directory / "camera_window_centroid_summary.ecsv")
    assert len(summary) == len(results) // 3
    assert (directory / "camera_window_optics.png").is_file()
    assert (directory / "camera_window_images.png").is_file()


def test_evaluate_window_study_rejects_dual_mirror_telescopes(optical_models, tmp_test_directory):
    telescope = _Telescope()
    telescope.bundles["instrument"].set_value(
        "telescope.optics.design", {"selected": "dual_mirror"}
    )
    telescope.camera = SimpleNamespace(
        pixels={"x": [0], "y": [0], "pix_on": [True], "orientation": 0},
        focal_length=850.0,
        get_pixel_diameter=lambda: 5.0,
        get_pixel_shape=lambda: 2,
    )
    settings = {
        "number_of_photons": 100,
        "wavelength_nm": 400,
        "camera_azimuth_deg": 0,
        "zenith_angle": 20 * u.deg,
        "offset_step": 0.5 * u.deg,
        "instrument_seed": 1,
        "simulation_seed": 1,
    }
    with pytest.raises(ValueError, match="single-mirror"):
        evaluate_window_study(telescope, settings, tmp_test_directory)
    optical_models.assert_not_called()


def test_angle_check_uses_panel_range_offset_and_tolerance():
    angles = np.array([5.0, 20.0])
    assert _angle_check(angles, 0.0, (4.0, 21.0))[2]
    assert not _angle_check(np.array([5.0, 25.0]), 0.0, (4.0, 21.0))[2]
    assert _angle_check(np.array([5.0, 25.0]), 3.5, (4.0, 21.0))[2]
    assert np.isnan(_angle_check(np.array([]), 0.0, (4.0, 21.0))[0])
