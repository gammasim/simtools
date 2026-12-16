"""Tests for the camera-window study helpers."""

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.ray_tracing.window_study import (
    _angle_check,
    _offsets,
    _reference_filter,
    _window_transmission,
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


def test_reference_filter_reads_spectral_table(tmp_test_directory):
    path = Path(tmp_test_directory) / "filter.ecsv"
    table = Table({"wavelength": [300, 500] * u.nm, "transmission": [0.8, 1.0]})
    table.write(path, format="ascii.ecsv")
    telescope = SimpleNamespace(
        parameters={"camera_filter": {"value": path.name}}, config_file_directory=tmp_test_directory
    )
    assert _reference_filter(telescope, 400) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="outside"):
        _reference_filter(telescope, 600)
    telescope.parameters["camera_filter"]["value"] = None
    with pytest.raises(ValueError, match="required"):
        _reference_filter(telescope, 400)
    for sentinel in ("none", "None", " NONE "):
        telescope.parameters["camera_filter"]["value"] = sentinel
        with pytest.raises(ValueError, match="required"):
            _reference_filter(telescope, 400)


def test_paired_models_trace_the_same_star_photons(tmp_test_directory):
    from simtools.ray_tracing.window_study import (
        _compile_models,
        _trace_offset,
        evaluate_window_study,
    )

    directory = Path(tmp_test_directory)
    (directory / "mirrors.dat").write_text("0 0 100 0 0 0\n", encoding="utf-8")
    (directory / "filter.ecsv").write_text(
        "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: wavelength, unit: nm, datatype: float64}\n"
        "# - {name: transmission, datatype: float64}\n# schema: astropy-2.0\n"
        "wavelength transmission\n300 0.9\n500 0.9\n",
        encoding="utf-8",
    )
    (directory / "index.ecsv").write_text("wavelength refractive_index\n300 1.5\n500 1.5\n")
    (directory / "transmittance.ecsv").write_text("wavelength transmittance\n300 1.0\n500 1.0\n")

    def record(value, unit=None, file=False):
        return {"value": value, "unit": unit, "file": file, "parameter_version": "1.0.0"}

    telescope = SimpleNamespace(
        name="TEST-01",
        model_version="1.0.0",
        config_file_directory=directory,
        parameters={
            "mirror_class": record(0),
            "focal_length": record(800.0, "cm"),
            "mirror_offset": record(-50.0, "cm"),
            "dish_shape_length": record(800.0, "cm"),
            "parabolic_dish": record(False),
            "mirror_focal_length": record(0.0, "cm"),
            "mirror_list": record("mirrors.dat", file=True),
            "focus_offset": record([0.0, 20.0, 0.0, 0.0], ["cm", "deg", None, None]),
            "camera_body_diameter": record(60.0, "cm"),
            "camera_body_shape": record(2),
            "camera_depth": record(0.0, "cm"),
            "random_focal_length": record([0.0, 0.0], ["cm", "cm"]),
            "mirror_reflection_random_angle": record([0.0, 0.0, 0.0], ["deg", "deg", None]),
            "mirror_align_random_distance": record(0.0, "cm"),
            "mirror_align_random_horizontal": record(
                [0.0, 20.0, 0.0, 0.0], ["deg", "deg", None, None]
            ),
            "mirror_align_random_vertical": record(
                [0.0, 20.0, 0.0, 0.0], ["deg", "deg", None, None]
            ),
            "pixel_shape": record(1),
            "camera_filter": record("filter.ecsv", file=True),
            "camera_window_parameters": record(
                {
                    "shape": "sphere",
                    "radius_of_curvature": {"value": 350, "unit": "cm"},
                    "thickness": {"value": 0.5, "unit": "cm"},
                    "aperture_diameter": {"value": 100, "unit": "cm"},
                    "outer_diameter": {"value": 120, "unit": "cm"},
                    "flange_offset": {"value": 2.0, "unit": "cm"},
                    "opaque_rim": True,
                }
            ),
            "camera_window_refractive_index": record("index.ecsv", file=True),
            "camera_window_transmittance": record("transmittance.ecsv", file=True),
        },
    )
    window = telescope.parameters["camera_window_parameters"]["value"]
    window["shape"] = "flat"
    with pytest.raises(ValueError, match="requires spherical input geometry"):
        _compile_models(telescope, 20, 1)
    window["shape"] = "sphere"
    models = _compile_models(telescope, 20, 1)
    assert telescope.parameters["camera_window_parameters"]["value"]["opaque_rim"] is True
    optics = {name: model.document["optics"] for name, model in models.items()}
    assert optics["spherical"]["camera_window"]["opaque_rim"] is False
    assert optics["spherical"]["camera_window"]["flat_rim"] is True
    assert "flat_rim" not in optics["flat"]["camera_window"]
    assert optics["spherical"]["camera_window"]["shape"] == "sphere"
    assert optics["flat"]["camera_window"]["shape"] == "flat"
    assert optics["flat"]["camera_window"]["thickness_m"] == pytest.approx(0.005)
    assert "camera_window" not in optics["reference"]
    results = _trace_offset(models, 0.0, 0.0, 5000, 1, 400)
    for name in ("flat", "spherical"):
        value, count = _window_transmission(results[name])
        assert count > 100
        assert 0 < value < 1
    assert {len(result["status"]) for result in results.values()} == {5000}
    off_axis = _trace_offset(models, 1.0, 0.0, 5000, 1, 400, 90.0)["reference"]
    selected = off_axis["status"] == 0
    assert np.mean(off_axis["position_m"][selected, 0]) > 0.0
    assert abs(np.mean(off_axis["position_m"][selected, 1])) < 0.01
    rotated = _trace_offset(models, 1.0, 60.0, 5000, 1, 400, 35.0)["reference"]
    selected = rotated["status"] == 0
    x = np.mean(rotated["position_m"][selected, 0])
    y = np.mean(rotated["position_m"][selected, 1])
    assert np.rad2deg(np.arctan2(y, x)) == pytest.approx(60.0, abs=1.0)
    telescope.mirrors = SimpleNamespace(
        mirror_table=Table(
            {
                "mirror_x": [0.0, 100.0, 0.0] * u.cm,
                "mirror_y": [0.0, 0.0, 200.0] * u.cm,
                "mirror_diameter": [120.0, 120.0, 120.0] * u.cm,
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
        "number_of_photons": 5000,
        "wavelength_nm": 400,
        "camera_azimuth_deg": 0,
        "zenith_angle": 20 * u.deg,
        "offset_step": 0.1 * u.deg,
        "instrument_seed": 1,
        "simulation_seed": 1,
    }
    evaluate_window_study(telescope, settings, directory)
    results = Table.read(directory / "camera_window_optics.ecsv")
    assert len(results) >= 4
    assert set(results["case"]) == {"reference", "flat", "spherical"}
    assert "d80_difference_vs_flat_deg" in results.colnames
    assert "ray_angle_max_deg" in results.colnames
    assert len(results.meta["panel_ray_angle_range_deg"]) == 2
    assert results.meta["opaque_rim"] is False
    assert results.meta["flat_rim"] is True
    summary = Table.read(directory / "camera_window_centroid_summary.ecsv")
    assert len(summary) == len(results) // 3
    assert np.allclose(
        summary["centroid_x_shift_spherical_minus_flat_deg"],
        summary["centroid_x_shift_spherical_minus_no_window_deg"]
        - summary["centroid_x_shift_flat_minus_no_window_deg"],
    )
    assert (directory / "camera_window_optics.png").is_file()
    assert (directory / "camera_window_images.png").is_file()


def test_angle_check_uses_panel_range_offset_and_tolerance():
    angles = np.array([5.0, 20.0])
    assert _angle_check(angles, 0.0, (4.0, 21.0))[2]
    assert not _angle_check(np.array([5.0, 25.0]), 0.0, (4.0, 21.0))[2]
    assert _angle_check(np.array([5.0, 25.0]), 3.5, (4.0, 21.0))[2]
    assert np.isnan(_angle_check(np.array([]), 0.0, (4.0, 21.0))[0])
