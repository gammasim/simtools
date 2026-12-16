#!/usr/bin/python3

import json
import math
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable
from obdeect.ray_tracing import DETECTED  # pylint: disable=no-name-in-module

from simtools.model_repository.bundle import BUNDLE_FORMAT, BUNDLE_FORMAT_VERSION
from simtools.ray_tracing.backends import obdeect as obdeect_backend
from simtools.ray_tracing.backends.interface import LightSourceRequest, StarImageRequest
from simtools.ray_tracing.backends.obdeect import (
    ObdeectBackend,
    ObdeectRayTracer,
    make_shower_tracer,
    star_direction,
)
from simtools.ray_tracing.parameter_changes import PERFECT_MIRROR


def test_star_direction():
    assert np.allclose(star_direction(20.0, 0.0, 0.0), (0.0, 0.0, 1.0), rtol=1e-6, atol=1e-15)
    # Camera x points down: a telescope pointing above the star sees it at +x.
    x, y, _ = star_direction(20.0, 1.0, 0.0)
    assert x == pytest.approx(math.sin(math.radians(1.0)))
    assert math.isclose(y, 0.0, rel_tol=1e-6, abs_tol=1e-15)
    direction = star_direction(20.0, 0.5, 1.0)
    assert math.isclose(math.degrees(math.asin(direction[1])), 1.0, rel_tol=1e-3, abs_tol=1e-12)
    assert math.isclose(np.linalg.norm(direction), 1.0, rel_tol=1e-6, abs_tol=1e-12)


@pytest.fixture
def telescope(mocker):
    """Telescope model: the ray tracer reads its name and model version only."""
    return SimpleNamespace(name="LSTN-01", model_version="8.0.0", site="North")


@pytest.fixture
def bundles(tmp_test_directory, mocker):
    """Stub the canonical bundle writer and the obdeect optical model compiler."""
    telescope_bundle = Path(tmp_test_directory) / "LSTN-01"
    telescope_bundle.mkdir()
    sphere = {"value": 12.5, "unit": "m"}
    record = {
        "value": sphere,
        "parameter_version": "1.0.0",
        "owner": "LSTN-01",
        "schema_version": "1.0.0",
    }
    document = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_version": "8.0.0",
        "instrument": "LSTN-01",
        "parameters": {"telescope.optics.bounding_sphere": record},
    }
    (telescope_bundle / "model.json").write_text(json.dumps(document), encoding="utf-8")
    site_bundle = Path(tmp_test_directory) / "OBS-North"
    write = mocker.patch.object(
        obdeect_backend,
        "write_telescope_bundles",
        return_value=(telescope_bundle, site_bundle),
    )
    compile_model = mocker.patch.object(
        obdeect_backend,
        "optical_model_from_bundle",
        side_effect=lambda *args, **kwargs: mocker.Mock(name="optical model"),
    )
    return SimpleNamespace(
        write=write,
        compile=compile_model,
        telescope_bundle=telescope_bundle,
        site_bundle=site_bundle,
    )


def test_tracer_writes_the_bundles_of_the_telescope_model(telescope, bundles):
    tracer = ObdeectRayTracer(telescope)
    bundles.write.assert_called_once()
    assert bundles.write.call_args.args[:2] == ("8.0.0", "LSTN-01")
    assert tracer._telescope_bundle == bundles.telescope_bundle
    assert tracer._site_bundle == bundles.site_bundle


def test_optical_model_is_compiled_from_bundles_and_cached(telescope, bundles):
    tracer = ObdeectRayTracer(telescope)
    model = tracer.optical_model(20.0, 3)
    assert tracer.optical_model(20.0, 3) is model
    bundles.compile.assert_called_once_with(
        bundles.telescope_bundle,
        bundles.site_bundle,
        configuration_seed=3,
        zenith_deg=20.0,
        propagation_group_index=1.0,
    )
    tracer.optical_model(20.0, 5)
    assert bundles.compile.call_count == 2


def test_make_shower_tracer(telescope, bundles):
    tracer = make_shower_tracer(telescope)
    assert isinstance(tracer, ObdeectRayTracer)


@pytest.mark.parametrize(
    "changes",
    [
        {"telescope.optics.primary.segmented.mirror_panel": {"table": "other.ecsv"}},
        PERFECT_MIRROR,
    ],
)
def test_ray_tracing_changes_are_not_supported_with_bundles(telescope, bundles, changes):
    tracer = ObdeectRayTracer(telescope)
    with pytest.raises(ValueError, match="not supported by the obdeect backend"):
        tracer.optical_model(20.0, 1, changes)
    bundles.compile.assert_not_called()


def test_trace_star_combines_the_instances(telescope, bundles):
    model = bundles.compile.side_effect(None, None)
    model.star_photons.return_value = "sample"
    model.trace.return_value = {
        "status": np.array([DETECTED, DETECTED + 1, DETECTED]),
        "position_m": np.array([[0.0, 0.0, 1.0], [9.0, 9.0, 9.0], [1.0, 1.0, 1.0]]),
    }
    model.sampling_area_m2 = 2.0
    model.has_structure = False
    bundles.compile.side_effect = lambda *args, **kwargs: model

    arrivals = ObdeectRayTracer(telescope).trace_star(20.0, 0.0, 0.0, 10000.0, 100, [(3, 4)])

    assert arrivals["total_photons"] == 100
    assert arrivals["total_area_m2"] == pytest.approx(2.0)
    assert not arrivals["has_structure"]
    assert arrivals["position_m"].shape == (2, 3)
    model.star_photons.assert_called_once()
    assert model.star_photons.call_args.kwargs["seed"] == 4


@pytest.fixture
def fake_trace(mocker):
    """Stub the star trace: 1000 detected photons on a 1 m x 1 m square of the camera."""
    rng = np.random.default_rng(1)
    count = 1000
    arrivals = {
        "position_m": np.column_stack([rng.uniform(-0.5, 0.5, (count, 2)), np.full(count, 8.5)]),
        "direction": np.tile([0.0, 0.0, 1.0], (count, 1)),
        "primary_point_m": np.zeros((count, 3)),
        "secondary_point_m": np.zeros((count, 3)),
        "primary_incidence_deg": np.full(count, 5.0),
        "secondary_incidence_deg": np.full(count, 6.0),
        "total_photons": 2000,
        "total_area_m2": 1.0,
        "has_structure": False,
    }
    return mocker.patch.object(ObdeectRayTracer, "trace_star", return_value=arrivals)


def _request(off_axis_x=0.0):
    return StarImageRequest(
        off_axis_x=off_axis_x,
        off_axis_y=0.0,
        source_distance_km=10.0,
        seeds=((3, 4),),
        photons_per_instance=2000,
    )


@pytest.fixture
def backend(telescope, bundles, fake_trace, run_context):
    return ObdeectBackend(telescope, None, "test", 20.0, False, context=run_context)


@pytest.mark.parametrize("save_photons", [False, True])
def test_backend_psf_image(backend, run_context, save_photons):
    request = _request()
    with pytest.raises(RuntimeError, match="simulate first"):
        backend.psf_image(request, 800.0, 0.8)
    backend.simulate([request], test=True, force=True, compress_photons=False, max_workers=1)

    image, traced_structure = backend.psf_image(request, 800.0, 0.8, save_photons=save_photons)

    assert traced_structure is False
    assert request.key not in backend._images
    # 1000 of 2000 photons reach the camera from an area of 1 m^2.
    assert image.get_effective_area() == pytest.approx(0.5, rel=0.05)
    files = list(run_context.paths.get_output_directory().glob("ray_tracing_photons*.ecsv"))
    assert len(files) == int(save_photons)
    if save_photons:
        photons = QTable.read(files[0])
        assert photons["x"].unit == u.cm
        assert photons.meta["total_photons"] == 2000
    with pytest.raises(ValueError, match="rx"):
        backend.psf_image(request, 800.0, 0.8, use_rx=True)


def test_backend_incidence_angles(backend, tmp_test_directory):
    data, files = backend.incidence_angles(_request(1.0), tmp_test_directory, "name", False)
    assert files == []
    assert np.all(np.isfinite(data["angle_incidence_focal"]))
    assert np.allclose(data["angle_incidence_focal"], 0.0, atol=1e-9)  # Along the axis.


def test_backend_incidence_angles_with_mirrors(backend, tmp_test_directory):
    data, _ = backend.incidence_angles(_request(1.0), tmp_test_directory, "name", True)
    for mirror in ("primary", "secondary"):
        for name in (f"angle_incidence_{mirror}", f"{mirror}_hit_x", f"{mirror}_hit_y"):
            assert len(data[name]) == len(data["angle_incidence_focal"])


def _light_source(**options):
    return LightSourceRequest(
        **{
            "position_m": (0.1, 0.0, -0.5),
            "axis": (0.0, 0.0, 1.0),
            "angular_profile": ([0.0, 2.0, 2.001], [1.0, 1.0, 0.0]),
            "pulse": ([-1.0, 1.0], [1.0, 1.0]),
            "wavelength_nm": 385.0,
            "photons_per_pulse": (2e5, 2e5),
            "telescope_zenith": 0.0,
            "seeds": (3, 4),
            "inside_telescope": True,
            "camera_radius_m": 0.3,
        }
        | options
    )


def test_light_source_tracing_uses_the_compiled_model(telescope, bundles):
    model = bundles.compile.side_effect(None, None)
    model.focal_surface_z_m = 8.5
    model.trace_emitter_blocks.return_value = iter([{"weight": np.ones(3)}])
    bundles.compile.side_effect = lambda *args, **kwargs: model

    pulses = list(ObdeectRayTracer(telescope).trace_light_source(_light_source()))

    assert len(pulses) == 2
    assert model.trace_emitter_blocks.call_args.kwargs["frame"] == "camera"
    assert model.trace_emitter_blocks.call_args.kwargs["direct"] is True


def test_light_source_first_pulse_continues_pulse_seeds(telescope, bundles):
    model = bundles.compile.side_effect(None, None)
    model.focal_surface_z_m = 8.5
    model.trace_emitter_blocks.return_value = iter([])
    bundles.compile.side_effect = lambda *args, **kwargs: model
    tracer = ObdeectRayTracer(telescope)

    list(tracer.trace_light_source(_light_source(photons_per_pulse=(1, 2, 3))))
    full = [call.kwargs["seed"] for call in model.trace_emitter_blocks.call_args_list]
    model.trace_emitter_blocks.reset_mock()
    list(tracer.trace_light_source(_light_source(photons_per_pulse=(2, 3), first_pulse=1)))
    later = [call.kwargs["seed"] for call in model.trace_emitter_blocks.call_args_list]

    assert later == full[1:]
    assert len(set(full)) == 3


def test_light_source_passes_the_spectral_width(telescope, bundles):
    model = bundles.compile.side_effect(None, None)
    model.focal_surface_z_m = 8.5
    model.trace_emitter_blocks.return_value = iter([])
    bundles.compile.side_effect = lambda *args, **kwargs: model

    list(ObdeectRayTracer(telescope).trace_light_source(_light_source(wavelength_fwhm_nm=10.0)))

    assert model.trace_emitter_blocks.call_args.kwargs["wavelength_fwhm_nm"] == pytest.approx(10.0)
