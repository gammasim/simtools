#!/usr/bin/python3

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simtools.model import mirrors
from simtools.ray_tracing.backends.obdeect import ObdeectRayTracer
from simtools.simulation_software import flasher_stream
from simtools.simulation_software.light_sources import (
    AngularDistribution,
    FlasherRequest,
    PulseShape,
    request_to_json,
)

obdeect_stream = pytest.importorskip("obdeect.stream")


def _request(**options):
    return FlasherRequest(
        **{
            "position_m": (0.1, 0.0, -0.5),
            "camera_radius_m": 0.3,
            "events": (1,),
            "photons": (200_000,),
            "wavelength_nm": 385.0,
            "angular": AngularDistribution("filled_cone", 2.0),
            "pulse": PulseShape("gaussian", 0.5, 0.0),
            "observation_level_m": 2158.0,
            "telescope": "TOY-01",
            "site": "North",
            "model_version": "9.9.9",
            "run_number": 3,
            "seed": 4,
            "instrument_seed": 3,
        }
        | options
    )


def _read(path):
    """Return the records of a stream and the concatenated photon columns."""
    records = list(obdeect_stream.Reader(str(path)))
    photons = [r for r in records if r["type"] == "photons"]
    columns = {
        name: np.concatenate([r["columns"][name] for r in photons])
        for name in flasher_stream._STREAM_COLUMNS
    }
    return records, photons, columns


def test_light_source_request():
    light = flasher_stream.light_source_request(_request())
    assert light.position_m == (0.1, 0.0, -0.5)
    assert light.axis == (0.0, 0.0, 1.0)
    assert light.inside_telescope
    assert light.camera_radius_m == pytest.approx(0.3)
    assert light.photons_per_pulse == (200_000,)
    assert light.seeds == (3, 4)
    assert light.telescope_zenith == pytest.approx(0.0)
    assert light.wavelength_nm == pytest.approx(385.0)
    assert light.angular_profile[0][-1] == pytest.approx(2.0)
    assert light.pulse is not None


def test_stream_matches_in_process_tracing(canonical_telescope, tmp_path):
    request = _request()
    output = tmp_path / "flasher.pst"
    total = flasher_stream.write_flasher_stream(
        ObdeectRayTracer(canonical_telescope), request, output
    )
    assert total > 100

    (pulse,) = ObdeectRayTracer(canonical_telescope).trace_light_source(
        flasher_stream.light_source_request(request)
    )
    blocks = list(pulse)
    # the detected photons of the pulse: the same sampling as the writer, with the same seed
    rng = np.random.default_rng(np.random.SeedSequence((request.seed, 1)))
    sampled = [flasher_stream.sample_photons(block, rng) for block in blocks]
    expected = {
        name: np.concatenate([block[name] for block in sampled])
        for name in ("position_m", "direction", "time_ns", "weight", "wavelength_nm")
    }
    records, photons, columns = _read(output)

    event = next(r for r in records if r["type"] == "event")
    assert event["metadata"]["primary_id"] == flasher_stream.LIGHT_SOURCE_PRIMARY_ID
    assert event["metadata"]["zenith_rad"] == pytest.approx(0.0)
    run = next(r for r in records if r["type"] == "run")
    assert run["metadata"]["telescope_x_m"] == [0.0]
    assert run["metadata"]["telescope_z_m"] == [0.0]
    # Bounding sphere of LSTN-design (legacy telescope_sphere_radius 12.5 m, see
    # simulation-models legacy model_parameters/LSTN-design/telescope_sphere_radius).
    assert run["metadata"]["telescope_r_m"] == pytest.approx([12.5])
    assert [r["type"] for r in records if r["type"] != "photons"] == [
        "stream",
        "run",
        "event",
        "telescope",
        "telescope_end",
        "event_end",
        "run_end",
    ]
    assert all(r["frame"] == 3 for r in photons)
    assert np.allclose(columns["x"], expected["position_m"][:, 0], atol=1e-6)
    assert np.allclose(columns["y"], expected["position_m"][:, 1], atol=1e-6)
    assert np.allclose(columns["cz"], expected["direction"][:, 2], atol=1e-6)
    assert np.allclose(columns["t"], expected["time_ns"], rtol=1e-6, atol=1e-4)
    # detected photons are unit photons
    assert np.allclose(columns["w"], 1.0)
    assert np.allclose(columns["wavelength"], 385.0)
    # emission altitude: the observation level when the request has none
    assert np.allclose(columns["zem"], 2158.0)
    # Light of a 2 deg cone from inside the telescope, on the camera: within the camera radius.
    assert np.all(np.hypot(columns["x"], columns["y"]) < 0.3)
    assert np.all(columns["cz"] > 0.0)
    end = next(r for r in records if r["type"] == "telescope_end")
    assert end["metadata"]["photons"] == pytest.approx(float(columns["w"].sum()), rel=1e-6)


def test_stream_chunks(canonical_telescope, tmp_path, monkeypatch):
    monkeypatch.setattr(flasher_stream, "MAX_ROWS", 1000)
    output = tmp_path / "flasher.pst"
    total = flasher_stream.write_flasher_stream(
        ObdeectRayTracer(canonical_telescope), _request(), output
    )
    _, photons, columns = _read(output)
    assert len(columns["x"]) == total
    assert len(photons) > 1
    assert all(len(r["columns"]["x"]) <= 1000 for r in photons)
    assert [r["first_index"] for r in photons[:2]] == [0, len(photons[0]["columns"]["x"])]


def test_dual_mirror_stream_filters_photon_directions(tmp_test_directory, mocker):
    telescope_model = mocker.Mock()
    telescope_model.value.return_value = {"selected": mirrors.DUAL_MIRROR_SELECTION}
    block = {
        "position_m": np.zeros((3, 3)),
        "direction": np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
        "time_ns": np.array([1.0, 2.0, 3.0]),
        "weight": np.ones(3),
        "wavelength_nm": np.full(3, 385.0),
    }
    tracer = mocker.Mock(telescope_model=telescope_model, sphere_radius_m=10.0)
    tracer.trace_light_source.return_value = [[block]]
    output = tmp_test_directory / "dual-mirror.pst"

    total = flasher_stream.write_flasher_stream(tracer, _request(), output)

    _, _, columns = _read(output)
    assert total == 2
    np.testing.assert_array_equal(columns["cz"], [-1.0, -1.0])
    np.testing.assert_array_equal(columns["t"], [1.0, 3.0])


def test_main_writes_stream(canonical_telescope, tmp_path):
    request_file = request_to_json(_request(), tmp_path / "request.json")
    output = tmp_path / "out.pst"
    seen = {}

    def factory(request, simulation_models_path=None, context=None):
        seen["request"], seen["path"], seen["context"] = request, simulation_models_path, context
        return canonical_telescope

    status = flasher_stream.main(
        ["--request", str(request_file), "--output", str(output), "--output-path", str(tmp_path)],
        telescope_model_factory=factory,
    )
    assert status == 0
    assert seen["request"] == _request()
    assert seen["path"] is None
    _, _, columns = _read(output)
    assert len(columns["x"]) > 1000


def test_telescope_run_fields_use_the_bounding_sphere_of_the_tracer():
    fields = flasher_stream.telescope_run_fields(SimpleNamespace(sphere_radius_m=12.5))
    assert fields == {
        "telescope_x_m": [0.0],
        "telescope_y_m": [0.0],
        "telescope_z_m": [0.0],
        "telescope_r_m": [12.5],
    }


def test_create_telescope_model_from_files_reader(mocker):
    model = mocker.patch("simtools.simulation_software.flasher_stream.TelescopeModel")
    repository = mocker.patch.object(flasher_stream.source, "repository_from_source_config")
    flasher_stream.create_telescope_model(_request(), simulation_models_path="models")
    repository.assert_called_once_with({"path": "models"})
    model.assert_called_once_with(
        site="North",
        telescope_name="TOY-01",
        model_version="9.9.9",
        model_reader=repository.return_value,
        context=None,
    )


def test_main_receives_model_context(canonical_telescope, tmp_test_directory, monkeypatch):
    import json

    root = Path(tmp_test_directory)
    request_file = request_to_json(_request(), root / "request.json")
    context_file = root / "context.json"
    overrides = {"TOY-01": {"mirror_offset": {"value": 12, "unit": "cm"}}}
    context_file.write_text(
        json.dumps({"model_source": None, "overwrite_model_parameters": overrides}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SIMTOOLS_FLASHER_CONTEXT", str(context_file))
    seen = {}

    def factory(request, simulation_models_path=None, context=None):
        seen["overrides"] = context.args["overwrite_model_parameters"]
        seen["request"] = request
        seen["path"] = simulation_models_path
        return canonical_telescope

    assert (
        flasher_stream.main(
            [
                "--request",
                str(request_file),
                "--output",
                str(root / "out.pst"),
                "--output-path",
                str(root),
            ],
            telescope_model_factory=factory,
        )
        == 0
    )
    assert seen["overrides"] == overrides
    assert seen["request"] == _request()
    assert seen["path"] is None


def test_sample_photons_keeps_each_photon_with_its_weight():
    weight = np.array([0.0, 1.0, 0.5, 0.25] * 2500)
    block = {
        "weight": weight,
        "time_ns": np.arange(weight.size, dtype=float),
        "pair": np.ones((weight.size, 3)),
        "direction": np.tile([0.0, 0.0, 1.0], (weight.size, 1)),
    }
    sampled = flasher_stream.sample_photons(block, np.random.default_rng(7))
    assert np.allclose(sampled["weight"], 1.0)
    assert len(sampled["time_ns"]) == len(sampled["weight"]) == len(sampled["pair"])
    # no photon with zero weight is kept; the kept count follows the sum of weights
    assert np.all(weight[sampled["time_ns"].astype(int)] > 0.0)
    assert len(sampled["time_ns"]) == pytest.approx(weight.sum(), rel=0.03)


def test_sample_photons_is_reproducible():
    weight = np.full(1000, 0.3)
    block = {
        "weight": weight,
        "time_ns": np.arange(1000, dtype=float),
        "direction": np.tile([0.0, 0.0, 1.0], (1000, 1)),
    }
    first = flasher_stream.sample_photons(block, np.random.default_rng(3))
    second = flasher_stream.sample_photons(block, np.random.default_rng(3))
    assert np.array_equal(first["time_ns"], second["time_ns"])


def test_sample_photons_drops_photons_moving_away_from_the_camera():
    weight = np.ones(2000)
    direction = np.zeros((2000, 3))
    direction[:, 2] = np.where(np.arange(2000) % 2 == 0, 1.0, -1.0)
    block = {"weight": weight, "direction": direction, "time_ns": np.arange(2000, dtype=float)}
    sampled = flasher_stream.sample_photons(block, np.random.default_rng(1))
    assert np.all(sampled["direction"][:, 2] > 0.0)
    assert len(sampled["time_ns"]) == 1000


def test_sample_photons_dual_mirror_keeps_photons_with_negative_cz():
    # Camera frame of a dual mirror: light travels towards the camera along -z.
    weight = np.ones(2000)
    direction = np.zeros((2000, 3))
    direction[:, 2] = np.where(np.arange(2000) % 2 == 0, 1.0, -1.0)
    block = {"weight": weight, "direction": direction, "time_ns": np.arange(2000, dtype=float)}
    sampled = flasher_stream.sample_photons(block, np.random.default_rng(1), dual_mirror=True)
    assert np.all(sampled["direction"][:, 2] < 0.0)
    assert len(sampled["time_ns"]) == 1000
