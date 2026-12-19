#!/usr/bin/python3

import math
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

from simtools.ray_tracing.backends.interface import AngularTable2D
from simtools.ray_tracing.backends.obdeect import ObdeectRayTracer
from simtools.simulation.light_source_profiles import beam_axis
from simtools.simulation_software import flasher_stream
from simtools.simulation_software.light_sources import (
    AngularDistribution,
    FlasherRequest,
    PulseShape,
    request_to_json,
)

obdeect_stream = pytest.importorskip("obdeect.stream")

# A toy Davies-Cotton telescope with seven circular 1 m mirrors and f = 8 m.
_MIRROR_LIST = """0 0 100.0 0.0 0 0
125 0 100.0 0.0 0 0
-125 0 100.0 0.0 0 0
62.5 108.3 100.0 0.0 0 0
-62.5 108.3 100.0 0.0 0 0
62.5 -108.3 100.0 0.0 0 0
-62.5 -108.3 100.0 0.0 0 0
"""


def _record(value, unit=None, file=False):
    return {"value": value, "unit": unit, "file": file, "parameter_version": "1.0.0"}


@pytest.fixture
def toy_telescope(tmp_test_directory, mocker):
    """Telescope model with the parameters obdeect reads for a single-mirror-class dish."""
    (tmp_test_directory / "mirrors.dat").write_text(_MIRROR_LIST, encoding="utf-8")
    parameters = {
        "mirror_class": _record(0),
        "focal_length": _record(800.0, "cm"),
        "mirror_offset": _record(-50.0, "cm"),
        "dish_shape_length": _record(800.0, "cm"),
        "parabolic_dish": _record(False),
        "mirror_focal_length": _record(0.0, "cm"),
        "mirror_list": _record("mirrors.dat", file=True),
        "focus_offset": _record([0.0, 20.0, 0.0, 0.0], ["cm", "deg", None, None]),
        "camera_body_diameter": _record(60.0, "cm"),
        "camera_body_shape": _record(2),
        "camera_depth": _record(0.0, "cm"),
        "random_focal_length": _record([20.0, 0.0], ["cm", "cm"]),
        "mirror_reflection_random_angle": _record([0.0, 0.0, 0.0], ["deg", "deg", None]),
        "mirror_align_random_distance": _record(0.0, "cm"),
        "mirror_align_random_horizontal": _record(
            [0.02, 20.0, 0.0, 0.0], ["deg", "deg", None, None]
        ),
        "mirror_align_random_vertical": _record([0.0, 20.0, 0.0, 0.0], ["deg", "deg", None, None]),
        "telescope_transmission": _record([0.9, 0, 0, 0, 0, 0]),
        "pixel_shape": _record(1),
    }
    telescope = mocker.Mock(
        parameters=parameters, config_file_directory=tmp_test_directory, model_version="9.9.9"
    )
    telescope.name = "TOY-01"
    telescope.site = "North"
    telescope.model_files_exported = False
    telescope.get_parameter_value.side_effect = lambda name: parameters[name]["value"]
    telescope.get_parameter_value_with_unit.side_effect = lambda name: {
        "telescope_sphere_radius": u.Quantity(1.5, "m")
    }[name]
    return telescope


def _request(**options):
    return FlasherRequest(
        **{
            "position_m": (0.1, 0.0, -0.5),
            "camera_radius_m": 0.3,
            "events": (1,),
            "photons": (200_000,),
            "wavelength_nm": 385.0,
            "angular": AngularDistribution("FilledCone", 2.0),
            "pulse": PulseShape("Gauss", 0.5, 0.0),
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


def test_light_source_request_pointing_offset():
    light = flasher_stream.light_source_request(_request(pointing_offset_deg=(2.0, -1.0)))
    assert light.axis == pytest.approx(beam_axis((2.0, -1.0)))
    assert math.degrees(math.atan2(light.axis[0], light.axis[2])) == pytest.approx(2.0)
    assert math.degrees(math.atan2(light.axis[1], light.axis[2])) == pytest.approx(-1.0)


def test_light_source_request_tabulated_profiles():
    one_d = _request(
        angular=AngularDistribution(
            "Tabulated", 0.0, {"angle_deg": [0.0, 1.0, 2.0], "relative_intensity": [1.0, 0.5, 0.0]}
        )
    )
    angles, intensities = flasher_stream.light_source_request(one_d).angular_profile
    assert angles == pytest.approx([0.0, 1.0, 2.0])
    assert intensities == pytest.approx([1.0, 0.5, 0.0])

    two_d = _request(
        angular=AngularDistribution(
            "Tabulated",
            0.0,
            {
                "theta_x_deg": [-1.0, 1.0],
                "theta_y_deg": [0.0, 2.0],
                "value": [[0.0, 1.0], [0.5, 0.25]],
            },
        )
    )
    profile = flasher_stream.light_source_request(two_d).angular_profile
    assert isinstance(profile, AngularTable2D)
    assert profile.theta_x_deg == pytest.approx([-1.0, 1.0])
    assert profile.theta_y_deg == pytest.approx([0.0, 2.0])
    assert np.allclose(profile.value, [[0.0, 1.0], [0.5, 0.25]])


def test_light_source_request_photon_variance():
    request = _request(events=(2,), photons=(1000,), photon_variance=0.1)
    light = flasher_stream.light_source_request(request)
    assert len(light.photons_per_pulse) == 2
    assert light.photons_per_pulse != (1000.0, 1000.0)
    assert light.photons_per_pulse == flasher_stream.light_source_request(request).photons_per_pulse
    nominal = flasher_stream.light_source_request(_request(events=(2,), photons=(1000,)))
    assert nominal.photons_per_pulse == (1000, 1000)


def test_stream_matches_in_process_tracing(toy_telescope, tmp_path):
    request = _request()
    output = tmp_path / "flasher.pst"
    total = flasher_stream.write_flasher_stream(ObdeectRayTracer(toy_telescope), request, output)
    assert total > 100

    (pulse,) = ObdeectRayTracer(toy_telescope).trace_light_source(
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
    assert run["metadata"]["telescope_r_m"] == pytest.approx([1.5])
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


def test_stream_chunks(toy_telescope, tmp_path, monkeypatch):
    monkeypatch.setattr(flasher_stream, "MAX_ROWS", 1000)
    output = tmp_path / "flasher.pst"
    total = flasher_stream.write_flasher_stream(ObdeectRayTracer(toy_telescope), _request(), output)
    _, photons, columns = _read(output)
    assert len(columns["x"]) == total
    assert len(photons) > 1
    assert all(len(r["columns"]["x"]) <= 1000 for r in photons)
    assert [r["first_index"] for r in photons[:2]] == [0, len(photons[0]["columns"]["x"])]


def test_dual_mirror_stream_filters_photon_directions(toy_telescope, tmp_test_directory, mocker):
    toy_telescope.parameters["mirror_class"]["value"] = 2
    block = {
        "position_m": np.zeros((3, 3)),
        "direction": np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
        "time_ns": np.array([1.0, 2.0, 3.0]),
        "weight": np.ones(3),
        "wavelength_nm": np.full(3, 385.0),
    }
    tracer = mocker.Mock(telescope_model=toy_telescope)
    tracer.trace_light_source.return_value = [[block]]
    output = tmp_test_directory / "dual-mirror.pst"

    total = flasher_stream.write_flasher_stream(tracer, _request(), output)

    _, _, columns = _read(output)
    assert total == 2
    np.testing.assert_array_equal(columns["cz"], [-1.0, -1.0])
    np.testing.assert_array_equal(columns["t"], [1.0, 3.0])


def test_main_writes_stream(toy_telescope, tmp_path):
    request_file = request_to_json(_request(), tmp_path / "request.json")
    output = tmp_path / "out.pst"
    seen = {}

    def factory(request, simulation_models_path=None, context=None):
        seen["request"], seen["path"], seen["context"] = request, simulation_models_path, context
        return toy_telescope

    status = flasher_stream.main(
        ["--request", str(request_file), "--output", str(output), "--output-path", str(tmp_path)],
        telescope_model_factory=factory,
    )
    assert status == 0
    assert seen["request"] == _request()
    assert seen["path"] is None
    _, _, columns = _read(output)
    assert len(columns["x"]) > 1000


def test_create_telescope_model_from_files_reader(mocker):
    model = mocker.patch("simtools.simulation_software.flasher_stream.TelescopeModel")
    reader = mocker.patch("simtools.simulation_software.flasher_stream.SimulationModelReader")
    flasher_stream.create_telescope_model(_request(), simulation_models_path="models")
    reader.from_files.assert_called_once_with("models")
    model.assert_called_once_with(
        site="North",
        telescope_name="TOY-01",
        model_version="9.9.9",
        model_reader=reader.from_files.return_value,
        context=None,
    )


def test_main_receives_model_context(toy_telescope, tmp_test_directory, monkeypatch):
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
        return toy_telescope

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
