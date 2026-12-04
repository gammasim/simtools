"""Tests for flasher photon tracing and parallel counting."""

import numpy as np
import pytest

from simtools.ray_tracing.backends.interface import LightSourceRequest
from simtools.runners import flasher_dc_photons as photons


def _pixels(x, y, shape=1, diameter=2.0, orientation=0.0, enabled=None):
    """Pixel dictionary as in the camera model (positions and diameter in cm)."""
    return {
        "x": list(x),
        "y": list(y),
        "pixel_shape": shape,
        "pixel_diameter": diameter,
        "orientation": orientation,
        "pix_on": [True] * len(x) if enabled is None else list(enabled),
    }


def _block(points_cm, weights=None):
    """Block of photons with camera-plane positions in cm and obdeect weights (default 1)."""
    positions = np.zeros((len(points_cm), 3))
    positions[:, :2] = np.asarray(points_cm, dtype=float) / 100.0
    if weights is None:
        weights = np.ones(len(points_cm))
    return {"position_m": positions, "weight": np.asarray(weights, dtype=float)}


def test_trace_flasher_pulses_builds_request_and_traces(mocker):
    flasher_request = mocker.patch.object(photons, "flasher_request", return_value="request")
    light_request = mocker.patch.object(photons, "light_source_request", return_value="light")
    tracer = mocker.patch.object(photons, "ObdeectRayTracer")
    telescope, calibration, site = mocker.Mock(), mocker.Mock(), mocker.Mock()
    config = {"number_of_events": 5}

    result = photons.trace_flasher_pulses(telescope, calibration, site, config, seed=7)

    flasher_request.assert_called_once_with(calibration, telescope, site, config, seed=7)
    light_request.assert_called_once_with("request")
    tracer.assert_called_once_with(telescope)
    tracer.return_value.trace_light_source.assert_called_once_with("light")
    assert result is tracer.return_value.trace_light_source.return_value


def test_pulse_chunks_contiguous_and_balanced():
    assert photons.pulse_chunks(10, 3) == [(0, 4), (4, 3), (7, 3)]
    assert photons.pulse_chunks(7, 7) == [(index, 1) for index in range(7)]


def test_pulse_chunks_fewer_pulses_than_workers():
    assert photons.pulse_chunks(2, 5) == [(0, 1), (1, 1)]
    assert photons.pulse_chunks(1, 1) == [(0, 1)]


def test_pulse_chunks_cover_all_pulses():
    chunks = photons.pulse_chunks(1000, 6)
    assert len(chunks) == 6
    assert sum(size for _, size in chunks) == 1000
    assert all(
        first == sum(size for _, size in chunks[:index]) for index, (first, _) in enumerate(chunks)
    )
    sizes = [size for _, size in chunks]
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(("number_of_pulses", "max_workers"), [(0, 1), (5, 0)])
def test_pulse_chunks_rejects_invalid_numbers(number_of_pulses, max_workers):
    with pytest.raises(ValueError, match="must be at least 1"):
        photons.pulse_chunks(number_of_pulses, max_workers)


def _fake_tracer(mocker, photons_per_pulse):
    """Tracer whose pulse ``p`` puts its photons at x = 0, 10 or 20 cm, depending on ``p``."""
    light = LightSourceRequest(
        position_m=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        angular_profile=None,
        pulse=None,
        wavelength_nm=365.0,
        photons_per_pulse=photons_per_pulse,
        telescope_zenith=0.0,
        seeds=(1, 2),
    )

    def trace(request):
        for index, number in enumerate(request.photons_per_pulse):
            pulse_number = request.first_pulse + index
            points = [[10.0 * ((pulse_number + k) % 3), 0.0] for k in range(number)]
            # Dyadic weights in {1/8, ..., 4/8}: the sums are exact in float64 in any order.
            weights = [((pulse_number + k) % 4 + 1) / 8 for k in range(number)]
            yield [_block(points, weights)] if points else []

    mocker.patch.object(photons, "flasher_request", return_value="request")
    mocker.patch.object(photons, "light_source_request", return_value=light)
    tracer = mocker.patch.object(photons, "ObdeectRayTracer")
    tracer.return_value.trace_light_source.side_effect = trace
    return tracer


def _count(max_workers):
    pixels = _pixels([0.0, 10.0, 20.0], [0.0, 0.0, 0.0], shape=2, diameter=2.0)
    return photons.count_flasher_photons(
        "telescope",
        "calibration",
        "site",
        {"number_of_events": 5},
        pixels,
        seed=3,
        max_workers=max_workers,
    )


def test_count_flasher_photons_parallel_equals_serial(mocker):
    _fake_tracer(mocker, (1, 2, 3, 4, 5))
    serial = _count(1)
    # Pulse p has p + 1 photons; photon k lands in pixel (p + k) % 3 with weight (p + k) % 4 + 1 / 8.
    expected = np.zeros(3)
    expected_squared = np.zeros(3)
    for pulse in range(5):
        for k in range(pulse + 1):
            weight = ((pulse + k) % 4 + 1) / 8
            expected[(pulse + k) % 3] += weight
            expected_squared[(pulse + k) % 3] += weight**2
    np.testing.assert_array_equal(serial.weighted, expected)
    np.testing.assert_array_equal(serial.weight_squared, expected_squared)
    assert not np.array_equal(serial.weighted, [5.0, 5.0, 5.0])
    for max_workers in (2, 3, 8):
        parallel = _count(max_workers)
        np.testing.assert_array_equal(parallel.weighted, serial.weighted)
        np.testing.assert_array_equal(parallel.weight_squared, serial.weight_squared)
        assert parallel.weighted.dtype == np.float64
        assert parallel.weight_squared.dtype == np.float64


def test_count_flasher_photons_serial_uses_one_tracer(mocker):
    tracer = _fake_tracer(mocker, (2, 2))
    _count(1)
    tracer.assert_called_once_with("telescope")
    request = tracer.return_value.trace_light_source.call_args.args[0]
    assert request.first_pulse == 0
    assert request.photons_per_pulse == (2, 2)


def test_count_flasher_photons_rejects_no_workers(mocker):
    _fake_tracer(mocker, (1,))
    with pytest.raises(ValueError, match="at least 1"):
        _count(0)


def test_count_chunk_traces_its_pulses_with_offset(mocker):
    tracer = _fake_tracer(mocker, (1, 2, 3, 4, 5))
    light = photons.light_source_request.return_value
    photons._SHARED.update(
        telescope_model="telescope",
        calibration_model="calibration",
        site_model="site",
        config={"number_of_events": 5},
        seed=3,
        camera_pixels=_pixels([0.0, 10.0, 20.0], [0.0, 0.0, 0.0], shape=2, diameter=2.0),
    )
    try:
        counts, number_of_photons = photons._count_chunk(2, 2)
    finally:
        photons._SHARED.clear()

    request = tracer.return_value.trace_light_source.call_args.args[0]
    assert request.first_pulse == 2
    assert request.photons_per_pulse == (3, 4)
    assert request.seeds == light.seeds
    assert number_of_photons == 7
    # Pulse 2 (3 photons): weights 3, 4, 1 eighths -> 1.0; pulse 3 (4 photons): 4, 1, 2, 3 -> 1.25.
    assert counts.weighted.sum() == pytest.approx(2.25)
    assert counts.weight_squared.sum() == pytest.approx((9 + 16 + 1 + 16 + 1 + 4 + 9) / 64)
