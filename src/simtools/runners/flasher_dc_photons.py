"""Trace and count flasher photons across serial or parallel pulses."""

import dataclasses
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from simtools.camera.flasher_dc_photons import (
    PhotonCounts,
    count_photons_per_pixel,
    count_pulses_with_total,
)
from simtools.ray_tracing.backends.obdeect import ObdeectRayTracer
from simtools.simulation_software.flasher_stream import light_source_request
from simtools.simulation_software.light_sources import flasher_request

_logger = logging.getLogger(__name__)
_SHARED = {}


def trace_flasher_pulses(telescope_model, calibration_model, site_model, config, seed=1):
    """
    Trace the light of the DC flasher pulse by pulse (tracing step).

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model of the FlashCam.
    calibration_model : CalibrationModel
        DC flasher model (``flat_fielding_dc`` device).
    site_model : SiteModel
        Site model.
    config : dict
        Flasher settings as for :func:`simulation_software.light_sources.flasher_request`
        (``number_of_events``, optional ``flasher_photons``, ``instrument_seed`` and others).
    seed : int
        Simulation seed.

    Returns
    -------
    iterator
        One iterator per pulse over blocks of photons at the camera plane (see
        :meth:`ray_tracing.backends.obdeect.ObdeectRayTracer.trace_light_source`).
    """
    request = flasher_request(calibration_model, telescope_model, site_model, config, seed=seed)
    return ObdeectRayTracer(telescope_model).trace_light_source(light_source_request(request))


def pulse_chunks(number_of_pulses, max_workers):
    """
    Split pulses into contiguous chunks for parallel workers.

    Parameters
    ----------
    number_of_pulses : int
        Number of pulses (at least 1).
    max_workers : int
        Maximum number of chunks (at least 1).

    Returns
    -------
    list of tuple
        (first pulse, number of pulses) per chunk. There are min(max_workers,
        number_of_pulses) chunks of sizes differing by at most one, covering all pulses.

    Raises
    ------
    ValueError
        If ``number_of_pulses`` or ``max_workers`` is below 1.
    """
    if number_of_pulses < 1:
        raise ValueError(f"Number of pulses must be at least 1, got {number_of_pulses}.")
    if max_workers < 1:
        raise ValueError(f"Number of workers must be at least 1, got {max_workers}.")
    chunks = min(max_workers, number_of_pulses)
    base, extra = divmod(number_of_pulses, chunks)
    first = 0
    result = []
    for index in range(chunks):
        size = base + (1 if index < extra else 0)
        result.append((first, size))
        first += size
    return result


def _flasher_light_request(telescope_model, calibration_model, site_model, config, seed):
    """Return the ray-tracing light request of the flasher for all its pulses."""
    return light_source_request(
        flasher_request(calibration_model, telescope_model, site_model, config, seed=seed)
    )


def _pulses_of_chunk(light_request, first, size):
    """Return the pulses ``first`` to ``first + size - 1`` of a light request."""
    chunk = dataclasses.replace(
        light_request,
        photons_per_pulse=light_request.photons_per_pulse[first : first + size],
        first_pulse=light_request.first_pulse + first,
    )
    return ObdeectRayTracer(_SHARED["telescope_model"]).trace_light_source(chunk)


def _count_chunk(first, size):
    """Trace and count the pulses of one chunk in a worker (see :func:`count_flasher_photons`)."""
    light_request = _flasher_light_request(
        _SHARED["telescope_model"],
        _SHARED["calibration_model"],
        _SHARED["site_model"],
        _SHARED["config"],
        _SHARED["seed"],
    )
    pulses = _pulses_of_chunk(light_request, first, size)
    return count_pulses_with_total(pulses, _SHARED["camera_pixels"])


def _count_in_workers(
    telescope_model, calibration_model, site_model, config, camera_pixels, seed, max_workers
):
    """Count the photons of all pulses in a process pool; return the counts and photons."""
    light_request = _flasher_light_request(
        telescope_model, calibration_model, site_model, config, seed
    )
    chunks = pulse_chunks(len(light_request.photons_per_pulse), max_workers)
    _SHARED.update(
        telescope_model=telescope_model,
        calibration_model=calibration_model,
        site_model=site_model,
        config=config,
        seed=seed,
        camera_pixels=camera_pixels,
    )
    try:
        with ProcessPoolExecutor(
            max_workers=len(chunks), mp_context=multiprocessing.get_context("fork")
        ) as executor:
            results = list(executor.map(_count_chunk, *zip(*chunks)))
    finally:
        _SHARED.clear()
    size = len(camera_pixels["x"])
    counts = PhotonCounts(np.zeros(size, dtype=np.float64), np.zeros(size, dtype=np.float64))
    number_of_photons = 0
    for chunk_counts, chunk_photons in results:
        counts.weighted[:] += chunk_counts.weighted
        counts.weight_squared[:] += chunk_counts.weight_squared
        number_of_photons += chunk_photons
    return counts, number_of_photons


def count_flasher_photons(
    telescope_model,
    calibration_model,
    site_model,
    config,
    camera_pixels,
    seed,
    max_workers=1,
):
    """
    Trace and count the flasher photons per pixel, optionally in parallel over pulses.

    With ``max_workers=1`` the pulses are traced and counted in this process. Otherwise the
    pulses are split into contiguous chunks (see :func:`pulse_chunks`) that are traced and
    counted in worker processes. Each worker builds its own tracer and continues the pulse
    numbering of its chunk, so the seeds of each pulse, and the counts, do not depend on
    ``max_workers``. Workers use the ``fork`` start method, which passes the models to the
    workers without pickling them (they may not be picklable). Fork is available on Linux
    and macOS only.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model of the FlashCam.
    calibration_model : CalibrationModel
        DC flasher model (``flat_fielding_dc`` device).
    site_model : SiteModel
        Site model.
    config : dict
        Flasher settings (see :func:`trace_flasher_pulses`).
    camera_pixels : dict
        Pixel dictionary of the camera model.
    seed : int
        Simulation seed.
    max_workers : int
        Number of worker processes (at least 1).

    Returns
    -------
    PhotonCounts
        Weighted counts and weight-squared sums per pixel (see
        :func:`simtools.camera.flasher_dc_photons.count_photons_per_pixel`). The result does not
        depend on ``max_workers``.

    Raises
    ------
    ValueError
        If ``max_workers`` is below 1.
    """
    if max_workers < 1:
        raise ValueError(f"Number of workers must be at least 1, got {max_workers}.")
    if max_workers == 1:
        pulses = trace_flasher_pulses(telescope_model, calibration_model, site_model, config, seed)
        return count_photons_per_pixel(pulses, camera_pixels)
    counts, number_of_photons = _count_in_workers(
        telescope_model,
        calibration_model,
        site_model,
        config,
        camera_pixels,
        seed,
        max_workers,
    )
    _logger.info(
        f"Traced {number_of_photons} photons; total weight inside pixels "
        f"{counts.weighted.sum():.6g}."
    )
    return counts
