"""Measure DC-flasher background rates and pedestal waveforms."""

import json
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table, vstack
from eventio import SimTelFile

from simtools.sim_events.simtel_io_metadata import (
    get_sim_telarray_telescope_id_to_telescope_name_mapping,
)
from simtools.visualization.plot_flasher_dc import plot_camera_response


def compare_rates(off_rate, on_rate, photon_map, qe_relative, nominal_rate):
    """Return the predicted DC contribution and residual, in GHz, per pixel."""
    arrays = [
        np.asarray(value, dtype=float) for value in (off_rate, on_rate, photon_map, qe_relative)
    ]
    if any(array.ndim != 1 or array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Rate, photon map and QE arrays must have the same pixel count.")
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Rate, photon map and QE arrays must be finite.")
    expected = float(nominal_rate) * arrays[2] * arrays[3]
    return expected, arrays[1] - arrays[0] - expected


def response_model_rms(shift, factors, active):
    """Return the relative RMS of ``shift`` about a response proportional to ``factors``.

    The proportionality constant is the least-squares scale over the active pixels with
    positive factors; the RMS of the residual is relative to the mean shift.
    """
    used = np.asarray(active, dtype=bool) & (np.asarray(factors, dtype=float) > 0)
    if np.count_nonzero(used) < 2:
        raise ValueError("Need at least two pixels with a positive expected response.")
    shift, factors = np.asarray(shift, dtype=float)[used], np.asarray(factors, dtype=float)[used]
    scale = np.dot(factors, shift) / np.dot(factors, factors)
    return float(np.std(shift - scale * factors) / np.mean(shift))


def _read_sample(path, telescope):
    """Read monitoring values and accumulate per-pixel waveform moments."""
    mapping = get_sim_telarray_telescope_id_to_telescope_name_mapping(path)
    tel_id = next((key for key, name in mapping.items() if name == telescope), None)
    if tel_id is None:
        raise ValueError(f"Telescope {telescope} not found in {path}.")
    count, sums, squares, monitor = 0, None, None, None
    with closing(SimTelFile(path, skip_calibration=False)) as source:
        camera = source.telescope_descriptions[tel_id]["camera_settings"]
        pixel_x = np.asarray(camera["pixel_x"], dtype=float)
        pixel_y = np.asarray(camera["pixel_y"], dtype=float)
        camera_rotation = float(camera["cam_rot"])
        for event in source:
            if (
                event.get("type") != "calibration"
                or event.get("calibration_type") != 1
                or tel_id not in event["telescope_events"]
            ):
                continue
            if tel_id in event.get("pixel_monitorings", {}):
                monitor = event["pixel_monitorings"][tel_id]
            samples = np.asarray(event["telescope_events"][tel_id]["adc_samples"][0], dtype=float)
            if sums is None:
                sums = np.zeros(samples.shape[0])
                squares = np.zeros(samples.shape[0])
            sums += samples.mean(axis=1)
            squares += samples.var(axis=1)
            count += 1
    if count < 2 or monitor is None:
        raise ValueError(f"Need at least two pedestal waveforms and pixel monitoring in {path}.")
    return {
        "count": count,
        "pixel_x": pixel_x,
        "pixel_y": pixel_y,
        "camera_rotation": camera_rotation,
        "mean": sums / count,
        "variance": squares / count,
        "rate": np.asarray(monitor["nsb_rate"], dtype=float),
        "qe": np.asarray(monitor["qe_rel"], dtype=float),
        "gain": np.asarray(monitor["gain_rel"], dtype=float),
        "disabled": np.asarray(monitor["disabled"], dtype=bool),
    }


def _validate_scan(files, rates):
    """Validate the matched files and the nominal rates of an intensity scan."""
    if len(files) != len(rates) or len(files) < 2 or rates[0] != 0:
        raise ValueError("Provide matching files and rates, starting with the zero-rate sample.")
    if not np.all(np.isfinite(rates)) or any(rate < 0 for rate in rates):
        raise ValueError("Nominal DC rates must be finite and non-negative.")
    if any(right <= left for left, right in pairwise(rates)):
        raise ValueError("Nominal DC rates must increase strictly.")


def _read_photon_map(photon_map_file):
    """Read the relative photon table (``pixel_id``, ``relative_photons``) and validate it.

    Returns the relative photons indexed by pixel ID.
    """
    table = Table.read(photon_map_file, format="ascii.ecsv")
    column = np.asarray(table["pixel_id"])
    pixel_ids = column.astype(int)
    if (
        len(pixel_ids) == 0
        or not np.array_equal(column, pixel_ids)
        or not np.array_equal(np.sort(pixel_ids), np.arange(len(pixel_ids)))
    ):
        raise ValueError("Photon map must list each pixel ID from 0 once.")
    photon_map = np.zeros(len(pixel_ids))
    photon_map[pixel_ids] = np.asarray(table["relative_photons"], dtype=float)
    if not np.any(photon_map > 0) or np.any(photon_map < 0):
        raise ValueError("Photon map must be a non-negative, non-empty pixel array.")
    return photon_map


def _check_matched(sample, off):
    """Require matching event counts, efficiencies and gains."""
    if (
        sample["count"] != off["count"]
        or not np.array_equal(sample["qe"], off["qe"])
        or not np.array_equal(sample["gain"], off["gain"])
    ):
        raise ValueError("Samples must have matched event counts, efficiencies and gains.")


def _level_table(sample, off, photon_map, rate):
    """Return the per-pixel table of one rate level."""
    expected, residual = compare_rates(off["rate"], sample["rate"], photon_map, off["qe"], rate)
    return Table(
        {
            "pixel_id": np.arange(len(photon_map)),
            "nominal_rate_ghz": np.full(len(photon_map), rate),
            "photon_map": photon_map,
            "qe_relative": off["qe"],
            "gain_relative": off["gain"],
            "background_rate_ghz": sample["rate"],
            "expected_dc_rate_ghz": expected,
            "rate_residual_ghz": residual,
            "baseline_mean_adc": sample["mean"],
            "baseline_shift_adc": sample["mean"] - off["mean"],
            "waveform_variance_adc2": sample["variance"],
            "disabled": sample["disabled"],
        }
    )


def _level_summary(table, sample, off, active, rate):
    """Return the summary metrics and the relative response (None at zero rate) of a level."""
    difference = table["baseline_shift_adc"]
    relative = difference / np.mean(difference[active]) if rate > 0 else None
    summary = {
        "nominal_rate_ghz": rate,
        "events": sample["count"],
        "max_abs_rate_residual_ghz": float(np.max(np.abs(table["rate_residual_ghz"][active]))),
        "mean_baseline_shift_adc": float(np.mean(difference[active])),
        "mean_waveform_variance_adc2": float(np.mean(sample["variance"][active])),
        "mean_variance_increase_adc2": float(
            np.mean(sample["variance"][active] - off["variance"][active])
        ),
        "disabled_pixels": int(np.count_nonzero(sample["disabled"])),
        "disabled_illuminated_fraction": float(np.mean(sample["disabled"][active])),
        "relative_response_rms": None if relative is None else float(np.std(relative[active])),
        "response_model_rms": None,
        "response_model_rms_without_gain": None,
    }
    if rate > 0:
        expected = rate * table["photon_map"] * off["qe"]
        summary["response_model_rms"] = response_model_rms(
            difference, expected * off["gain"], active
        )
        summary["response_model_rms_without_gain"] = response_model_rms(
            difference, expected, active
        )
    return summary, relative


def analyze(files, rates, telescope, photon_map_file, output_path):
    """Write per-pixel DC rate and waveform statistics for a matched intensity scan."""
    _validate_scan(files, rates)
    photon_map = _read_photon_map(photon_map_file)
    active = photon_map > 0
    off = _read_sample(files[0], telescope)
    rows, summary, responses = [], [], []
    for path, rate in zip(files, rates):
        sample = off if rate == 0 else _read_sample(path, telescope)
        _check_matched(sample, off)
        table = _level_table(sample, off, photon_map, rate)
        level, relative = _level_summary(table, sample, off, active, rate)
        rows.append(table)
        summary.append(level)
        if relative is not None:
            responses.append((rate, relative, sample["disabled"]))
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    vstack(rows).write(output / "flasher_dc_pixels.ecsv", format="ascii.ecsv", overwrite=True)
    photon_map_summary = {
        "pixels": int(np.count_nonzero(active)),
        "mean": float(np.mean(photon_map[active])),
        "median": float(np.median(photon_map[active])),
    }
    (output / "flasher_dc_summary.json").write_text(
        json.dumps({"photon_map": photon_map_summary, "levels": summary}, indent=2) + "\n"
    )
    plot_camera_response(
        responses,
        off["pixel_x"],
        off["pixel_y"],
        active,
        telescope,
        output / "flasher_dc.pdf",
        rotate_angle=off["camera_rotation"] * u.rad,
    )
