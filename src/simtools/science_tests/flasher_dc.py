"""Measure DC-flasher background rates and pedestal waveforms."""

import json
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack
from eventio import SimTelFile

from simtools.sim_events.simtel_io_metadata import (
    get_sim_telarray_telescope_id_to_telescope_name_mapping,
)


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


def _read_sample(path, telescope):
    """Read monitoring values and accumulate per-pixel waveform moments."""
    mapping = get_sim_telarray_telescope_id_to_telescope_name_mapping(path)
    tel_id = next((key for key, name in mapping.items() if name == telescope), None)
    if tel_id is None:
        raise ValueError(f"Telescope {telescope} not found in {path}.")
    count, sums, squares, monitor = 0, None, None, None
    with closing(SimTelFile(path, skip_calibration=False)) as source:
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
        "mean": sums / count,
        "variance": squares / count,
        "rate": np.asarray(monitor["nsb_rate"], dtype=float),
        "qe": np.asarray(monitor["qe_rel"], dtype=float),
        "gain": np.asarray(monitor["gain_rel"], dtype=float),
        "disabled": np.asarray(monitor["disabled"], dtype=bool),
    }


def analyze(files, rates, telescope, photon_map_file, output_path):
    """Write per-pixel DC rate and waveform statistics for a matched intensity scan."""
    if len(files) != len(rates) or len(files) < 2 or rates[0] != 0:
        raise ValueError("Provide matching files and rates, starting with the zero-rate sample.")
    if not np.all(np.isfinite(rates)) or any(rate < 0 for rate in rates):
        raise ValueError("Nominal DC rates must be finite and non-negative.")
    if any(right <= left for left, right in pairwise(rates)):
        raise ValueError("Nominal DC rates must increase strictly.")
    photon_map = np.asarray(
        json.loads(Path(photon_map_file).read_text(encoding="utf-8"))["value"], dtype=float
    )
    if photon_map.ndim != 1 or not np.any(photon_map > 0) or np.any(photon_map < 0):
        raise ValueError("Photon map must be a non-negative, non-empty pixel array.")
    active = photon_map > 0
    off = _read_sample(files[0], telescope)
    rows, summary = [], []
    for path, rate in zip(files, rates):
        sample = off if rate == 0 else _read_sample(path, telescope)
        if (
            sample["count"] != off["count"]
            or not np.array_equal(sample["qe"], off["qe"])
            or not np.array_equal(sample["gain"], off["gain"])
        ):
            raise ValueError("Samples must have matched event counts, efficiencies and gains.")
        expected, residual = compare_rates(off["rate"], sample["rate"], photon_map, off["qe"], rate)
        difference = sample["mean"] - off["mean"]
        rows.append(
            Table(
                {
                    "pixel_id": np.arange(len(photon_map)),
                    "nominal_rate_ghz": np.full(len(photon_map), rate),
                    "photon_map": photon_map,
                    "qe_relative": off["qe"],
                    "background_rate_ghz": sample["rate"],
                    "expected_dc_rate_ghz": expected,
                    "rate_residual_ghz": residual,
                    "baseline_mean_adc": sample["mean"],
                    "baseline_shift_adc": difference,
                    "waveform_variance_adc2": sample["variance"],
                    "disabled": sample["disabled"],
                }
            )
        )
        summary.append(
            {
                "nominal_rate_ghz": rate,
                "events": sample["count"],
                "max_abs_rate_residual_ghz": float(np.max(np.abs(residual[active]))),
                "mean_baseline_shift_adc": float(np.mean(difference[active])),
                "mean_waveform_variance_adc2": float(np.mean(sample["variance"][active])),
                "mean_variance_increase_adc2": float(
                    np.mean(sample["variance"][active] - off["variance"][active])
                ),
                "disabled_pixels": int(np.count_nonzero(sample["disabled"])),
            }
        )
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    vstack(rows).write(output / "flasher_dc_pixels.ecsv", format="ascii.ecsv", overwrite=True)
    (output / "flasher_dc_summary.json").write_text(
        json.dumps({"levels": summary}, indent=2) + "\n"
    )
