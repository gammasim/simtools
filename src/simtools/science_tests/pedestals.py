"""Summarize the pedestal events of one telescope from sim_telarray files."""

from contextlib import closing
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table
from eventio import SimTelFile

from simtools.sim_events.simtel_io_metadata import (
    get_sim_telarray_telescope_id_to_telescope_name_mapping,
)

PEDESTAL_SUMMARY = "pedestal_summary.ecsv"
GAINS = ("HG", "LG")
# sim_telarray calibration event types: 0 dark (camera closed), 1 pedestal (camera open),
# 2 in-lid LED, 3 and above flat-field laser.
PEDESTAL_CALIBRATION_TYPE = 1


def analyze(files, telescope, output_path):
    """Write the per-pixel pedestal mean and standard deviation of one telescope.

    The statistics are those of the single ADC samples (in ct), pooled over all samples
    of all pedestal events (calibration type ``PEDESTAL_CALIBRATION_TYPE``) in all files.
    Dark, LED and laser calibration events are ignored.

    Parameters
    ----------
    files : list of path-like
        sim_telarray files with pedestal events.
    telescope : str
        Telescope name stored in the file metadata.
    output_path : str or pathlib.Path
        Directory receiving ``pedestal_summary.ecsv``.

    Returns
    -------
    astropy.table.Table
        One row per gain channel and pixel. The table metadata holds the camera medians.

    Raises
    ------
    ValueError
        Missing telescope, no pedestal events, or inconsistent sample shapes.
    """
    totals = None
    for path in files:
        totals = _accumulate(path, telescope, totals)
    if totals is None:
        raise ValueError(f"No pedestal events of telescope {telescope} in the input files.")
    table = _summary_table(*totals)
    table.meta["telescope"] = telescope
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    table.write(output / PEDESTAL_SUMMARY, format="ascii.ecsv", overwrite=True)
    return table


def _accumulate(path, telescope, totals):
    """Add the events of one file to (events, samples per event, sums, sums of squares)."""
    mapping = get_sim_telarray_telescope_id_to_telescope_name_mapping(path)
    tel_id = next((key for key, name in mapping.items() if name == telescope), None)
    if tel_id is None:
        raise ValueError(f"Telescope {telescope} not found in {path}.")
    with closing(SimTelFile(path, skip_calibration=False)) as source:
        for event in source:
            if (
                event.get("type") != "calibration"
                or event.get("calibration_type") != PEDESTAL_CALIBRATION_TYPE
                or tel_id not in event["telescope_events"]
            ):
                continue
            adc = event["telescope_events"][tel_id].get("adc_samples")
            totals = _add_event(totals, np.asarray(adc, dtype=float), path)
    return totals


def _add_event(totals, adc, path):
    """Add the samples (gain, pixel, sample) of one event."""
    if adc.ndim != 3 or not 1 <= adc.shape[0] <= len(GAINS) or adc.shape[2] == 0:
        raise ValueError(f"Expected raw ADC samples of one or two gain channels in {path}.")
    if totals is None:
        totals = (0, adc.shape[2], np.zeros(adc.shape[:2]), np.zeros(adc.shape[:2]))
    events, n_samples, sums, squares = totals
    if adc.shape != (*sums.shape, n_samples):
        raise ValueError(f"Inconsistent ADC sample shape in {path}.")
    return events + 1, n_samples, sums + adc.sum(axis=2), squares + np.square(adc).sum(axis=2)


def _summary_table(events, n_samples, sums, squares):
    """Return the per-pixel summary table with camera medians in its metadata."""
    count = events * n_samples
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
    n_gains, n_pixels = mean.shape
    table = Table(
        {
            "gain": np.repeat(GAINS[:n_gains], n_pixels),
            "pixel": np.tile(np.arange(n_pixels), n_gains),
            "pedestal_mean": mean.ravel() * u.ct,
            "pedestal_std": std.ravel() * u.ct,
            "event_count": np.full(mean.size, events),
        }
    )
    table.meta["samples_per_event"] = n_samples
    table.meta["camera_median"] = {
        gain: {
            "pedestal_mean_ct": float(np.median(mean[index])),
            "pedestal_std_ct": float(np.median(std[index])),
        }
        for index, gain in enumerate(GAINS[:n_gains])
    }
    return table
