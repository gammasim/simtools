"""Camera-wide response of a simulated flasher intensity scan.

For each intensity all pixels of one telescope are measured in the high gain, the low gain and,
for a known ADC ceiling, the gain-switched charge (high gain unless its trace reaches the ceiling,
else low gain times the measured HG/LG charge ratio). The charge is the sum of the
pedestal-subtracted samples over the full readout window. The saturated fraction of the
gain-switched charge is that of the channel in use (both gains clipped).

sim_telarray and obdeect write triggered events only, so the fraction of simulated events found
in the output is the trigger fraction. All charges are conditional on the trigger.
"""

import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table
from eventio import SimTelFile

from simtools.sim_events.simtel_io_metadata import (
    get_sim_telarray_telescope_id_to_telescope_name_mapping,
)
from simtools.simtel.pulse_response import GAINS, TELESCOPE_EVENTS, event_traces

SUMMARY_FILE = "flasher_camera_summary.ecsv"
SPECTRUM_FILE = "flasher_spe_spectrum.ecsv"
SWITCHED = "switched"
# Intensities with a lower mean number of photoelectrons per pixel give a single-pe spectrum.
SPE_MAXIMUM_PE = 0.5
# Pixel events used for the HG/LG ratio: high-gain charge above this many times its pedestal
# noise. No cut is made on the low gain, which would bias the ratio.
RATIO_HG_SIGMA = 10.0
MINIMUM_RATIO_PIXEL_EVENTS = 1000
_SPECTRUM_BINS = 200
_COLUMNS = (
    "illumination",
    "gain",
    "expected_events",
    "triggered_events",
    "pixels",
    "trigger_fraction",
    "photoelectrons",
    "charge",
    "charge_noise",
    "resolution",
    "pixel_spread",
    "saturated_fraction",
    "charge_per_pe",
)
_COUNT_COLUMNS = ("charge", "charge_noise", "charge_per_pe")

_logger = logging.getLogger(__name__)


def model_saturation_adc(model):
    """
    Return the ADC ceiling of a high-gain and a low-gain sample of a telescope model.

    Parameters
    ----------
    model : TelescopeModel
        Telescope model with ``fadc_max_signal`` and ``fadc_lg_max_signal``.

    Returns
    -------
    tuple of float
        High and low gain ceiling. As in sim_telarray, a negative low-gain value takes the
        high-gain value.
    """
    high = float(model.get_parameter_value("fadc_max_signal"))
    low = float(model.get_parameter_value("fadc_lg_max_signal"))
    return high, low if low >= 0 else high


def measure_camera_response(
    files,
    illuminations,
    events_per_level,
    telescope,
    saturation_adc=None,
    pedestal=None,
    stream_factory=SimTelFile,
    mapping_reader=get_sim_telarray_telescope_id_to_telescope_name_mapping,
):
    """
    Measure the camera response of a flasher intensity scan.

    Parameters
    ----------
    files : list of path-like
        One file per intensity.
    illuminations : list of float
        Flasher photons per intensity.
    events_per_level : list of int
        Simulated events per intensity; one count broadcasts to all intensities.
    telescope : str
        Telescope name stored in the file metadata.
    saturation_adc : tuple of float, optional
        ADC ceiling of a sample in the high and low gain. Without it, no saturated fraction
        and gain-switched charge are derived.
    pedestal : float, optional
        Explicit per-sample pedestal; otherwise the monitoring pedestals.
    stream_factory : callable, optional
        Reader of the event files.
    mapping_reader : callable, optional
        Reader of the telescope ID to name mapping of a file.

    Returns
    -------
    tuple of astropy.table.Table
        Summary with one row per intensity and gain, and single-pe charge spectra of the
        intensities below ``SPE_MAXIMUM_PE`` photoelectrons per pixel (may be empty).

    Raises
    ------
    ValueError
        If the files, intensities and event counts do not match, the telescope is missing or a
        file holds more events than simulated.
    """
    counts = list(events_per_level)
    if len(counts) == 1:
        counts *= len(illuminations)
    if not len(files) == len(illuminations) == len(counts):
        raise ValueError("The camera response needs one file and event count per intensity")
    levels = []
    for file, expected in zip(files, counts, strict=True):
        levels.append(
            _read_level(file, telescope, expected, pedestal, stream_factory, mapping_reader)
        )
    ratio = _gain_ratio(levels, saturation_adc)
    gains = _recorded_gains(levels, saturation_adc)
    rows, spectra = [], []
    for level, expected, data in zip(illuminations, counts, levels, strict=True):
        charges = _charges(data, ratio, saturation_adc)
        for gain in gains:
            row, spectrum = _level_row(data, charges.get(gain), expected, saturation_adc, gain)
            rows.append({"illumination": float(level), "gain": gain, **row})
            spectra.extend(
                {"illumination": float(level), "gain": gain, **entry} for entry in spectrum
            )
    summary = Table(rows=rows, names=_COLUMNS)
    for name in _COUNT_COLUMNS:
        summary[name].unit = u.ct
    summary.meta["telescope"] = telescope
    summary.meta["hg_lg_ratio"] = None if np.isnan(ratio) else float(ratio)
    summary.meta["saturation_adc"] = None if saturation_adc is None else list(saturation_adc)
    return summary, _spectrum_table(spectra)


def _read_level(file, telescope, expected, pedestal, stream_factory, mapping_reader):
    """Read the charges, noise, saturation and photoelectrons of all events of one file."""
    mapping = mapping_reader(file)
    tel_id = next((key for key, value in mapping.items() if value == telescope), None)
    if tel_id is None:
        raise ValueError(f"Telescope {telescope} is missing from {file}")
    data = {"charge": [], "peak": [], "noise": [], "pe": []}
    with stream_factory(file, skip_calibration=False) as stream:
        index = _telescope_index(stream, tel_id)
        for event in stream:
            if event.get(TELESCOPE_EVENTS, {}).get(tel_id) is None:
                continue
            adc, baselines, noise = event_traces(event, tel_id, pedestal)
            data["charge"].append((adc.sum(axis=2) - baselines * adc.shape[2]).astype(np.float32))
            data["peak"].append(adc.max(axis=2).astype(np.float32))
            data["noise"].append(noise.astype(np.float32))
            data["pe"].append(_photoelectrons(event, index, adc.shape[1]))
    if len(data["charge"]) > expected:
        raise ValueError(f"Event count exceeds the {expected} simulated events in {file}")
    if not data["charge"]:
        _logger.warning("No triggered events in %s", file)
        return None
    return {key: np.stack(values) for key, values in data.items()}


def _telescope_index(stream, tel_id):
    """Return the position of a telescope in the file's telescope order (None if unknown)."""
    order = getattr(stream, "header", None)
    order = [] if order is None else [int(value) for value in order.get("tel_id", [])]
    return order.index(tel_id) if tel_id in order else None


def _photoelectrons(event, index, pixels):
    """
    Return the mean number of photoelectrons per pixel of one telescope (NaN if not stored).

    The photoelectron sums hold one value per telescope of the file, in the file's order.
    """
    values = (event.get("photoelectron_sums") or {}).get("n_pe")
    if values is None or index is None or index >= len(values):
        return np.float64("nan")
    return np.float64(values[index] / pixels)


def _recorded_gains(levels, saturation_adc):
    """Return the gains of the scan (high gain only if no level has an event)."""
    count = max((data["charge"].shape[1] for data in levels if data is not None), default=1)
    gains = list(GAINS[:count])
    return [*gains, SWITCHED] if saturation_adc is not None else gains


def _gain_ratio(levels, saturation_adc):
    """Return the HG/LG charge ratio of unsaturated, well measured pixel events (NaN if none)."""
    if saturation_adc is None:
        return float("nan")
    high = low = 0.0
    count = 0
    for data in levels:
        if data is None or data["charge"].shape[1] < len(GAINS):
            continue
        charge, noise = data["charge"], data["noise"]
        use = (
            (data["peak"][:, 0] < saturation_adc[0])
            & (data["peak"][:, 1] < saturation_adc[1])
            & (charge[:, 0] > RATIO_HG_SIGMA * noise[:, 0])
        )
        count += int(use.sum())
        high += float(charge[:, 0][use].sum(dtype=float))
        low += float(charge[:, 1][use].sum(dtype=float))
    return high / low if count >= MINIMUM_RATIO_PIXEL_EVENTS and low > 0 else float("nan")


def _charges(data, ratio, saturation_adc):
    """Return ``{gain: (charge, noise)}`` of one level, both (events, pixels)."""
    if data is None:
        return {}
    charge, noise = data["charge"], data["noise"]
    result = {
        gain: (charge[:, index], noise[:, index])
        for index, gain in enumerate(GAINS[: charge.shape[1]])
    }
    if saturation_adc is None:
        return result
    high, high_noise = result[GAINS[0]]
    if charge.shape[1] < len(GAINS):
        result[SWITCHED] = (high, high_noise)
        return result
    saturated = data["peak"][:, 0] >= saturation_adc[0]
    low, low_noise = result[GAINS[1]]
    result[SWITCHED] = (
        np.where(saturated, ratio * low, high),
        np.where(saturated, ratio * low_noise, high_noise),
    )
    return result


def _level_row(data, charges, expected, saturation_adc, gain):
    """Return the summary row and spectrum entries of one level and gain."""
    triggered = 0 if data is None else len(data["charge"])
    row = dict.fromkeys(_COLUMNS[2:], float("nan"))
    row.update(
        expected_events=expected,
        triggered_events=triggered,
        trigger_fraction=triggered / expected,
    )
    if charges is None:
        return row, []
    charge, noise = charges
    row["pixels"] = charge.shape[1]
    row["photoelectrons"] = float(np.mean(data["pe"]))
    row["charge"] = float(np.mean(charge))
    row["charge_noise"] = float(np.median(noise))
    event_means = np.mean(charge, axis=1)
    if triggered > 1 and event_means.mean() > 0:
        row["resolution"] = float(np.std(event_means, ddof=1) / event_means.mean())
    pixel_means = np.mean(charge, axis=0)
    if pixel_means.size > 1 and pixel_means.mean() > 0:
        row["pixel_spread"] = float(np.std(pixel_means, ddof=1) / pixel_means.mean())
    if saturation_adc is not None:
        row["saturated_fraction"] = float(np.mean(_clipped(data["peak"], saturation_adc, gain)))
    if not 0 < row["photoelectrons"] < SPE_MAXIMUM_PE:
        return row, []
    row["charge_per_pe"] = row["charge"] / row["photoelectrons"]
    if gain != GAINS[0]:
        return row, []
    return row, _spectrum(np.asarray(charge, dtype=float).ravel())


def _clipped(peak, saturation_adc, gain):
    """
    Return the pixel events (events, pixels) whose charge in this gain clips at the ADC ceiling.

    For the gain-switched charge this is the channel in use: the low gain, clipped only where
    the high gain also clips (for a single-gain camera, the high gain).
    """
    ceilings = np.reshape(saturation_adc[: peak.shape[1]], (1, -1, 1))
    clipped = peak >= ceilings
    return clipped.all(axis=1) if gain == SWITCHED else clipped[:, GAINS.index(gain)]


def _spectrum(values):
    """Return the normalized charge histogram between the 0.1 and 99.9 % quantiles."""
    density, edges = np.histogram(
        values, bins=_SPECTRUM_BINS, range=tuple(np.percentile(values, (0.1, 99.9))), density=True
    )
    centres = 0.5 * (edges[1:] + edges[:-1])
    return [
        {"charge": float(charge), "density": float(value)}
        for charge, value in zip(centres, density, strict=True)
    ]


def _spectrum_table(rows):
    """Return the single-pe spectra as a table (possibly empty)."""
    table = Table(
        rows=rows or None,
        names=("illumination", "gain", "charge", "density"),
        dtype=(float, "U8", float, float),
    )
    table["charge"].unit = u.ct
    return table


def write_camera_response(summary, spectra, output_directory):
    """
    Write the camera summary and, if present, the single-pe spectra.

    Parameters
    ----------
    summary, spectra : astropy.table.Table
        Tables of ``measure_camera_response``.
    output_directory : path-like
        Output directory.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    summary.write(output_directory / SUMMARY_FILE, overwrite=True)
    if len(spectra):
        spectra.write(output_directory / SPECTRUM_FILE, overwrite=True)
