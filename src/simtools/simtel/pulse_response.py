"""Characterize tabulated pulses and raw gain-resolved flasher waveforms."""

import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table
from eventio import SimTelFile
from scipy.ndimage import gaussian_filter1d

from simtools.camera.waveform_metrics import measure_waveform
from simtools.sim_events.simtel_io_metadata import (
    get_sim_telarray_telescope_id_to_telescope_name_mapping,
)
from simtools.visualization.plot_pulse_response import plot_response

PEAK_TIME = "peak_time_ns"
RESPONSE = "response"
PIXEL = "pixel"
INTEGRAL = "integral_adc_ns"
PEDESTAL = "pedestal"
TABLE_INTENSITY = "intensity"
WAVEFORM = "waveform"
FLASHER = "flasher"
EVENT_ID = "event_id"
TELESCOPE_EVENTS = "telescope_events"

GAINS = ("HG", "LG")
GAIN_CHANNELS = ("high_gain", "low_gain")
PULSE_SHAPE = "telescope.camera.signal_chain.pulse_shape"
SIGNAL_AMPLITUDE = "telescope.camera.signal_chain.amplitude"
SIGNAL_SENSITIVITY = "telescope.camera.signal_chain.sensitivity"
SIGNAL_PEDESTAL = "telescope.camera.signal_chain.pedestal"
SIGNAL_SATURATION = "telescope.camera.signal_chain.saturation"
SAMPLING_RATE = "telescope.camera.digitiser.sampling_rate"
TIMING = "telescope.camera.photodetector.timing"
INTENSITY = "illumination"
NONLINEAR = "nonlinear"
LINEAR = "linear_clipped"
AMPLITUDE = "amplitude"
TIME = "time"
ADC_SUM = "adc_sum"
PEAK = "peak_adc"
WIDTH = "width_ns"
WIDTH_FRACTION = "width_fraction"
THRESHOLD_ADC = "threshold_adc"
TEMPLATE_KIND = "template_kind"
GAIN = "gain"
REFERENCE = "single_pe"
INTENSITY_DEPENDENT = "intensity_dependent"

logger = logging.getLogger(__name__)


def template_responses(model, illuminations, width_fraction=0.95, threshold_adc=None):
    """Measure model pulse tables and a clipped-linear control at requested p.e. levels.

    Parameters
    ----------
    model : TelescopeModel
        Model supplying pulse tables and nominal ADC conversion parameters.
    illuminations : array-like
        Positive illumination levels in p.e.
    width_fraction : float
        Fraction of peak used for the pulse width.
    threshold_adc : float, optional
        Absolute width threshold overriding the fractional threshold.

    Returns
    -------
    astropy.table.Table, list
        Metrics and waveform dictionaries for both gains. Nonlinear responses are
        included when intensity-dependent templates are available.
        This is direct linear interpolation of the input tables, not a reproduction
        of the simulator's internal rpolator resampling or stochastic digitization.
    """
    levels = _positive_levels(illuminations)
    unified = model.table(PULSE_SHAPE)
    rows, waves = [], []
    for gain_index, gain in enumerate(GAINS):
        time, single, nonlinear, scale, pedestal, ceiling = _gain_response(
            model, unified, gain_index
        )
        dt = float(time[1] - time[0])
        for level in levels:
            shapes = [(LINEAR, level * single)]
            if nonlinear is not None:
                shapes.insert(0, (NONLINEAR, _interpolate_response(nonlinear, time, single, level)))
            for response, shape in shapes:
                wave = np.clip(shape * scale, -pedestal, ceiling)
                row = {
                    INTENSITY: level,
                    "gain": gain,
                    RESPONSE: response,
                    "above_table": nonlinear is not None
                    and level > np.max(nonlinear[TABLE_INTENSITY]),
                    **measure_waveform(wave, dt, width_fraction, threshold_adc),
                }
                row[PEAK_TIME] += time[0]
                rows.append(row)
                waves.append({**row, TIME: time, WAVEFORM: wave})
    table = _metrics_table(rows, "p.e.", width_fraction, threshold_adc)
    table.meta["interpolation"] = "Linear input-table interpolation; not simulator resampling"
    return table, waves


def _finite(value, what):
    """Return a finite float, or raise for a missing or non-finite value."""
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Pulse response requires a finite value for {what}")
    return number


def _channel(model, path, gain_index, inherit_high_gain=True):
    """
    Return the record of one gain channel of a signal-chain parameter.

    The low-gain channel inherits the high-gain record when it is not in the model
    (``inherit_high_gain``); otherwise its absence is an error.
    """
    channels = model.value(path)["channels"]
    name = GAIN_CHANNELS[gain_index]
    if name in channels:
        return channels[name]
    if inherit_high_gain and gain_index:
        return channels[GAIN_CHANNELS[0]]
    raise ValueError(f"{path} has no {name} channel")


def _transit_time_jitter(model):
    """Return the photon-scope transit-time spread [ns] of the photodetector timing."""
    sigmas = [
        variation["distribution"]["sigma"]
        for variation in model.value(TIMING).get("variations", [])
        if variation["scope"] == "photon"
    ]
    if not sigmas:
        raise ValueError(f"{TIMING} has no photon-scope variation (transit-time jitter)")
    return _finite(sigmas[-1], TIMING)


def _time_ns(table):
    """Convert a model time column to ns, accepting bare ns values."""
    column = table[TIME]
    return np.asarray(u.Quantity(column, unit=column.unit or u.ns).to_value(u.ns))


def _gain_templates(unified, gain_index):
    """Select reference and optional intensity-dependent templates for one gain."""
    nonlinear = None
    if TEMPLATE_KIND in unified.colnames:
        nonlinear = unified[
            (np.asarray(unified[TEMPLATE_KIND]) == INTENSITY_DEPENDENT)
            & (np.asarray(unified[GAIN]) == GAINS[gain_index])
        ]
        reference = unified[
            (np.asarray(unified[TEMPLATE_KIND]) == REFERENCE)
            & (np.asarray(unified[GAIN]) == GAINS[gain_index])
        ]
        if len(reference) == 0 or len(nonlinear) == 0:
            raise ValueError(f"Unified FADC table is missing {GAINS[gain_index]} templates")
        if not np.all(np.asarray(reference[TABLE_INTENSITY], dtype=float) == 1):
            raise ValueError("Unified FADC reference rows must have intensity 1")
    else:
        reference = unified.copy()
        low_gain = next(
            (
                name
                for name in ("amplitude_low_gain", "amplitude (low gain)")
                if name in reference.colnames
            ),
            None,
        )
        if gain_index and low_gain:
            reference[AMPLITUDE] = reference[low_gain]
    return reference, nonlinear


def _gain_response(model, unified, gain_index):
    """Build one gain's uniformly sampled linear reference and ADC conversion."""
    reference, nonlinear = _gain_templates(unified, gain_index)
    frequency = model.quantity(SAMPLING_RATE).to_value(u.MHz)
    jitter = _transit_time_jitter(model)
    if frequency <= 0 or jitter < 0:
        raise ValueError("Sampling frequency must be positive and jitter non-negative")
    dt = 1000 / frequency
    reference.sort(TIME)
    raw_time = _time_ns(reference)
    time_nl = _time_ns(nonlinear) if nonlinear is not None else raw_time
    start = min(raw_time.min(), time_nl.min()) - 5 * jitter
    stop = max(raw_time.max(), time_nl.max()) + 5 * jitter
    time = np.arange(start, stop + 0.5 * dt, dt)
    fine_dt = min(dt, 0.1)
    fine_time = np.arange(start, stop + fine_dt, fine_dt)
    raw = np.asarray(reference[AMPLITUDE], dtype=float).copy()
    raw[raw_time < 0] = 0
    if not np.all(np.isfinite(raw)) or raw.max() <= 0:
        raise ValueError("Linear pulse must have a finite positive peak")
    fine_pulse = np.interp(fine_time, raw_time, raw / raw.max(), left=0, right=0)
    if jitter > 0:
        fine_pulse = gaussian_filter1d(fine_pulse, jitter / fine_dt, mode="constant")
    single = np.interp(time, fine_time, fine_pulse)
    scale, pedestal, ceiling = _gain_parameters(model, gain_index)
    return time, single, nonlinear, scale, pedestal, ceiling


def _gain_parameters(model, gain_index):
    """Return the gain-channel sensitivity, pedestal, scale and ADC headroom of one gain."""
    sensitivity = _finite(
        _channel(model, SIGNAL_SENSITIVITY, gain_index)["value"], SIGNAL_SENSITIVITY
    )
    pedestal = _finite(
        _channel(model, SIGNAL_PEDESTAL, gain_index)["nominal"]["value"], SIGNAL_PEDESTAL
    )
    amplitude = _finite(
        _channel(model, SIGNAL_AMPLITUDE, gain_index, inherit_high_gain=False)["value"],
        SIGNAL_AMPLITUDE,
    )
    scale = amplitude * sensitivity
    maximum = _finite(_channel(model, SIGNAL_SATURATION, gain_index)["value"], SIGNAL_SATURATION)
    ceiling = maximum - pedestal
    if scale <= 0 or ceiling <= 0:
        raise ValueError("Gain and ADC headroom must be positive")
    return scale, pedestal, ceiling


def _interpolate_response(table, time, single, level):
    """Interpolate complete pulse amplitudes without applying intensity twice."""
    levels = np.unique(np.asarray(table[TABLE_INTENSITY], dtype=float))
    if levels.size < 2 or not np.all(np.isfinite(levels)) or levels[0] <= 0:
        raise ValueError("Non-linear pulse table requires two positive finite intensity levels")
    if level < levels[0]:
        return single * level
    upper = min(np.searchsorted(levels, level, side="right"), len(levels) - 1)
    lower = max(0, upper - 1)
    fraction = np.clip((level - levels[lower]) / (levels[upper] - levels[lower]), 0, 1)
    pulses = []
    for index in (lower, upper):
        selected = table[np.asarray(table[TABLE_INTENSITY]) == levels[index]]
        selected.sort(TIME)
        times = _time_ns(selected)
        amplitudes = np.asarray(selected[AMPLITUDE], dtype=float)
        if not np.all(np.diff(times) > 0) or not np.all(np.isfinite(amplitudes)):
            raise ValueError("Pulse table needs increasing times and finite amplitudes")
        pulses.append(np.interp(time, times, amplitudes, left=0, right=0))
    return (1 - fraction) * pulses[0] + fraction * pulses[1]


def _positive_levels(illuminations):
    """Validate scan coordinates."""
    levels = np.asarray(illuminations, dtype=float)
    if levels.ndim != 1 or not levels.size or not np.all(np.isfinite(levels) & (levels > 0)):
        raise ValueError("Provide positive finite illumination levels")
    return levels


def flasher_responses(
    files,
    illuminations,
    events_per_level,
    telescope,
    pixels,
    width_fraction=0.95,
    threshold_adc=None,
    pedestal=None,
):
    """Measure raw HG/LG flasher traces, using requested photons as the scan axis.

    Parameters
    ----------
    files : list of path-like
        One file per intensity, or one file containing the entire ordered scan.
    illuminations : list of float
        Requested photon counts, one per scan step, not detected p.e.
    events_per_level : list of int
        Expected event counts per intensity; one count broadcasts to all steps.
    telescope : str
        Telescope name stored in the file metadata.
    pixels : list of int
        Fixed pixel IDs to measure independently.
    width_fraction : float
        Fraction of peak for the width.
    threshold_adc : float, optional
        Absolute width threshold above pedestal.
    pedestal : float, optional
        Explicit per-sample pedestal for both gains. Otherwise use gain-specific
        monitoring pedestals; missing monitoring is an error.

    Returns
    -------
    astropy.table.Table, list
        Per-event metrics and mean-waveform dictionaries for each step, pixel and gain.
        Multi-level files with some missing events cannot be assigned unambiguously.
    """
    levels = _positive_levels(illuminations)
    counts = np.asarray(events_per_level, dtype=int)
    if counts.size == 1:
        counts = np.repeat(counts, len(levels))
    if counts.shape != levels.shape or np.any(counts <= 0):
        raise ValueError("Provide positive event counts, one or one per illumination step")
    if len(files) not in (1, len(levels)):
        raise ValueError("Provide one file for all steps or one file per illumination")
    if not pixels or len(set(pixels)) != len(pixels) or min(pixels) < 0:
        raise ValueError("Provide distinct non-negative pixel IDs")
    rows, sums = [], {}
    width_options = {WIDTH_FRACTION: width_fraction, THRESHOLD_ADC: threshold_adc}
    for index, file in enumerate(files):
        indices = np.arange(len(levels)) if len(files) == 1 else np.array([index])
        expected_steps = np.repeat(indices, counts[indices])
        for row, wave, dt in _read_scan_file(
            file,
            telescope,
            pixels,
            levels,
            expected_steps,
            width_options,
            pedestal,
            allow_incomplete=len(files) == len(levels),
        ):
            rows.append(row)
            key = (row["step"], row[PIXEL], row["gain"])
            _accumulate_waveform(sums, key, wave, dt)
    waves = []
    for (step, pixel, gain), (total, count, dt) in sums.items():
        waves.append(
            {
                "step": step,
                PIXEL: pixel,
                "gain": gain,
                INTENSITY: levels[step],
                RESPONSE: FLASHER,
                TIME: np.arange(total.size) * dt,
                WAVEFORM: total / count,
            }
        )
    table = _metrics_table(rows, "photons", width_fraction, threshold_adc)
    table.meta["scan_levels"] = levels.tolist()
    table.meta["scan_expected_events"] = counts.tolist()
    table.meta["scan_pixels"] = list(pixels)
    table.meta["response_selection"] = "Recorded triggers only; mean response may be biased."
    return table, waves


def _accumulate_waveform(sums, key, wave, dt):
    """Accumulate equally sampled waveforms for one step, pixel and gain."""
    total, count, interval = sums.get(key, (np.zeros_like(wave), 0, dt))
    if total.shape != wave.shape or interval != dt:
        raise ValueError("Inconsistent waveform sampling within one scan step")
    sums[key] = (total + wave, count + 1, dt)


def _read_scan_file(
    file,
    telescope,
    pixels,
    levels,
    expected_steps,
    width_options,
    pedestal,
    *,
    allow_incomplete=False,
    stream_factory=SimTelFile,
    mapping_reader=get_sim_telarray_telescope_id_to_telescope_name_mapping,
):
    """Yield measured gain channels from an ordered scan, checking event counts."""
    mapping = mapping_reader(file)
    tel_id = next((key for key, value in mapping.items() if value == telescope), None)
    if tel_id is None:
        raise ValueError(f"Telescope {telescope} is missing from {file}")
    count = 0
    with stream_factory(file, skip_calibration=False) as stream:
        dt = stream.telescope_descriptions[tel_id]["pixel_settings"]["time_slice"]
        for event in stream:
            if event[TELESCOPE_EVENTS].get(tel_id) is None:
                raise ValueError(f"Missing telescope event in {file}; scan assignment is ambiguous")
            if count >= len(expected_steps):
                raise ValueError(f"Event count exceeds the declared scan in {file}")
            step = int(expected_steps[count])
            for pixel, gain, wave in _event_waveforms(event, tel_id, pixels, pedestal):
                row = {
                    "file": str(file),
                    EVENT_ID: event[EVENT_ID],
                    "step": step,
                    PIXEL: pixel,
                    "gain": gain,
                    RESPONSE: FLASHER,
                    INTENSITY: levels[step],
                    **measure_waveform(wave, dt, **width_options),
                }
                yield row, wave, dt
            count += 1
    if count != len(expected_steps):
        message = f"Event count in {file}: expected {len(expected_steps)}, found {count}"
        if count and not allow_incomplete:
            raise ValueError(message)
        logger.warning("%s; response is conditional on recorded triggers.", message)


def _event_waveforms(event, tel_id, pixels, pedestal):
    """Yield pedestal-subtracted raw gain channels for the selected pixels."""
    adc = np.asarray(event[TELESCOPE_EVENTS][tel_id].get("adc_samples"), dtype=float)
    if adc.ndim != 3 or adc.shape[0] not in (1, len(GAINS)) or max(pixels) >= adc.shape[1]:
        raise ValueError("Expected one or two raw gain channels and valid selected pixels")
    baselines = _pedestals(event, tel_id, adc.shape[:2], pedestal)
    for pixel in pixels:
        for gain_index, gain in enumerate(GAINS[: adc.shape[0]]):
            yield pixel, gain, adc[gain_index, pixel] - baselines[gain_index, pixel]


def _pedestals(event, tel_id, shape, pedestal):
    """Convert integrated monitoring pedestals into per-sample HG/LG baselines."""
    if pedestal is not None:
        if not np.isfinite(pedestal):
            raise ValueError("Explicit pedestal must be finite")
        return np.full(shape, pedestal)
    try:
        monitoring = event["camera_monitorings"][tel_id]
        slices = monitoring["n_ped_slices"]
        values = np.asarray(monitoring[PEDESTAL], dtype=float)
        if slices <= 0 or values.shape != shape or not np.all(np.isfinite(values)):
            raise ValueError
        return values / slices
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing valid HG/LG monitoring pedestals; provide --pedestal") from exc


def _metrics_table(rows, axis, fraction, threshold):
    """Attach units and width conventions to response measurements."""
    if rows:
        table = Table(rows=rows)
    else:
        table = Table(
            names=(
                "file",
                EVENT_ID,
                "step",
                PIXEL,
                "gain",
                RESPONSE,
                INTENSITY,
                PEAK,
                ADC_SUM,
                INTEGRAL,
                PEAK_TIME,
                WIDTH,
                "truncated",
            ),
            dtype=(
                "U1",
                int,
                int,
                int,
                "U8",
                "U16",
                float,
                float,
                float,
                float,
                float,
                float,
                bool,
            ),
        )
    for name in (PEAK, ADC_SUM):
        table[name].unit = u.ct
    table[INTEGRAL].unit = u.ct * u.ns
    for name in (WIDTH, PEAK_TIME):
        table[name].unit = u.ns
    table.meta["illumination_unit"] = axis
    table.meta[WIDTH_FRACTION] = fraction
    table.meta[THRESHOLD_ADC] = threshold
    return table


def write_response(table, waves, output_directory, name):
    """Write response measurements, aggregate statistics, and diagnostic plots.

    Parameters
    ----------
    table : astropy.table.Table
        Per-event or per-template response measurements.
    waves : list of dict
        Waveforms with gain, illumination, response, time and waveform entries.
    output_directory : path-like
        Directory receiving ECSV tables and PDF figures.
    name : str
        Output filename stem.

    Returns
    -------
    pathlib.Path
        Path to the per-event or per-template ECSV table.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.ecsv"
    table.write(path, overwrite=True)
    summary = summarize_response(table)
    summary.write(directory / f"{name}_summary.ecsv", overwrite=True)
    plot_response(summary, waves, directory / f"{name}.pdf")
    return path


def _summarize_group(group, keys, metadata):
    """Aggregate measurements for one response group."""
    row = {key: group[key][0] for key in keys}
    row["event_count"] = len(group)
    if "scan_expected_events" in metadata:
        row["expected_event_count"] = metadata["scan_expected_events"][int(row["step"])]
    row["truncated_count"] = int(np.sum(group["truncated"]))
    for name in (PEAK, ADC_SUM, INTEGRAL, WIDTH):
        values = np.asarray(group[name], dtype=float)
        finite = values[np.isfinite(values)]
        row[name] = float(np.mean(finite)) if finite.size else float("nan")
        row[f"{name}_std"] = float(np.std(finite)) if finite.size else float("nan")
    return row


def summarize_response(table):
    """Aggregate event metrics per intensity, gain and pixel, retaining dispersion.

    Parameters
    ----------
    table : astropy.table.Table
        Response measurements.

    Returns
    -------
    astropy.table.Table
        Mean metrics, population standard deviations, counts and truncation counts.
    """
    keys = [INTENSITY, "gain", RESPONSE]
    if "step" in table.colnames:
        keys.append("step")
    if PIXEL in table.colnames:
        keys.append(PIXEL)
    rows = []
    for group in table.group_by(keys).groups if len(table) else []:
        rows.append(_summarize_group(group, keys, table.meta))
    _append_missing_scan_rows(table, rows)
    summary = Table(rows=rows, meta=table.meta)
    if "scan_levels" in table.meta:
        summary.sort(["step", PIXEL, "gain"])
    for name in (PEAK, ADC_SUM, INTEGRAL, WIDTH):
        summary[name].unit = table[name].unit
        summary[f"{name}_std"].unit = table[name].unit
    return summary


def _append_missing_scan_rows(table, rows):
    """Represent unrecorded levels without manufacturing measurements."""
    if "scan_levels" in table.meta:
        present = {(row["step"], row[PIXEL]) for row in rows}
        for step, level in enumerate(table.meta["scan_levels"]):
            for pixel in table.meta["scan_pixels"]:
                if (step, pixel) in present:
                    continue
                row = {
                    INTENSITY: level,
                    "gain": "none",
                    RESPONSE: FLASHER,
                    "step": step,
                    PIXEL: pixel,
                    "event_count": 0,
                    "expected_event_count": table.meta["scan_expected_events"][step],
                    "truncated_count": 0,
                }
                for name in (PEAK, ADC_SUM, INTEGRAL, WIDTH):
                    row[name] = row[f"{name}_std"] = float("nan")
                rows.append(row)
