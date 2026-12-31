"""Measure baseline-subtracted digitized pulses."""

import numpy as np

TIMING_QUANTITIES = ("rise_time_ns", "fall_time_ns", "mean_time_ns", "fwhm_ns")
# Peak fractions bounding the rise and fall times; the lower one also bounds the mean time.
_LOW_FRACTION = 0.1
_HIGH_FRACTION = 0.9


def measure_waveform(samples, dt_ns, width_fraction=0.95, threshold_adc=None):
    """Return peak, sample sum, time integral, and width of the main pulse.

    Parameters
    ----------
    samples : array-like
        One baseline-subtracted waveform in ADC counts. Negative tails are retained.
    dt_ns : float
        Uniform sample interval in ns.
    width_fraction : float
        Fraction of the peak defining the width, unless an absolute threshold is supplied.
    threshold_adc : float, optional
        Absolute width threshold in ADC counts above pedestal.

    Returns
    -------
    dict
        Peak ADC, ADC sum, integral in ADC ns, first peak time in ns, width in ns,
        and a flag for a pulse whose threshold crossings leave the readout window.
        Width covers the contiguous component containing the first maximum, using
        linear interpolation at crossings. Width is zero if the peak is below threshold.

    Raises
    ------
    ValueError
        If the waveform, sampling interval, or threshold is invalid.
    """
    wave = np.asarray(samples, dtype=float)
    if wave.ndim != 1 or wave.size < 2:
        raise ValueError("A waveform requires at least two samples in one dimension")
    if not np.all(np.isfinite(wave)) or not np.isfinite(dt_ns) or dt_ns <= 0:
        raise ValueError("Waveform values must be finite and the sample interval positive")
    _validate_width_fraction(width_fraction)
    if threshold_adc is not None and (not np.isfinite(threshold_adc) or threshold_adc <= 0):
        raise ValueError("Absolute width threshold must be finite and positive")
    peak_index = int(np.argmax(wave))
    peak = float(wave[peak_index])
    threshold = threshold_adc if threshold_adc is not None else width_fraction * peak
    width, truncated = _pulse_width(wave, peak_index, threshold, dt_ns)
    total = float(np.sum(wave))
    return {
        "peak_adc": peak,
        "adc_sum": total,
        "integral_adc_ns": total * dt_ns,
        "peak_time_ns": peak_index * dt_ns,
        "width_ns": width,
        "truncated": truncated,
    }


def measure_pulse_timing(samples, dt_ns):
    """Return rise time, fall time, mean time and FWHM of the main pulse.

    All quantities refer to the contiguous component containing the first maximum, with
    linear interpolation between samples at threshold crossings. Times count from the
    first sample.

    Parameters
    ----------
    samples : array-like
        One baseline-subtracted waveform in ADC counts.
    dt_ns : float
        Uniform sample interval in ns.

    Returns
    -------
    dict
        ``rise_time_ns`` (10 to 90 % of the peak), ``fall_time_ns`` (90 to 10 %),
        ``mean_time_ns`` (signal-weighted mean time between the 10 % crossings) and
        ``fwhm_ns``. A quantity is NaN if the peak is not positive or a crossing it needs
        lies outside the readout window.
    """
    wave = np.asarray(samples, dtype=float)
    timing = dict.fromkeys(TIMING_QUANTITIES, float("nan"))
    if wave.ndim != 1 or wave.size < 2 or not np.all(np.isfinite(wave)):
        return timing
    peak_index = int(np.argmax(wave))
    peak = float(wave[peak_index])
    if peak <= 0:
        return timing
    low, high = _LOW_FRACTION * peak, _HIGH_FRACTION * peak
    # Crossing positions in samples; the trailing edge is measured on the reversed waveform.
    last = wave.size - 1
    start_low = _leading_crossing(wave, peak_index, low)
    start_high = _leading_crossing(wave, peak_index, high)
    stop_low = last - _leading_crossing(wave[::-1], last - peak_index, low)
    stop_high = last - _leading_crossing(wave[::-1], last - peak_index, high)
    fwhm, _ = _pulse_width(wave, peak_index, 0.5 * peak, dt_ns)
    timing["rise_time_ns"] = (start_high - start_low) * dt_ns
    timing["fall_time_ns"] = (stop_low - stop_high) * dt_ns
    timing["mean_time_ns"] = _mean_position(wave, start_low, stop_low, low) * dt_ns
    timing["fwhm_ns"] = fwhm
    return timing


def _leading_crossing(wave, peak_index, threshold):
    """Return the position (in samples) of the threshold crossing preceding the peak, or NaN."""
    below = np.flatnonzero(wave[:peak_index] < threshold)
    if not below.size:
        return float("nan")
    index = int(below[-1])
    return float(index + (threshold - wave[index]) / (wave[index + 1] - wave[index]))


def _mean_position(wave, start, stop, threshold):
    """Return the mean position of the piecewise-linear pulse between two crossings."""
    if not np.isfinite(start) or not np.isfinite(stop):
        return float("nan")
    inside = np.arange(int(np.floor(start)) + 1, int(np.ceil(stop)))
    x = np.concatenate(([start], inside, [stop]))
    y = np.concatenate(([threshold], wave[inside], [threshold]))
    step = np.diff(x)
    area = np.sum(step * (y[:-1] + y[1:]))
    moment = np.sum(step * (x[:-1] * (2 * y[:-1] + y[1:]) + x[1:] * (y[:-1] + 2 * y[1:])))
    return float(moment / (3 * area))


def _validate_width_fraction(fraction):
    """Require a fraction strictly between zero and one."""
    if not np.logical_and(np.greater(fraction, 0), np.less(fraction, 1)):
        raise ValueError("Width fraction must be between zero and one")


def _pulse_width(wave, peak_index, threshold, dt_ns):
    """Interpolate crossings around the main above-threshold component."""
    peak = wave[peak_index]
    if peak <= 0:
        return 0.0, False
    if peak < threshold:
        return 0.0, False
    left = right = peak_index
    while left > 0 and wave[left - 1] >= threshold:
        left -= 1
    while right < len(wave) - 1 and wave[right + 1] >= threshold:
        right += 1
    if left == 0 or right == len(wave) - 1:
        return float("nan"), True
    start = left - 1 + (threshold - wave[left - 1]) / (wave[left] - wave[left - 1])
    stop = right + (wave[right] - threshold) / (wave[right] - wave[right + 1])
    return float((stop - start) * dt_ns), False
