"""Compare candidate and baseline flasher response summaries for acceptance.

Inputs are the ``flasher_response_summary.ecsv`` tables written per telescope by the
flasher scan (``summarize_response``). Each input is a mapping from telescope name to
its summary ``astropy.table.Table`` with the columns:

- ``illumination`` : flasher intensity in photons (the pairing key)
- ``gain`` : ``HG`` or ``LG``; rows with other values (``none``, unrecorded levels) are ignored
- ``adc_sum`` : mean integrated charge per intensity in ct (the charge)
- ``adc_sum_std`` : population standard deviation of the charge in ct
- ``peak_adc``, ``peak_adc_std`` : mean and standard deviation of the pulse peak in ct
- ``adc_sum_noise`` : pedestal noise of the charge in ct (candidate only)
- ``event_count`` : number of events; rows with no events are ignored
- ``pixel`` : optional pixel ID; without this column all rows belong to pixel 0
- ``rise_time_ns``, ``fall_time_ns``, ``mean_time_ns``, ``fwhm_ns`` : optional pulse timing of
  the mean waveform in ns

Rows with a non-finite charge or dispersion are excluded and reported as unpaired.
Unpaired entries identify each side where the intensity was recorded.
Intensities are paired per pixel and gain; a pixel present in only one table is unpaired.

A paired intensity is compared only if both sides have at least two events, a mean charge
above ``NOISE_SIGMA`` times the pedestal noise, a non-zero charge dispersion, and no clipped
pulse peak; otherwise it is listed with the reason under ``skipped_points``. Both sides use the
same telescope model, so the pedestal noise of the candidate applies to both. A clipped peak
(all events with the same peak) marks a saturated ADC.

The pulse timing of compared intensities is checked too. This check is advisory: a difference
above ``max(TIMING_RELATIVE_LIMIT * baseline, TIMING_ABSOLUTE_LIMIT)`` is flagged only.
"""

from collections import namedtuple

import astropy.units as u
import numpy as np

from simtools.camera.waveform_metrics import TIMING_QUANTITIES

GAINS = ("HG", "LG")
ILLUMINATION = "illumination"
GAIN = "gain"
PIXEL = "pixel"
CHARGE = "adc_sum"
CHARGE_STD = "adc_sum_std"
PEAK = "peak_adc"
PEAK_STD = "peak_adc_std"
NOISE = "adc_sum_noise"
EVENT_COUNT = "event_count"
REQUIRED_COLUMNS = (ILLUMINATION, GAIN, CHARGE, CHARGE_STD, PEAK, PEAK_STD, EVENT_COUNT)
NOISE_SIGMA = 5.0
# Peak dispersion relative to the peak below which all events reach the same (clipped) peak.
CLIPPED_PEAK_SPREAD = 1.0e-6
MIN_EVENTS = 2
# Standard errors by which the charge must fall below the saturation threshold.
ONSET_SIGMA = 3.0
DEFAULT_SATURATION_FRACTION = 0.95
# Advisory limit of pulse-timing differences: relative to the baseline, at least absolute (ns).
TIMING_RELATIVE_LIMIT = 0.1
TIMING_ABSOLUTE_LIMIT = 0.5
_DEFAULT_PIXEL = 0
_WORST_CASE_KEYS = (
    "mean_charge_max_relative_difference",
    "charge_rms_max_relative_difference",
    "saturation_onset_relative_difference",
)

_Channels = namedtuple("_Channels", "levels samples")
_Sample = namedtuple("_Sample", "mean std count peak peak_std noise timing")

# Summary key -> per-telescope metric it is the maximum of.
SUMMARY_METRICS = (
    ("max_mean_charge_relative_difference", "mean_charge_max_relative_difference"),
    ("max_charge_rms_relative_difference", "charge_rms_max_relative_difference"),
    ("max_saturation_onset_relative_difference", "saturation_onset_relative_difference"),
)


def _count_columns(table):
    """Return charge, dispersion, peak, peak dispersion and noise in ct (noise NaN if absent)."""
    columns = [u.Quantity(table[name], u.ct).value for name in (CHARGE, CHARGE_STD, PEAK, PEAK_STD)]
    if NOISE in table.colnames:
        columns.append(u.Quantity(table[NOISE], u.ct).value)
    else:
        columns.append(np.full(len(table), np.nan))
    return columns


def _has_timing(table):
    """Return True if the table has all pulse-timing columns."""
    return set(TIMING_QUANTITIES) <= set(table.colnames)


def _timing_rows(table):
    """Return the pulse timing in ns of each row (None if the table has no timing columns)."""
    if not _has_timing(table):
        return [None] * len(table)
    columns = [u.Quantity(table[name], u.ns).value for name in TIMING_QUANTITIES]
    return list(zip(*columns, strict=True))


def _channel_values(table, name, required=REQUIRED_COLUMNS):
    """Index recorded levels and finite samples separately by gain and pixel."""
    missing = [column for column in required if column not in table.colnames]
    if missing:
        raise ValueError(f"Flasher summary for {name} lacks column(s): {', '.join(missing)}.")
    has_pixels = PIXEL in table.colnames
    levels = {}
    samples = {}
    for row, mean, std, peak, peak_std, noise, timing in zip(
        table, *_count_columns(table), _timing_rows(table), strict=True
    ):
        gain = str(row[GAIN])
        count = int(row[EVENT_COUNT])
        if gain not in GAINS or count <= 0:
            continue
        level = float(row[ILLUMINATION])
        pixel = int(row[PIXEL]) if has_pixels else _DEFAULT_PIXEL
        key = (gain, pixel)
        recorded = levels.setdefault(key, set())
        if level in recorded:
            where = f" pixel {pixel}" if has_pixels else ""
            raise ValueError(
                f"Duplicate {gain}{where} rows at {level} photons in summary for {name}."
            )
        recorded.add(level)
        if np.isfinite(mean) and np.isfinite(std):
            samples.setdefault(key, {})[level] = _Sample(
                float(mean), float(std), count, float(peak), float(peak_std), float(noise), timing
            )
    return _Channels(levels, samples)


def _relative_difference(candidate, baseline):
    """Return |candidate / baseline - 1| for a positive baseline."""
    return abs(candidate - baseline) / baseline


def _relative_rms(sample):
    """Return the charge dispersion relative to the (positive) mean charge."""
    return sample.std / sample.mean


def _is_clipped(sample):
    """Return True if all events reach the same pulse peak (saturated ADC)."""
    return (
        sample.count >= MIN_EVENTS
        and np.isfinite(sample.peak)
        and sample.peak_std <= CLIPPED_PEAK_SPREAD * abs(sample.peak)
    )


def _above_noise(sample, noise):
    """Return True if the mean charge exceeds NOISE_SIGMA times the pedestal noise."""
    return sample.mean > NOISE_SIGMA * noise


def _channel_noise(channel):
    """Return the median pedestal noise of the charge of one channel (NaN if unknown)."""
    noises = [sample.noise for sample in channel.values() if np.isfinite(sample.noise)]
    return float(np.median(noises)) if noises else float("nan")


def _reference_level(channel, noise):
    """Return the lowest unclipped intensity with a mean above the noise cut, or None."""
    for level in sorted(channel):
        sample = channel[level]
        if sample.count >= MIN_EVENTS and _above_noise(sample, noise) and not _is_clipped(sample):
            return level
    return None


def _onset_for(channel, fraction, noise):
    """Return ``(onset, reference)`` for one channel of one table.

    The reference is the lowest unclipped intensity with at least ``MIN_EVENTS`` events and
    a mean charge above ``NOISE_SIGMA`` times the pedestal noise. The onset is the lowest
    intensity above the reference with a clipped peak or a charge significantly below
    ``fraction`` of the reference charge per photon (see ``_below_threshold``). Both are None
    without a reference.
    """
    reference = _reference_level(channel, noise)
    if reference is None:
        return None, None
    for level in sorted(channel):
        if level > reference and (
            _is_clipped(channel[level])
            or _below_threshold(channel[level], level, channel[reference], reference, fraction)
        ):
            return level, reference
    return None, reference


def _standard_error(sample):
    """Return the standard error of the mean charge."""
    return sample.std / np.sqrt(sample.count)


def _below_threshold(sample, level, reference_sample, reference, fraction):
    """Return True if the charge falls below the saturation threshold by ONSET_SIGMA errors.

    The threshold is ``fraction`` times the reference charge scaled to ``level``; its error
    and the error of the mean charge add in quadrature.
    """
    scale = fraction * level / reference
    deficit = scale * reference_sample.mean - sample.mean
    error = np.hypot(_standard_error(sample), scale * _standard_error(reference_sample))
    return deficit > ONSET_SIGMA * error


def _sides(condition, cand_sample, base_sample):
    """Return the sides ('candidate', 'baseline') whose sample satisfies ``condition``."""
    return [
        side
        for side, sample in (("candidate", cand_sample), ("baseline", base_sample))
        if condition(sample)
    ]


def _point_skip_reason(cand_sample, base_sample, noise):
    """Return why a paired intensity is not compared, or None when it is compared."""
    if not np.isfinite(noise):
        return "no pedestal noise in candidate"
    checks = (
        (lambda sample: sample.count < MIN_EVENTS, f"fewer than {MIN_EVENTS} events"),
        (
            lambda sample: not _above_noise(sample, noise),
            f"mean charge below {NOISE_SIGMA:g} x pedestal noise",
        ),
        (_is_clipped, "clipped peak (saturated)"),
        (lambda sample: sample.std == 0, "zero charge RMS"),
    )
    for condition, reason in checks:
        sides = _sides(condition, cand_sample, base_sample)
        if sides:
            return f"{reason} in {' and '.join(sides)}"
    return None


def _unpaired(candidate, baseline, field, paired):
    """List unpaired values from each side, sorted by value and then by side."""
    entries = [{field: value, "present_in": "candidate"} for value in candidate - paired]
    entries += [{field: value, "present_in": "baseline"} for value in baseline - paired]
    return sorted(entries, key=lambda item: (item[field], item["present_in"]))


def _skip_reason(cand_reference, base_reference):
    """Return why a channel is skipped for saturation, or None when it is compared."""
    sides = [
        side
        for side, reference in (("candidate", cand_reference), ("baseline", base_reference))
        if reference is None
    ]
    if not sides:
        return None
    return (
        f"no saturation reference (mean above {NOISE_SIGMA:g} x pedestal noise) in "
        f"{' and '.join(sides)}"
    )


def _timing_entry(candidate, baseline, level):
    """Return the timing difference of one point, or None if it is undefined on a side."""
    if not (np.isfinite(candidate) and np.isfinite(baseline)):
        return None
    limit = max(TIMING_RELATIVE_LIMIT * abs(baseline), TIMING_ABSOLUTE_LIMIT)
    difference = candidate - baseline
    return {
        "difference": float(difference),
        "limit": float(limit),
        ILLUMINATION: level,
        "exceeds_limit": bool(abs(difference) > limit),
    }


def _worst_timing(entries):
    """Return the entry with the largest difference in units of its limit, or None."""
    present = [entry for entry in entries if entry is not None]
    if not present:
        return None
    return max(present, key=lambda entry: abs(entry["difference"]) / entry["limit"])


def _compare_timing(cand, base, levels):
    """Return the worst difference per timing quantity over the compared intensities.

    None if either table has no timing columns.
    """
    if any(sample.timing is None for sample in (*cand.values(), *base.values())):
        return None
    return {
        name: _worst_timing(
            _timing_entry(cand[level].timing[index], base[level].timing[index], level)
            for level in levels
        )
        for index, name in enumerate(TIMING_QUANTITIES)
    }


def _compare_channel(cand, base, fraction):
    """Compare one gain channel of one pixel over the intensities paired in both."""
    noise = _channel_noise(cand)
    mean_differences = []
    rms_differences = []
    compared = []
    skipped_points = []
    for level in sorted(set(cand) & set(base)):
        cand_sample = cand[level]
        base_sample = base[level]
        reason = _point_skip_reason(cand_sample, base_sample, noise)
        if reason is not None:
            skipped_points.append({ILLUMINATION: level, "reason": reason})
            continue
        compared.append(level)
        mean_differences.append(_relative_difference(cand_sample.mean, base_sample.mean))
        rms_differences.append(
            _relative_difference(_relative_rms(cand_sample), _relative_rms(base_sample))
        )
    onset_candidate, cand_reference = _onset_for(cand, fraction, noise)
    onset_baseline, base_reference = _onset_for(base, fraction, noise)
    skip_reason = _skip_reason(cand_reference, base_reference)
    onset_difference = None
    if skip_reason is None and onset_candidate is not None and onset_baseline is not None:
        onset_difference = _relative_difference(onset_candidate, onset_baseline)
    return {
        "mean_charge_max_relative_difference": _max_or_none(mean_differences),
        "charge_rms_max_relative_difference": _max_or_none(rms_differences),
        "skipped_points": skipped_points,
        "saturation_reference_candidate": cand_reference,
        "saturation_reference_baseline": base_reference,
        "saturation_onset_candidate": onset_candidate,
        "saturation_onset_baseline": onset_baseline,
        "saturation_onset_relative_difference": onset_difference,
        "skip_reason": skip_reason,
        "timing": _compare_timing(cand, base, compared),
    }


def _max_or_none(values):
    """Return the maximum of the non-None values, or None if there are none."""
    present = [value for value in values if value is not None]
    return max(present) if present else None


def _worst_case(items):
    """Return the maximum over ``items`` of each relative-difference key (None if no onset)."""
    items = list(items)
    return {key: _max_or_none(item[key] for item in items) for key in _WORST_CASE_KEYS}


def _worst_pixel(pixels):
    """Return the pixel with the largest onset difference, ties to the lowest pixel ID.

    Without any onset difference, the lowest pixel ID is returned.
    """
    ordered = sorted(pixels)
    onset = {pixel: pixels[pixel]["saturation_onset_relative_difference"] for pixel in ordered}
    with_onset = [pixel for pixel in ordered if onset[pixel] is not None]
    if not with_onset:
        return ordered[0]
    return max(with_onset, key=lambda pixel: (onset[pixel], -pixel))


def _aggregate_timing(pixels):
    """Return the worst timing difference per quantity over pixels (None without timing)."""
    timings = [
        (pixel, result["timing"])
        for pixel, result in sorted(pixels.items())
        if result["timing"] is not None
    ]
    if not timings:
        return None
    return {
        name: _worst_timing(
            None if timing[name] is None else {**timing[name], PIXEL: pixel}
            for pixel, timing in timings
        )
        for name in TIMING_QUANTITIES
    }


def _aggregate_gain(pixels):
    """Aggregate the per-pixel results of one gain channel.

    The max_* differences are the maxima over pixels. The saturation reference, onset and
    skip reason are taken from the worst pixel (see ``_worst_pixel``).
    """
    worst = _worst_case(pixels.values())
    reference = pixels[_worst_pixel(pixels)]
    return {
        "mean_charge_max_relative_difference": worst["mean_charge_max_relative_difference"],
        "charge_rms_max_relative_difference": worst["charge_rms_max_relative_difference"],
        "saturation_reference_candidate": reference["saturation_reference_candidate"],
        "saturation_reference_baseline": reference["saturation_reference_baseline"],
        "saturation_onset_candidate": reference["saturation_onset_candidate"],
        "saturation_onset_baseline": reference["saturation_onset_baseline"],
        "saturation_onset_relative_difference": worst["saturation_onset_relative_difference"],
        "skip_reason": reference["skip_reason"],
        "timing": _aggregate_timing(pixels),
    }


def _skipped_points(gain, pixels, has_pixels):
    """List the skipped intensities of one gain channel over its pixels."""
    entries = []
    for pixel, result in sorted(pixels.items()):
        for point in result["skipped_points"]:
            entry = {"gain": gain, **point}
            if has_pixels:
                entry["pixel"] = pixel
            entries.append(entry)
    return entries


def _summary(telescopes):
    """Aggregate the per-telescope results into the top-level summary."""
    summary = {
        "n_telescopes": len(telescopes),
        "n_skipped_channels": sum(len(item["skipped_channels"]) for item in telescopes.values()),
        "n_skipped_points": sum(len(item["skipped_points"]) for item in telescopes.values()),
    }
    for key, metric in SUMMARY_METRICS:
        value = _max_or_none(item[metric] for item in telescopes.values())
        if value is not None:
            summary[key] = value
    return summary


def _unpaired_by_channel(cand_values, base_values, paired_levels, has_pixels):
    """Return ``(unpaired, unpaired_by_gain)`` for all (gain, pixel) keys of one telescope."""
    unpaired = []
    unpaired_by_gain = {}
    for key, paired in paired_levels.items():
        gain, pixel = key
        for entry in _unpaired(
            cand_values.levels.get(key, set()),
            base_values.levels.get(key, set()),
            ILLUMINATION,
            paired,
        ):
            if has_pixels:
                entry["pixel"] = pixel
            unpaired_by_gain.setdefault(gain, []).append(entry)
            unpaired.append({"gain": gain, **entry})
    return unpaired, unpaired_by_gain


def _assemble_channels(per_pixel, unpaired_by_gain, has_pixels):
    """Return ``(channels, skipped, skipped_points)`` from the per-pixel results of each gain."""
    channels = {}
    skipped = []
    skipped_points = []
    for gain, pixels in per_pixel.items():
        channel = _aggregate_gain(pixels)
        channel["unpaired_intensities"] = unpaired_by_gain.get(gain, [])
        channel["skipped_points"] = _skipped_points(gain, pixels, has_pixels)
        skipped_points += channel["skipped_points"]
        if has_pixels:
            channel["pixels"] = pixels
        channels[gain] = channel
        for pixel, result in sorted(pixels.items()):
            if result["skip_reason"] is not None:
                entry = {"gain": gain, "reason": result["skip_reason"]}
                if has_pixels:
                    entry["pixel"] = pixel
                skipped.append(entry)
    return channels, skipped, skipped_points


def _compare_telescope(name, candidate_table, baseline_table, fraction):
    """Compare all gain channels and pixels of one telescope and aggregate the worst case."""
    has_pixels = PIXEL in candidate_table.colnames or PIXEL in baseline_table.colnames
    cand_values = _channel_values(candidate_table, f"candidate {name}", (*REQUIRED_COLUMNS, NOISE))
    base_values = _channel_values(baseline_table, f"baseline {name}")
    keys = sorted(set(cand_values.levels) | set(base_values.levels))
    paired_levels = {
        key: cand_values.samples.get(key, {}).keys() & base_values.samples.get(key, {}).keys()
        for key in keys
    }
    paired = [key for key, levels in paired_levels.items() if levels]
    if not paired:
        raise ValueError(f"No paired flasher intensities for telescope {name}.")

    unpaired, unpaired_by_gain = _unpaired_by_channel(
        cand_values, base_values, paired_levels, has_pixels
    )
    per_pixel = {}
    for gain, pixel in paired:
        per_pixel.setdefault(gain, {})[pixel] = _compare_channel(
            cand_values.samples[(gain, pixel)], base_values.samples[(gain, pixel)], fraction
        )
    channels, skipped, skipped_points = _assemble_channels(per_pixel, unpaired_by_gain, has_pixels)

    return {
        **_worst_case(channels.values()),
        "unpaired_intensities": unpaired,
        "skipped_channels": skipped,
        "skipped_points": skipped_points,
        "channels": channels,
    }


def compare_flasher_response(
    candidate_tables, baseline_tables, saturation_fraction=DEFAULT_SATURATION_FRACTION
):
    """Compare candidate and baseline flasher response summaries per telescope and gain.

    Charge is the mean ``adc_sum`` per intensity and its dispersion is ``adc_sum_std``.
    Intensities are paired by ``illumination`` within each pixel and gain channel. Tables
    without a ``pixel`` column are treated as pixel 0.

    Per telescope and gain, the ``max_*`` relative differences are the maxima over pixels.
    The onset difference of a gain is the maximum over its pixels; the onset values,
    reference and skip reason of a gain are those of the worst pixel (largest onset
    difference, ties to the lowest pixel ID). A pixel present in only one table is reported
    under ``unpaired_intensities``.

    Point selection: a paired intensity enters the charge comparison only if it passes the
    noise cut (mean charge above 5 times ``adc_sum_noise`` of the candidate), has at least two
    events and a non-zero ``adc_sum_std``, and has no clipped peak on either side; otherwise it
    is listed under ``skipped_points`` with the reason.

    Pulse timing (advisory): at the compared intensities, the difference candidate minus
    baseline of each timing quantity is flagged if it exceeds the larger of 10 % of the
    baseline value and 0.5 ns. Intensities where the quantity is undefined on a side are
    not used.

    Saturation reference: per telescope, gain and pixel, the reference is the lowest
    unclipped intensity with at least two events that passes the noise cut. The onset is the
    lowest intensity above it with a clipped peak or a charge more than 3 standard errors below
    ``saturation_fraction`` times the reference charge per photon. A channel without a reference
    on either side is listed under ``skipped_channels`` and has no saturation onset; its charge
    comparison is still reported.

    Parameters
    ----------
    candidate_tables : dict[str, astropy.table.Table]
        Candidate flasher response summary per telescope name.
    baseline_tables : dict[str, astropy.table.Table]
        Baseline flasher response summary per telescope name.
    saturation_fraction : float
        Charge per photon below this fraction of its value at the reference intensity marks
        saturation onset. Must be between 0 and 1 (exclusive).

    Returns
    -------
    dict
        ``{"telescopes": {...}, "unpaired_telescopes": [...], "summary": {...}}``.

        Per telescope: ``mean_charge_max_relative_difference`` and
        ``charge_rms_max_relative_difference`` (worst case over gains, pixels and compared
        intensities; None if no intensity is compared),
        ``saturation_onset_relative_difference`` (worst case over gains and pixels with an
        onset on both sides; None if none has one), ``unpaired_intensities`` (dicts with
        ``gain``, ``illumination``, ``present_in`` and ``pixel`` if the table has a pixel
        column), ``skipped_channels`` (dicts with ``gain``, ``reason`` and ``pixel`` if the
        table has a pixel column), ``skipped_points`` (dicts with ``gain``, ``illumination``,
        ``reason`` and ``pixel`` if the table has a pixel column), and ``channels`` with the
        metrics per gain, including ``skipped_points`` of the gain,
        ``saturation_reference_candidate/baseline``, ``saturation_onset_candidate/baseline``
        and ``skip_reason`` (see the pixel rules above) and ``pixels`` (per-pixel results
        keyed by pixel ID) when the table has a pixel column.

        ``channels[gain]["timing"]`` is None if a table lacks the timing columns. Otherwise it
        maps each timing quantity to None (no comparable intensity) or to the point with the
        largest difference relative to its limit: ``difference`` (ns), ``limit`` (ns),
        ``illumination``, ``exceeds_limit`` and ``pixel``.

        ``unpaired_telescopes`` lists dicts with ``telescope`` and ``present_in``.

        ``summary``: ``n_telescopes``, ``n_skipped_channels`` (number of skipped gain and
        pixel combinations), ``n_skipped_points``, and the maxima over telescopes with a value:
        ``max_mean_charge_relative_difference``, ``max_charge_rms_relative_difference`` and
        ``max_saturation_onset_relative_difference`` (the last key is omitted when no
        telescope has an onset on both sides).

    Raises
    ------
    ValueError
        If the saturation fraction is invalid, no telescope is present in both sets, a
        summary lacks required columns (``adc_sum_noise`` is required in the candidate), or a
        telescope has no paired intensity in any gain and pixel.
    """
    if not 0.0 < saturation_fraction < 1.0:
        raise ValueError("saturation_fraction must be between 0 and 1 (exclusive).")
    common = sorted(set(candidate_tables) & set(baseline_tables))
    if not common:
        raise ValueError("No telescope is present in both candidate and baseline summaries.")
    telescopes = {
        name: _compare_telescope(
            name, candidate_tables[name], baseline_tables[name], saturation_fraction
        )
        for name in common
    }
    return {
        "telescopes": telescopes,
        "unpaired_telescopes": _unpaired(
            set(candidate_tables), set(baseline_tables), "telescope", set(common)
        ),
        "summary": _summary(telescopes),
    }
