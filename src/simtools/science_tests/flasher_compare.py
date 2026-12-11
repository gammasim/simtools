"""Compare candidate and baseline flasher response summaries for acceptance.

Inputs are the ``flasher_response_summary.ecsv`` tables written per telescope by the
flasher scan (``summarize_response``). Each input is a mapping from telescope name to
its summary ``astropy.table.Table`` with the columns:

- ``illumination`` : flasher intensity in photons (the pairing key)
- ``gain`` : ``HG`` or ``LG``; rows with other values (``none``, unrecorded levels) are ignored
- ``adc_sum`` : mean integrated charge per intensity in ct (the charge)
- ``adc_sum_std`` : population standard deviation of the charge in ct
- ``event_count`` : number of events; rows with no events are ignored
- ``pixel`` : optional pixel ID; without this column all rows belong to pixel 0

Rows with a non-finite charge or dispersion are ignored as well and count as unpaired.
Intensities are paired per pixel and gain; a pixel present in only one table is unpaired.
"""

import json
from collections import namedtuple
from pathlib import Path

import numpy as np

GAINS = ("HG", "LG")
ILLUMINATION = "illumination"
GAIN = "gain"
PIXEL = "pixel"
CHARGE = "adc_sum"
CHARGE_STD = "adc_sum_std"
EVENT_COUNT = "event_count"
REQUIRED_COLUMNS = (ILLUMINATION, GAIN, CHARGE, CHARGE_STD, EVENT_COUNT)
REFERENCE_SIGMA = 5.0
DEFAULT_SATURATION_FRACTION = 0.95
_ENCODING = "utf-8"
_DEFAULT_PIXEL = 0
_WORST_CASE_KEYS = (
    "mean_charge_max_relative_difference",
    "charge_rms_max_relative_difference",
    "saturation_onset_relative_difference",
)

_Sample = namedtuple("_Sample", "mean std count")

# Summary key -> per-telescope metric it is the maximum of.
SUMMARY_METRICS = (
    ("max_mean_charge_relative_difference", "mean_charge_max_relative_difference"),
    ("max_charge_rms_relative_difference", "charge_rms_max_relative_difference"),
    ("max_saturation_onset_relative_difference", "saturation_onset_relative_difference"),
)


def _channel_values(table, name):
    """Return ``{(gain, pixel): {illumination: _Sample}}`` for valid rows of one table."""
    missing = [column for column in REQUIRED_COLUMNS if column not in table.colnames]
    if missing:
        raise ValueError(f"Flasher summary for {name} lacks column(s): {', '.join(missing)}.")
    has_pixels = PIXEL in table.colnames
    values = {}
    for row in table:
        gain = str(row[GAIN])
        mean = float(row[CHARGE])
        std = float(row[CHARGE_STD])
        count = int(row[EVENT_COUNT])
        if gain not in GAINS or count <= 0 or not (np.isfinite(mean) and np.isfinite(std)):
            continue
        level = float(row[ILLUMINATION])
        pixel = int(row[PIXEL]) if has_pixels else _DEFAULT_PIXEL
        channel = values.setdefault((gain, pixel), {})
        if level in channel:
            where = f" pixel {pixel}" if has_pixels else ""
            raise ValueError(
                f"Duplicate {gain}{where} rows at {level} photons in summary for {name}."
            )
        channel[level] = _Sample(mean, std, count)
    return values


def _relative_difference(candidate, baseline, quantity, label):
    """Return |candidate / baseline - 1| for a quantity with a non-zero baseline."""
    if not baseline or not np.isfinite(baseline):
        raise ValueError(f"Baseline {quantity} is zero or invalid for {label}; cannot compare.")
    return abs(candidate - baseline) / abs(baseline)


def _relative_rms(sample, label):
    """Return the charge dispersion relative to the magnitude of the mean charge."""
    if sample.mean == 0:
        raise ValueError(f"Zero mean charge for {label}; RMS undefined.")
    return sample.std / abs(sample.mean)


def _reference_level(channel):
    """Return the lowest intensity whose mean exceeds REFERENCE_SIGMA standard errors, or None."""
    for level in sorted(channel):
        sample = channel[level]
        if sample.mean > REFERENCE_SIGMA * sample.std / np.sqrt(sample.count):
            return level
    return None


def _onset_for(channel, fraction):
    """Return ``(onset, reference)`` for one channel of one table.

    The reference is the lowest intensity exceeding REFERENCE_SIGMA standard errors. The
    onset is the lowest intensity at or above the reference where the charge per photon
    drops below ``fraction`` of its value at the reference. Both are None without a reference.
    """
    reference = _reference_level(channel)
    if reference is None:
        return None, None
    reference_per_photon = channel[reference].mean / reference
    for level in sorted(channel):
        if level >= reference and channel[level].mean / level < fraction * reference_per_photon:
            return level, reference
    return None, reference


def _one_sided(candidate, baseline, field):
    """List values present in only one of two sets, sorted by value and then by side."""
    entries = [{field: value, "present_in": "candidate"} for value in candidate - baseline]
    entries += [{field: value, "present_in": "baseline"} for value in baseline - candidate]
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
        f"no saturation reference (mean above {REFERENCE_SIGMA:g} standard errors) in "
        f"{' and '.join(sides)}"
    )


def _compare_channel(cand, base, fraction, label):
    """Compare one gain channel of one pixel over the intensities paired in both."""
    mean_differences = []
    rms_differences = []
    for level in sorted(set(cand) & set(base)):
        cand_sample = cand[level]
        base_sample = base[level]
        point = f"{label} {level}"
        mean_differences.append(
            _relative_difference(cand_sample.mean, base_sample.mean, "mean charge", point)
        )
        rms_differences.append(
            _relative_difference(
                _relative_rms(cand_sample, point),
                _relative_rms(base_sample, point),
                "relative RMS",
                point,
            )
        )
    onset_candidate, cand_reference = _onset_for(cand, fraction)
    onset_baseline, base_reference = _onset_for(base, fraction)
    skip_reason = _skip_reason(cand_reference, base_reference)
    onset_difference = None
    if skip_reason is None and onset_candidate is not None and onset_baseline is not None:
        onset_difference = _relative_difference(
            onset_candidate, onset_baseline, "saturation onset", label
        )
    return {
        "mean_charge_max_relative_difference": max(mean_differences),
        "charge_rms_max_relative_difference": max(rms_differences),
        "saturation_reference_candidate": cand_reference,
        "saturation_reference_baseline": base_reference,
        "saturation_onset_candidate": onset_candidate,
        "saturation_onset_baseline": onset_baseline,
        "saturation_onset_relative_difference": onset_difference,
        "skip_reason": skip_reason,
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
    }


def _summary(telescopes):
    """Aggregate the per-telescope results into the top-level summary."""
    summary = {
        "n_telescopes": len(telescopes),
        "n_skipped_channels": sum(len(item["skipped_channels"]) for item in telescopes.values()),
    }
    for key, metric in SUMMARY_METRICS:
        value = _max_or_none(item[metric] for item in telescopes.values())
        if value is not None:
            summary[key] = value
    return summary


def _unpaired_by_channel(cand_values, base_values, keys, has_pixels):
    """Return ``(unpaired, unpaired_by_gain)`` for all (gain, pixel) keys of one telescope."""
    unpaired = []
    unpaired_by_gain = {}
    for gain, pixel in keys:
        cand_levels = set(cand_values.get((gain, pixel), {}))
        base_levels = set(base_values.get((gain, pixel), {}))
        for entry in _one_sided(cand_levels, base_levels, ILLUMINATION):
            if has_pixels:
                entry["pixel"] = pixel
            unpaired_by_gain.setdefault(gain, []).append(entry)
            unpaired.append({"gain": gain, **entry})
    return unpaired, unpaired_by_gain


def _assemble_channels(per_pixel, unpaired_by_gain, has_pixels):
    """Return ``(channels, skipped)`` from the per-pixel results of each gain."""
    channels = {}
    skipped = []
    for gain, pixels in per_pixel.items():
        channel = _aggregate_gain(pixels)
        channel["unpaired_intensities"] = unpaired_by_gain.get(gain, [])
        if has_pixels:
            channel["pixels"] = pixels
        channels[gain] = channel
        for pixel, result in sorted(pixels.items()):
            if result["skip_reason"] is not None:
                entry = {"gain": gain, "reason": result["skip_reason"]}
                if has_pixels:
                    entry["pixel"] = pixel
                skipped.append(entry)
    return channels, skipped


def _compare_telescope(name, candidate_table, baseline_table, fraction):
    """Compare all gain channels and pixels of one telescope and aggregate the worst case."""
    has_pixels = PIXEL in candidate_table.colnames or PIXEL in baseline_table.colnames
    cand_values = _channel_values(candidate_table, f"candidate {name}")
    base_values = _channel_values(baseline_table, f"baseline {name}")
    keys = sorted(set(cand_values) | set(base_values))
    paired = [key for key in keys if set(cand_values.get(key, {})) & set(base_values.get(key, {}))]
    if not paired:
        raise ValueError(f"No paired flasher intensities for telescope {name}.")

    unpaired, unpaired_by_gain = _unpaired_by_channel(cand_values, base_values, keys, has_pixels)
    per_pixel = {}
    for gain, pixel in paired:
        label = f"{name} {gain} pixel {pixel}" if has_pixels else f"{name} {gain}"
        per_pixel.setdefault(gain, {})[pixel] = _compare_channel(
            cand_values[(gain, pixel)], base_values[(gain, pixel)], fraction, label
        )
    channels, skipped = _assemble_channels(per_pixel, unpaired_by_gain, has_pixels)

    return {
        **_worst_case(channels.values()),
        "unpaired_intensities": unpaired,
        "skipped_channels": skipped,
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

    Saturation reference: per telescope, gain and pixel, the reference is the lowest
    intensity whose mean charge exceeds 5 standard errors (``adc_sum_std / sqrt(event_count)``).
    Intensities below the reference are not used for the onset. A channel without a valid
    reference on either side is listed under ``skipped_channels`` and has no saturation onset;
    its charge comparison is still reported.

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
        ``charge_rms_max_relative_difference`` (worst case over gains and pixels),
        ``saturation_onset_relative_difference`` (worst case over gains and pixels with an
        onset on both sides; None if none has one), ``unpaired_intensities`` (dicts with
        ``gain``, ``illumination``, ``present_in`` and ``pixel`` if the table has a pixel
        column), ``skipped_channels`` (dicts with ``gain``, ``reason`` and ``pixel`` if the
        table has a pixel column), and ``channels`` with the metrics per gain, including
        ``saturation_reference_candidate/baseline``, ``saturation_onset_candidate/baseline``
        and ``skip_reason`` (see the pixel rules above) and ``pixels`` (per-pixel results
        keyed by pixel ID) when the table has a pixel column.

        ``unpaired_telescopes`` lists dicts with ``telescope`` and ``present_in``.

        ``summary``: ``n_telescopes``, ``n_skipped_channels`` (number of skipped gain and
        pixel combinations), and the maxima over telescopes with a value:
        ``max_mean_charge_relative_difference``, ``max_charge_rms_relative_difference`` and
        ``max_saturation_onset_relative_difference`` (the last key is omitted when no
        telescope has an onset on both sides).

    Raises
    ------
    ValueError
        If the saturation fraction is invalid, no telescope is present in both sets, a
        summary lacks required columns, or a telescope has no paired intensity in any gain
        and pixel.
    """
    if not 0 < saturation_fraction < 1:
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
        "unpaired_telescopes": _one_sided(set(candidate_tables), set(baseline_tables), "telescope"),
        "summary": _summary(telescopes),
    }


def write_flasher_comparison(result, path):
    """Write a flasher comparison result as JSON for the acceptance metric format.

    Acceptance keys then resolve as ``telescopes.<name>.<metric>`` or ``summary.<metric>``,
    for example ``telescopes.LSTN-01.mean_charge_max_relative_difference`` and
    ``summary.max_mean_charge_relative_difference``.

    Parameters
    ----------
    result : dict
        Output of ``compare_flasher_response``.
    path : pathlib.Path or str
        Output JSON file.

    Returns
    -------
    pathlib.Path
        Written file.
    """
    path = Path(path)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding=_ENCODING)
    return path
