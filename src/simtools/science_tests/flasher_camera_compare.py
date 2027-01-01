"""Compare the camera-wide flasher response of a candidate with a baseline (advisory).

Inputs are the ``flasher_camera_summary.ecsv`` tables of the flasher scan and, if present, of
the single-pe scan (see ``simtools.camera.flasher_camera_response``), paired by illumination
and gain. A difference is flagged if it exceeds its limit and ``SIGMA`` times its statistical
error; a difference without an estimable error is reported but never flagged. The limits are
provisional and never fail a test.

Charges, their resolution and the pixel spread are conditional on the trigger and are compared
only where all events of both sides triggered, the mean charge exceeds ``NOISE_SIGMA`` times the
pedestal noise and the charge is not clipped (for the gain-switched charge: in the channel in
use). High-gain charges per photoelectron are compared at the single-pe intensities, also only
where all events triggered, but without the noise cut.
"""

from pathlib import Path

import numpy as np
from astropy.table import Table

from simtools.camera.flasher_camera_response import SUMMARY_FILE

SINGLE_PE_DIRECTORY = "flasher_response.single_pe"
NOISE_SIGMA = 5.0
SIGMA = 3.0
# Relative differences, and absolute differences for the two fractions.
LIMITS = {
    "charge": 0.01,
    "resolution": 0.03,
    "pixel_spread": 0.05,
    "charge_per_pe": 0.01,
    "trigger_fraction": 0.02,
    "saturated_fraction": 0.02,
}


def compare_camera_directories(candidate_path, baseline_path, telescopes=None):
    """
    Compare the camera summaries of the flasher and single-pe scans of two releases.

    Parameters
    ----------
    candidate_path, baseline_path : path-like
        ``flasher_response.scan`` runner directories with one directory per telescope. The
        single-pe summaries are read from the sibling ``flasher_response.single_pe``.
    telescopes : list of str, optional
        Telescopes to compare (all when none are given).

    Returns
    -------
    dict
        ``{telescope: {"status": ..., "metrics": {...}}}``. The status is ``compared`` or
        ``no_reference`` (a side without camera summary or without comparable points).
    """
    candidate = _read_summaries(candidate_path, telescopes)
    baseline = _read_summaries(baseline_path, telescopes)
    result = {}
    for name in sorted(set(candidate) | set(baseline)):
        metrics = {}
        if name in candidate and name in baseline:
            metrics = compare_camera_response(candidate[name], baseline[name])
        status = "compared" if metrics else "no_reference"
        result[name] = {"status": status, "metrics": metrics}
    return result


def _read_summaries(path, telescopes):
    """Return ``{telescope: {(illumination, gain): row}}`` of both scans."""
    path = Path(path)
    summaries = {}
    for directory in (path, path.parent / SINGLE_PE_DIRECTORY):
        for file in sorted(directory.glob(f"*/{SUMMARY_FILE}")):
            name = file.parent.name
            if telescopes and name not in telescopes:
                continue
            table = Table.read(file, format="ascii.ecsv")
            rows = summaries.setdefault(name, {})
            for row in table:
                values = {column: row[column] for column in table.colnames}
                rows.setdefault((float(row["illumination"]), str(row["gain"])), values)
    return summaries


def compare_camera_response(candidate, baseline):
    """
    Return the largest difference of each camera quantity over the paired rows.

    Parameters
    ----------
    candidate, baseline : dict
        Summary row per ``(illumination, gain)``.

    Returns
    -------
    dict
        Per quantity with comparable points: ``value``, ``limit``, ``illumination``,
        ``gain``, ``exceeds_limit`` and ``n_exceeding``.
    """
    points = {}
    for key in sorted(set(candidate) & set(baseline)):
        for quantity, value, error in _differences(candidate[key], baseline[key], key[1]):
            if np.isfinite(value):
                points.setdefault(quantity, []).append((abs(value), error, key))
    return {quantity: _worst(quantity, entries) for quantity, entries in points.items()}


def _worst(quantity, entries):
    """Return the metric entry of the worst point; flagged points come first."""
    limit = LIMITS[quantity]
    # A point without a statistical error cannot be classified as significant.
    flagged = [
        value > limit and np.isfinite(error) and value > SIGMA * error
        for value, error, _key in entries
    ]
    value, _error, key = max(
        (entry for entry, flag in zip(entries, flagged) if flag or not any(flagged)),
        key=lambda entry: entry[0],
    )
    return {
        "value": float(value),
        "limit": limit,
        "illumination": key[0],
        "gain": key[1],
        "exceeds_limit": any(flagged),
        "n_exceeding": int(sum(flagged)),
    }


def _differences(candidate, baseline, gain):
    """Yield ``(quantity, difference, statistical error)`` of one paired row."""
    sides = (candidate, baseline)
    if gain == "HG":
        # The trigger does not depend on the gain; saturation is that of the high gain.
        yield _fraction_difference("trigger_fraction", *sides, "expected_events")
        # Pixels of an event are correlated: the events are the independent samples.
        yield _fraction_difference("saturated_fraction", *sides, "triggered_events")
    if not all(row["trigger_fraction"] == 1 for row in sides):
        # The recorded events are trigger-selected; their charges are biased.
        return
    error = _charge_error(sides)
    if all(np.isfinite(row["charge_per_pe"]) for row in sides):
        # At the single-pe intensities the low-gain signal is far below its noise.
        if gain == "HG":
            yield "charge_per_pe", _relative(candidate, baseline, "charge_per_pe"), error
        return
    if not all(_is_unbiased(row) for row in sides):
        return
    yield "charge", _relative(candidate, baseline, "charge"), error
    yield "resolution", _relative(candidate, baseline, "resolution"), _resolution_error(sides)
    yield "pixel_spread", _relative(candidate, baseline, "pixel_spread"), _spread_error(sides)


def _charge_error(rows):
    """Return the statistical error of the relative charge difference (NaN if undefined)."""
    if not all(row["triggered_events"] > 1 and np.isfinite(row["resolution"]) for row in rows):
        return float("nan")
    return float(np.sqrt(sum(row["resolution"] ** 2 / row["triggered_events"] for row in rows)))


def _resolution_error(rows):
    """Return the error of the relative resolution difference (Gaussian sampling of the events)."""
    degrees = [max(row["triggered_events"] - 1, 1) for row in rows]
    return float(np.sqrt(sum(0.5 / value for value in degrees)))


def _spread_error(rows):
    """
    Return the error of the relative pixel-spread difference (NaN if undefined).

    The spread is the standard deviation of the pixel means, sampled from the pixels of each
    side (Gaussian approximation, independent simulated pixel responses).
    """
    pixels = [row.get("pixels", float("nan")) for row in rows]
    if not all(np.isfinite(value) and value > 1 for value in pixels):
        return float("nan")
    return float(np.sqrt(sum(0.5 / (value - 1) for value in pixels)))


def _is_unbiased(row):
    """Return True if the charge is above noise and not clipped (all events triggered)."""
    return bool(
        row["trigger_fraction"] == 1
        and row["charge"] > NOISE_SIGMA * row["charge_noise"]
        and not row["saturated_fraction"] > 0
    )


def _relative(candidate, baseline, name):
    """Return ``candidate / baseline - 1`` (NaN for a non-positive baseline)."""
    if baseline[name] > 0:
        return candidate[name] / baseline[name] - 1.0
    return float("nan")


def _fraction_difference(name, candidate, baseline, events):
    """Return the difference of two fractions with its binomial error (NaN if undefined)."""
    rows = (candidate, baseline)
    if not all(row[events] > 0 for row in rows):
        return name, float("nan"), float("nan")
    error = np.sqrt(sum(row[name] * (1 - row[name]) / row[events] for row in rows))
    return name, candidate[name] - baseline[name], float(error)
