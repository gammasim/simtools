"""Extract independent run samples from site production products."""

import logging
import math
import re
from statistics import mean, stdev

import astropy.units as u
import h5py
from astropy.table import Table

from simtools.production_configuration.production_file_selection import (
    reject_missing_runs,
    select_file_groups,
)
from simtools.utils.names import validate_site_name

_logger = logging.getLogger(__name__)
MINIMUM_NSB_RATE = 100 * u.Hz
_RATIO = "unpaired_ratio"


def extract_samples(baseline, candidate, margins=None):
    """Return baseline and candidate samples from two site derived directories.

    Pool triggers over each run's full energy range. Retain separate samples for
    each pointing, energy range and exposure. Gate NSB thresholds on baseline rate.

    Parameters
    ----------
    baseline, candidate : pathlib.Path
        Site derived directories with bias curves or a sibling gamma production.
    margins : dict, optional
        Select observables using the configured test names. Omit to read all products.

    Returns
    -------
    tuple of dict
        Reference and candidate samples grouped by site and observable.
    """
    site = validate_site_name(baseline.parent.name)
    if validate_site_name(candidate.parent.name) != site:
        raise ValueError(f"Different sites for equivalence: {baseline} and {candidate}.")
    reference, current = {}, {}
    observables = {name.partition("/")[0] for name in margins or ()}
    if not margins or observables.intersection({"triggered_count_ratio", "trigger_probability"}):
        reference = _gamma_samples(baseline.parent / "gamma", site)
        current = _gamma_samples(candidate.parent / "gamma", site)
    if not margins or "nsb_bias_rate" in observables:
        _add_nsb_samples(baseline, candidate, reference, current)
    return {site: _selected(reference, margins)}, {site: _selected(current, margins)}


def _selected(samples, margins):
    """Match explicit groups or all groups for an observable."""
    return {
        name: sample
        for name, sample in samples.items()
        if not margins or name in margins or name.partition("/")[0] in margins
    }


def _add_nsb_samples(baseline, candidate, reference, current):
    """Apply the reference threshold cut to both sides.

    Only thresholds of telescopes on both sides are compared: baseline thresholds that the
    candidate did not simulate (also of telescopes it did not simulate) are skipped, so a
    candidate may scan a subset of the baseline thresholds and telescopes. Candidate thresholds
    of a telescope without any baseline NSB data are skipped as well.
    """
    reference_rates = _nsb_samples(baseline)
    current_rates = _nsb_samples(candidate)
    reference_telescopes = {name.split("/")[1] for name in reference_rates}
    skipped = sorted(reference_rates.keys() - current_rates.keys())
    if skipped:
        _logger.info(f"Skipping {len(skipped)} baseline-only NSB thresholds: {skipped}")
    unmatched = sorted(
        name
        for name in current_rates.keys() - reference_rates.keys()
        if name.split("/")[1] not in reference_telescopes
    )
    if unmatched:
        _logger.info(f"Skipping {len(unmatched)} candidate-only NSB thresholds: {unmatched}")
    for name in (reference_rates.keys() | current_rates.keys()) - set(skipped) - set(unmatched):
        if name in reference_rates:
            values = reference_rates[name]
            if mean(values) * u.Hz < MINIMUM_NSB_RATE:
                continue
            reference[name] = {"method": _RATIO, "values": values}
        if name in current_rates:
            current[name] = {"method": _RATIO, "values": current_rates[name]}


def _nsb_samples(directory):
    """Convert each run's trigger count to Hz using the common per-run exposure."""
    samples = {}
    for path in sorted(directory.glob("bias_curves/*/nsb_rates.ecsv")):
        table = Table.read(path, format="ascii.ecsv")
        runs = [name for name in table.colnames if name.startswith("run") and name[3:].isdigit()]
        for row in table:
            name = f"nsb_bias_rate/{path.parent.name}/{row['threshold']}"
            if name in samples:
                raise ValueError(f"Duplicate NSB threshold for {name} in {path}.")
            samples[name] = _row_rates(row, runs, f"{name} in {path}")
    if not samples:
        raise ValueError(f"No NSB run tables under {directory}/bias_curves.")
    return samples


def _row_rates(row, runs, label):
    """Return the rates of the runs in one NSB table row, assuming equal exposures.

    Runs without a count (NaN) did not scan the threshold. The table holds no per-run
    exposure, so rows that are inconsistent with equal exposures are rejected.
    """
    duration = float(row["Time (s)"])
    counts = [float(row[run]) for run in runs if not math.isnan(float(row[run]))]
    if not counts or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid NSB exposure for {label}.")
    rates = [count * len(counts) / duration for count in counts]
    if any(rate < 0 for rate in rates) or not math.isclose(mean(rates), row["Rate (Hz)"]):
        raise ValueError(f"Inconsistent per-run counts for {label}.")
    if not _has_equal_exposures(row, rates, duration):
        raise ValueError(f"Cannot establish equal per-run exposure for {label}.")
    return rates


def _has_equal_exposures(row, rates, duration):
    """Check a row against the event total and rate error expected for equal exposures.

    The NSB table error is the larger of the exposure-weighted standard error of the run
    rates and the Poisson error of the total count.
    """
    scatter = stdev(rates) / math.sqrt(len(rates)) if len(rates) > 1 else 0.0
    poisson = math.sqrt(mean(rates) / duration)
    return row["Out of"] % len(rates) == 0 and math.isclose(
        max(scatter, poisson), row["Error (Hz)"]
    )


def _gamma_samples(directory, site):
    """Read validated gamma manifests and keep one observation per run.

    Without the job grid of the production, missing runs are detected between the first and
    last run of each configuration group only.
    """
    selection = select_file_groups(
        directory,
        selections=["configuration.primary=gamma", f"configuration.site={site}"],
    )
    reject_missing_runs(selection)
    groups = selection["groups"]
    if not groups:
        raise ValueError(f"No gamma run products for {site} in {directory}.")
    samples = {}
    for group in groups:
        label = _group_label(group.configuration)
        count = f"triggered_count_ratio/{label}"
        if count in samples:
            raise ValueError(f"Ambiguous gamma configurations for {label} in {directory}.")
        runs = [_run_counts(paths) for paths in group.files_by_run_number.values()]
        samples[count] = {"method": _RATIO, "values": [number for number, _ in runs]}
        samples[f"trigger_probability/{label}"] = {
            "method": "unpaired_difference",
            "values": [number / total for number, total in runs],
        }
    return samples


def _group_label(config):
    """Normalize physical coordinates so equivalent units match across releases."""
    coordinates = []
    for key, unit in (
        ("energy_min", u.TeV),
        ("energy_max", u.TeV),
        ("zenith_angle", u.deg),
        ("azimuth_angle", u.deg),
    ):
        value = u.Quantity(**config[key]).to_value(unit)
        coordinates.append(f"{value:.12g}{unit}")
    return "/".join([*coordinates, f"{config['showers_per_run']}x{config['cores_per_shower']}"])


def _run_counts(paths):
    """Count stereo triggers and simulated events across all files of a run."""
    triggered = total = 0
    for path in paths:
        with h5py.File(path, "r") as data:
            total += sum(len(data[key]) for key in data if re.fullmatch(r"SHOWERS(_\d+)?", key))
            triggered += sum(
                len(set(names.split(b",")) - {b""}) >= 2
                for key in data
                if re.fullmatch(r"TRIGGERS(_\d+)?", key)
                for names in data[key]["telescope_list"]
            )
    if total == 0 or triggered > total:
        raise ValueError(f"Invalid gamma run counts ({triggered}/{total}) in {paths}.")
    return triggered, total
