"""Compare and report equivalence samples."""

from pathlib import Path

from simtools.io import ascii_handler
from simtools.science_tests import comparison_io, equivalence_report, equivalence_samples
from simtools.visualization import plot_science_comparison as plots

_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_BASELINE_LABEL = "baseline_label"
_CANDIDATE_LABEL = "candidate_label"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"
_STATUS = "status"
_SUMMARY = "summary"


def compare(args, tolerances, result, pdf_pages):
    """Evaluate equivalence of candidate and reference samples per site and test."""
    baseline = Path(args[_BASELINE_PATH])
    candidate = Path(args[_CANDIDATE_PATH])
    if baseline.is_dir() or candidate.is_dir():
        reference, current = equivalence_samples.extract_samples(baseline, candidate, tolerances)
        if not _has_pairs(reference, current):
            result[_STATUS] = comparison_io.NO_REFERENCE
            result[_DIAGNOSTICS].append("No reference and candidate samples to compare.")
            return False
    else:
        reference, current = _read_samples(baseline), _read_samples(candidate)
    comparison = equivalence_report.build_equivalence_comparison(reference, current, tolerances)
    result[_COMPARISONS] = comparison["comparisons"]
    result[_DIAGNOSTICS].extend(comparison["diagnostics"])
    result[_SUMMARY] = comparison["summary"]
    plots.plot_verdict_table(comparison, (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL]), pdf_pages)

    return bool(result[_COMPARISONS])


def _has_pairs(reference, current):
    """Return whether any site and test has samples on both sides."""
    return any(
        bool(tests.keys() & current.get(site, {}).keys()) for site, tests in reference.items()
    )


def _read_samples(path):
    """Return samples by site and test from a YAML or JSON file."""
    samples = ascii_handler.collect_data_from_file(path)
    if not isinstance(samples, dict) or not all(
        isinstance(tests, dict) for tests in samples.values()
    ):
        raise ValueError(f"Samples in {path} must map site names to {{test: [floats]}} mappings.")
    return {
        site: {test: _sample(values, f"{path} for {site} {test}") for test, values in tests.items()}
        for site, tests in samples.items()
    }


def _sample(sample, label):
    """Read paired values or an independent sample with its comparison method."""
    values = sample.get("values") if isinstance(sample, dict) else sample
    if values is not None and not isinstance(values, list):
        raise ValueError(
            f"Samples must map site names to test mappings. Values in {label} must be a list."
        )
    try:
        numbers = [float(value) for value in values or []]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Samples in {label} must be numeric.") from exc
    if isinstance(sample, dict):
        return {"method": sample.get("method"), "values": numbers}
    return numbers
