"""Compare and report equivalence samples."""

from pathlib import Path

from simtools.io import ascii_handler
from simtools.science_tests import equivalence_report
from simtools.visualization import plot_science_comparison as plots

_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_BASELINE_LABEL = "baseline_label"
_CANDIDATE_LABEL = "candidate_label"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"
_SUMMARY = "summary"


def compare(args, tolerances, result, pdf_pages):
    """Evaluate equivalence of candidate and reference samples per site and test."""
    comparison = equivalence_report.build_equivalence_comparison(
        _read_samples(Path(args[_BASELINE_PATH])),
        _read_samples(Path(args[_CANDIDATE_PATH])),
        tolerances,
    )
    result[_COMPARISONS] = comparison["comparisons"]
    result[_DIAGNOSTICS].extend(comparison["diagnostics"])
    result[_SUMMARY] = comparison["summary"]
    plots.plot_verdict_table(comparison, (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL]), pdf_pages)

    return bool(result[_COMPARISONS])


def _read_samples(path):
    """Return ``{site: {test: [floats]}}`` from a YAML or JSON file."""
    samples = ascii_handler.collect_data_from_file(path)
    if not isinstance(samples, dict) or not all(
        isinstance(tests, dict) for tests in samples.values()
    ):
        raise ValueError(f"Samples in {path} must map site names to {{test: [floats]}} mappings.")
    result = {}
    for site, tests in samples.items():
        result[site] = {}
        for test, values in tests.items():
            if values is not None and not isinstance(values, list):
                raise ValueError(f"Samples in {path} for {site} {test} must be a list.")
            try:
                result[site][test] = [float(value) for value in values or []]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Samples in {path} for {site} {test} must be numeric.") from exc
    return result
