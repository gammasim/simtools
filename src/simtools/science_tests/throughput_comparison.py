"""Compare and report telescope-throughput results."""

from simtools.science_tests import telescope_throughput as throughput
from simtools.visualization import plot_science_comparison as plots

_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_BASELINE_LABEL = "baseline_label"
_CANDIDATE_LABEL = "candidate_label"
_TELESCOPES = "telescopes"
_COMPARE_BY = "compare_by"
_REQUIRE_TABLES = "require_wavelength_tables"
_STATUS = "status"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"


def compare(args, tolerances, result, pdf_pages):
    """Compare telescope-throughput summaries telescope by telescope."""
    try:
        baselines = throughput.load_results(args[_BASELINE_PATH])
        candidates = throughput.load_results(args[_CANDIDATE_PATH])
        for telescope in args[_TELESCOPES] or sorted(set(baselines) | set(candidates)):
            result[_COMPARISONS][telescope] = _compare_telescope(
                telescope, baselines, candidates, tolerances, args, pdf_pages
            )
    finally:
        result[_DIAGNOSTICS].extend(
            f"{telescope}: {diagnostic}"
            for telescope, comparison in result[_COMPARISONS].items()
            for diagnostic in comparison[_DIAGNOSTICS]
        )
    return bool(result[_COMPARISONS]) and not result[_DIAGNOSTICS]


def _compare_telescope(telescope, baselines, candidates, tolerances, args, pdf_pages):
    """Compare and plot one telescope present in both result sets."""
    if telescope not in baselines or telescope not in candidates:
        return {_STATUS: throughput.INCOMPLETE, _DIAGNOSTICS: ["Missing baseline or candidate."]}
    baseline, candidate = baselines[telescope], candidates[telescope]
    comparison = throughput.compare_results(baseline, candidate, tolerances, args[_COMPARE_BY])
    labels = (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL])
    title = f"{telescope}: {labels[0]} vs {labels[1]}"
    if comparison[throughput.CHANGES]:
        plots.plot_metric_changes(comparison[throughput.CHANGES], title, pdf_pages)
    table_diagnostics = plots.plot_spectra(
        baseline[throughput.TABLES], candidate[throughput.TABLES], title, labels, pdf_pages
    )
    channels = sorted(set(baseline[throughput.TABLES]) | set(candidate[throughput.TABLES]))
    for channel in channels:
        if channel in baseline[throughput.TABLES] and channel in candidate[throughput.TABLES]:
            diagnostic = plots.plot_components(
                baseline[throughput.TABLES][channel],
                candidate[throughput.TABLES][channel],
                f"{title} ({channel})",
                labels,
                pdf_pages,
            )
        else:
            diagnostic = f"Wavelength table for {channel} is missing in baseline or candidate."
        if diagnostic:
            table_diagnostics.append(diagnostic)
    if not channels:
        table_diagnostics.append("No wavelength tables found.")
    if args[_REQUIRE_TABLES]:
        comparison[_DIAGNOSTICS].extend(table_diagnostics)
        if table_diagnostics:
            comparison[_STATUS] = throughput.INCOMPLETE
    else:
        comparison["table_diagnostics"] = table_diagnostics
    return comparison
