"""Compare and report bias-curve results."""

from simtools.science_tests import bias_curve_comparison
from simtools.science_tests import telescope_throughput as throughput

_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_BASELINE_LABEL = "baseline_label"
_CANDIDATE_LABEL = "candidate_label"
_TELESCOPES = "telescopes"
_STATUS = "status"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"


def compare(args, tolerances, result, pdf_pages):
    """Compare and plot bias curves keyed by telescope."""
    try:
        baselines = bias_curve_comparison.load_results(args[_BASELINE_PATH], args[_TELESCOPES])
        candidates = bias_curve_comparison.load_results(args[_CANDIDATE_PATH], args[_TELESCOPES])
        telescopes = args[_TELESCOPES] or sorted(set(baselines) | set(candidates))
        for telescope in telescopes:
            if telescope not in baselines or telescope not in candidates:
                result[_COMPARISONS][telescope] = {
                    _STATUS: throughput.INCOMPLETE,
                    _DIAGNOSTICS: ["Missing baseline or candidate bias curve."],
                }
                continue
            try:
                changes = bias_curve_comparison.compare_results(
                    baselines[telescope], candidates[telescope], tolerances
                )
                bias_curve_comparison.plot_comparison(
                    baselines[telescope],
                    candidates[telescope],
                    telescope,
                    (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL]),
                    pdf_pages,
                )
                result[_COMPARISONS][telescope] = {
                    _STATUS: throughput.COMPLETE,
                    "changes": changes,
                    _DIAGNOSTICS: [],
                }
            except (KeyError, ValueError) as exc:
                result[_COMPARISONS][telescope] = {
                    _STATUS: throughput.INCOMPLETE,
                    "changes": {},
                    _DIAGNOSTICS: [str(exc)],
                }
    finally:
        result[_DIAGNOSTICS].extend(
            f"{telescope}: {diagnostic}"
            for telescope, comparison in result[_COMPARISONS].items()
            for diagnostic in comparison[_DIAGNOSTICS]
        )
    return bool(result[_COMPARISONS]) and not result[_DIAGNOSTICS]
