"""Compare and report bias-curve results."""

from pathlib import Path

from simtools.science_tests import bias_curve_comparison, comparison_io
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
    """Compare and plot bias curves keyed by telescope.

    Without a telescope selection, the candidate telescopes are compared. A telescope without a
    baseline curve is ``no_reference``; the comparison is ``no_reference`` if no telescope has a
    baseline curve.
    """
    try:
        candidates = bias_curve_comparison.load_results(args[_CANDIDATE_PATH], args[_TELESCOPES])
        baselines = _load_baselines(args[_BASELINE_PATH], args[_TELESCOPES], candidates)
        telescopes = args[_TELESCOPES] or sorted(candidates)
        for telescope in telescopes:
            if telescope not in candidates:
                result[_COMPARISONS][telescope] = {
                    _STATUS: throughput.INCOMPLETE,
                    _DIAGNOSTICS: ["Missing baseline or candidate bias curve."],
                }
                continue
            if telescope not in baselines:
                result[_COMPARISONS][telescope] = {
                    _STATUS: comparison_io.NO_REFERENCE,
                    _DIAGNOSTICS: [],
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
    comparisons = result[_COMPARISONS].values()
    if comparisons and all(
        comparison[_STATUS] == comparison_io.NO_REFERENCE for comparison in comparisons
    ):
        result[_STATUS] = comparison_io.NO_REFERENCE
        return False
    return bool(result[_COMPARISONS]) and not result[_DIAGNOSTICS]


def _load_baselines(path, telescopes, candidates):
    """Load baseline curves of the compared telescopes.

    Only the selected telescopes, or the candidate telescopes without a selection, are read, so
    baseline-only telescopes are not compared. A baseline directory without curves of these
    telescopes has no reference for them. A missing path is an error.
    """
    path = Path(path)
    if not path.is_dir():
        return bias_curve_comparison.load_results(path, telescopes)
    selected = set(telescopes or candidates)
    if not any(
        file.parent.name in selected for file in path.rglob(bias_curve_comparison.CURVE_FILE)
    ):
        return {}
    return bias_curve_comparison.load_results(path, selected)
