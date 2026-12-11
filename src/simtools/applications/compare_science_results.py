#!/usr/bin/python3
"""Compare science results of two releases.

Compares science results without rerunning a calculation and writes ``science-comparison.json``
and ``report.pdf`` to the output path. Comparison types:

- ``telescope_throughput``: telescope-throughput summaries, telescope by telescope.
- ``bias_curves``: derived bias-curve ECSV tables, telescope by telescope.
- ``flasher_response``: directories with one subdirectory per telescope holding
  ``flasher_response_summary.ecsv``.
- ``equivalence``: YAML or JSON files with samples ``{site: {test: [floats]}}``. The baseline
  file holds the reference samples, the candidate file the candidate samples, paired by index.
  ``--tolerance TEST=MARGIN`` gives the relative equivalence margin of each test.
"""

from pathlib import Path

from astropy.table import Table

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.data_model.metadata_collector import MetadataCollector, write_sidecar_metadata
from simtools.io import ascii_handler
from simtools.science_tests import bias_curve_comparison, flasher_compare, parity_report
from simtools.science_tests import telescope_throughput as throughput
from simtools.visualization import plot_science_comparison as plots
from simtools.visualization.visualize import pdf_report

_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_BASELINE_LABEL = "baseline_label"
_CANDIDATE_LABEL = "candidate_label"
_TELESCOPES = "telescopes"
_COMPARE_BY = "compare_by"
_TOLERANCE = "tolerance"
_REQUIRE_TABLES = "require_wavelength_tables"
_COMPARISON_TYPE = "comparison_type"
_SATURATION_FRACTION = "saturation_fraction"
_APPEND = "append"
_PATH_HELP = (
    "Summary or result file, telescope result directory, or directory of telescope results "
    "(telescope_throughput, bias_curves); directory of telescope flasher summaries "
    "(flasher_response); YAML or JSON samples (equivalence)"
)
_TELESCOPE_THROUGHPUT = "telescope_throughput"
_BIAS_CURVES = "bias_curves"
_FLASHER_RESPONSE = "flasher_response"
_EQUIVALENCE = "equivalence"
_TELESCOPE_TYPES = (_TELESCOPE_THROUGHPUT, _BIAS_CURVES)
FLASHER_SUMMARY = "flasher_response_summary.ecsv"
_ECSV_FORMAT = "ascii.ecsv"
_REPORT_FILE = "report.pdf"
_RESULT_FILE = "science-comparison.json"
_STATUS = "status"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"
_SUMMARY = "summary"
_UNPAIRED_TELESCOPES = "unpaired_telescopes"
_LABEL = "label"

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(_BASELINE_PATH, type=str, required=True, help=f"{_PATH_HELP}."),
        cli.ArgumentDefinition(_CANDIDATE_PATH, type=str, required=True, help=f"{_PATH_HELP}."),
        cli.ArgumentDefinition(_BASELINE_LABEL, type=str, default=throughput.BASELINE),
        cli.ArgumentDefinition(_CANDIDATE_LABEL, type=str, default=throughput.CANDIDATE),
        cli.ArgumentDefinition(
            _COMPARISON_TYPE,
            type=str,
            choices=(_TELESCOPE_THROUGHPUT, _BIAS_CURVES, _FLASHER_RESPONSE, _EQUIVALENCE),
            default=_TELESCOPE_THROUGHPUT,
            help="Type of science results to compare.",
        ),
        cli.ArgumentDefinition(
            _TELESCOPES,
            type=str,
            nargs="+",
            default=[],
            help="Restrict the comparison to these telescopes (not used by equivalence).",
        ),
        cli.ArgumentDefinition(
            _COMPARE_BY,
            action=_APPEND,
            default=[],
            help="Summary metadata key allowed to differ; repeat for each key.",
        ),
        cli.ArgumentDefinition(
            _TOLERANCE,
            action=_APPEND,
            nargs="+",
            default=[],
            help=(
                "Advisory relative tolerances as METRIC=VALUE; for equivalence the relative "
                "margin of each test as TEST=MARGIN."
            ),
        ),
        cli.ArgumentDefinition(
            _REQUIRE_TABLES,
            action="store_true",
            help="Mark the comparison incomplete if wavelength tables cannot be compared.",
        ),
        cli.ArgumentDefinition(
            _SATURATION_FRACTION,
            type=float,
            default=flasher_compare.DEFAULT_SATURATION_FRACTION,
            help="Flasher response: charge per photon below this fraction of its reference marks "
            "saturation onset.",
        ),
        *cli.OUTPUT_PATH_ARGUMENTS,
    ),
    excluded_standard_arguments=("test",),
    needs=("corsika", "output"),
)


def main():
    """Compare baseline and candidate results and write the report and JSON summary."""
    context = APPLICATION.start()
    args = context.args
    output = context.paths.get_output_directory()
    comparison_type = args[_COMPARISON_TYPE]
    result = {
        _STATUS: throughput.INCOMPLETE,
        throughput.BASELINE: {_LABEL: args[_BASELINE_LABEL]},
        throughput.CANDIDATE: {_LABEL: args[_CANDIDATE_LABEL]},
        _COMPARISONS: {},
        _DIAGNOSTICS: [],
        "report": _REPORT_FILE,
    }
    try:
        tolerances = throughput.parse_tolerances(args[_TOLERANCE])
        report_metadata = MetadataCollector(args, context=context).get_top_level_metadata()
        with pdf_report(output / _REPORT_FILE, metadata=report_metadata) as pdf_pages:
            _COMPARISON_HANDLERS[comparison_type](args, tolerances, result, pdf_pages)
    except (OSError, ValueError) as exc:
        result[_DIAGNOSTICS].append(str(exc))
    if comparison_type in _TELESCOPE_TYPES:
        result[_DIAGNOSTICS].extend(
            f"{telescope}: {diagnostic}"
            for telescope, comparison in result[_COMPARISONS].items()
            for diagnostic in comparison[_DIAGNOSTICS]
        )
    if _is_complete(result, comparison_type):
        result[_STATUS] = throughput.COMPLETE
    throughput.write_json(output / _RESULT_FILE, result)
    write_sidecar_metadata(output / _RESULT_FILE, context=context)


def _is_complete(result, comparison_type):
    """Return True when the comparison ran.

    Equivalence verdicts, including MISSING ones, are results; their diagnostics do not
    make the comparison incomplete. Other types are complete without diagnostics.
    """
    if not result[_COMPARISONS]:
        return False
    return comparison_type == _EQUIVALENCE or not result[_DIAGNOSTICS]


def _compare_throughput_results(args, tolerances, result, pdf_pages):
    """Compare telescope-throughput summaries telescope by telescope."""
    baselines = throughput.load_results(args[_BASELINE_PATH])
    candidates = throughput.load_results(args[_CANDIDATE_PATH])
    for telescope in args[_TELESCOPES] or sorted(set(baselines) | set(candidates)):
        result[_COMPARISONS][telescope] = _compare_telescope(
            telescope, baselines, candidates, tolerances, args, pdf_pages
        )


def _compare_bias_curve_results(args, tolerances, result, pdf_pages):
    """Compare and plot bias curves keyed by telescope."""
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


def _compare_flasher_responses(args, _tolerances, result, pdf_pages):
    """Compare flasher response summaries per telescope and write a summary table."""
    candidates = _select_telescopes(
        _read_flasher_summaries(Path(args[_CANDIDATE_PATH])), args[_TELESCOPES]
    )
    baselines = _select_telescopes(
        _read_flasher_summaries(Path(args[_BASELINE_PATH])), args[_TELESCOPES]
    )
    comparison = flasher_compare.compare_flasher_response(
        candidates, baselines, saturation_fraction=args[_SATURATION_FRACTION]
    )
    result[_COMPARISONS] = comparison["telescopes"]
    result[_SUMMARY] = comparison["summary"]
    result[_UNPAIRED_TELESCOPES] = comparison["unpaired_telescopes"]
    plots.plot_flasher_summary(
        comparison, (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL]), pdf_pages
    )


def _compare_equivalence(args, tolerances, result, pdf_pages):
    """Evaluate equivalence of candidate and reference samples per site and test."""
    comparison = parity_report.build_equivalence_comparison(
        _read_samples(Path(args[_BASELINE_PATH])),
        _read_samples(Path(args[_CANDIDATE_PATH])),
        tolerances,
    )
    result[_COMPARISONS] = comparison["comparisons"]
    result[_DIAGNOSTICS].extend(comparison["diagnostics"])
    result[_SUMMARY] = comparison["summary"]
    plots.plot_verdict_table(comparison, (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL]), pdf_pages)


_COMPARISON_HANDLERS = {
    _TELESCOPE_THROUGHPUT: _compare_throughput_results,
    _BIAS_CURVES: _compare_bias_curve_results,
    _FLASHER_RESPONSE: _compare_flasher_responses,
    _EQUIVALENCE: _compare_equivalence,
}


def _read_flasher_summaries(directory):
    """Return ``{telescope: Table}`` for each telescope subdirectory with a summary table."""
    if not directory.is_dir():
        raise ValueError(f"Flasher summary directory does not exist: {directory}")
    return {
        path.name: Table.read(path / FLASHER_SUMMARY, format=_ECSV_FORMAT)
        for path in sorted(directory.iterdir())
        if (path / FLASHER_SUMMARY).is_file()
    }


def _read_samples(path):
    """Return ``{site: {test: [floats]}}`` from a YAML or JSON file."""
    samples = ascii_handler.collect_data_from_file(path)
    if not isinstance(samples, dict) or not all(
        isinstance(tests, dict) for tests in samples.values()
    ):
        raise ValueError(f"Samples in {path} must map site names to {{test: [floats]}} mappings.")
    return {
        site: {test: [float(value) for value in values or []] for test, values in tests.items()}
        for site, tests in samples.items()
    }


def _select_telescopes(tables, telescopes):
    """Return the tables of the selected telescopes, or all tables when none are selected."""
    if not telescopes:
        return tables
    return {name: table for name, table in tables.items() if name in telescopes}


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


if __name__ == "__main__":
    main()
