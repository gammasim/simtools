#!/usr/bin/python3
"""Compare science results of two releases.

Compares science results without rerunning a calculation and writes ``science-comparison.json``
and ``report.pdf`` to the output path. Comparison types:

- ``telescope_throughput``: telescope-throughput summaries, telescope by telescope.
- ``bias_curves``: derived bias-curve ECSV tables, telescope by telescope.
- ``flasher_response``: directories with one subdirectory per telescope holding
  ``flasher_response_summary.ecsv``.
- ``optics``: directories with one subdirectory per telescope holding the field-angle table
  of ``simtools-validate-optics`` (D80, effective area and focal length per off-axis angle).
  The status is ``no_reference`` if the baseline directory does not exist.
- ``pedestals``: directories with one subdirectory per telescope holding
  ``pedestal_summary.ecsv`` (pedestal level and noise per pixel). The status is
  ``no_reference`` if the baseline directory does not exist.
- ``illuminator``: directories with one subdirectory per telescope holding the image summary
  and pixel table of ``simtools-simulate-illuminator --image_summary``. The status is
  ``no_reference`` if the baseline directory does not exist.
- ``image_parameters``: directories with one subdirectory per telescope holding
  ``image_parameters.fits.zst`` of ``simtools-write-image-parameters`` (mean image parameters
  per zenith angle). The status is ``no_reference`` if the baseline directory does not exist.
- ``mirror_structure``: directories with one subdirectory per telescope holding the summary of
  ``simtools-validate-mirror-structure``. The status is ``no_reference`` if the baseline
  directory does not exist.
- ``transmission``: directories with one subdirectory per telescope holding the tables of
  ``simtools-validate-transmission``. The status is ``no_reference`` if the baseline
  directory does not exist.
- ``equivalence``: site derived directories for independent gamma and NSB runs, or YAML
  and JSON samples. Lists pair by index. Independent samples specify a method and values.
  Use an absolute margin for differences and a relative margin for ratios.
"""

from simtools.application.definition import ApplicationDefinition
from simtools.configuration import arguments as cli
from simtools.data_model.metadata_collector import MetadataCollector, write_sidecar_metadata
from simtools.science_tests import (
    bias_comparison_report,
    comparison_io,
    equivalence_comparison_report,
    flasher_compare,
    flasher_comparison_report,
    illuminator_comparison,
    image_comparison,
    mirror_structure_comparison,
    optics_comparison,
    pedestal_comparison,
    throughput_comparison,
    transmission_comparison,
)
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
    "(flasher_response); directory of telescope optics results (optics); "
    "directory of telescope pedestal summaries (pedestals); "
    "directory of telescope illuminator images (illuminator); "
    "directory of telescope image-parameter tables (image_parameters); "
    "directory of telescope mirror and structure results (mirror_structure); "
    "directory of telescope transmission tables (transmission); "
    "site derived directories or YAML or JSON samples (equivalence)"
)
_TELESCOPE_THROUGHPUT = "telescope_throughput"
_BIAS_CURVES = "bias_curves"
_FLASHER_RESPONSE = "flasher_response"
_EQUIVALENCE = "equivalence"
_OPTICS = "optics"
_PEDESTALS = "pedestals"
_TRANSMISSION = "transmission"
_ILLUMINATOR = "illuminator"
_IMAGE_PARAMETERS = "image_parameters"
_MIRROR_STRUCTURE = "mirror_structure"
_REPORT_FILE = "report.pdf"
_RESULT_FILE = "science-comparison.json"
_STATUS = "status"
_DIAGNOSTICS = "diagnostics"
_COMPARISONS = "comparisons"
_LABEL = "label"

APPLICATION = ApplicationDefinition.for_module(
    __name__,
    arguments=(
        cli.ArgumentDefinition(_BASELINE_PATH, type=str, required=True, help=f"{_PATH_HELP}."),
        cli.ArgumentDefinition(_CANDIDATE_PATH, type=str, required=True, help=f"{_PATH_HELP}."),
        cli.ArgumentDefinition(_BASELINE_LABEL, type=str, default="baseline"),
        cli.ArgumentDefinition(_CANDIDATE_LABEL, type=str, default="candidate"),
        cli.ArgumentDefinition(
            _COMPARISON_TYPE,
            type=str,
            choices=(
                _TELESCOPE_THROUGHPUT,
                _BIAS_CURVES,
                _FLASHER_RESPONSE,
                _EQUIVALENCE,
                _OPTICS,
                _PEDESTALS,
                _TRANSMISSION,
                _ILLUMINATOR,
                _IMAGE_PARAMETERS,
                _MIRROR_STRUCTURE,
            ),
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
                "Advisory tolerances as METRIC=VALUE, relative unless stated otherwise; the "
                "optics metrics time_delay [ns] and incidence_mean [deg] are absolute; for "
                "equivalence the margin of each test as TEST=MARGIN."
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
    """Compare baseline and candidate results and write the report and JSON summary.

    Each handler populates comparisons and diagnostics in the shared result and returns
    whether execution is complete. Acceptance is evaluated separately from this status.
    """
    context = APPLICATION.start()
    args = context.args
    output = context.paths.get_output_directory()
    comparison_type = args[_COMPARISON_TYPE]
    result = {
        _STATUS: "incomplete",
        "baseline": {_LABEL: args[_BASELINE_LABEL]},
        "candidate": {_LABEL: args[_CANDIDATE_LABEL]},
        _COMPARISONS: {},
        _DIAGNOSTICS: [],
        "report": _REPORT_FILE,
    }
    complete = False
    try:
        tolerances = comparison_io.parse_tolerances(args[_TOLERANCE])
        report_metadata = MetadataCollector(args, context=context).get_top_level_metadata()
        with pdf_report(output / _REPORT_FILE, metadata=report_metadata) as pdf_pages:
            complete = _COMPARISON_HANDLERS[comparison_type](args, tolerances, result, pdf_pages)
    except (OSError, ValueError) as exc:
        complete = False
        result[_DIAGNOSTICS].append(str(exc))
    if complete:
        result[_STATUS] = "complete"
    comparison_io.write_json(output / _RESULT_FILE, result)
    write_sidecar_metadata(output / _RESULT_FILE, context=context)


_COMPARISON_HANDLERS = {
    _TELESCOPE_THROUGHPUT: throughput_comparison.compare,
    _BIAS_CURVES: bias_comparison_report.compare,
    _FLASHER_RESPONSE: flasher_comparison_report.compare,
    _EQUIVALENCE: equivalence_comparison_report.compare,
    _OPTICS: optics_comparison.compare,
    _PEDESTALS: pedestal_comparison.compare,
    _TRANSMISSION: transmission_comparison.compare,
    _ILLUMINATOR: illuminator_comparison.compare,
    _IMAGE_PARAMETERS: image_comparison.compare,
    _MIRROR_STRUCTURE: mirror_structure_comparison.compare,
}


if __name__ == "__main__":
    main()
