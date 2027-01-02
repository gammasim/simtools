"""Compare and report flasher-response results."""

from pathlib import Path

from astropy.table import Table

from simtools.science_tests import flasher_camera_compare, flasher_compare
from simtools.visualization import plot_science_comparison as plots

FLASHER_SUMMARY = "flasher_response_summary.ecsv"
_ECSV_FORMAT = "ascii.ecsv"

_BASELINE_PATH = "baseline_path"
_CANDIDATE_PATH = "candidate_path"
_BASELINE_LABEL = "baseline_label"
_CANDIDATE_LABEL = "candidate_label"
_TELESCOPES = "telescopes"
_SATURATION_FRACTION = "saturation_fraction"
_COMPARISONS = "comparisons"
_DIAGNOSTICS = "diagnostics"
_SUMMARY = "summary"
_CAMERA_RESPONSE = "camera_response"
_UNPAIRED_TELESCOPES = "unpaired_telescopes"


def compare(args, _tolerances, result, pdf_pages):
    """Compare flasher response summaries per telescope and write a summary table."""
    candidates = _read_flasher_summaries(args[_CANDIDATE_PATH], args[_TELESCOPES])
    baselines = _read_flasher_summaries(args[_BASELINE_PATH], args[_TELESCOPES])
    comparison = flasher_compare.compare_flasher_response(
        candidates, baselines, saturation_fraction=args[_SATURATION_FRACTION]
    )
    result[_COMPARISONS] = comparison["telescopes"]
    result[_SUMMARY] = comparison["summary"]
    result[_UNPAIRED_TELESCOPES] = comparison["unpaired_telescopes"]
    # Advisory: reported, never part of the returned status or of the acceptance metrics.
    camera = flasher_camera_compare.compare_camera_directories(
        args[_CANDIDATE_PATH], args[_BASELINE_PATH], args[_TELESCOPES]
    )
    result[_CAMERA_RESPONSE] = camera
    result[_SUMMARY]["n_camera_limits_exceeded"] = sum(
        entry["exceeds_limit"] for item in camera.values() for entry in item["metrics"].values()
    )
    plots.plot_flasher_summary(
        comparison, (args[_BASELINE_LABEL], args[_CANDIDATE_LABEL]), pdf_pages
    )

    return bool(result[_COMPARISONS]) and not result[_DIAGNOSTICS]


def _read_flasher_summaries(directory, telescopes):
    """Return ``{telescope: Table}`` of the selected telescopes (all when none are given)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Flasher summary directory does not exist: {directory}")
    tables = {
        path.name: Table.read(path / FLASHER_SUMMARY, format=_ECSV_FORMAT)
        for path in sorted(directory.iterdir())
        if (path / FLASHER_SUMMARY).is_file()
    }
    if not telescopes:
        return tables
    return {name: table for name, table in tables.items() if name in telescopes}
