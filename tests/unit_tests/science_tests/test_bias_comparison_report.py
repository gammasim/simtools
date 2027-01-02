from pathlib import Path

import pytest

from simtools.science_tests import bias_comparison_report, bias_curve_comparison


def test_missing_bias_curves_report_error(tmp_test_directory):
    args = {
        "baseline_path": Path(tmp_test_directory) / "missing",
        "candidate_path": Path(tmp_test_directory) / "missing",
        "telescopes": [],
    }
    with pytest.raises(ValueError, match=r"No bias_curve\.ecsv files found"):
        bias_comparison_report.compare(args, {}, {"comparisons": {}, "diagnostics": []}, None)


@pytest.fixture
def curves(tmp_test_directory, mocker):
    """Write one bias-curve file per telescope; curves are compared as their telescope name."""
    mocker.patch.object(
        bias_curve_comparison,
        "_read_curve",
        side_effect=lambda path: path.parent.name,
    )
    mocker.patch.object(
        bias_curve_comparison, "compare_results", return_value={"NSB rate (Hz)": {}}
    )
    mocker.patch.object(bias_curve_comparison, "plot_comparison")

    def write(label, telescopes):
        directory = Path(tmp_test_directory) / label
        directory.mkdir(parents=True, exist_ok=True)
        for telescope in telescopes:
            path = directory / telescope
            path.mkdir(parents=True, exist_ok=True)
            (path / bias_curve_comparison.CURVE_FILE).write_text("curve", encoding="utf-8")
        return directory

    return write


def _args(baseline, candidate, telescopes=()):
    return {
        "baseline_path": baseline,
        "candidate_path": candidate,
        "telescopes": list(telescopes),
        "baseline_label": "baseline",
        "candidate_label": "candidate",
    }


def test_candidate_only_telescope_is_no_reference(curves):
    baseline = curves("baseline", ["MSTN-01"])
    candidate = curves("candidate", ["MSTN-01", "LSTN-01"])
    result = {"comparisons": {}, "diagnostics": []}

    complete = bias_comparison_report.compare(_args(baseline, candidate), {}, result, None)

    assert result["comparisons"]["LSTN-01"] == {"status": "no_reference", "diagnostics": []}
    assert result["comparisons"]["MSTN-01"]["status"] == "complete"
    assert result["diagnostics"] == []
    assert complete is True
    assert result.get("status") is None


def test_no_telescope_with_reference_is_no_reference(curves):
    baseline = curves("baseline", [])
    candidate = curves("candidate", ["MSTN-01", "LSTN-01"])
    result = {"status": "incomplete", "comparisons": {}, "diagnostics": []}

    complete = bias_comparison_report.compare(_args(baseline, candidate), {}, result, None)

    assert {item["status"] for item in result["comparisons"].values()} == {"no_reference"}
    assert result["diagnostics"] == []
    assert result["status"] == "no_reference"
    assert complete is False


def test_baseline_only_telescope_is_not_compared(curves):
    baseline = curves("baseline", ["MSTN-01", "LSTN-01"])
    candidate = curves("candidate", ["MSTN-01"])
    result = {"comparisons": {}, "diagnostics": []}

    complete = bias_comparison_report.compare(_args(baseline, candidate), {}, result, None)

    assert list(result["comparisons"]) == ["MSTN-01"]
    assert result["diagnostics"] == []
    assert complete is True


def test_selected_telescope_missing_in_candidate_stays_incomplete(curves):
    baseline = curves("baseline", ["MSTN-01", "LSTN-01"])
    candidate = curves("candidate", ["MSTN-01"])
    result = {"comparisons": {}, "diagnostics": []}

    complete = bias_comparison_report.compare(
        _args(baseline, candidate, ["MSTN-01", "LSTN-01"]), {}, result, None
    )

    assert result["comparisons"]["LSTN-01"]["status"] == "incomplete"
    assert result["diagnostics"] == ["LSTN-01: Missing baseline or candidate bias curve."]
    assert complete is False


def test_selected_candidate_telescope_without_baseline_is_no_reference(curves):
    baseline = curves("baseline", ["MSTN-01"])
    candidate = curves("candidate", ["MSTN-01", "LSTN-01"])
    result = {"comparisons": {}, "diagnostics": []}

    complete = bias_comparison_report.compare(
        _args(baseline, candidate, ["LSTN-01"]), {}, result, None
    )

    assert result["comparisons"] == {"LSTN-01": {"status": "no_reference", "diagnostics": []}}
    assert complete is False


def test_missing_baseline_path_still_raises(curves):
    candidate = curves("candidate", ["MSTN-01"])
    args = _args(Path(candidate).parent / "missing", candidate)
    with pytest.raises(ValueError, match=r"No bias_curve\.ecsv files found"):
        bias_comparison_report.compare(args, {}, {"comparisons": {}, "diagnostics": []}, None)


def test_duplicate_curve_of_baseline_only_telescope_is_not_read(curves):
    baseline = curves("baseline", ["MSTN-01"])
    for name in ("a", "b"):
        duplicate = baseline / "LSTN-01" / name
        duplicate.mkdir(parents=True)
        (duplicate / bias_curve_comparison.CURVE_FILE).write_text("curve", encoding="utf-8")
    candidate = curves("candidate", ["MSTN-01"])
    result = {"comparisons": {}, "diagnostics": []}

    complete = bias_comparison_report.compare(_args(baseline, candidate), {}, result, None)

    assert list(result["comparisons"]) == ["MSTN-01"]
    assert result["diagnostics"] == []
    assert complete is True
