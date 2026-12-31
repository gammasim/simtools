import json
from pathlib import Path

import pytest

from simtools.science_tests import comparison_io, optics_comparison, pedestal_comparison


def test_parse_tolerances_and_write_result(tmp_test_directory):
    tolerances = comparison_io.parse_tolerances([["charge=0.1"], "rate=0.2"])
    path = Path(tmp_test_directory) / "result" / "comparison.json"
    comparison_io.write_json(path, tolerances)
    assert json.loads(path.read_text(encoding="utf-8")) == tolerances


def test_invalid_tolerance_is_rejected():
    with pytest.raises(ValueError, match="Invalid tolerance"):
        comparison_io.parse_tolerances(["charge=-1"])


@pytest.mark.parametrize("handler", [optics_comparison.compare, pedestal_comparison.compare])
def test_comparison_inputs(handler, comparison_paths, run_comparison):
    baseline, candidate = comparison_paths
    candidate.mkdir()
    complete, result, pages = run_comparison(handler)
    assert not complete
    assert result["status"] == "no_reference"
    assert result["comparisons"] == {}
    assert pages == 1

    with pytest.raises(ValueError, match="unknown metric"):
        run_comparison(handler, {"unknown": 0.1})

    baseline.mkdir()
    with pytest.raises(ValueError, match="No telescope directories"):
        run_comparison(handler)


@pytest.mark.parametrize("handler", [optics_comparison.compare, pedestal_comparison.compare])
def test_missing_candidate(handler, comparison_paths, run_comparison):
    baseline, candidate = comparison_paths
    (baseline / "LSTN-01").mkdir(parents=True)
    complete, result, pages = run_comparison(handler)
    assert not complete
    assert result["status"] == "incomplete"
    assert result["comparisons"] == {}
    assert result["diagnostics"] == [f"No candidate results: {candidate} does not exist."]
    assert pages == 1
