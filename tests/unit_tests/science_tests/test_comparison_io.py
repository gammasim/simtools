import json
from pathlib import Path

import pytest

from simtools.science_tests import comparison_io


def test_parse_tolerances_and_write_result(tmp_test_directory):
    tolerances = comparison_io.parse_tolerances([["charge=0.1"], "rate=0.2"])
    path = Path(tmp_test_directory) / "result" / "comparison.json"
    comparison_io.write_json(path, tolerances)
    assert json.loads(path.read_text(encoding="utf-8")) == tolerances


def test_invalid_tolerance_is_rejected():
    with pytest.raises(ValueError, match="Invalid tolerance"):
        comparison_io.parse_tolerances(["charge=-1"])
