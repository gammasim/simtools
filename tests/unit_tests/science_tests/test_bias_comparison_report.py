from pathlib import Path

import pytest

from simtools.science_tests import bias_comparison_report


def test_missing_bias_curves_report_error(tmp_test_directory):
    args = {"baseline_path": Path(tmp_test_directory) / "missing", "telescopes": []}
    with pytest.raises(ValueError, match=r"No bias_curve\.ecsv files found"):
        bias_comparison_report.compare(args, {}, {"comparisons": {}, "diagnostics": []}, None)
