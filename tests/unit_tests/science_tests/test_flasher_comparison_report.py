from pathlib import Path

import pytest

from simtools.science_tests import flasher_comparison_report


def test_missing_flasher_directory_reports_error(tmp_test_directory):
    path = Path(tmp_test_directory) / "missing"
    with pytest.raises(ValueError, match="Flasher summary directory does not exist"):
        flasher_comparison_report._read_flasher_summaries(path, [])
