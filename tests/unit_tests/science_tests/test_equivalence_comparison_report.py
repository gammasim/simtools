from pathlib import Path

import pytest

from simtools.science_tests import equivalence_comparison_report


def test_sample_file_requires_site_mappings(tmp_test_directory):
    path = Path(tmp_test_directory) / "samples.yml"
    path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must map site names"):
        equivalence_comparison_report._read_samples(path)
