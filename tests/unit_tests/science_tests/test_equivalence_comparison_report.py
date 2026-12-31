from pathlib import Path

import pytest

from simtools.science_tests import equivalence_comparison_report


def test_sample_file_requires_site_mappings(tmp_test_directory):
    path = Path(tmp_test_directory) / "samples.yml"
    path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must map site names"):
        equivalence_comparison_report._read_samples(path)


def test_read_independent_samples(tmp_test_directory):
    path = Path(tmp_test_directory) / "samples.yml"
    path.write_text("North: {test: {method: unpaired_ratio, values: [1, 2]}}", encoding="utf-8")
    assert equivalence_comparison_report._read_samples(path) == {
        "North": {"test": {"method": "unpaired_ratio", "values": [1, 2]}}
    }


@pytest.mark.parametrize(("values", "message"), [("1", "list"), (["x"], "numeric")])
def test_invalid_samples(values, message):
    with pytest.raises(ValueError, match=message):
        equivalence_comparison_report._sample(values, "sample")
