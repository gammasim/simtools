"""Science-test table normalization and validation."""

from pathlib import Path

import pytest
from astropy.table import Table

from simtools.io import science_products


def test_read_optics_file(tmp_test_directory, write_optics):
    path = write_optics(Path(tmp_test_directory) / "optics.ecsv", [1])
    rows = science_products.read_optics_file(path)
    assert rows[1, 0] == pytest.approx({"d80": 12, "eff_area": 90, "eff_flen": 1001})


@pytest.mark.parametrize(
    ("offsets", "message"), [([], "Empty optics table"), ([1, 1], "Duplicate off-axis angle")]
)
def test_invalid_optics_table(tmp_test_directory, write_optics, offsets, message):
    path = write_optics(Path(tmp_test_directory) / "optics.ecsv", offsets, on_axis=False)
    with pytest.raises(ValueError, match=message):
        science_products.read_optics_file(path)


@pytest.mark.parametrize(
    "reader", [science_products.read_optics_file, science_products.read_summary]
)
def test_missing_columns(tmp_test_directory, reader):
    path = Path(tmp_test_directory) / "incomplete.ecsv"
    Table({"pixel": [1]}).write(path)
    with pytest.raises(ValueError, match="Missing column"):
        reader(path)
