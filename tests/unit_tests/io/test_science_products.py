"""Science-test table normalization and validation."""

from pathlib import Path

import astropy.units as u
import pytest
from astropy.table import QTable, Table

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


def _write_extras(path, **columns):
    table = QTable({"off_x": [0.0, 1.0] * u.deg, "off_y": [0.0, 0.0] * u.deg})
    for name, value in columns.items():
        table[name] = value
    table.write(path, format="ascii.ecsv")
    return path


def test_read_optics_extras_file_converts_units(tmp_test_directory):
    path = _write_extras(
        Path(tmp_test_directory) / "optics_extras.ecsv",
        d68=[20.0, 30.0] * u.mm,
        time_rms=[500.0, 600.0] * u.ps,
        incidence_focal_mean=[1.0, 2.0] * u.arcmin,
    )
    rows = science_products.read_optics_extras_file(path)
    assert rows[1.0, 0.0] == pytest.approx(
        {"d68": 3.0, "time_rms": 0.6, "incidence_focal_mean": 2.0 / 60.0}
    )


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"d68": [1.0, 2.0] * u.ns}, "Column d68"),
        ({"d68": [1.0, 2.0]}, "Column d68 has no unit"),
    ],
)
def test_read_optics_extras_file_rejects_units(tmp_test_directory, columns, message):
    path = _write_extras(Path(tmp_test_directory) / "optics_extras.ecsv", **columns)
    with pytest.raises(ValueError, match=message):
        science_products.read_optics_extras_file(path)


@pytest.mark.parametrize("second_offset", [0.0, 0.000001])
def test_read_optics_extras_file_duplicate_offset(tmp_test_directory, second_offset):
    path = Path(tmp_test_directory) / "optics_extras.ecsv"
    QTable(
        {
            "off_x": [0.0, second_offset] * u.deg,
            "off_y": [0.0, 0.0] * u.deg,
            "d68": [1.0, 2.0] * u.cm,
        }
    ).write(path, format="ascii.ecsv")
    with pytest.raises(ValueError, match="Duplicate off-axis angle"):
        science_products.read_optics_extras_file(path)
