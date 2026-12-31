import logging
import re
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table
from astropy.tests.helper import assert_quantity_allclose

from simtools.io.table_handler import write_tables
from simtools.sim_events.reader import (
    EventDataReader,
)


@pytest.fixture
def mock_tables():
    """Create mock tables with test data."""
    # Create SHOWERS table
    shower_table = Table()
    shower_table.meta["EXTNAME"] = "SHOWERS"
    shower_table["shower_id"] = [1, 2]
    shower_table["event_id"] = [1, 2]
    shower_table["file_id"] = [0, 0]
    shower_table["simulated_energy"] = [1.0, 2.0] * u.TeV
    shower_table["x_core"] = [100.0, 200.0]
    shower_table["y_core"] = [150.0, 250.0]
    shower_table["shower_azimuth"] = [0.1, 0.2]
    shower_table["shower_altitude"] = [1.0, 1.1]
    shower_table["area_weight"] = [1.0, 1.0]

    # Create TRIGGERS table
    trigger_table = Table()
    trigger_table.meta["EXTNAME"] = "TRIGGERS"
    trigger_table["shower_id"] = [1, 2]
    trigger_table["event_id"] = [1, 2]
    trigger_table["file_id"] = [0, 0]
    trigger_table["array_altitude"] = [1.1, 1.2] * u.rad
    trigger_table["array_azimuth"] = [0.2, 0.3] * u.rad
    trigger_table["telescope_list"] = ["LSTN-01,LSTN-02,LSTN-03", "LSTN-03, LSTN-04, MSTN-01"]

    # Create FILE_INFO table
    file_info_table = Table()
    file_info_table.meta["EXTNAME"] = "FILE_INFO"
    file_info_table["file_name"] = ["test.hdf5"]
    file_info_table["file_id"] = [0]
    file_info_table["particle_id"] = [1]
    file_info_table["spectral_index"] = [-2.0]
    file_info_table["zenith"] = [20.0] * u.deg
    file_info_table["azimuth"] = [0.0] * u.deg
    file_info_table["nsb_level"] = [1.0]
    file_info_table["energy_min"] = [0.001] * u.TeV
    file_info_table["energy_max"] = [100.0] * u.TeV
    file_info_table["viewcone_min"] = [0.0] * u.deg
    file_info_table["viewcone_max"] = [10.0] * u.deg
    file_info_table["core_scatter_min"] = [0.0] * u.m
    file_info_table["core_scatter_max"] = [1.0e3] * u.m

    return shower_table, trigger_table, file_info_table


@pytest.fixture
def mock_hdf5_file(mock_tables, tmp_test_directory):
    """Create a mock HDF5 file with test data."""
    test_file = tmp_test_directory / "test.hdf5"
    shower_table, trigger_table, file_info_table = mock_tables

    write_tables(
        [shower_table, trigger_table, file_info_table],
        test_file,
        file_type="HDF5",
    )

    return str(test_file)


def test_reader_initialization(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    data_sets = reader.data_sets

    assert len(data_sets) > 0
    assert all("SHOWERS" in ds and "TRIGGERS" in ds for ds in data_sets)


def test_reader_rejects_fits_file(tmp_test_directory):
    test_file = tmp_test_directory / "test.fits"

    with pytest.raises(ValueError, match="Only HDF5 files"):
        EventDataReader(test_file)


def test_telescope_filtering(mock_hdf5_file):
    # Should only keep events with telescope 1
    reader = EventDataReader(mock_hdf5_file, telescope_list=["LSTN-01"])
    _, _, _, triggered_data = reader.read_event_data(mock_hdf5_file)

    assert len(triggered_data.telescope_list) == 1
    assert "LSTN-01" in triggered_data.telescope_list[0]

    # Should keep both events (all have telescope "LSTN-03")
    reader = EventDataReader(mock_hdf5_file, telescope_list=["LSTN-03"])
    _, _, _, triggered_data = reader.read_event_data(mock_hdf5_file)

    assert len(triggered_data.telescope_list) == 2
    for tel_list in triggered_data.telescope_list:
        assert "LSTN-03" in tel_list


def test_telescope_filtering_requires_minimum_layout_multiplicity(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    _, _, triggered_shower, triggered_data = reader.read_event_data(mock_hdf5_file)
    triggered_data.telescope_list = [
        ["LSTN-01", "LSTN-02"],
        ["LSTN-01", "MSTN-01"],
    ]

    filtered_data, _ = reader.filter_by_telescopes(
        triggered_data,
        triggered_shower,
        telescope_list=["LSTN-01", "LSTN-02"],
        minimum_triggered_telescopes=2,
    )

    assert filtered_data.telescope_list == [["LSTN-01", "LSTN-02"]]


def test_telescope_filtering_rejects_zero_minimum(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    _, _, triggered_shower, triggered_data = reader.read_event_data(mock_hdf5_file)

    with pytest.raises(ValueError, match="must be at least 1"):
        reader.filter_by_telescopes(
            triggered_data,
            triggered_shower,
            telescope_list=["LSTN-01"],
            minimum_triggered_telescopes=0,
        )


def test_shower_coordinate_transformation(mock_tables, tmp_test_directory):
    shower, triggers, file_info = mock_tables
    shower["shower_azimuth"] = [0.0, 0.0]
    shower["shower_altitude"] = [30.0, 30.0]
    path = Path(tmp_test_directory) / "coordinates.hdf5"
    write_tables([shower, triggers, file_info], path, file_type="HDF5")
    reader = EventDataReader(path)
    _, _, triggered_shower, _ = reader.read_event_data(path)

    np.testing.assert_allclose(triggered_shower.x_core_shower, [50.0, 100.0])
    np.testing.assert_allclose(triggered_shower.y_core_shower, [150.0, 250.0])
    np.testing.assert_allclose(
        triggered_shower.core_distance_shower, np.hypot([50, 100], [150, 250])
    )


def test_get_reduced_simulation_info(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    file_info, _, _, _ = reader.read_event_data(mock_hdf5_file)
    info = reader.get_reduced_simulation_file_info(file_info)

    assert info["primary_particle"] == "gamma"
    assert info["spectral_index"] == pytest.approx(-2.0)
    assert_quantity_allclose(info["zenith"], 20.0 * u.deg)
    assert_quantity_allclose(info["azimuth"], 0.0 * u.deg)
    assert info["nsb_level"] == pytest.approx(1.0)


def test_energy_only_histograms_match_full_results(mock_hdf5_file):
    from simtools.sim_events.histograms import EventDataHistograms

    full = EventDataHistograms(mock_hdf5_file)
    full.fill()
    energy_only = EventDataHistograms(mock_hdf5_file)
    energy_only.energy_only = True
    energy_only.fill()
    for name in ("energy", "energy_mc", "energy_eff"):
        np.testing.assert_array_equal(
            energy_only.histograms[name].values, full.histograms[name].values
        )
    assert "core_distance" not in energy_only.histograms


def test_get_reduced_simulation_info_preserves_energy_bounds(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    file_info, _, _, _ = reader.read_event_data(mock_hdf5_file)
    file_info["energy_min"] = [0.00002] * u.TeV
    file_info["energy_max"] = [0.000025] * u.TeV

    info = reader.get_reduced_simulation_file_info(file_info)

    assert_quantity_allclose(info["energy_min"], 0.00002 * u.TeV)
    assert_quantity_allclose(info["energy_max"], 0.000025 * u.TeV)


@patch("simtools.sim_events.reader.PrimaryParticle")
def test_get_reduced_simulation_info_with_warning(mock_primary_particle, mock_hdf5_file, caplog):

    reader = EventDataReader(mock_hdf5_file)

    new_file_info = Table()
    new_file_info.meta["EXTNAME"] = "FILE_INFO"
    new_file_info["file_name"] = ["test1.hdf5", "test2.hdf5"]
    new_file_info["file_id"] = [0, 1]
    new_file_info["particle_id"] = [1, 1]  # Same value, no warning
    new_file_info["spectral_index"] = [-2.0, -2.0]
    new_file_info["zenith"] = [20.0, 30.0]  # Different value, warning
    new_file_info["azimuth"] = [0.0, 0.0]
    new_file_info["nsb_level"] = [1.0, 1.0]
    new_file_info["energy_min"] = [1.0, 1.0]
    new_file_info["energy_max"] = [1.0, 1.0]
    new_file_info["viewcone_min"] = [1.0 * u.deg, 1.0 * u.deg]
    new_file_info["viewcone_max"] = [1.0 * u.deg, 1.0 * u.deg]
    new_file_info["core_scatter_min"] = [1.0 * u.m, 1.0 * u.m]
    new_file_info["core_scatter_max"] = [1.0 * u.m, 1.0 * u.m]

    # Replace the existing table
    reader.simulation_file_info = new_file_info
    mock_primary_particle.return_value.name = "gamma"

    with caplog.at_level(logging.WARNING):
        info = reader.get_reduced_simulation_file_info(new_file_info)

    assert "Simulation file info has non-unique values" in caplog.text
    assert info["primary_particle"] == "gamma"
    assert info["zenith"] == pytest.approx(20.0)  # Should use first value


def test_get_reduced_simulation_info_with_string_encoded_numeric_values(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)

    file_info = Table()
    file_info.meta["EXTNAME"] = "FILE_INFO"
    file_info["file_name"] = ["test.hdf5"]
    file_info["file_id"] = [0]
    file_info["particle_id"] = [b"1"]
    file_info["spectral_index"] = [b"-2.0"]
    file_info["zenith"] = [20.0] * u.deg
    file_info["azimuth"] = [0.0] * u.deg
    file_info["nsb_level"] = [b"0.24053832149999996"]
    file_info["energy_min"] = [0.003] * u.TeV
    file_info["energy_max"] = [330.0] * u.TeV
    file_info["viewcone_min"] = [0.0] * u.deg
    file_info["viewcone_max"] = [10.0] * u.deg
    file_info["core_scatter_min"] = [0.0] * u.m
    file_info["core_scatter_max"] = [1900.0] * u.m

    info = reader.get_reduced_simulation_file_info(file_info)

    assert info["primary_particle"] == "gamma"
    assert info["spectral_index"] == pytest.approx(-2.0)
    assert info["nsb_level"] == pytest.approx(0.24)


def test_convert_numeric_column_decodes_object_bytes(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)

    values = np.array([b" 1.5 ", b"2.0"], dtype=object)
    result = reader._convert_numeric_column(values, key="nsb_level", dtype=np.float64)

    np.testing.assert_allclose(result, np.array([1.5, 2.0]))


def test_convert_numeric_column_raises_on_invalid_values(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)

    values = np.array(["not-a-number"], dtype=np.str_)

    with pytest.raises(
        ValueError,
        match=r"Unable to convert FILE_INFO column 'nsb_level' to numeric values\.",
    ):
        reader._convert_numeric_column(values, key="nsb_level", dtype=np.float64)


def test_get_triggered_shower_data_no_matches(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    _, shower_data, _, _ = reader.read_event_data(mock_hdf5_file)

    with pytest.raises(
        ValueError,
        match=(
            r"^Reduced event data has triggers without a unique matching shower: "
            r"1 without match, 0 with multiple matches. First ids: shower 999 event 999 file 999"
        ),
    ):
        reader._get_triggered_shower_data(
            shower_data,
            [999],  # file_id
            [999],  # event_id
            [999],  # shower_id
        )


def test_unmatched_triggers_error_names_file_being_read(
    mock_hdf5_file, mock_tables, tmp_test_directory
):
    """The error names the file being read, not the file used to create the reader."""
    showers, triggers, file_info = mock_tables
    triggers["shower_id"] = [1, 999]
    unmatched_file = tmp_test_directory / "unmatched.hdf5"
    write_tables([showers, triggers, file_info], unmatched_file, file_type="HDF5")
    reader = EventDataReader(mock_hdf5_file)

    with pytest.raises(
        ValueError,
        match=(
            rf"file '{re.escape(str(unmatched_file))}' has triggers without a unique "
            r"matching shower: 1 without match, 0 with multiple matches\. "
            r"First ids: shower 999 event 2 file 0\."
        ),
    ):
        reader.read_event_data(unmatched_file)


def test_get_triggered_shower_data_multiple_matches(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    _, shower_data, _, _ = reader.read_event_data(mock_hdf5_file)

    for attribute, values in vars(shower_data).items():
        if not attribute.endswith("_unit") and isinstance(values, np.ndarray):
            setattr(shower_data, attribute, np.concatenate([values, values[:1]]))

    with pytest.raises(
        ValueError,
        match=(
            r"0 without match, 1 with multiple matches. First ids: "
            r"shower 1 event 1 file 0\."
        ),
    ):
        reader._get_triggered_shower_data(shower_data, [0], [1], [1])


def test_get_triggered_shower_data_reports_at_most_five_ids(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    _, shower_data, _, _ = reader.read_event_data(mock_hdf5_file)
    shower_ids = list(range(100, 107))

    with pytest.raises(ValueError, match=r"7 without match") as exc_info:
        reader._get_triggered_shower_data(
            shower_data,
            [999] * 7,  # file_id
            [999] * 7,  # event_id
            shower_ids,  # shower_id
        )
    assert str(exc_info.value).count("shower ") == 5
    assert "shower 104 event 999 file 999." in str(exc_info.value)
    assert "shower 105" not in str(exc_info.value)


def test_get_triggered_shower_data_numpy_matching_preserves_order(mock_hdf5_file):
    reader = EventDataReader(mock_hdf5_file)
    _, shower_data, _, _ = reader.read_event_data(mock_hdf5_file)

    triggered_shower = reader._get_triggered_shower_data(
        shower_data,
        [0, 0],
        [2, 1],
        [2, 1],
    )
    np.testing.assert_array_equal(triggered_shower.shower_id, np.array([2, 1]))


def test_read_event_data_rejects_string_encoded_shower_numeric_columns(
    tmp_test_directory, mock_tables
):
    test_file = tmp_test_directory / "test_string_encoded_showers.hdf5"
    shower_table, trigger_table, file_info_table = mock_tables
    shower_table["event_id"] = ["100", "101"]
    shower_table["x_core"] = ["100.0", "200.0"]
    shower_table["y_core"] = ["150.0", "250.0"]
    shower_table["area_weight"] = ["1.0", "1.0"]

    write_tables(
        [shower_table, trigger_table, file_info_table],
        test_file,
        file_type="HDF5",
    )

    reader = EventDataReader(str(test_file))

    with pytest.raises(
        ValueError,
        match=(
            "table 'SHOWERS' has non-numeric dtype for required numeric column\\(s\\): "
            "event_id, x_core, y_core, area_weight"
        ),
    ):
        reader.read_event_data(str(test_file))


def test_read_event_data_with_missing_triggers(tmp_test_directory, mock_tables):

    test_file = tmp_test_directory / "test_no_triggers.hdf5"
    shower_table, _, file_info_table = mock_tables

    write_tables([shower_table, file_info_table], test_file, file_type="HDF5")

    reader = EventDataReader(str(test_file))

    with pytest.raises(ValueError, match="missing a required table or column"):
        reader.read_event_data(str(test_file))

    file_info, shower_data, triggered_shower, triggered_data = reader.read_event_data(
        str(test_file),
        table_name_map={"SHOWERS": "SHOWERS", "FILE_INFO": "FILE_INFO"},
    )

    assert triggered_shower is None
    assert triggered_data is None
    assert hasattr(file_info, "colnames")
    assert hasattr(shower_data, "shower_id")


def test_read_event_data_accepts_empty_triggers_table(tmp_test_directory, mock_tables):
    test_file = tmp_test_directory / "test_empty_triggers.hdf5"
    shower_table, trigger_table, file_info_table = mock_tables
    trigger_table = trigger_table[:0]

    write_tables(
        [shower_table, trigger_table, file_info_table],
        test_file,
        file_type="HDF5",
    )

    reader = EventDataReader(str(test_file))

    file_info, shower_data, triggered_shower, triggered_data = reader.read_event_data(
        str(test_file)
    )

    assert len(file_info) == 1
    assert len(shower_data.shower_id) == 2
    assert len(triggered_shower.shower_id) == 0
    assert len(triggered_data.event_id) == 0
