import json
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.histogram.fits import HISTOGRAM_EDGE, HISTOGRAM_INDEX, HISTOGRAM_VALUES
from simtools.io import table_handler
from simtools.sim_events import fits_output_validation as validate_run_outputs
from simtools.sim_events.fits_output_validation import (
    validate_reduced_event_data_file,
    validate_sim_events,
    validate_trigger_histogram_file,
)


def _reduced_event_tables(trigger_shower_id=1, duplicate_shower=False):
    """Return minimal linked reduced-event tables for structural validation tests."""
    shower_ids = [1, 1] if duplicate_shower else [1]
    return {
        "SHOWERS": Table(
            {
                "file_id": np.array([1] * len(shower_ids), dtype=np.uint32),
                "event_id": [2] * len(shower_ids),
                "shower_id": shower_ids,
            }
        ),
        "TRIGGERS": Table(
            {
                "file_id": np.array([1], dtype=np.uint32),
                "event_id": [2],
                "shower_id": [trigger_shower_id],
            }
        ),
        "FILE_INFO": Table({"file_id": np.array([1], dtype=np.uint32)}),
    }


def _mock_reduced_event_dependencies(mocker, tables):
    """Mock file access and table-schema details for reduced-event validator tests."""
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_file_type",
        return_value="FITS",
    )
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_list",
        return_value={
            name: [name]
            for name in ("SHOWERS", "TRIGGERS", "FILE_INFO", "METADATA", "SIMULATION_METADATA")
        },
    )
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_tables", return_value=tables
    )
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_metadata_document",
        return_value={},
    )
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")
    mocker.patch("simtools.sim_events.fits_output_validation.validate_simulation_metadata")
    return mocker.patch("simtools.sim_events.fits_output_validation.validate_data.DataValidator")


def test_validate_reduced_event_data_file_validates_all_tables(mocker):
    mock_validator = _mock_reduced_event_dependencies(mocker, _reduced_event_tables())

    assert validate_reduced_event_data_file("events.fits.zst") is True
    assert mock_validator.call_count == 3


def test_validate_reduced_event_data_file_rejects_unmatched_trigger(mocker):
    _mock_reduced_event_dependencies(mocker, _reduced_event_tables(trigger_shower_id=3))

    with pytest.raises(ValueError, match="triggers without matching showers"):
        validate_reduced_event_data_file("events.fits.zst")


def test_validate_reduced_event_data_file_rejects_missing_entries(mocker):
    _mock_reduced_event_dependencies(mocker, _reduced_event_tables())
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_list",
        return_value={"SHOWERS": ["SHOWERS"], "TRIGGERS": [], "FILE_INFO": ["FILE_INFO"]},
    )

    with pytest.raises(ValueError, match="missing required entries: TRIGGERS"):
        validate_reduced_event_data_file("events.fits.zst")


def test_validate_reduced_event_data_file_rejects_non_fits_input(mocker):
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_file_type",
        return_value="CSV",
    )

    with pytest.raises(ValueError, match="must be a FITS file"):
        validate_reduced_event_data_file("events.fits")


def test_validate_reduced_event_data_file_rejects_unknown_file_id(mocker):
    tables = _reduced_event_tables()
    tables["TRIGGERS"]["file_id"][0] = 3
    _mock_reduced_event_dependencies(mocker, tables)

    with pytest.raises(ValueError, match=r"references unknown file_id values: \[3\]"):
        validate_reduced_event_data_file("events.fits.zst")


def test_validate_reduced_event_data_file_rejects_duplicate_shower_key(mocker):
    _mock_reduced_event_dependencies(mocker, _reduced_event_tables(duplicate_shower=True))

    with pytest.raises(ValueError, match="duplicate shower composite keys"):
        validate_reduced_event_data_file("events.fits.zst")


def _write_trigger_histogram_file(output_file, topology_reference_id="reference_0"):
    """Write a minimal, structurally valid trigger-histogram file."""
    metadata = Table(
        {
            "reference_id": ["reference_0"],
            "production_index": np.array([0], dtype=np.int64),
            "site": ["North"],
            "array_name": ["alpha"],
            "telescope_ids": ["LSTN-01"],
            "primary_particle": ["gamma"],
            "zenith": u.Quantity([20.0], u.deg),
            "azimuth": u.Quantity([0.0], u.deg),
            "nsb_level": np.array([0.0], dtype=np.float64),
            "spectral_index": np.array([-2.0], dtype=np.float64),
            "energy_min": u.Quantity([0.01], u.TeV),
            "energy_max": u.Quantity([100.0], u.TeV),
            "viewcone_min": u.Quantity([0.0], u.deg),
            "viewcone_max": u.Quantity([5.0], u.deg),
            "core_scatter_min": u.Quantity([0.0], u.m),
            "core_scatter_max": u.Quantity([500.0], u.m),
            "scatter_area": u.Quantity([1.0], u.cm**2),
            "solid_angle": u.Quantity([1.0], u.sr),
            "angular_distance_min": u.Quantity([0.0], u.deg),
            "angular_distance_max": u.Quantity([5.0], u.deg),
            "energy_bins_per_decade": np.array([5], dtype=np.int64),
            "angular_distance_bin_width": u.Quantity([1.0], u.deg),
            "angular_distance_bin_count": np.array([5], dtype=np.int64),
            "core_distance_bin_count": np.array([1], dtype=np.int64),
            "total_simulated_events": np.array([1], dtype=np.int64),
            "total_triggered_events": np.array([1], dtype=np.int64),
        }
    )
    metadata.meta["EXTNAME"] = "TRIGGER_REFERENCE_METADATA"
    bins = Table(
        {
            "reference_id": ["reference_0"],
            "production_index": np.array([0], dtype=np.int64),
            "array_name": ["alpha"],
            "angular_distance_bin_index": np.array([0], dtype=np.int64),
            "energy_bin_index": np.array([0], dtype=np.int64),
            "core_distance_bin_index": np.array([0], dtype=np.int64),
            "angular_distance_low": u.Quantity([0.0], u.deg),
            "angular_distance_high": u.Quantity([1.0], u.deg),
            "energy_low": u.Quantity([0.01], u.TeV),
            "energy_high": u.Quantity([0.1], u.TeV),
            "core_distance_low": u.Quantity([0.0], u.m),
            "core_distance_high": u.Quantity([500.0], u.m),
            "simulated_count": np.array([1], dtype=np.int64),
            "triggered_count": np.array([1], dtype=np.int64),
            "trigger_efficiency": np.array([1.0], dtype=np.float64),
        }
    )
    bins.meta["EXTNAME"] = "TRIGGER_REFERENCE_BINS"
    topology = Table(
        {
            "reference_id": [topology_reference_id],
            "count_type": ["trigger_multiplicity"],
            "subset": [""],
            "key": ["1"],
            "count": np.array([1], dtype=np.int64),
        }
    )
    topology.meta["EXTNAME"] = "TRIGGER_TOPOLOGY_COUNTS"
    subset = Table(
        {
            "reference_id": ["reference_0"],
            "subset": ["all"],
            "quantity": ["energy"],
            "bin_index": np.array([0], dtype=np.int64),
            "bin_low": np.array([0.01], dtype=np.float64),
            "bin_high": np.array([0.1], dtype=np.float64),
            "count": np.array([1], dtype=np.int64),
        }
    )
    subset.meta["EXTNAME"] = "TRIGGER_SUBSET_HISTOGRAMS"
    table_handler.write_tables(
        [metadata, bins, topology, subset],
        output_file,
        extra_hdus=_indexed_histograms(),
        file_type="FITS",
        metadata_documents={"METADATA": {"cta": {}}},
    )


def test_validate_trigger_histogram_file_validates_references_and_payload(
    tmp_test_directory, mocker
):
    output_file = Path(tmp_test_directory) / "trigger_histograms.fits.zst"
    _write_trigger_histogram_file(output_file)
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")

    assert validate_trigger_histogram_file(output_file) is True


def test_validate_trigger_histogram_file_rejects_unknown_table_reference(
    tmp_test_directory, mocker
):
    output_file = Path(tmp_test_directory) / "trigger_histograms.fits.zst"
    _write_trigger_histogram_file(output_file, topology_reference_id="missing")
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")

    with pytest.raises(
        ValueError,
        match=r"TRIGGER_TOPOLOGY_COUNTS.*unknown reference IDs: \['missing'\]",
    ):
        validate_trigger_histogram_file(output_file)


def test_validate_trigger_histogram_file_rejects_non_fits_input(mocker):
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_file_type",
        return_value="CSV",
    )

    with pytest.raises(ValueError, match="must be a FITS file"):
        validate_trigger_histogram_file("trigger_histograms.fits")


def test_validate_trigger_histogram_file_rejects_missing_entries(mocker):
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_file_type",
        return_value="FITS",
    )
    mocker.patch(
        "simtools.sim_events.fits_output_validation.table_handler.read_table_list",
        return_value={
            "TRIGGER_REFERENCE_METADATA": [],
            "TRIGGER_REFERENCE_BINS": ["TRIGGER_REFERENCE_BINS"],
            "TRIGGER_TOPOLOGY_COUNTS": ["TRIGGER_TOPOLOGY_COUNTS"],
            "TRIGGER_SUBSET_HISTOGRAMS": ["TRIGGER_SUBSET_HISTOGRAMS"],
        },
    )

    with pytest.raises(ValueError, match="missing required entries: TRIGGER_REFERENCE_METADATA"):
        validate_trigger_histogram_file("trigger_histograms.fits.zst")


@pytest.mark.parametrize(
    ("metadata_ids", "bin_ids", "message"),
    [
        ([], ["reference_0"], "no reference metadata rows"),
        (["reference_0", "reference_0"], ["reference_0"], "duplicate reference IDs"),
        (["reference_0"], [], "references without histogram bins"),
    ],
)
def test_validate_trigger_histogram_table_references_rejects_invalid_ids(
    metadata_ids, bin_ids, message
):
    tables = {
        "TRIGGER_REFERENCE_METADATA": Table({"reference_id": metadata_ids}),
        "TRIGGER_REFERENCE_BINS": Table({"reference_id": bin_ids}),
        "TRIGGER_TOPOLOGY_COUNTS": Table({"reference_id": metadata_ids[:1]}),
        "TRIGGER_SUBSET_HISTOGRAMS": Table({"reference_id": metadata_ids[:1]}),
    }

    with pytest.raises(ValueError, match=message):
        validate_run_outputs._validate_trigger_histogram_table_references(tables, "output.fits.zst")


def test_validate_trigger_histogram_file_rejects_missing_table_column(tmp_test_directory, mocker):
    output_file = Path(tmp_test_directory) / "trigger_histograms.fits.zst"
    table_names = (
        "TRIGGER_REFERENCE_METADATA",
        "TRIGGER_REFERENCE_BINS",
        "TRIGGER_TOPOLOGY_COUNTS",
        "TRIGGER_SUBSET_HISTOGRAMS",
    )
    tables = []
    for table_name in table_names:
        table = Table({"reference_id": ["reference_0"]})
        table.meta["EXTNAME"] = table_name
        tables.append(table)
    table_handler.write_tables(
        tables,
        output_file,
        file_type="FITS",
        metadata_documents={"METADATA": {"cta": {}}},
    )
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")

    with pytest.raises(KeyError, match="Missing required column production_index"):
        validate_trigger_histogram_file(output_file)


def test_validate_sim_events(tmp_test_directory):
    files = [tmp_test_directory / f"test_{i}.fits.zst" for i in range(2)]
    for path in files:
        table_handler.write_tables([Table({"id": range(4)}, meta={"EXTNAME": "SHOWERS"})], path)
    validate_sim_events(files, 4)
    with pytest.raises(ValueError, match="Inconsistent event counts"):
        validate_sim_events(files, 5)


def test_validate_sim_events_rejects_csv_files(tmp_test_directory):
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_sim_events(tmp_test_directory / "test_events.csv", 3)


def test_validate_event_numbers_missing_showers_table(tmp_test_directory):
    path = tmp_test_directory / "test_events.fits.zst"
    table_handler.write_tables([Table({"id": [1]}, meta={"EXTNAME": "OTHER_TABLE"})], path)
    with pytest.raises(ValueError, match="SHOWERS table not found"):
        validate_sim_events(path, 3)


def _indexed_histograms(include_edge=True):
    index = Table(
        {
            "reference_id": ["reference_0"],
            "histogram_name": ["energy"],
            "ndim": [1],
            "values_extver": [1],
            "edge_extvers": [json.dumps([2])],
            "axis_names": ["null"],
            "axis_units": ["null"],
        }
    )
    hdus = [
        fits.BinTableHDU(index, name=HISTOGRAM_INDEX),
        fits.ImageHDU(np.array([1.0, 2.0]), name=HISTOGRAM_VALUES, ver=1),
    ]
    if include_edge:
        hdus.append(fits.ImageHDU(np.array([0.0, 1.0, 2.0]), name=HISTOGRAM_EDGE, ver=2))
    return hdus


def _indexed_histogram_file(path, include_edge=True):
    fits.HDUList([fits.PrimaryHDU(), *_indexed_histograms(include_edge)]).writeto(path)


def test_fits_histogram_payload_accepts_indexed_image_extensions(tmp_test_directory):
    path = tmp_test_directory / "histograms.fits"
    _indexed_histogram_file(path)

    validate_run_outputs._validate_trigger_histogram_dense_payload(path, {"reference_0"})


def test_fits_histogram_payload_rejects_missing_image_extension(tmp_test_directory):
    path = tmp_test_directory / "histograms.fits"
    _indexed_histogram_file(path, include_edge=False)

    with pytest.raises(ValueError, match="references a missing image"):
        validate_run_outputs._validate_trigger_histogram_dense_payload(path, {"reference_0"})
