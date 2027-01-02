from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from simtools.histogram.fits import HISTOGRAM_EDGE, HISTOGRAM_INDEX, HISTOGRAM_VALUES
from simtools.io import fits_stream_writer, table_handler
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


@pytest.fixture
def reduced_product(tmp_test_directory, mocker, monkeypatch):
    """Write real compressed batches, isolating reference checks from schema details."""
    monkeypatch.setattr(validate_run_outputs, "_BATCH_ROWS", 1)
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")
    mocker.patch("simtools.sim_events.fits_output_validation.validate_simulation_metadata")
    mocker.patch("simtools.sim_events.fits_output_validation.validate_data.DataValidator")

    def write(tables):
        path = tmp_test_directory / "events.fits.zst"
        for name, table in tables.items():
            table.meta["EXTNAME"] = name
        fits_stream_writer.write_table_chunks(
            [list(tables.values())],
            path,
            metadata_documents={"METADATA": {}, "SIMULATION_METADATA": {}},
        )
        return path

    return write


def test_validate_reduced_event_data_file_validates_all_tables(reduced_product, mocker):
    tables = _reduced_event_tables()
    tables["SHOWERS"].add_row((1, 2, 0))
    path = reduced_product(tables)
    decompress = mocker.spy(table_handler.zstd, "open")
    assert validate_reduced_event_data_file(path) is True
    assert decompress.call_count == 1
    assert validate_run_outputs.validate_data.DataValidator.call_count == 4


@pytest.mark.parametrize("empty_showers", [True, False])
def test_validate_empty_triggers(reduced_product, empty_showers):
    tables = _reduced_event_tables()
    tables["TRIGGERS"] = tables["TRIGGERS"][:0]
    if empty_showers:
        tables["SHOWERS"] = tables["SHOWERS"][:0]
    assert validate_reduced_event_data_file(reduced_product(tables))


def test_validate_reduced_event_data_file_rejects_unmatched_trigger(reduced_product):
    path = reduced_product(_reduced_event_tables(trigger_shower_id=3))
    with pytest.raises(ValueError, match="triggers without matching showers"):
        validate_reduced_event_data_file(path)


def test_validate_reduced_event_data_file_rejects_missing_entries(reduced_product):
    tables = _reduced_event_tables()
    del tables["TRIGGERS"]
    path = reduced_product(tables)
    with pytest.raises(ValueError, match="missing required entries: TRIGGERS"):
        validate_reduced_event_data_file(path)


def test_validate_reduced_event_data_file_rejects_duplicate_entries(
    reduced_product, tmp_test_directory
):
    path = reduced_product(_reduced_event_tables())
    duplicate = Path(tmp_test_directory) / "duplicate.fits"
    with table_handler.open_fits(path) as hdus:
        fits.HDUList([hdu.copy() for hdu in hdus] + [hdus["SHOWERS"].copy()]).writeto(duplicate)
    with pytest.raises(ValueError, match="duplicate required entries: SHOWERS"):
        validate_reduced_event_data_file(duplicate)


def test_validate_reduced_event_data_file_rejects_non_fits_input(mocker):
    with pytest.raises(ValueError, match="must be a FITS file"):
        validate_reduced_event_data_file("events.csv")


def test_validate_reduced_event_data_file_rejects_unknown_file_id(reduced_product):
    tables = _reduced_event_tables()
    tables["TRIGGERS"]["file_id"][0] = 3
    path = reduced_product(tables)
    with pytest.raises(ValueError, match=r"references unknown file_id values: \[3\]"):
        validate_reduced_event_data_file(path)


def test_validate_reduced_event_data_file_rejects_duplicate_shower_key(reduced_product):
    path = reduced_product(_reduced_event_tables(duplicate_shower=True))
    with pytest.raises(ValueError, match="duplicate shower composite keys"):
        validate_reduced_event_data_file(path)


def test_validate_reduced_event_data_file_rejects_overflow(reduced_product):
    tables = _reduced_event_tables()
    tables["TRIGGERS"]["event_id"][0] = 2**32 + 2
    path = reduced_product(tables)
    with pytest.raises(ValueError, match="Invalid uint32 identifier"):
        validate_reduced_event_data_file(path)


def _write_trigger_histogram_file(output_file, topology_reference_id="reference_0", **index):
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
    fits_stream_writer.write_table_chunks(
        [[metadata, bins, topology, subset]],
        output_file,
        extra_hdus=_indexed_histograms(**index),
        metadata_documents={"METADATA": {"cta": {}}},
    )


def test_validate_trigger_histogram_file_validates_references_and_payload(
    tmp_test_directory, mocker
):
    output_file = Path(tmp_test_directory) / "trigger_histograms.fits.zst"
    _write_trigger_histogram_file(output_file)
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")

    decompress = mocker.spy(table_handler.zstd, "open")
    assert validate_trigger_histogram_file(output_file) is True
    assert decompress.call_count == 1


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
    with pytest.raises(ValueError, match="must be a FITS file"):
        validate_trigger_histogram_file("trigger_histograms.csv")


def test_validate_trigger_histogram_file_rejects_missing_entries(tmp_test_directory):
    path = tmp_test_directory / "trigger_histograms.fits.zst"
    fits_stream_writer.write_table_chunks([Table({"id": [1]}, meta={"EXTNAME": "OTHER"})], path)
    with pytest.raises(ValueError, match="missing required entries: TRIGGER_REFERENCE_METADATA"):
        validate_trigger_histogram_file(path)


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
    fits_stream_writer.write_table_chunks(
        [tables],
        output_file,
        extra_hdus=_indexed_histograms(),
        metadata_documents={"METADATA": {"cta": {}}},
    )
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")

    with pytest.raises(KeyError, match="Missing required column production_index"):
        validate_trigger_histogram_file(output_file)


def test_validate_sim_events(tmp_test_directory):
    files = [tmp_test_directory / f"test_{i}.fits.zst" for i in range(2)]
    for path in files:
        fits_stream_writer.write_table_chunks(
            [[Table({"id": range(4)}, meta={"EXTNAME": "SHOWERS"})]], path
        )
    validate_sim_events(files, 4)
    with pytest.raises(ValueError, match="Inconsistent event counts"):
        validate_sim_events(files, 5)


def test_validate_sim_events_rejects_csv_files(tmp_test_directory):
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_sim_events(tmp_test_directory / "test_events.csv", 3)


def test_validate_event_numbers_missing_showers_table(tmp_test_directory):
    path = tmp_test_directory / "test_events.fits.zst"
    fits_stream_writer.write_table_chunks(
        [[Table({"id": [1]}, meta={"EXTNAME": "OTHER_TABLE"})]], path
    )
    with pytest.raises(ValueError, match="SHOWERS table not found"):
        validate_sim_events(path, 3)


def _indexed_histograms(include_edge=True, index_id="reference_0"):
    index = Table(
        {
            "reference_id": [index_id],
            "histogram_name": ["energy"],
            "ndim": [1],
            "values_extver": [1],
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


@pytest.mark.parametrize(
    ("index", "message"),
    [
        ({"include_edge": False}, "references a missing image"),
        ({"index_id": "other"}, "histogram index references do not match"),
    ],
)
def test_invalid_histogram_payload(tmp_test_directory, mocker, index, message):
    path = tmp_test_directory / "histograms.fits"
    _write_trigger_histogram_file(path, **index)
    mocker.patch("simtools.sim_events.fits_output_validation.schema.validate_dict_using_schema")
    with pytest.raises(ValueError, match=message):
        validate_trigger_histogram_file(path)
