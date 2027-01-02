"""Unit tests for nsb_trigger_calculator."""

from unittest.mock import patch

import numpy as np
import pytest
from astropy.table import Table

from simtools.io import fits_stream_writer, table_handler
from simtools.simtel import nsb_trigger_calculator


def _write_fits(file_path, tables, metadata=None):
    """Write compressed FITS tables and optional metadata for tests."""
    for name, table in tables.items():
        table.meta["EXTNAME"] = name
    fits_stream_writer.write_table_chunks(
        [list(tables.values())], file_path, metadata_documents=metadata
    )


def _append_metadata(file_path, document):
    """Rewrite a FITS fixture with one metadata document."""
    if not file_path.exists():
        _write_fits(file_path, {"SHOWERS": Table({"event_id": []})})
    with table_handler.open_fits(file_path) as hdus:
        tables = {
            hdu.name: table_handler.read_tables(file_path, [hdu.name])[hdu.name]
            for hdu in hdus
            if hasattr(hdu, "columns")
        }
    _write_fits(file_path, tables, {"SIMULATION_METADATA": document})


def _write_nsb_fits(file_path, n_showers=0, n_triggers=None, threshold=None):
    """Create a minimal reduced event-data FITS file for NSB calculator tests."""
    tables = {"SHOWERS": Table({"event_id": list(range(n_showers))})}
    if n_triggers is not None:
        tables["TRIGGERS"] = Table({"event_id": list(range(n_triggers))})
    file_info_name = (
        f"gamma_run000001_asum{threshold}.simtel.zst"
        if threshold is not None
        else "gamma_run000001.simtel.zst"
    )
    tables["FILE_INFO"] = Table({"file_name": [file_info_name]})
    metadata = None
    if threshold is not None:
        metadata = {
            "SIMULATION_METADATA": _threshold_document("AnalogSum", "asum_threshold", threshold)
        }
    _write_fits(file_path, tables, metadata)


def _threshold_document(trigger, parameter, threshold):
    return {
        "inputs": {
            "files": [
                {
                    "sim_telarray_telescope_metadata": {
                        "1": {"values": {"default_trigger": trigger, parameter: str(threshold)}}
                    }
                }
            ]
        }
    }


def _write_threshold_metadata(file_path, trigger, parameter, threshold):
    _append_metadata(file_path, _threshold_document(trigger, parameter, threshold))


def test_extract_run_number_returns_none_when_missing(tmp_path):
    missing = tmp_path / "subdir" / "file.reduced_event_data.fits.zst"
    assert nsb_trigger_calculator.extract_run_number(missing) is None


def test_extract_run_number_decodes_bytes_and_returns_none_without_run(tmp_path):
    fits_file = tmp_path / "no_run.reduced_event_data.fits.zst"
    _write_fits(fits_file, {"FILE_INFO": Table({"file_name": [b"gamma_asum220.simtel.zst"]})})

    assert nsb_trigger_calculator.extract_run_number(fits_file) is None


def test_extract_threshold_returns_none_when_file_info_missing(tmp_path):
    missing = tmp_path / "subdir" / "file.reduced_event_data.fits.zst"
    assert nsb_trigger_calculator.extract_threshold(missing) is None


def test_parse_nsb_fits_file_returns_parsed_data(tmp_test_directory, mocker):
    fits_file = tmp_test_directory / "gamma_run000001_asum220.reduced_event_data.fits.zst"
    _write_nsb_fits(fits_file, n_showers=200, n_triggers=20, threshold=220)
    decompress = mocker.spy(table_handler.zstd, "open")

    result = nsb_trigger_calculator.parse_nsb_fits_file(fits_file)

    assert decompress.call_count == 1
    assert result == {
        "run": 1,
        "threshold": 220,
        "triggers": 20,
        "events": 200,
        "file_path": str(fits_file),
    }


def test_parse_nsb_fits_file_uses_zero_when_triggers_table_missing(tmp_path):
    fits_file = tmp_path / "gamma_run000001_asum220.reduced_event_data.fits.zst"
    _write_nsb_fits(fits_file, n_showers=200, n_triggers=None, threshold=220)

    result = nsb_trigger_calculator.parse_nsb_fits_file(fits_file)

    assert result["triggers"] == 0
    assert result["events"] == 200


def test_parse_nsb_fits_file_returns_none_when_events_table_missing(tmp_path):
    fits_file = tmp_path / "gamma_run000001_asum220.reduced_event_data.fits.zst"
    _write_fits(fits_file, {"TRIGGERS": Table({"event_id": [1]})})

    assert nsb_trigger_calculator.parse_nsb_fits_file(fits_file) is None


def test_parse_nsb_fits_file_returns_none_when_critical_info_is_missing(tmp_path):
    fits_file = tmp_path / "gamma_run000001.reduced_event_data.fits.zst"
    _write_nsb_fits(fits_file, n_showers=100, n_triggers=10)

    assert nsb_trigger_calculator.parse_nsb_fits_file(fits_file) is None


def test_parse_nsb_fits_files_filters_failed_parses(tmp_path):
    files = [tmp_path / "good.fits.zst", tmp_path / "bad.fits.zst"]

    with patch(
        "simtools.simtel.nsb_trigger_calculator.parse_nsb_fits_file",
        side_effect=[
            {"run": 1, "threshold": 220, "triggers": 10, "events": 100},
            None,
        ],
    ):
        assert nsb_trigger_calculator.parse_nsb_fits_files(files) == [
            {"run": 1, "threshold": 220, "triggers": 10, "events": 100}
        ]


def test_parse_nsb_fits_files_raises_when_all_parses_fail(tmp_path):
    with patch("simtools.simtel.nsb_trigger_calculator.parse_nsb_fits_file", return_value=None):
        with pytest.raises(ValueError, match="No FITS files could be parsed successfully"):
            nsb_trigger_calculator.parse_nsb_fits_files([tmp_path / "bad.fits.zst"])


def test_find_fits_files_raises_for_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError, match="No files found"):
        nsb_trigger_calculator.find_fits_files(tmp_path / "missing")


def test_find_fits_files_returns_sorted_matches(tmp_path):
    first = tmp_path / "gamma_run000001_asum220.reduced_event_data.fits.zst"
    second = tmp_path / "gamma_run000002_asum220.reduced_event_data.fits.zst"
    second.touch()
    first.touch()

    matches = nsb_trigger_calculator.find_fits_files(tmp_path)
    assert matches == [first, second]


def test_group_by_threshold_and_run():
    grouped = nsb_trigger_calculator.group_by_threshold_and_run(
        [
            {"threshold": 220, "run": 1, "triggers": 10, "events": 100},
            {"threshold": 220, "run": 2, "triggers": 20, "events": 100},
            {"threshold": 240, "run": 1, "triggers": 5, "events": 50},
        ]
    )

    assert grouped == {
        220: {
            1: {"triggers": 10, "events": 100},
            2: {"triggers": 20, "events": 100},
        },
        240: {
            1: {"triggers": 5, "events": 50},
        },
    }


def test_group_by_threshold_and_run_rejects_duplicate_runs():
    with pytest.raises(ValueError, match=r"Duplicate NSB input.*first\.fits.zst.*second\.fits.zst"):
        nsb_trigger_calculator.group_by_threshold_and_run(
            [
                {
                    "threshold": 220,
                    "run": 1,
                    "triggers": 10,
                    "events": 100,
                    "file_path": "first.fits.zst",
                },
                {
                    "threshold": 220,
                    "run": 1,
                    "triggers": 20,
                    "events": 100,
                    "file_path": "second.fits.zst",
                },
            ]
        )


def test_calculate_statistics_with_multiple_runs():
    stats = nsb_trigger_calculator.calculate_statistics(
        {
            220: {
                1: {"triggers": 10, "events": 100},
                2: {"triggers": 20, "events": 100},
            }
        },
        time_window=0.001,
    )

    threshold_stats = stats[220]
    assert threshold_stats["runs"] == {1: 10, 2: 20}
    assert threshold_stats["total_triggers"] == 30
    assert threshold_stats["total_events"] == 200
    assert threshold_stats["time_s"] == pytest.approx(0.2)
    assert threshold_stats["rate_hz"] == pytest.approx(150.0)
    assert threshold_stats["rate_khz"] == pytest.approx(0.15)
    assert threshold_stats["error_hz"] == pytest.approx(50.0)
    assert threshold_stats["num_runs"] == 2


def test_calculate_statistics_with_no_events_returns_zero_rate():
    stats = nsb_trigger_calculator.calculate_statistics(
        {220: {1: {"triggers": 0, "events": None}}},
        time_window=0.001,
    )

    assert stats[220]["runs"] == {}
    assert stats[220]["total_triggers"] == 0
    assert stats[220]["total_events"] == 0
    assert stats[220]["time_s"] == 0
    assert stats[220]["rate_hz"] == 0
    assert stats[220]["error_hz"] == 0
    assert stats[220]["num_runs"] == 0


def test_calculate_statistics_excludes_zero_event_runs():
    stats = nsb_trigger_calculator.calculate_statistics(
        {220: {1: {"triggers": 10, "events": 0}, 2: {"triggers": 20, "events": 100}}},
        time_window=0.001,
    )

    assert stats[220]["runs"] == {2: 20}
    assert stats[220]["num_runs"] == 1


@pytest.mark.parametrize("events", [float("nan"), float("inf")])
def test_calculate_statistics_excludes_nonfinite_event_counts(events):
    stats = nsb_trigger_calculator.calculate_statistics(
        {220: {1: {"triggers": 10, "events": events}}},
        time_window=0.001,
    )

    assert stats[220]["runs"] == {}
    assert stats[220]["num_runs"] == 0


def test_calculate_statistics_error_includes_poisson_term_for_equal_rates():
    stats = nsb_trigger_calculator.calculate_statistics(
        {220: {1: {"triggers": 10, "events": 100}, 2: {"triggers": 100, "events": 1000}}},
        time_window=0.001,
    )

    assert stats[220]["rate_hz"] == pytest.approx(100.0)
    # Poisson error sqrt(110) / 1.1 s exceeds the zero run scatter
    assert stats[220]["error_hz"] == pytest.approx(np.sqrt(110) / 1.1)


def test_calculate_statistics_single_run_has_poisson_error():
    stats = nsb_trigger_calculator.calculate_statistics(
        {220: {1: {"triggers": 10, "events": 100}}},
        time_window=0.001,
    )

    assert stats[220]["rate_hz"] == pytest.approx(100.0)
    assert stats[220]["error_hz"] == pytest.approx(np.sqrt(10) / 0.1)
    assert np.isnan(stats[220]["upper_limit_hz"])


def test_calculate_statistics_zero_triggers_gives_upper_limit():
    stats = nsb_trigger_calculator.calculate_statistics(
        {220: {1: {"triggers": 0, "events": 100}}},
        time_window=0.001,
    )

    assert stats[220]["rate_hz"] == 0
    assert stats[220]["error_hz"] == 0
    # 95 % Poisson upper limit for zero counts: 3 events over the exposure time 0.1 s
    assert stats[220]["upper_limit_hz"] == pytest.approx(30.0)


@pytest.mark.parametrize("time_window", [0, -1, float("nan"), float("inf")])
def test_calculate_statistics_rejects_invalid_time_window(time_window):
    with pytest.raises(ValueError, match="time_window must be finite and positive"):
        nsb_trigger_calculator.calculate_statistics({}, time_window=time_window)


def test_generate_ecsv_output_writes_table(tmp_path):
    output_file = tmp_path / "nsb_rates.ecsv"
    statistics = {
        220: {
            "runs": {1: 10, 2: 20},
            "total_triggers": 30,
            "total_events": 200,
            "time_s": 0.2,
            "rate_hz": 150.0,
            "rate_khz": 0.15,
            "error_hz": 1.0,
            "upper_limit_hz": np.nan,
            "num_runs": 2,
        },
        240: {
            "runs": {1: 5},
            "total_triggers": 5,
            "total_events": 100,
            "time_s": 0.1,
            "rate_hz": 50.0,
            "rate_khz": 0.05,
            "error_hz": 0.0,
            "upper_limit_hz": np.nan,
            "num_runs": 1,
        },
    }

    nsb_trigger_calculator.generate_ecsv_output(statistics, output_file, time_window=0.001)

    table = Table.read(output_file, format="ascii.ecsv")
    assert list(table["threshold"]) == [220, 240]
    assert "run1" in table.colnames
    assert "run2" in table.colnames
    assert table.meta["comments"][0] == "Total events: 300"
    assert "Upper limit (Hz)" in table.colnames


def test_generate_ecsv_output_raises_for_empty_statistics(tmp_path):
    with pytest.raises(ValueError, match="No statistics to write"):
        nsb_trigger_calculator.generate_ecsv_output({}, tmp_path / "empty.ecsv", 0.001)


@pytest.mark.parametrize("write_output", [False, True])
def test_derive_nsb_triggers_pipeline_output_toggle(tmp_path, write_output):
    output_file = tmp_path / "rates.ecsv"
    args = {"root_dir": tmp_path, "time_window": 0.001}
    if write_output:
        args["output"] = output_file

    with (
        patch("simtools.simtel.nsb_trigger_calculator.find_fits_files", return_value=["f1"]),
        patch(
            "simtools.simtel.nsb_trigger_calculator.parse_nsb_fits_files",
            return_value=[{"threshold": 220, "run": 1, "triggers": 10, "events": 100}],
        ),
        patch(
            "simtools.simtel.nsb_trigger_calculator.group_by_threshold_and_run",
            return_value={220: {1: {"triggers": 10, "events": 100}}},
        ),
        patch(
            "simtools.simtel.nsb_trigger_calculator.calculate_statistics",
            return_value={
                220: {
                    "rate_hz": 100.0,
                    "rate_khz": 0.1,
                    "error_hz": 0.0,
                    "total_triggers": 10,
                    "num_runs": 1,
                }
            },
        ),
        patch("simtools.simtel.nsb_trigger_calculator.generate_ecsv_output") as mock_generate,
    ):
        stats = nsb_trigger_calculator.derive_nsb_triggers(args)

    assert stats[220]["rate_hz"] == 100
    if write_output:
        mock_generate.assert_called_once()
    else:
        mock_generate.assert_not_called()


def test_derive_nsb_triggers_raises_for_missing_time_window(tmp_path):
    with pytest.raises(ValueError, match="Missing required argument 'time_window'"):
        nsb_trigger_calculator.derive_nsb_triggers({"root_dir": tmp_path})


@pytest.mark.parametrize("time_window", [0, -1e-9, float("nan"), float("inf")])
def test_derive_nsb_triggers_raises_for_invalid_time_window(tmp_path, time_window):
    with pytest.raises(ValueError, match="Argument 'time_window' must be finite and > 0"):
        nsb_trigger_calculator.derive_nsb_triggers(
            {"root_dir": tmp_path, "time_window": time_window}
        )


def test_derive_nsb_triggers_raises_for_non_numeric_time_window(tmp_path):
    with pytest.raises(ValueError, match="must be a number"):
        nsb_trigger_calculator.derive_nsb_triggers(
            {"root_dir": tmp_path, "time_window": "not-a-number"}
        )


@pytest.mark.parametrize(
    ("trigger", "parameter"),
    [
        ("AnalogSum", "asum_threshold"),
        ("DigitalSum", "dsum_threshold"),
        ("Majority", "discriminator_threshold"),
    ],
)
@pytest.mark.parametrize("threshold", [0, 7, 7.2, 7.4, 8, 9])
def test_extract_threshold_preserves_decimals(tmp_test_directory, trigger, parameter, threshold):
    file_path = tmp_test_directory / "events.fits.zst"
    _write_threshold_metadata(file_path, trigger, parameter, threshold)
    assert nsb_trigger_calculator.extract_threshold(file_path) == pytest.approx(threshold)


def test_nsb_grouping_preserves_decimal_thresholds(tmp_test_directory):
    parsed = []
    for threshold in (7, 7.2, 7.4):
        file_path = tmp_test_directory / f"gamma_asum{threshold}.fits.zst"
        _write_nsb_fits(file_path, n_showers=10, n_triggers=2, threshold=threshold)
        parsed.append(nsb_trigger_calculator.parse_nsb_fits_file(file_path))
    grouped = nsb_trigger_calculator.group_by_threshold_and_run(parsed)
    assert set(grouped) == {7, 7.2, 7.4}
    assert all(data[1]["triggers"] == 2 for data in grouped.values())


@pytest.mark.parametrize("threshold", ["bad", "nan", "inf", "-inf", -1])
def test_extract_threshold_rejects_invalid_values(tmp_test_directory, threshold):
    file_path = tmp_test_directory / "gamma_run000001_asum220.fits.zst"
    _write_threshold_metadata(file_path, "AnalogSum", "asum_threshold", threshold)
    assert nsb_trigger_calculator.extract_threshold(file_path) is None


def test_extract_threshold_does_not_fall_back_to_filename(tmp_test_directory):
    file_path = tmp_test_directory / "gamma_run000001_asum220.fits.zst"
    _write_fits(
        file_path, {"FILE_INFO": Table({"file_name": ["gamma_run000001_asum220.simtel.zst"]})}
    )
    assert nsb_trigger_calculator.extract_threshold(file_path) is None


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"default_trigger": "unknown"},
        {"default_trigger": "AnalogSum"},
        {"default_trigger": "AnalogSum", "asum_threshold": None},
        {"default_trigger": "AnalogSum", "asum_threshold": True},
        {"default_trigger": "AnalogSum", "asum_threshold": []},
    ],
)
def test_extract_threshold_rejects_incomplete_metadata(tmp_test_directory, values):
    metadata = {
        "inputs": {"files": [{"sim_telarray_telescope_metadata": {"1": {"values": values}}}]}
    }
    file_path = tmp_test_directory / "events.fits.zst"
    _write_fits(file_path, {"SHOWERS": Table({"event_id": []})}, {"SIMULATION_METADATA": metadata})
    assert nsb_trigger_calculator.extract_threshold(file_path) is None


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ([], None),
        ([{}], None),
        ([{"1": {"values": None}}], None),
        ([{"1": {"values": {"default_trigger": "AnalogSum", "asum_threshold": 7.2}}}] * 2, 7.2),
        ([{"1": {"values": {"default_trigger": "AnalogSum", "asum_threshold": 7.2}}}, {}], None),
    ],
)
def test_extract_threshold_validates_all_inputs(tmp_test_directory, sources, expected):
    metadata = {
        "inputs": {
            "files": [{"sim_telarray_telescope_metadata": telescopes} for telescopes in sources]
        }
    }
    file_path = tmp_test_directory / "events.fits.zst"
    _write_fits(file_path, {"SHOWERS": Table({"event_id": []})}, {"SIMULATION_METADATA": metadata})
    result = nsb_trigger_calculator.extract_threshold(file_path)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("trigger", "parameter", "value", "expected"),
    [
        ("AnalogSum", "asum_threshold", 7.2, 7.2),
        ("AnalogSum", "asum_threshold", 7.4, None),
        ("Majority", "discriminator_threshold", 7.2, None),
    ],
)
def test_extract_threshold_validates_all_telescopes(
    tmp_test_directory, trigger, parameter, value, expected
):
    metadata = {
        "inputs": {
            "files": [
                {
                    "sim_telarray_telescope_metadata": {
                        "1": {
                            "values": {
                                "default_trigger": "AnalogSum",
                                "asum_threshold": "7.2",
                                "discriminator_threshold": "9999",
                            }
                        },
                        "2": {"values": {"default_trigger": trigger, parameter: value}},
                    }
                }
            ]
        }
    }
    file_path = tmp_test_directory / "events.fits.zst"
    _write_fits(
        file_path,
        {"FILE_INFO": Table({"file_name": ["gamma_run000001_asum999.simtel.zst"]})},
        {"SIMULATION_METADATA": metadata},
    )
    result = nsb_trigger_calculator.extract_threshold(file_path)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("document", ["not-json", "null", "{}"])
def test_extract_threshold_rejects_malformed_document(tmp_test_directory, document):
    file_path = tmp_test_directory / "events.fits.zst"
    _write_fits(file_path, {"SHOWERS": Table({"event_id": []})}, {"SIMULATION_METADATA": document})
    assert nsb_trigger_calculator.extract_threshold(file_path) is None
