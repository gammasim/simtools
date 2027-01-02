"""Unit tests for bias_curve_generator."""

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from astropy import units as u
from astropy.table import Table

from simtools.applications import derive_bias_curves
from simtools.configuration.commandline_parser import CommandLineParser
from simtools.io import fits_stream_writer, table_handler
from simtools.simtel import bias_curve_generator
from simtools.simtel.telescope_trigger_rates import NoTriggeredEventsError
from simtools.visualization.matplotlib_backend import pyplot as plt
from tests.unit_tests.builders.tables import write_reduced_event_file

PARAMETER_NAME = "parameter_name"


def _base_args(tmp_path):
    return {
        "event_data_directory": tmp_path,
        "figure_file": tmp_path / "bias_curve.png",
        "site": "North",
        "model_version": "7.0.0",
        "telescope": "LSTN-01",
        "scaling_factor": 1.35,
        "proton_intersection_fraction": 0.1,
        "parameter_version": "test",
        "overwrite_model_parameters": False,
        "title": "Trigger Rate Bias Curves",
    }


def _write_file_info_fits(file_path, file_name, threshold=220, extra_tables=()):
    """Create a FITS file with run and explicit telescope threshold metadata."""
    metadata = None
    if threshold is not None:
        metadata = {
            "SIMULATION_METADATA": {
                "inputs": {
                    "files": [
                        {
                            "sim_telarray_telescope_metadata": {
                                "1": {
                                    "values": {
                                        "default_trigger": "AnalogSum",
                                        "asum_threshold": str(threshold),
                                    }
                                }
                            }
                        }
                    ]
                }
            }
        }
    table = Table({"file_name": [file_name]}, meta={"EXTNAME": "FILE_INFO"})
    fits_stream_writer.write_table_chunks(
        [[table, *extra_tables]], file_path, metadata_documents=metadata
    )


def test_calculate_time_window_requires_telescope(tmp_path, run_context):
    args = _base_args(tmp_path)
    args["telescope"] = ""

    with pytest.raises(ValueError, match="telescope must be provided"):
        bias_curve_generator._calculate_time_window(args, run_context)


@pytest.mark.parametrize(
    ("disc_bins", "fadc_bins", "effective_bins"), [(68, 75, 75), (100, 75, 100)]
)
def test_calculate_time_window_reads_telescope_model(
    tmp_test_directory, run_context, disc_bins, fadc_bins, effective_bins
):
    args = _base_args(tmp_test_directory)

    telescope_model = MagicMock()
    telescope_model.get_parameter_value.side_effect = {
        "disc_bins": disc_bins,
        "fadc_bins": fadc_bins,
        "fadc_mhz": 1024,
    }.__getitem__

    with (
        patch("simtools.simtel.bias_curve_generator.TelescopeModel", return_value=telescope_model),
    ):
        time_window = bias_curve_generator._calculate_time_window(args, run_context)

    assert time_window == pytest.approx(effective_bins / (1024 * 1e6))


def test_extract_nsb_rates_uses_gamma_fits(tmp_path):
    args = _base_args(tmp_path)
    fits_file = tmp_path / "gamma_run000001_asum220.reduced_event_data.fits.zst"
    fits_file.touch()

    with patch(
        "simtools.simtel.bias_curve_generator._run_nsb_trigger_derivation",
        return_value={220: {"rate_hz": 10.0}},
    ) as mock_run:
        result = bias_curve_generator._extract_nsb_rates(args, time_window=0.001)

    assert result == {220: {"rate_hz": 10.0}}
    mock_run.assert_called_once_with(tmp_path, args, 0.001)


def test_extract_nsb_rates_raises_when_no_logs(tmp_path):
    args = _base_args(tmp_path)

    with pytest.raises(
        FileNotFoundError,
        match=r"No gamma\*\.reduced_event_data\.fits.zst files found",
    ):
        bias_curve_generator._extract_nsb_rates(args, time_window=0.001)


@pytest.mark.parametrize("include_proton", [False, True])
def test_group_fits_files_by_threshold_and_run(tmp_test_directory, include_proton, mocker):
    directory = Path(tmp_test_directory)
    valid = directory / "proton_run000001_asum220.reduced_event_data.fits.zst"
    if include_proton:
        _write_file_info_fits(valid, "proton_run000001_asum220.simtel.zst")
    _write_file_info_fits(
        directory / "gamma_run000001_asum220.reduced_event_data.fits.zst",
        "gamma_run000001_asum220.simtel.zst",
    )
    _write_file_info_fits(
        directory / "proton_missing_threshold.reduced_event_data.fits.zst",
        "proton_run000001.simtel.zst",
        threshold=None,
    )

    decompress = mocker.spy(table_handler.zstd, "open")
    grouped = bias_curve_generator._group_fits_files_by_threshold_and_run(directory)
    assert decompress.call_count == 1 + int(include_proton)

    assert grouped == ({220: {1: valid}} if include_proton else {})


def test_group_fits_files_by_threshold_and_run_rejects_duplicates(tmp_path):
    first = tmp_path / "a" / "proton_run000001_asum220.reduced_event_data.fits.zst"
    second = tmp_path / "b" / "proton_run000001_asum220.reduced_event_data.fits.zst"
    first.parent.mkdir()
    second.parent.mkdir()
    _write_file_info_fits(first, "proton_run000001_asum220.simtel.zst")
    _write_file_info_fits(second, "proton_run000001_asum220.simtel.zst")

    with pytest.raises(ValueError, match=r"Duplicate proton input.*a.*b"):
        bias_curve_generator._group_fits_files_by_threshold_and_run(tmp_path)


def test_extract_proton_rates_raises_when_no_files(tmp_path, run_context):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator._group_fits_files_by_threshold_and_run",
        return_value={},
    ):
        with pytest.raises(
            FileNotFoundError,
            match="No proton FITS files with threshold metadata found",
        ):
            bias_curve_generator._extract_proton_rates(args, run_context)


def test_extract_proton_rates_calculates_statistics_per_threshold(tmp_path, run_context):
    args = _base_args(tmp_path)
    grouped_files = {
        240: {2: tmp_path / "run2.fits.zst"},
        220: {1: tmp_path / "run1.fits.zst", 3: tmp_path / "run3.fits.zst"},
    }

    with (
        patch(
            "simtools.simtel.bias_curve_generator._group_fits_files_by_threshold_and_run",
            return_value=grouped_files,
        ),
        patch(
            "simtools.simtel.bias_curve_generator._calculate_proton_statistics_for_threshold",
            side_effect=[
                {"runs": {1: 10.0, 3: 12.0}, "rate_hz": 11.0, "error_hz": 1.0, "num_runs": 2},
                {"runs": {2: 5.0}, "rate_hz": 5.0, "error_hz": 0.0, "num_runs": 1},
            ],
        ) as mock_calc,
    ):
        stats = bias_curve_generator._extract_proton_rates(args, run_context)

    assert stats == {
        220: {"runs": {1: 10.0, 3: 12.0}, "rate_hz": 11.0, "error_hz": 1.0, "num_runs": 2},
        240: {"runs": {2: 5.0}, "rate_hz": 5.0, "error_hz": 0.0, "num_runs": 1},
    }
    assert mock_calc.call_count == 2
    assert mock_calc.call_args_list[0].args == (grouped_files[220], args, run_context)
    assert mock_calc.call_args_list[1].args == (grouped_files[240], args, run_context)


def test_calculate_proton_statistics_for_threshold_uses_all_rates(tmp_path, run_context):
    files = {
        1: tmp_path / "run1.fits.zst",
        2: tmp_path / "run2.fits.zst",
        3: tmp_path / "run3.fits.zst",
    }

    with patch(
        "simtools.simtel.bias_curve_generator._calculate_proton_rate_for_file",
        side_effect=[(10.0, 1.0), (12.0, 1.0), (20.0, 1.0)],
    ):
        stats = bias_curve_generator._calculate_proton_statistics_for_threshold(
            files, {}, run_context
        )

    assert stats["runs"] == {1: 10.0, 2: 12.0, 3: 20.0}
    assert stats["rate_hz"] == pytest.approx(14.0)
    # Run scatter (std / sqrt(3) = 3.055 Hz) exceeds the statistical error (sqrt(3) / 3 Hz).
    assert stats["error_hz"] == pytest.approx(np.std([10.0, 12.0, 20.0], ddof=1) / np.sqrt(3))
    assert stats["num_runs"] == 3


def test_calculate_proton_statistics_uses_statistical_error_above_scatter(
    tmp_test_directory, run_context
):
    directory = Path(tmp_test_directory)
    files = {
        run: write_reduced_event_file(
            directory / f"run{run}.fits.zst", simulated=[4], triggered=[2]
        )
        for run in (1, 2)
    }

    stats = bias_curve_generator._calculate_proton_statistics_for_threshold(
        files, _base_args(directory), run_context
    )

    # Efficiency 0.5 +- 0.25 per run, averaged over two runs without scatter.
    assert stats["rate_hz"] > 0
    assert math.isclose(stats["error_hz"] / stats["rate_hz"], 0.5 / np.sqrt(2), rel_tol=1e-9)


def test_trigger_threshold_from_single_triggered_proton_event(tmp_test_directory, run_context):
    """A single run with one simulated and triggered event in a bin can be fitted."""
    directory = Path(tmp_test_directory)
    proton = {}
    for threshold in (1, 3):
        event_file = write_reduced_event_file(
            directory / f"asum{threshold}.fits.zst", simulated=[1, 5], triggered=[1, 0]
        )
        proton[threshold] = bias_curve_generator._calculate_proton_statistics_for_threshold(
            {1: event_file}, _base_args(directory), run_context
        )
        # Efficiency error 1 / (1 + 1) of the fully efficient bin.
        relative_error = proton[threshold]["error_hz"] / proton[threshold]["rate_hz"]
        assert math.isclose(relative_error, 0.5, rel_tol=1e-9)

    # The NSB rate falls by a decade per unit and crosses the flat proton curve at 2.
    crossing_rate = 0.1 * proton[1]["rate_hz"]
    nsb = {
        t: {"rate_hz": crossing_rate * 10.0 ** (2 - t), "error_hz": crossing_rate * 10.0 ** (1 - t)}
        for t in (1, 3)
    }
    threshold = bias_curve_generator._calculate_trigger_threshold(
        {"scaling_factor": 1, "proton_intersection_fraction": 0.1}, nsb, proton
    )
    assert math.isclose(threshold, 2.0, rel_tol=1e-9)


def test_calculate_proton_statistics_for_threshold_fails_on_lost_run(tmp_path, run_context):
    files = {1: tmp_path / "run1.fits.zst", 2: tmp_path / "run2.fits.zst"}

    with (
        patch(
            "simtools.simtel.bias_curve_generator._calculate_proton_rate_for_file",
            side_effect=[(10.0, 1.0), None],
        ),
        pytest.raises(ValueError, match=r"run2\.fits\.zst"),
    ):
        bias_curve_generator._calculate_proton_statistics_for_threshold(files, {}, run_context)


def test_calculate_proton_rate_for_file_with_array_layout(tmp_path, run_context):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates_with_errors",
        return_value={"array": (5 * u.Hz, 0.5 * u.Hz)},
    ):
        assert bias_curve_generator._calculate_proton_rate_for_file(
            tmp_path / "events.fits.zst", args, run_context
        ) == pytest.approx((5.0, 0.5))


def test_calculate_proton_rate_for_file_returns_zero_without_triggered_events(
    tmp_path, run_context
):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates_with_errors",
        side_effect=NoTriggeredEventsError("No triggered events"),
    ):
        assert bias_curve_generator._calculate_proton_rate_for_file(
            tmp_path / "events.fits.zst", args, run_context
        ) == pytest.approx((0.0, 0.0))


def test_calculate_proton_rate_for_file_logs_unexpected_error_with_file_name(
    tmp_path, run_context, caplog
):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates_with_errors",
        side_effect=TypeError("'NoneType' object is not subscriptable"),
    ):
        assert (
            bias_curve_generator._calculate_proton_rate_for_file(
                tmp_path / "events.fits.zst", args, run_context
            )
            is None
        )
    assert "events.fits.zst" in caplog.text


def test_calculate_proton_rate_for_file_returns_none_without_telescope_config(
    tmp_path, run_context
):
    assert (
        bias_curve_generator._calculate_proton_rate_for_file(
            tmp_path / "events.fits.zst", {}, run_context
        )
        is None
    )


def test_write_proton_ecsv_writes_table(tmp_path):
    output_file = tmp_path / "proton.ecsv"
    proton_stats = {
        220: {
            "runs": {1: 10.0, 2: 20.0},
            "rate_hz": 15.126,
            "error_hz": 5.889,
            "num_runs": 2,
        },
        240: {"runs": {1: 5.0}, "rate_hz": 5.0, "error_hz": 0.0, "num_runs": 1},
    }

    bias_curve_generator._write_proton_ecsv(proton_stats, output_file)

    table = Table.read(output_file, format="ascii.ecsv")
    assert list(table["threshold"]) == [220, 240]
    assert "run1" in table.colnames
    assert "run2" in table.colnames
    assert table["Rate (Hz)"][0] == pytest.approx(15.13)
    assert table["Error (Hz)"][0] == pytest.approx(5.89)

    output_text = output_file.read_text(encoding="utf-8")
    assert "220 10.0 20.0 15.13 5.89 2" in output_text


def test_write_proton_ecsv_raises_for_empty_stats(tmp_path):
    with pytest.raises(ValueError, match="No proton statistics to write"):
        bias_curve_generator._write_proton_ecsv({}, tmp_path / "empty.ecsv")


def test_write_bias_curve_ecsv_writes_combined_table(tmp_path):
    output_file = tmp_path / "bias.ecsv"

    bias_curve_generator._write_bias_curve_ecsv(
        nsb_stats={220: {"rate_hz": 100.125, "error_hz": 1.234, "upper_limit_hz": np.nan}},
        proton_stats={
            220: {"rate_hz": 5.987, "error_hz": 0.456},
            240: {"rate_hz": 7.0, "error_hz": 0.0},
        },
        output_file=output_file,
    )

    table = Table.read(output_file, format="ascii.ecsv")
    assert list(table["threshold"]) == [220, 240]
    assert table["NSB rate (Hz)"][0] == pytest.approx(100.12)
    assert np.isnan(table["NSB rate (Hz)"][1])
    assert table["NSB error (Hz)"][0] == pytest.approx(1.23)
    assert np.isnan(table["NSB error (Hz)"][1])
    assert table["Proton rate (Hz)"][0] == pytest.approx(5.99)
    assert table["Proton rate (Hz)"][1] == pytest.approx(7.0)
    assert table["Proton error (Hz)"][0] == pytest.approx(0.46)
    assert table["Proton error (Hz)"][1] == pytest.approx(0.0)

    output_text = output_file.read_text(encoding="utf-8")
    assert "220 100.12 1.23 nan 5.99 0.46" in output_text


def test_bias_curve_table_has_nsb_upper_limit_without_nsb_table_file(tmp_test_directory):
    for run, (threshold, n_triggers) in enumerate([(220, 5), (240, 0)], start=1):
        file_name = f"gamma_run{run:06d}"
        events = [
            Table({"event_id": np.arange(n_rows)}, meta={"EXTNAME": name})
            for name, n_rows in (("SHOWERS", 100), ("TRIGGERS", n_triggers))
        ]
        _write_file_info_fits(
            tmp_test_directory / f"{file_name}.reduced_event_data.fits.zst",
            f"{file_name}.simtel.zst",
            threshold=threshold,
            extra_tables=events,
        )
    output_file = tmp_test_directory / "bias.ecsv"

    # no nsb_table_file: the bias-curve table is the only NSB output
    nsb_stats = bias_curve_generator._extract_nsb_rates(
        _base_args(tmp_test_directory), time_window=0.001
    )
    bias_curve_generator._write_bias_curve_ecsv(
        nsb_stats, {260: {"rate_hz": 7.0, "error_hz": 0.0}}, output_file
    )

    table = Table.read(output_file, format="ascii.ecsv")
    assert list(table["threshold"]) == [220, 240, 260]
    np.testing.assert_allclose(table["NSB rate (Hz)"], [50.0, 0.0, np.nan])
    # 95 % upper limit of 3 counts in 100 events of 1 ms
    np.testing.assert_allclose(table["NSB upper limit (Hz)"], [np.nan, 30.0, np.nan])


def test_generate_bias_curves_raises_when_no_nsb_inputs_exist(tmp_path):
    args = _base_args(tmp_path)
    args["nsb_table_file"] = tmp_path / "nsb.ecsv"

    with (
        patch("simtools.simtel.bias_curve_generator._calculate_time_window", return_value=0.001),
        patch("simtools.simtel.bias_curve_generator._extract_nsb_rates", return_value={}),
        patch("simtools.simtel.bias_curve_generator._extract_proton_rates") as mock_extract_proton,
        patch(
            "simtools.simtel.bias_curve_generator._resolve_plot_output_path",
            return_value=tmp_path / "bias.png",
        ),
        patch("simtools.simtel.bias_curve_generator._plot_bias_curves") as mock_plot,
        patch("simtools.simtel.bias_curve_generator._write_bias_curve_ecsv") as mock_write_bias,
    ):
        with pytest.raises(FileNotFoundError, match="No NSB input files found"):
            bias_curve_generator.generate_bias_curves(args)

    mock_extract_proton.assert_not_called()
    mock_plot.assert_not_called()
    mock_write_bias.assert_not_called()


def test_generate_bias_curves_raises_when_no_proton_inputs_exist(tmp_path):
    args = _base_args(tmp_path)

    with (
        patch("simtools.simtel.bias_curve_generator._calculate_time_window", return_value=0.001),
        patch(
            "simtools.simtel.bias_curve_generator._extract_nsb_rates",
            return_value={220: {"rate_hz": 100.0}},
        ),
        patch("simtools.simtel.bias_curve_generator._extract_proton_rates", return_value={}),
        patch("simtools.simtel.bias_curve_generator._plot_bias_curves") as mock_plot,
        patch("simtools.simtel.bias_curve_generator._write_bias_curve_ecsv") as mock_write_bias,
    ):
        with pytest.raises(FileNotFoundError, match="No proton input files found"):
            bias_curve_generator.generate_bias_curves(args)

    mock_plot.assert_not_called()
    mock_write_bias.assert_not_called()


def test_calculate_trigger_threshold_success():
    """Test successful trigger threshold calculation with intersecting curves."""

    # Create sample data where NSB and 1.35*proton curves intersect
    # Need NSB > scaled_proton at low threshold and NSB < scaled_proton at high threshold
    nsb_stats = {
        220: {"rate_hz": 1500.0, "error_hz": 50.0},
        250: {"rate_hz": 1000.0, "error_hz": 30.0},
        280: {"rate_hz": 400.0, "error_hz": 20.0},  # Lower NSB to ensure sign change
    }
    proton_stats = {
        220: {"rate_hz": 11000.0, "error_hz": 40.0},
        250: {"rate_hz": 7400.0, "error_hz": 25.0},
        280: {"rate_hz": 3700.0, "error_hz": 15.0},
    }

    args = {"scaling_factor": 1.35, "proton_intersection_fraction": 0.1}
    threshold = bias_curve_generator._calculate_trigger_threshold(args, nsb_stats, proton_stats)
    # Intersection of the fits weighted by the errors in log10(rate).
    assert threshold == pytest.approx(235.018393199691)


def test_calculate_trigger_threshold_no_valid_points():
    """Test that ValueError is raised when no valid threshold points exist."""
    args = {"scaling_factor": 1.35, "proton_intersection_fraction": 0.1}
    nsb_stats = {}
    proton_stats = {}

    with pytest.raises(ValueError, match="At least two finite positive rates"):
        bias_curve_generator._calculate_trigger_threshold(args, nsb_stats, proton_stats)


def test_calculate_trigger_threshold_no_intersection():
    """Test that ValueError is raised when curves don't intersect."""
    args = {"scaling_factor": 1.35, "proton_intersection_fraction": 0.1}
    # Parallel curves: NSB rates are always higher than the scaled proton rates
    nsb_stats = {
        220: {"rate_hz": 1000.0, "error_hz": 50.0},
        250: {"rate_hz": 800.0, "error_hz": 30.0},
        280: {"rate_hz": 640.0, "error_hz": 20.0},
    }
    proton_stats = {
        220: {"rate_hz": 500.0, "error_hz": 40.0},
        250: {"rate_hz": 400.0, "error_hz": 25.0},
        280: {"rate_hz": 320.0, "error_hz": 15.0},
    }

    with pytest.raises(ValueError, match="Could not find intersection point"):
        bias_curve_generator._calculate_trigger_threshold(args, nsb_stats, proton_stats)


def test_calculate_trigger_threshold_with_nan_values():
    """Test that NaN values are filtered out correctly."""

    # Mix of valid and NaN values - need at least 2 valid points with sign change
    nsb_stats = {
        220: {"rate_hz": np.nan, "error_hz": 50.0},  # Invalid
        250: {"rate_hz": 1000.0, "error_hz": 30.0},  # Valid
        280: {"rate_hz": 400.0, "error_hz": 20.0},  # Valid - adjusted to create sign change
    }
    proton_stats = {
        220: {"rate_hz": 7000.0, "error_hz": 40.0},
        250: {"rate_hz": 7400.0, "error_hz": 25.0},
        280: {"rate_hz": 3700.0, "error_hz": 15.0},
    }

    # Should work with the valid points (250, 280) and find intersection
    args = {"scaling_factor": 1.35, "proton_intersection_fraction": 0.1}
    threshold = bias_curve_generator._calculate_trigger_threshold(args, nsb_stats, proton_stats)

    assert threshold is not None
    # Intersection should be between 250 and 280
    assert 250 <= threshold <= 280


def test_export_trigger_threshold_as_model_parameter(run_context):
    """Test successful export of trigger threshold as model parameter."""
    args = {
        "telescope": "LSTN-01",
        "site": "North",
        "model_version": "7.0.0",
        "parameter_version": "1.0.0",
    }

    with patch(
        "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_parameter"
    ) as mock_write:
        with patch("simtools.simtel.bias_curve_generator.TelescopeModel") as mock_tel:
            mock_model = MagicMock()
            mock_model.get_parameter_value.return_value = "DigitalSum"
            mock_tel.return_value = mock_model

            bias_curve_generator._export_trigger_threshold_as_model_parameter(
                args, 250.0, context=run_context
            )

        # Verify the model parameter was written with correct values
        mock_write.assert_called_once()
        call_kwargs = mock_write.call_args.kwargs
        assert call_kwargs[PARAMETER_NAME] == "dsum_threshold"
        assert call_kwargs["value"] == 250  # int for DigitalSum
        assert call_kwargs["instrument"] == "LSTN-01"
        assert call_kwargs["parameter_version"] == "1.0.0"
        assert call_kwargs["unit"] == "count"
        assert call_kwargs["check_for_existing_parameter"] is False


@pytest.mark.parametrize(
    ("default_trigger", PARAMETER_NAME),
    [("AnalogSum", "asum_threshold"), ("majority", "discriminator_threshold")],
)
def test_export_trigger_threshold_in_millivolts(default_trigger, parameter_name, run_context):
    """Export rounded floating-point thresholds for AnalogSum and Majority."""
    args = {
        "telescope": "LSTN-01",
        "site": "North",
        "model_version": "7.0.0",
        "parameter_version": "1.0.0",
    }

    with patch(
        "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_parameter"
    ) as mock_write:
        with patch("simtools.simtel.bias_curve_generator.TelescopeModel") as mock_tel:
            mock_model = MagicMock()
            mock_model.get_parameter_value.return_value = default_trigger
            mock_tel.return_value = mock_model

            bias_curve_generator._export_trigger_threshold_as_model_parameter(
                args, 250.567, context=run_context
            )

        # Verify the parameter, unit, type, and rounding for each trigger.
        mock_write.assert_called_once()
        call_kwargs = mock_write.call_args.kwargs
        assert call_kwargs[PARAMETER_NAME] == parameter_name
        assert isinstance(call_kwargs["value"], float)
        assert call_kwargs["value"] == pytest.approx(250.57, abs=1e-9)
        assert call_kwargs["instrument"] == "LSTN-01"
        assert call_kwargs["parameter_version"] == "1.0.0"
        assert call_kwargs["unit"] == "mV"
        assert call_kwargs["check_for_existing_parameter"] is False


def test_export_trigger_threshold_handles_missing_telescope(run_context):
    """Test that missing telescope name defaults to 'unknown' and function returns early."""
    args = {"parameter_version": "1.0.0"}  # No telescope, no site, no model_version

    with patch(
        "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_parameter"
    ) as mock_write:
        with patch("simtools.simtel.bias_curve_generator._logger") as mock_logger:
            bias_curve_generator._export_trigger_threshold_as_model_parameter(
                args, 250.0, context=run_context
            )

        # Should warn about missing telescope and then fail when trying to create TelescopeModel
        assert mock_logger.warning.call_count >= 1
        # Write should not be called since we can't create TelescopeModel without site/model_version
        mock_write.assert_not_called()


def test_export_trigger_threshold_handles_exception(run_context):
    """Test that exceptions during export are caught and logged."""
    args = {
        "telescope": "LSTN-01",
        "parameter_version": "1.0.0",
        "site": "North",
        "model_version": "7.0.0",
    }

    with patch(
        "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_parameter"
    ) as mock_write:
        mock_write.side_effect = OSError("Disk full")

        with patch("simtools.simtel.bias_curve_generator.TelescopeModel") as mock_tel:
            mock_model = MagicMock()
            mock_model.get_parameter_value.return_value = "DigitalSum"
            mock_tel.return_value = mock_model

            with patch("simtools.simtel.bias_curve_generator._logger") as mock_logger:
                bias_curve_generator._export_trigger_threshold_as_model_parameter(
                    args, 250.0, context=run_context
                )

            # Should catch the exception and log warning
            mock_logger.warning.assert_called_once_with(
                "Failed to export trigger threshold as model parameter: Disk full"
            )


def test_generate_bias_curves_runs_full_pipeline(tmp_path):
    """Test that generate_bias_curves runs the full pipeline successfully."""
    args = _base_args(tmp_path)
    args["proton_table_file"] = tmp_path / "proton.ecsv"
    args["nsb_table_file"] = tmp_path / "nsb.ecsv"

    with (
        patch("simtools.simtel.bias_curve_generator._calculate_time_window", return_value=0.001),
        patch(
            "simtools.simtel.bias_curve_generator._extract_nsb_rates",
            return_value={220: {"rate_hz": 100.0}},
        ),
        patch(
            "simtools.simtel.bias_curve_generator._extract_proton_rates",
            return_value={
                220: {"runs": {1: 10.0}, "rate_hz": 10.0, "error_hz": 0.0, "num_runs": 1}
            },
        ),
        patch("simtools.simtel.bias_curve_generator._write_proton_ecsv") as mock_write_proton,
        patch(
            "simtools.simtel.bias_curve_generator._resolve_plot_output_path",
            return_value=tmp_path / "bias.png",
        ),
        patch("simtools.simtel.bias_curve_generator._plot_bias_curves") as mock_plot,
        patch("simtools.simtel.bias_curve_generator._threshold_unit", return_value="mV"),
        patch("simtools.simtel.bias_curve_generator._write_bias_curve_ecsv") as mock_write_bias,
        patch(
            "simtools.simtel.bias_curve_generator._calculate_trigger_threshold", return_value=250.0
        ) as mock_calc_threshold,
        patch(
            "simtools.simtel.bias_curve_generator._export_trigger_threshold_as_model_parameter"
        ) as mock_export,
    ):
        bias_curve_generator.generate_bias_curves(args)

    mock_write_proton.assert_called_once_with(
        {220: {"runs": {1: 10.0}, "rate_hz": 10.0, "error_hz": 0.0, "num_runs": 1}},
        tmp_path / "proton.ecsv",
    )
    mock_plot.assert_called_once()
    assert mock_plot.call_args.kwargs["threshold_unit"] == "mV"
    mock_write_bias.assert_called_once()
    mock_calc_threshold.assert_called_once()
    mock_export.assert_called_once()


def test_run_nsb_trigger_derivation(tmp_path):
    """Test _run_nsb_trigger_derivation function."""
    args = _base_args(tmp_path)
    args["nsb_table_file"] = tmp_path / "nsb.ecsv"

    with (
        patch(
            "simtools.simtel.bias_curve_generator.derive_nsb_triggers",
            return_value={220: {"rate_hz": 100.0}},
        ) as mock_derive,
    ):
        result = bias_curve_generator._run_nsb_trigger_derivation(tmp_path, args, 0.001)

    assert result == {220: {"rate_hz": 100.0}}
    mock_derive.assert_called_once_with(
        {
            "root_dir": tmp_path,
            "pattern": "gamma*.reduced_event_data.fits.zst",
            "output": tmp_path / "nsb.ecsv",
            "time_window": 0.001,
            "verbose": False,
        }
    )


def test_calculate_proton_statistics_single_run(tmp_path, run_context):
    """Test _calculate_proton_statistics_for_threshold with a single run."""
    files = {1: tmp_path / "run1.fits.zst"}

    with patch(
        "simtools.simtel.bias_curve_generator._calculate_proton_rate_for_file",
        return_value=(10.0, 0.5),
    ):
        stats = bias_curve_generator._calculate_proton_statistics_for_threshold(
            files, {}, run_context
        )

    assert stats["runs"] == {1: 10.0}
    assert stats["rate_hz"] == pytest.approx(10.0)
    assert stats["error_hz"] == pytest.approx(0.5)  # Statistical error of the single run
    assert stats["num_runs"] == 1


@pytest.mark.parametrize(
    "error", [OSError("missing"), KeyError("missing"), ValueError("bad"), AttributeError("missing")]
)
def test_calculate_proton_rate_for_file_returns_none_for_errors(tmp_path, run_context, error):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates_with_errors",
        side_effect=error,
    ):
        result = bias_curve_generator._calculate_proton_rate_for_file(
            tmp_path / "events.fits.zst", args, run_context
        )
        assert result is None


def test_group_fits_files_skips_missing_metadata(tmp_test_directory):
    """Test that _group_fits_files_by_threshold_and_run skips files with missing metadata."""
    from pathlib import Path

    tmp_path = Path(str(tmp_test_directory))
    # Create a file without proper metadata
    (tmp_path / "proton_run000001.reduced_event_data.fits.zst").touch()

    result = bias_curve_generator._group_fits_files_by_threshold_and_run(tmp_path)
    assert result == {}  # File skipped due to missing threshold/run


@pytest.mark.parametrize("scaling_factor", [1.0, 1.35, 2.0])
def test_trigger_threshold_matches_scaled_fitted_curves(scaling_factor):
    nsb = {
        t: {"rate_hz": 100 * 10 ** (-(t - 7)), "error_hz": 10 * 10 ** (-(t - 7))}
        for t in (7, 7.2, 7.4, 8, 9)
    }
    proton = {t: {"rate_hz": 100.0, "error_hz": 10.0} for t in (7.1, 7.3, 8.1, 9.1)}
    threshold = bias_curve_generator._calculate_trigger_threshold(
        {"scaling_factor": scaling_factor, "proton_intersection_fraction": 0.1}, nsb, proton
    )
    assert threshold == pytest.approx(8 - np.log10(scaling_factor))


def test_group_proton_files_preserves_decimal_thresholds(tmp_test_directory):
    tmp_test_directory = Path(tmp_test_directory)
    expected = {}
    for threshold in (7, 7.2, 7.4, 8, 9):
        file_path = tmp_test_directory / f"proton_asum{threshold}.reduced_event_data.fits.zst"
        _write_file_info_fits(file_path, "proton_run000001_asum999.simtel.zst", threshold=threshold)
        expected[threshold] = {1: file_path}
    assert (
        bias_curve_generator._group_fits_files_by_threshold_and_run(tmp_test_directory) == expected
    )


def test_trigger_threshold_extrapolates_intersection_outside_data_range():
    nsb = {220: {"rate_hz": 1000, "error_hz": 100}, 230: {"rate_hz": 100, "error_hz": 10}}
    proton_rate = 10 / (1.35 * 0.1)
    proton = {
        220: {"rate_hz": proton_rate, "error_hz": 1},
        230: {"rate_hz": proton_rate, "error_hz": 1},
    }

    threshold = bias_curve_generator._calculate_trigger_threshold(
        {"proton_intersection_fraction": 0.1}, nsb, proton
    )

    assert threshold == pytest.approx(240)
    assert threshold > 230


@pytest.mark.parametrize(
    ("thresholds", "rates"), [([7], [10]), ([7, 7], [10, 20]), ([7, 8], [0, -1])]
)
def test_fit_bias_curve_insufficient_points(thresholds, rates):
    assert bias_curve_generator.fit_bias_curve(thresholds, rates) is None


def test_fit_bias_curve_weights_points_by_their_errors():
    thresholds = [1, 2, 3]
    rates = [100.0, 10.0, 100.0]
    # The outlier at threshold 3 has a large error and hardly pulls the fit.
    _, weighted = bias_curve_generator.fit_bias_curve(thresholds, rates, [1.0, 0.1, 1.0e4])
    _, unweighted = bias_curve_generator.fit_bias_curve(thresholds, rates)
    assert weighted[0] == pytest.approx(-1.0, abs=1e-3)
    assert unweighted[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("bad_error", [0.0, np.nan])
def test_fit_bias_curve_rejects_missing_errors(bad_error):
    with pytest.raises(ValueError, match="finite positive errors"):
        bias_curve_generator.fit_bias_curve([1, 2], [100.0, 10.0], [1.0, bad_error])


def test_fit_bias_curve_logs_thresholds_without_rate(caplog):
    with caplog.at_level("INFO"):
        bias_curve_generator.fit_bias_curve([1, 2, 3], [100.0, 10.0, 0.0])
    assert "not fitted: [3.0]" in caplog.text


def test_calculate_trigger_threshold_logs_uncertainty(caplog):
    # Exact log-linear curves crossing at threshold 1; 10 % errors on every rate.
    nsb = {t: {"rate_hz": 10.0 ** (2 - t), "error_hz": 0.1 * 10.0 ** (2 - t)} for t in (0, 2)}
    proton = {t: {"rate_hz": 100.0, "error_hz": 10.0} for t in (0, 2)}
    with caplog.at_level("INFO"):
        threshold = bias_curve_generator._calculate_trigger_threshold(
            {"scaling_factor": 1, "proton_intersection_fraction": 0.1}, nsb, proton
        )
    assert math.isclose(threshold, 1.0, rel_tol=1e-9)
    # Each line has sigma(log10 rate) = 0.1 / ln(10) at both ends, so the value of each
    # line at the crossing (mid-way) has sigma / sqrt(2); slope difference is 1 per unit.
    expected = 0.1 / np.log(10.0)
    assert f"+- {expected:.6f}"[:9] in caplog.text


def test_fit_bias_curve_filters_invalid_points():
    thresholds, coefficients = bias_curve_generator.fit_bias_curve(
        [7, 7.2, 8, 9, 10, np.inf], [100, 0, 10, np.nan, np.inf, 1]
    )
    assert thresholds == pytest.approx([7, 8])
    assert coefficients == pytest.approx([-1, 9])


@pytest.mark.parametrize("scale", [1.0, 1.35, 2.0])
@pytest.mark.parametrize("fraction", [0.1, 0.25])
def test_prepare_bias_curve_plot(scale, fraction):
    nsb = {8: {"rate_hz": 10, "error_hz": 1}, 7: {"rate_hz": 100, "error_hz": 2}}
    proton = {7: {"rate_hz": 20, "error_hz": 3}, 8: {"rate_hz": 10, "error_hz": 1}}
    threshold = bias_curve_generator._calculate_trigger_threshold(
        {"scaling_factor": scale, "proton_intersection_fraction": fraction}, nsb, proton
    )
    data, config = bias_curve_generator._prepare_bias_curve_plot(
        nsb,
        proton,
        {"title": "Bias", "scaling_factor": scale, "proton_intersection_fraction": fraction},
        threshold,
    )
    assert len(data) == 9
    for label, factor in (
        ("Proton", 1),
        (f"{scale} x Proton", scale),
        (f"{fraction} x {scale} x Proton", fraction * scale),
    ):
        assert data[label]["threshold"] == pytest.approx([7, 8])
        assert data[label]["rate"] == pytest.approx(np.array([20, 10]) * factor)
        assert data[label]["error"] == pytest.approx(np.array([3, 1]) * factor)
        fitted = data[f"_{label} fit"]
        assert len(fitted) == 100
        assert fitted["rate"][[0, -1]] == pytest.approx(np.array([20, 10]) * factor)
    assert data["_NSB fit"]["rate"][[0, -1]] == pytest.approx([100, 10])
    marker = data[f"Trigger Threshold: {threshold:.1f}"]
    assert marker["threshold"] == pytest.approx([threshold, threshold])
    assert marker["rate"] == pytest.approx(config["ylim"])
    assert config["ylim"] == pytest.approx([max(1, 4.5 * fraction * scale), 204])
    assert config["yscale"] == "log"
    assert config["series_options"]["NSB"]["linestyle"] == "None"
    assert config["series_options"]["_NSB fit"]["linestyle"] == "--"


def test_bias_curve_plot_limits_cover_simulations_and_uncertainties():
    nsb = {10: {"rate_hz": 100, "error_hz": 90}, 20: {"rate_hz": 10, "error_hz": 2}}
    proton = {12: {"rate_hz": 2, "error_hz": 1}, 18: {"rate_hz": 200, "error_hz": 100}}
    data, config = bias_curve_generator._prepare_bias_curve_plot(
        nsb, proton, {"title": "Bias", "proton_intersection_fraction": 0.5}, 30
    )
    assert config["xlim"] == (8, 22)
    for label, table in data.items():
        if label.startswith("Trigger Threshold"):
            continue
        errors = table["error"] if "error" in table.dtype.names else 0
        lower = table["rate"] - errors
        if config["ylim"][0] > 1:
            assert np.all(lower[lower > 0] >= config["ylim"][0])
        else:
            assert config["ylim"][0] == 1
        assert np.all(table["rate"] + errors <= config["ylim"][1])


@pytest.mark.parametrize(
    ("thresholds", "expected"),
    [([220, 230, 240], (210, 250)), ([6, 6.5, 7], (5.5, 7.5)), ([5], (None, None))],
)
def test_bias_curve_threshold_limits_extend_endpoint_steps(thresholds, expected):
    stats = dict.fromkeys(thresholds)
    assert bias_curve_generator._bias_curve_threshold_limits(stats, {}) == expected


@pytest.mark.parametrize(
    ("unit", "expected"),
    [("mV", "Threshold [mV]"), ("count", "Threshold [count]"), (None, "Threshold")],
)
def test_bias_curve_plot_threshold_unit(unit, expected):
    _, config = bias_curve_generator._prepare_bias_curve_plot(
        {}, {}, {"title": "Bias", "proton_intersection_fraction": 0.1}, threshold_unit=unit
    )
    assert config["xtitle"] == expected


@pytest.mark.parametrize(
    ("trigger", "expected"),
    [("Majority", "mV"), ("AnalogSum", "mV"), ("DigitalSum", "count"), ("unknown", None)],
)
def test_threshold_unit_from_telescope_model(trigger, expected, run_context):
    args = {"site": "North", "telescope": "MSTN-01", "model_version": "8.0.0"}
    with patch("simtools.simtel.bias_curve_generator.TelescopeModel") as model:
        model.return_value.get_parameter_value.return_value = trigger
        assert bias_curve_generator._threshold_unit(args, run_context) == expected


@pytest.mark.parametrize("threshold", [None, 0.0])
def test_prepare_bias_curve_plot_empty(threshold, caplog):
    data, config = bias_curve_generator._prepare_bias_curve_plot(
        {},
        {},
        {"title": "Empty", "ymin": 2, "ymax": 200, "proton_intersection_fraction": 0.1},
        threshold,
    )
    assert len(data["_empty"]) == 0
    assert config["ylim"] == (2, 200)
    assert config["no_legend"] == (threshold is None)
    assert "writing empty bias-curve plot" in caplog.text


@pytest.mark.parametrize("rates", [[100], [0, np.nan]])
def test_prepare_bias_curve_plot_without_fit(rates):
    data, _ = bias_curve_generator._prepare_bias_curve_plot(
        {index: {"rate_hz": rate, "error_hz": 0} for index, rate in enumerate(rates)},
        {},
        {"title": "Insufficient data", "proton_intersection_fraction": 0.1},
    )
    assert list(data) == ["NSB"]
    np.testing.assert_allclose(data["NSB"]["rate"], rates)


@pytest.mark.parametrize("empty", [False, True])
def test_plot_bias_curves_writes_figure(tmp_test_directory, empty):
    stats = {} if empty else {7: {"rate_hz": 100, "error_hz": 2}, 8: {"rate_hz": 10, "error_hz": 1}}
    output = Path(tmp_test_directory) / "nested" / "bias.png"
    figures_before = plt.get_fignums()
    bias_curve_generator._plot_bias_curves(
        stats, stats, {"title": "Bias", "proton_intersection_fraction": 0.1}, output, 7.5
    )
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plt.get_fignums() == figures_before
    assert bias_curve_generator._resolve_plot_output_path(output) == output
    assert bias_curve_generator._resolve_plot_output_path(output.parent) == (
        output.parent / "bias_curve.png"
    )


@pytest.mark.parametrize("fraction", [0.1, 0.25, 0.5])
def test_trigger_threshold_uses_configured_proton_fraction(fraction):
    nsb = {0: {"rate_hz": 100, "error_hz": 10}, 1: {"rate_hz": 10, "error_hz": 1}}
    proton = {0: {"rate_hz": 100, "error_hz": 10}, 1: {"rate_hz": 100, "error_hz": 10}}
    threshold = bias_curve_generator._calculate_trigger_threshold(
        {"scaling_factor": 1, "proton_intersection_fraction": fraction}, nsb, proton
    )
    assert threshold == pytest.approx(-np.log10(fraction))


def test_trigger_threshold_requires_proton_intersection_fraction():
    with pytest.raises(KeyError, match="proton_intersection_fraction"):
        bias_curve_generator._calculate_trigger_threshold({}, {}, {})


def test_bias_curve_plot_requires_proton_intersection_fraction():
    with pytest.raises(KeyError, match="proton_intersection_fraction"):
        bias_curve_generator._prepare_bias_curve_plot({}, {}, {"title": "Bias"})


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [([], 0.1), (["--proton_intersection_fraction", "0.25"], 0.25)],
)
def test_cli_proton_intersection_fraction(extra_args, expected, tmp_test_directory):
    parser = CommandLineParser()
    parser.add_argument_definitions(derive_bias_curves._ARGUMENTS)
    args = parser.parse_args(["--event_data_directory", str(tmp_test_directory), *extra_args])

    assert args.proton_intersection_fraction == pytest.approx(expected)
