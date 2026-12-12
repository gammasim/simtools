"""Unit tests for bias_curve_generator."""

import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest
from astropy import units as u
from astropy.table import Table

from simtools.applications import derive_bias_curves
from simtools.configuration.commandline_parser import CommandLineParser
from simtools.simtel import bias_curve_generator
from simtools.visualization.matplotlib_backend import pyplot as plt

PARAMETER_NAME = "parameter"


def _set_trigger_record(model, algorithm):
    """Set the grouped trigger record of an algorithm: its threshold and one other field."""
    model.override(
        f"telescope.camera.trigger.{algorithm}",
        {"clipping": {"value": 85, "unit": "count"}, "threshold": {"value": 100, "unit": "mV"}},
    )


class _InMemoryTelescopeModel:
    """Dict-backed stand-in for a telescope model with the values set by ``override``."""

    def __init__(self):
        self._values = {}

    def override(self, path, value):
        self._values[path] = value

    def value(self, path):
        return self._values[path]

    def quantity(self, path):
        node = self.value(path)
        return u.Quantity(node["value"], node["unit"])


@pytest.fixture
def telescope_model_mst():
    """In-memory telescope model; the tests set the values they read."""
    return _InMemoryTelescopeModel()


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


def _write_file_info_hdf5(file_path, file_name, threshold=220):
    """Create an HDF5 file with run and explicit telescope threshold metadata."""
    Table({"file_name": [file_name]}).write(
        file_path, path="FILE_INFO", format="hdf5", overwrite=True
    )

    if threshold is not None:
        metadata = {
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
        with h5py.File(file_path, "a") as file:
            file.create_dataset("SIMULATION_METADATA", data=[json.dumps(metadata)])


def test_calculate_time_window_requires_telescope(tmp_path, run_context):
    args = _base_args(tmp_path)
    args["telescope"] = ""

    with pytest.raises(ValueError, match="telescope must be provided"):
        bias_curve_generator._calculate_time_window(args, run_context)


@pytest.mark.parametrize(
    ("disc_bins", "fadc_bins", "effective_bins"), [(68, 75, 75), (100, 75, 100)]
)
def test_calculate_time_window_reads_telescope_model(
    tmp_test_directory, run_context, telescope_model_mst, disc_bins, fadc_bins, effective_bins
):
    args = _base_args(tmp_test_directory)
    telescope_model_mst.override(
        "software.sim_telarray.trigger_simulation_window",
        {"samples": {"value": disc_bins}, "start": {"value": 0}},
    )
    telescope_model_mst.override("software.sim_telarray.simulated_samples", {"value": fadc_bins})
    telescope_model_mst.override(
        "telescope.camera.digitiser.sampling_rate", {"value": 1.024, "unit": "GHz"}
    )

    with patch(
        "simtools.simtel.bias_curve_generator.TelescopeModel", return_value=telescope_model_mst
    ):
        time_window = bias_curve_generator._calculate_time_window(args, run_context)

    assert time_window == pytest.approx(effective_bins / 1.024e9)


def test_extract_nsb_rates_uses_gamma_hdf5(tmp_path):
    args = _base_args(tmp_path)
    hdf5_file = tmp_path / "gamma_run000001_asum220.reduced_event_data.hdf5"
    hdf5_file.touch()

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
        match=r"No gamma\*\.reduced_event_data\.hdf5 files found",
    ):
        bias_curve_generator._extract_nsb_rates(args, time_window=0.001)


@pytest.mark.parametrize("include_proton", [False, True])
def test_group_hdf5_files_by_threshold_and_run(tmp_test_directory, include_proton):
    directory = Path(tmp_test_directory)
    valid = directory / "proton_run000001_asum220.reduced_event_data.hdf5"
    if include_proton:
        _write_file_info_hdf5(valid, "proton_run000001_asum220.simtel.zst")
    _write_file_info_hdf5(
        directory / "gamma_run000001_asum220.reduced_event_data.hdf5",
        "gamma_run000001_asum220.simtel.zst",
    )
    _write_file_info_hdf5(
        directory / "proton_missing_threshold.reduced_event_data.hdf5",
        "proton_run000001.simtel.zst",
        threshold=None,
    )

    grouped = bias_curve_generator._group_hdf5_files_by_threshold_and_run(directory)

    assert grouped == ({220: {1: valid}} if include_proton else {})


def test_group_hdf5_files_by_threshold_and_run_rejects_duplicates(tmp_path):
    first = tmp_path / "a" / "proton_run000001_asum220.reduced_event_data.hdf5"
    second = tmp_path / "b" / "proton_run000001_asum220.reduced_event_data.hdf5"
    first.parent.mkdir()
    second.parent.mkdir()
    _write_file_info_hdf5(first, "proton_run000001_asum220.simtel.zst")
    _write_file_info_hdf5(second, "proton_run000001_asum220.simtel.zst")

    with pytest.raises(ValueError, match=r"Duplicate proton input.*a.*b"):
        bias_curve_generator._group_hdf5_files_by_threshold_and_run(tmp_path)


def test_extract_proton_rates_raises_when_no_files(tmp_path, run_context):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator._group_hdf5_files_by_threshold_and_run",
        return_value={},
    ):
        with pytest.raises(
            FileNotFoundError,
            match="No proton HDF5 files with threshold metadata found",
        ):
            bias_curve_generator._extract_proton_rates(args, run_context)


def test_extract_proton_rates_calculates_statistics_per_threshold(tmp_path, run_context):
    args = _base_args(tmp_path)
    grouped_files = {
        240: {2: tmp_path / "run2.hdf5"},
        220: {1: tmp_path / "run1.hdf5", 3: tmp_path / "run3.hdf5"},
    }

    with (
        patch(
            "simtools.simtel.bias_curve_generator._group_hdf5_files_by_threshold_and_run",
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


def test_calculate_proton_statistics_for_threshold_uses_non_none_rates(tmp_path, run_context):
    files = {1: tmp_path / "run1.hdf5", 2: tmp_path / "run2.hdf5", 3: tmp_path / "run3.hdf5"}

    with patch(
        "simtools.simtel.bias_curve_generator._calculate_proton_rate_for_file",
        side_effect=[10.0, None, 20.0],
    ):
        stats = bias_curve_generator._calculate_proton_statistics_for_threshold(
            files, {}, run_context
        )

    assert stats["runs"] == {1: 10.0, 3: 20.0}
    assert stats["rate_hz"] == pytest.approx(15.0)
    assert stats["error_hz"] > 0
    assert stats["num_runs"] == 2


def test_calculate_proton_statistics_for_threshold_returns_nan_when_no_rates(tmp_path, run_context):
    with patch(
        "simtools.simtel.bias_curve_generator._calculate_proton_rate_for_file",
        return_value=None,
    ):
        stats = bias_curve_generator._calculate_proton_statistics_for_threshold(
            {1: tmp_path / "run1.hdf5"}, {}, run_context
        )

    assert stats["runs"] == {}
    assert np.isnan(stats["rate_hz"])
    assert np.isnan(stats["error_hz"])
    assert stats["num_runs"] == 0


def test_calculate_proton_rate_for_file_with_array_layout(tmp_path, run_context):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates",
        return_value={"array": 5 * u.Hz},
    ):
        assert (
            bias_curve_generator._calculate_proton_rate_for_file(
                tmp_path / "events.hdf5", args, run_context
            )
            == 5
        )


def test_calculate_proton_rate_for_file_returns_zero_for_missing_trigger_histograms(
    tmp_path, run_context
):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates",
        side_effect=TypeError("'NoneType' object is not subscriptable"),
    ):
        assert (
            bias_curve_generator._calculate_proton_rate_for_file(
                tmp_path / "events.hdf5", args, run_context
            )
            == 0
        )


def test_calculate_proton_rate_for_file_returns_none_without_telescope_config(
    tmp_path, run_context
):
    assert (
        bias_curve_generator._calculate_proton_rate_for_file(
            tmp_path / "events.hdf5", {}, run_context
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
        nsb_stats={220: {"rate_hz": 100.125, "error_hz": 1.234}},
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
    assert "220 100.12 1.23 5.99 0.46" in output_text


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
    assert threshold == pytest.approx(231.81755150982445)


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
    # NSB rates are always higher than 1.35*proton rates
    nsb_stats = {
        220: {"rate_hz": 1000.0, "error_hz": 50.0},
        250: {"rate_hz": 800.0, "error_hz": 30.0},
        280: {"rate_hz": 600.0, "error_hz": 20.0},
    }
    proton_stats = {
        220: {"rate_hz": 500.0, "error_hz": 40.0},
        250: {"rate_hz": 400.0, "error_hz": 25.0},
        280: {"rate_hz": 300.0, "error_hz": 15.0},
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


def test_export_trigger_threshold_as_model_parameter(run_context, telescope_model_mst):
    """Test successful export of trigger threshold as model parameter."""
    telescope_model_mst.override("telescope.camera.trigger.algorithm", {"selected": "digital_sum"})
    _set_trigger_record(telescope_model_mst, "digital_sum")
    args = {
        "telescope": "MSTx-FlashCam",
        "site": "South",
        "model_version": "8.0.0",
        "parameter_version": "1.0.0",
    }

    with patch(
        "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_record"
    ) as mock_write:
        with patch(
            "simtools.simtel.bias_curve_generator.TelescopeModel", return_value=telescope_model_mst
        ):
            bias_curve_generator._export_trigger_threshold_as_model_parameter(
                args, 250.0, context=run_context
            )

        # Verify the model parameter was written with correct values (MST: digital sum trigger)
        mock_write.assert_called_once()
        call_kwargs = mock_write.call_args.kwargs
        assert call_kwargs[PARAMETER_NAME] == "telescope.camera.trigger.digital_sum"
        assert call_kwargs["value"] == {
            "clipping": {"value": 85, "unit": "count"},
            "threshold": {"value": 250, "unit": "count"},  # int for digital sum
        }
        assert call_kwargs["instrument"] == "MSTx-FlashCam"
        assert call_kwargs["parameter_version"] == "1.0.0"
        assert call_kwargs["output_file"] == "telescope.camera.trigger.digital_sum-1.0.0.json"
        assert call_kwargs["output_path"].name == "telescope.camera.trigger.digital_sum"


class _TableModel:
    """Model double that serves table texts by record path and field."""

    def __init__(self):
        self.requests = []

    def table_text(self, path, field):
        self.requests.append((path, field))
        return "# %ECSV 1.0\n"


def test_write_record_tables_writes_referenced_tables(tmp_test_directory):
    """Tables referenced in a record value are written next to it and named by file name."""
    model = _TableModel()
    record_value = {
        "threshold": {"value": 62, "unit": "count"},
        "shaping": {"table": "assets/model/dsum_shaping-1.0.0.ecsv"},
    }
    directory = Path(tmp_test_directory) / "record"

    result = bias_curve_generator._write_record_tables(
        model, "telescope.camera.trigger.digital_sum", record_value, directory
    )

    assert result == {
        "threshold": {"value": 62, "unit": "count"},
        "shaping": {"table": "dsum_shaping-1.0.0.ecsv"},
    }
    assert model.requests == [("telescope.camera.trigger.digital_sum", "shaping.table")]
    assert (directory / "dsum_shaping-1.0.0.ecsv").read_text(encoding="utf-8") == "# %ECSV 1.0\n"


def test_write_record_tables_without_tables_returns_value(tmp_test_directory):
    """A record value without table references is returned unchanged and nothing is written."""
    model = _TableModel()
    record_value = {"threshold": {"value": 200.0, "unit": "mV"}, "shaping": None}
    directory = Path(tmp_test_directory) / "plain"

    assert (
        bias_curve_generator._write_record_tables(model, "x.y", record_value, directory)
        == record_value
    )
    assert not directory.exists()
    assert model.requests == []


@pytest.mark.parametrize(
    ("algorithm", "parameter_name"),
    [
        ("analog_sum", "telescope.camera.trigger.analog_sum"),
        ("majority", "telescope.camera.trigger.majority"),
    ],
)
def test_export_trigger_threshold_in_millivolts(
    algorithm, parameter_name, run_context, telescope_model_mst
):
    """Export rounded floating-point thresholds for analog-sum and majority triggers."""
    args = {
        "telescope": "MSTx-FlashCam",
        "site": "South",
        "model_version": "8.0.0",
        "parameter_version": "1.0.0",
    }
    telescope_model_mst.override("telescope.camera.trigger.algorithm", {"selected": algorithm})
    _set_trigger_record(telescope_model_mst, algorithm)

    with patch(
        "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_record"
    ) as mock_write:
        with patch(
            "simtools.simtel.bias_curve_generator.TelescopeModel", return_value=telescope_model_mst
        ):
            bias_curve_generator._export_trigger_threshold_as_model_parameter(
                args, 250.567, context=run_context
            )

        # Verify the record, unit, type, and rounding of the threshold field for each trigger.
        mock_write.assert_called_once()
        call_kwargs = mock_write.call_args.kwargs
        assert call_kwargs[PARAMETER_NAME] == parameter_name
        threshold = call_kwargs["value"]["threshold"]
        assert isinstance(threshold["value"], float)
        assert threshold["value"] == pytest.approx(250.57, abs=1e-9)
        assert threshold["unit"] == "mV"
        assert call_kwargs["value"]["clipping"] == {"value": 85, "unit": "count"}
        assert call_kwargs["instrument"] == "MSTx-FlashCam"
        assert call_kwargs["parameter_version"] == "1.0.0"


def test_export_trigger_threshold_requires_telescope(run_context):
    """Exporting without a telescope is an error."""
    with pytest.raises(ValueError, match="needs a telescope"):
        bias_curve_generator._export_trigger_threshold_as_model_parameter(
            {"parameter_version": "1.0.0"}, 250.0, context=run_context
        )


def test_export_trigger_threshold_propagates_write_errors(run_context, telescope_model_mst):
    """A failed record write is not hidden."""
    telescope_model_mst.override("telescope.camera.trigger.algorithm", {"selected": "digital_sum"})
    _set_trigger_record(telescope_model_mst, "digital_sum")
    args = {
        "telescope": "MSTx-FlashCam",
        "parameter_version": "1.0.0",
        "site": "South",
        "model_version": "8.0.0",
    }

    with (
        patch(
            "simtools.simtel.bias_curve_generator.model_data_writer.ModelDataWriter.write_model_record",
            side_effect=OSError("Disk full"),
        ),
        patch(
            "simtools.simtel.bias_curve_generator.TelescopeModel", return_value=telescope_model_mst
        ),
        pytest.raises(OSError, match="Disk full"),
    ):
        bias_curve_generator._export_trigger_threshold_as_model_parameter(
            args, 250.0, context=run_context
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
            "pattern": "gamma*.reduced_event_data.hdf5",
            "output": tmp_path / "nsb.ecsv",
            "time_window": 0.001,
            "verbose": False,
        }
    )


def test_calculate_proton_statistics_single_run(tmp_path, run_context):
    """Test _calculate_proton_statistics_for_threshold with a single run."""
    files = {1: tmp_path / "run1.hdf5"}

    with patch(
        "simtools.simtel.bias_curve_generator._calculate_proton_rate_for_file",
        return_value=10.0,
    ):
        stats = bias_curve_generator._calculate_proton_statistics_for_threshold(
            files, {}, run_context
        )

    assert stats["runs"] == {1: 10.0}
    assert stats["rate_hz"] == pytest.approx(10.0)
    assert stats["error_hz"] == pytest.approx(0.0)  # Zero error for single run
    assert stats["num_runs"] == 1


@pytest.mark.parametrize(
    "error", [OSError("missing"), KeyError("missing"), ValueError("bad"), AttributeError("missing")]
)
def test_calculate_proton_rate_for_file_returns_none_for_errors(tmp_path, run_context, error):
    args = _base_args(tmp_path)

    with patch(
        "simtools.simtel.bias_curve_generator.telescope_trigger_rates",
        side_effect=error,
    ):
        result = bias_curve_generator._calculate_proton_rate_for_file(
            tmp_path / "events.hdf5", args, run_context
        )
        assert result is None


def test_group_hdf5_files_skips_missing_metadata(tmp_test_directory):
    """Test that _group_hdf5_files_by_threshold_and_run skips files with missing metadata."""
    from pathlib import Path

    tmp_path = Path(str(tmp_test_directory))
    # Create a file without proper metadata
    (tmp_path / "proton_run000001.reduced_event_data.hdf5").touch()

    result = bias_curve_generator._group_hdf5_files_by_threshold_and_run(tmp_path)
    assert result == {}  # File skipped due to missing threshold/run


@pytest.mark.parametrize("scaling_factor", [1.0, 1.35, 2.0])
def test_trigger_threshold_matches_scaled_fitted_curves(scaling_factor):
    nsb = {t: {"rate_hz": 100 * 10 ** (-(t - 7))} for t in (7, 7.2, 7.4, 8, 9)}
    proton = {t: {"rate_hz": 100.0} for t in (7.1, 7.3, 8.1, 9.1)}
    threshold = bias_curve_generator._calculate_trigger_threshold(
        {"scaling_factor": scaling_factor, "proton_intersection_fraction": 0.1}, nsb, proton
    )
    assert threshold == pytest.approx(8 - np.log10(scaling_factor))


def test_group_proton_files_preserves_decimal_thresholds(tmp_test_directory):
    tmp_test_directory = Path(tmp_test_directory)
    expected = {}
    for threshold in (7, 7.2, 7.4, 8, 9):
        file_path = tmp_test_directory / f"proton_asum{threshold}.reduced_event_data.hdf5"
        _write_file_info_hdf5(file_path, "proton_run000001_asum999.simtel.zst", threshold=threshold)
        expected[threshold] = {1: file_path}
    assert (
        bias_curve_generator._group_hdf5_files_by_threshold_and_run(tmp_test_directory) == expected
    )


def test_trigger_threshold_extrapolates_intersection_outside_data_range():
    nsb = {220: {"rate_hz": 1000}, 230: {"rate_hz": 100}}
    proton_rate = 10 / (1.35 * 0.1)
    proton = {220: {"rate_hz": proton_rate}, 230: {"rate_hz": proton_rate}}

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
    ("algorithm", "expected"),
    [("majority", "mV"), ("analog_sum", "mV"), ("digital_sum", "count")],
)
def test_threshold_unit_from_telescope_model(algorithm, expected, run_context, telescope_model_mst):
    args = {"site": "South", "telescope": "MSTx-FlashCam", "model_version": "8.0.0"}
    telescope_model_mst.override("telescope.camera.trigger.algorithm", {"selected": algorithm})
    with patch(
        "simtools.simtel.bias_curve_generator.TelescopeModel", return_value=telescope_model_mst
    ):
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
    nsb = {0: {"rate_hz": 100}, 1: {"rate_hz": 10}}
    proton = {0: {"rate_hz": 100}, 1: {"rate_hz": 100}}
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
