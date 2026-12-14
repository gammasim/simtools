#!/usr/bin/python3

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from simtools.model.array_model import ArrayModel
from simtools.simtel.model_writer import get_model_writer
from simtools.simtel.output_validation import (
    _assert_sim_telarray_seed,
    _extract_parameter_value,
    _read_sim_telarray_items,
    _resolve_file_parameter_value,
    assert_events_of_type,
    assert_expected_sim_telarray_metadata,
    assert_expected_sim_telarray_output_and_event_type,
    assert_n_showers_and_energy_range,
    assert_sim_telarray_metadata,
    is_equal,
    validate_sim_telarray,
    validate_sim_telarray_event_numbers,
    validate_sim_telarray_logs,
    validate_sim_telarray_metadata,
)
from simtools.simtel.simtel_config_writer import (
    get_simtel_site_parameters,
    instrument_and_global_parameters,
)
from simtools.simulation.nsb import NsbSettings, scale_nsb_parameters, site_nsb_factor
from tests.unit_tests.builders.model_export import pixel_rate_ecsv


@pytest.fixture
def array_model_lst(model_version, run_context, model_repository):
    """Return a real North array model with one LST telescope from the test model repository."""
    model_repository.set_record("LSTN-01", "telescope.camera.pixels.count", {"value": 1855})
    model_repository.set_record(
        "LSTN-01",
        "telescope.camera.night_sky.pixel_rate",
        {"table": "nsb_pixel_rate-1.0.0.ecsv"},
        assets={"nsb_pixel_rate-1.0.0.ecsv": pixel_rate_ecsv()},
    )
    model_repository.set_record(
        "OBS-North",
        "conditions.night_sky.airmass_scaling",
        {
            "airglow_fraction": {"value": 0.2},
            "airmass_model": "garstang_1989",
            "extinction_coefficient": {"value": 0.15},
        },
    )
    return ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )


def test_telescope_count_mismatch(tmp_path, array_model_lst):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")
    array_model = _nsb_array_model(array_model_lst)

    with patch("simtools.simtel.output_validation.read_sim_telarray_metadata") as read_meta_mock:
        read_meta_mock.return_value = ({}, {1: {}, 2: {}, 3: {}})

        with pytest.raises(ValueError, match="Number of telescopes"):
            assert_sim_telarray_metadata(sim_file, array_model)


def test_telescope_not_found(tmp_path, array_model_lst):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")
    array_model = _nsb_array_model(array_model_lst)

    with patch("simtools.simtel.output_validation.read_sim_telarray_metadata") as read_meta_mock:
        read_meta_mock.return_value = ({}, {1: {}})

        with patch(
            "simtools.simtel.output_validation.get_sim_telarray_telescope_id"
        ) as get_id_mock:
            get_id_mock.return_value = None

            with pytest.raises(ValueError, match="not found"):
                assert_sim_telarray_metadata(sim_file, array_model)


def test_valid_metadata(tmp_path, array_model_lst):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")
    array_model = _nsb_array_model(array_model_lst)

    with patch("simtools.simtel.output_validation.read_sim_telarray_metadata") as read_meta_mock:
        read_meta_mock.return_value = ({}, {1: {}})

        with patch(
            "simtools.simtel.output_validation.get_sim_telarray_telescope_id"
        ) as get_id_mock:
            get_id_mock.return_value = 1

            assert_sim_telarray_metadata(sim_file, array_model)


@pytest.mark.parametrize(
    ("mock_return", "expected_mc", "expected_shower", "should_raise"),
    [
        ((100, 1000), 1000, 100, False),
        ((50, 500), 1000, 100, True),
    ],
)
def test_validate_sim_telarray_event_numbers(
    tmp_path, mock_return, expected_mc, expected_shower, should_raise
):
    data_file = tmp_path / "test.simtel.zst"
    data_file.write_bytes(b"dummy")

    with patch("simtools.simtel.output_validation.file_info.get_simulated_events") as mock_events:
        mock_events.return_value = mock_return
        if should_raise:
            with pytest.raises(ValueError, match="Event mismatch"):
                validate_sim_telarray_event_numbers([data_file], expected_mc, expected_shower)
        else:
            validate_sim_telarray_event_numbers([data_file], expected_mc, expected_shower)


def test_valid_log_files(tmp_path):
    log_file = tmp_path / "test.log"
    log_file.write_text("test log content")

    with patch("simtools.simtel.output_validation.check_plain_logs") as mock_check:
        mock_check.return_value = True
        assert validate_sim_telarray_logs([log_file]) is None


def test_invalid_log_files(tmp_path):
    log_file = tmp_path / "test.log"
    log_file.write_text("test log content")

    with patch("simtools.simtel.output_validation.check_plain_logs") as mock_check:
        mock_check.return_value = False
        with pytest.raises(ValueError, match="validation failed"):
            validate_sim_telarray_logs([log_file])


def test_rejects_photon_bunch_read_error(tmp_test_directory):
    log_file = Path(tmp_test_directory) / "simtel.log"
    log_file.write_text("Finished.\nSim_telarray finished at end\n")
    log_file.with_suffix(".err").write_text("Too many photon bunches in item type 1205.\n")
    with pytest.raises(ValueError, match="validation failed"):
        validate_sim_telarray_logs([log_file])


def test_valid_showers_and_energy(tmp_path):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")

    mock_event = {
        "mc_shower": {"energy": 1.0},
        "type": "data",
    }
    mock_run_header = {
        "n_showers": 100,
        "E_range": [0.5, 10.0],
    }

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.__exit__.return_value = None
        mock_instance.mc_run_headers = [mock_run_header]
        mock_instance.__iter__.return_value = [mock_event] * 99
        mock_file.return_value = mock_instance

        result = assert_n_showers_and_energy_range(sim_file)
        assert result is True


def test_shower_count_mismatch(tmp_path):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")

    mock_event = {"mc_shower": {"energy": 1.0}, "type": "data"}
    mock_run_header = {"n_showers": 1000, "E_range": [0.5, 10.0]}

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.__exit__.return_value = None
        mock_instance.mc_run_headers = [mock_run_header]
        mock_instance.__iter__.return_value = [mock_event] * 50
        mock_file.return_value = mock_instance

        with pytest.raises(ValueError, match="does not match"):
            assert_n_showers_and_energy_range(sim_file)


def test_energy_range_exceeded(tmp_path):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")

    mock_event = {"mc_shower": {"energy": 20.0}, "type": "data"}
    mock_run_header = {"n_showers": 100, "E_range": [0.5, 10.0]}

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.__exit__.return_value = None
        mock_instance.mc_run_headers = [mock_run_header]
        mock_instance.__iter__.return_value = [mock_event] * 100
        mock_file.return_value = mock_instance

        with pytest.raises(ValueError, match="Energy range"):
            assert_n_showers_and_energy_range(sim_file)


def test_extract_telescope_events(tmp_path):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")

    mock_event = {
        "type": "data",
        "trigger_information": {"trigger_times": [1.0, 2.0]},
        "photoelectron_sums": {
            "n_pe": np.array([10, 20, 30]),
            "photons": np.array([100, 200, 300]),
            "photons_atm_qe": np.array([50, 100, 150]),
        },
        "telescope_events": [{"data": "test"}],
    }
    expected_output = {
        "trigger_time": [1.0, 2.0],
        "pe_sum": [10, 20, 30],
        "photons": [50, 100, 150],
    }

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.__exit__.return_value = None
        mock_instance.__iter__.return_value = [mock_event]
        mock_file.return_value = mock_instance

        result = _read_sim_telarray_items(sim_file, expected_output, set())

        assert "n_telescope_events" in result
        assert result["n_telescope_events"] == 1


def test_expected_output_and_event_type_uses_one_traversal(tmp_path):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")
    mock_event = {
        "type": "data",
        "trigger_information": {"trigger_times": [1.0]},
        "photoelectron_sums": {
            "n_pe": np.array([10]),
            "photons": np.array([100]),
            "photons_atm_qe": np.array([50]),
        },
        "telescope_events": [{"data": "test"}],
    }

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.__exit__.return_value = None
        mock_instance.__iter__.return_value = [mock_event]
        mock_file.return_value = mock_instance

        result = assert_expected_sim_telarray_output_and_event_type(
            sim_file,
            {"event_type": "shower", "pe_sum": [0.0, 100.0]},
            event_type="shower",
        )

    assert result is True
    mock_file.assert_called_once_with(sim_file)


def test_none_expected_metadata():
    result = assert_expected_sim_telarray_metadata(Path("/dummy/file.zst"), None)
    assert result is True


@pytest.mark.parametrize(
    ("expected_metadata", "metadata_return", "expected_result"),
    [
        ({"key": "value"}, ({"key": "value"}, {}), True),
        ({"missing_key": "value"}, ({}, {}), False),
        ({"key": "expected_value"}, ({"key": "actual_value"}, {}), False),
    ],
)
def test_assert_expected_sim_telarray_metadata(expected_metadata, metadata_return, expected_result):
    with patch("simtools.simtel.output_validation.read_sim_telarray_metadata") as mock_read:
        mock_read.return_value = metadata_return
        result = assert_expected_sim_telarray_metadata(Path("/dummy/file.zst"), expected_metadata)
        assert result is expected_result


@pytest.mark.parametrize(
    ("mock_events", "event_type", "expected_result"),
    [
        ([{"type": "data"}], "shower", True),
        ([{"type": "calibration"}], "pedestal", True),
        ([], "shower", False),
    ],
)
def test_assert_events_of_type(tmp_path, mock_events, event_type, expected_result):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_instance = MagicMock()
        mock_instance.__enter__.return_value = mock_instance
        mock_instance.__exit__.return_value = None
        mock_instance.__iter__.return_value = mock_events
        mock_file.return_value = mock_instance

        result = assert_events_of_type(sim_file, event_type)
        assert result is expected_result


@pytest.mark.parametrize(
    ("filename", "model_version", "should_call_assert"),
    [
        ("model_v1.0.0.simtel.zst", "1.0.0", True),
        ("other_v2.0.0.simtel.zst", "1.0.0", False),
    ],
)
def test_validate_sim_telarray_metadata(tmp_path, filename, model_version, should_call_assert):
    test_file = tmp_path / filename
    test_file.write_bytes(b"dummy")

    model_mock = MagicMock()
    model_mock.model_version = model_version

    with patch("simtools.simtel.output_validation.assert_sim_telarray_metadata") as mock_assert:
        validate_sim_telarray_metadata([test_file], [model_mock])
        if should_call_assert:
            mock_assert.assert_called_once()
        else:
            mock_assert.assert_not_called()


@pytest.mark.parametrize(
    ("array_models", "should_call_metadata"),
    [
        (None, False),
        ([MagicMock()], True),
    ],
)
def test_validate_sim_telarray(tmp_path, array_models, should_call_metadata):
    data_file = tmp_path / "test.simtel.zst"
    data_file.write_bytes(b"dummy")
    log_file = tmp_path / "test.log"
    log_file.write_text("test log")

    with patch("simtools.simtel.output_validation.validate_sim_telarray_logs") as mock_log:
        with patch("simtools.simtel.output_validation.validate_sim_telarray_metadata") as mock_meta:
            validate_sim_telarray([data_file], [log_file], array_models=array_models)
            mock_log.assert_called_once()
            if should_call_metadata:
                mock_meta.assert_called_once()
            else:
                mock_meta.assert_not_called()


def test_validate_sim_telarray_checks_zero_expected_events(tmp_path):
    data_file = tmp_path / "test.simtel.zst"
    data_file.write_bytes(b"dummy")
    log_file = tmp_path / "test.log"
    log_file.write_text("test log")

    with (
        patch("simtools.simtel.output_validation.validate_sim_telarray_logs"),
        patch(
            "simtools.simtel.output_validation.validate_sim_telarray_event_numbers"
        ) as mock_events,
    ):
        validate_sim_telarray(
            [data_file], [log_file], expected_mc_events=0, expected_shower_events=0
        )

    mock_events.assert_called_once_with([data_file], 0, 0)


def test_assert_events_of_type_not_found(tmp_path, caplog):
    caplog.set_level(logging.ERROR)
    data_file = tmp_path / "test.simtel.zst"
    data_file.write_bytes(b"dummy")

    with patch("simtools.simtel.output_validation.SimTelFile") as mock_file:
        mock_file.return_value.__enter__.return_value = iter([{"type": "calibration"}])
        result = assert_events_of_type(data_file, event_type="shower")
        assert result is False
        assert "No events of type" in caplog.text


def _nsb_array_model(array_model, settings=None, exported=True):
    """Return the array model with one telescope and a sim_telarray writer that recorded NSB."""
    array_model.telescope_models = dict(list(array_model.telescope_models.items())[:1])
    writer = get_model_writer(array_model)
    writer.nsb_settings = settings
    writer.array_model_file_exported = exported
    array_model.configuration_writers["sim_telarray"] = writer
    return array_model


def _expected_nsb_metadata(array_model, settings):
    """Return the NSB-scaled telescope and site values as written to the configuration."""
    telescope = next(iter(array_model.telescope_models.values()))
    site_factor = site_nsb_factor(get_simtel_site_parameters(array_model.site_model))
    telescope_parameters, _ = instrument_and_global_parameters(telescope)
    scaled = scale_nsb_parameters(telescope_parameters, settings, site_factor)
    return scaled["nsb_pixel_rate"]["value"], scaled["nsb_autoscale_airmass"]["value"]


def _assert_nsb_metadata(tmp_path, array_model, pixel_rate, airmass):
    sim_file = tmp_path / "test.simtel.zst"
    sim_file.write_bytes(b"dummy")
    telescope_name = next(iter(array_model.telescope_models))
    global_meta = {}
    telescope_meta = {"nsb_pixel_rate": pixel_rate, "nsb_autoscale_airmass": airmass}
    with (
        patch("simtools.simtel.output_validation.read_sim_telarray_metadata") as read_meta,
        patch("simtools.simtel.output_validation.get_sim_telarray_telescope_id", return_value=1),
    ):
        read_meta.return_value = (global_meta, {1: telescope_meta})
        assert_sim_telarray_metadata(sim_file, array_model)
    assert telescope_name


def test_assert_sim_telarray_metadata_accepts_nsb_scaled_values(tmp_path, array_model_lst):
    settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=True)
    array_model = _nsb_array_model(array_model_lst, settings)
    pixel_rate, airmass = _expected_nsb_metadata(array_model, settings)

    _assert_nsb_metadata(tmp_path, array_model, pixel_rate=pixel_rate, airmass=airmass)


def test_assert_sim_telarray_metadata_rejects_unscaled_nsb_rate(tmp_path, array_model_lst):
    settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=True)
    array_model = _nsb_array_model(array_model_lst, settings)
    scaled_rate, airmass = _expected_nsb_metadata(array_model, settings)
    telescope = next(iter(array_model.telescope_models.values()))
    parameters, _ = instrument_and_global_parameters(telescope)
    unscaled_rate = parameters["nsb_pixel_rate"]["value"]
    assert scaled_rate != unscaled_rate

    with pytest.raises(ValueError, match="nsb_pixel_rate"):
        _assert_nsb_metadata(tmp_path, array_model, pixel_rate=unscaled_rate, airmass=airmass)


def test_assert_sim_telarray_metadata_without_nsb_settings_uses_model_values(
    tmp_path, array_model_lst
):
    array_model = _nsb_array_model(array_model_lst, None)
    telescope = next(iter(array_model.telescope_models.values()))
    parameters, _ = instrument_and_global_parameters(telescope)

    _assert_nsb_metadata(
        tmp_path,
        array_model,
        pixel_rate=parameters["nsb_pixel_rate"]["value"],
        airmass=parameters["nsb_autoscale_airmass"]["value"],
    )


def test_assert_sim_telarray_metadata_requires_exported_configuration(tmp_path, array_model_lst):
    array_model = _nsb_array_model(array_model_lst, exported=False)

    with pytest.raises(ValueError, match="are unknown"):
        _assert_nsb_metadata(tmp_path, array_model, pixel_rate=0.2, airmass="0.84 0.29")


@pytest.mark.parametrize(
    "nsb_message",
    [
        "NSB level is auto-scaled",
        "NSB level is scaled by a factor",
        "Telescope has NSB scaling factor",
    ],
)
def test_validate_sim_telarray_logs_rejects_nsb_scaling_messages(tmp_test_directory, nsb_message):
    log_file = Path(tmp_test_directory) / "sim_telarray.log"
    log_file.write_text(f"Sim_telarray finished at now\nFinished.\n{nsb_message}\n")

    with pytest.raises(ValueError, match="validation failed"):
        validate_sim_telarray_logs([log_file])


@pytest.mark.parametrize(
    ("value", "parameter_type", "expected"),
    [
        ("12", "string", 12),
        ("text", "file", "text"),
        (True, "boolean", True),
        ("all: 1.5", "float64", 1.5),
        ("1.0, 2.0", "float64", [1.0, 2.0]),
        ("1 2 3", "int64", [1, 2, 3]),
        ("none", "float64", None),
        (3, "int64", 3),
        ("1", "bool", True),
        ("0 1", "bool", [False, True]),
    ],
)
def test_extract_parameter_value(value, parameter_type, expected):
    result = _extract_parameter_value({"x": value}, "x", parameter_type)
    if expected is None:
        assert result is None
    else:
        assert np.all(result == np.array(expected))


@pytest.mark.parametrize(
    ("value1", "value2", "value_type", "expected"),
    [
        (None, "none", "float64", True),
        ("none", None, "string", True),
        ("a ", "a", "string", True),
        ("a", "b", "file", False),
        ({"a": 1}, {"a": 1}, "dict", True),
        (1, True, "boolean", True),
        ((2.0, "x"), 2.0, "float64", True),
        (1.0, 1.0 + 1e-12, "float64", True),
        (1.0, 1.1, "float64", False),
        ([1.0, 2.0], np.array([1.0, 2.0]), "float64", True),
        ([2.0, 2.0], 2.0, "float64", True),
        (2.0, [2.0, 2.0], "float64", True),
    ],
)
def test_is_equal(value1, value2, value_type, expected):
    assert is_equal(value1, value2, value_type) is expected


def test_resolve_file_parameter_value_passes_other_values():
    assert _resolve_file_parameter_value("file.dat", {}) == "file.dat"
    assert _resolve_file_parameter_value(None, {}) is None


def test_assert_sim_telarray_seed_without_inputs():
    seeds = SimpleNamespace(instrument_seed=7)
    assert _assert_sim_telarray_seed({}, None) is None
    assert _assert_sim_telarray_seed({"instrument_seed": 7}, seeds) is None
    metadata = {"instrument_seed": 7, "instrument_instances": 2}
    assert _assert_sim_telarray_seed(metadata, seeds) is None
    message = _assert_sim_telarray_seed({**metadata, "instrument_seed": 8}, seeds)
    assert "instrument_seed mismatch" in message


def test_assert_sim_telarray_seed_checks_rng_select_seed(monkeypatch):
    seeds = SimpleNamespace(instrument_seed=7)
    metadata = {"instrument_seed": 7, "instrument_instances": 2, "rng_select_seed": 1}
    monkeypatch.setattr("simtools.simtel.output_validation.get_corsika_run_number", lambda _file: 1)
    message = _assert_sim_telarray_seed(metadata, seeds, "run.simtel.zst")
    assert "rng_select_seed mismatch" in message
