"""Unit tests of export_camera (conversion of model bundles to sim_telarray)."""

import io
from pathlib import Path

import pytest
from astropy.table import Table

from simtools.model import export_camera, export_common, model_export
from tests.unit_tests.builders.model_export import (
    record,
    telescope_parameters,
    write_bundle,
)


def test_per_pixel_rate_and_transmission_follow_sim_telarray_lists(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["nsb_pixel_rate"]["value"] == [pytest.approx(0.2)] * 1855
    assert parameters["nsb_pixel_rate"]["unit"] == "GHz"
    assert parameters["telescope_transmission"]["value"] == [
        pytest.approx(0.969),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]


def test_sum_saturation_null_and_inherited_low_gain(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["fadc_max_sum"]["value"] == 16777215
    assert "fadc_lg_max_sum" not in parameters
    assert parameters["fadc_lg_max_signal"]["value"] == 4249


def test_window_filter_branch_writes_filter_tables(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    filter_ecsv = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: x, datatype: float64}\nx\n1.0\n"
    angle_ecsv = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: y, datatype: float64}\ny\n0.5\n"
    base = "assets/LSTN-design/telescope.camera.entrance.window.filter"
    parameters_in = telescope_parameters()
    parameters_in.update(
        {
            "telescope.camera.entrance.window.filter.transmission": record(
                "LSTN-design", {"table": f"{base}.transmission/camera_filter-1.0.0.ecsv"}
            ),
            "telescope.camera.entrance.window.filter.incidence_angle": record(
                "LSTN-design", {"table": f"{base}.incidence_angle/angle-1.0.0.ecsv"}
            ),
        }
    )
    directory = Path(tmp_test_directory) / "window-filter"
    write_bundle(
        directory,
        "LSTN-01",
        parameters_in,
        assets={
            f"{base}.transmission/camera_filter-1.0.0.ecsv": filter_ecsv,
            f"{base}.incidence_angle/angle-1.0.0.ecsv": angle_ecsv,
        },
    )
    parameters, tables = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["camera_filter"]["value"] == "camera_filter-1.0.0.ecsv"
    assert parameters["camera_filter_photon_incident_angle"]["value"] == "angle-1.0.0.ecsv"
    assert set(tables) >= {"camera_filter-1.0.0.ecsv", "angle-1.0.0.ecsv"}


def test_traced_window_is_rejected(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.entrance.window.type"] = record(
        "LSTN-design", {"selected": "traced"}
    )
    parameters_in["telescope.camera.entrance.window.traced.geometry"] = record(
        "LSTN-design", {"shape": "flat", "thickness": {"unit": "m", "value": 0.01}}
    )
    directory = Path(tmp_test_directory) / "traced"
    write_bundle(directory, "LSTN-01", parameters_in)
    with pytest.raises(export_common.ModelExportError, match="cannot trace a camera window"):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_window_without_type_is_rejected(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    del parameters_in["telescope.camera.entrance.window.type"]
    parameters_in["telescope.camera.entrance.window.filter.transmission"] = record(
        "LSTN-design", {"table": "assets/x.ecsv"}
    )
    directory = Path(tmp_test_directory) / "no-type"
    write_bundle(directory, "LSTN-01", parameters_in)
    with pytest.raises(export_common.ModelExportError, match="is missing"):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_equalisation_without_adjust_gain_writes_flatfielding_only(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["flatfielding"]["value"] is True
    assert "adjust_gain" not in parameters


def test_equalisation_with_adjust_gain_writes_both_fields(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.photodetector.equalisation"] = record(
        "MSTN-design",
        {"adjust_gain": {"unit": "dimensionless", "value": 1.2}, "flatfielding": False},
    )
    directory = Path(tmp_test_directory) / "equalisation"
    write_bundle(directory, "MSTN-01", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["adjust_gain"]["value"] == pytest.approx(1.2)
    assert parameters["flatfielding"]["value"] is False


def _gaussian(sigma, scope, **extra):
    return {
        "scope": scope,
        "relative": False,
        "distribution": {"type": "gaussian", "sigma": sigma, "unit": "count"},
        **extra,
    }


def _pedestal_parameters(variations, calibration_errors=None):
    parameters_in = telescope_parameters()
    channel = {"nominal": {"unit": "count", "value": 400.0}, "variations": variations}
    if calibration_errors is not None:
        channel["calibration_errors"] = calibration_errors
    parameters_in["telescope.camera.signal_chain.pedestal"] = record(
        "LSTN-design", {"per": "sample", "channels": {"high_gain": channel}}
    )
    return parameters_in


def _convert_pedestal(tmp_test_directory, bundles, name, parameters_in):
    _, site, global_dir = bundles
    directory = Path(tmp_test_directory) / name
    write_bundle(directory, "LSTN-01", parameters_in)
    return model_export.to_sim_telarray_parameters(directory, site, global_dir)[0]


def test_pedestal_variations_map_to_their_sim_telarray_names(tmp_test_directory, bundles):
    parameters = _convert_pedestal(
        tmp_test_directory,
        bundles,
        "pedestal",
        _pedestal_parameters(
            [
                _gaussian(0.4, "channel"),
                _gaussian(0.2, "adc", lifetime="setup"),
                _gaussian(0.04, "event", shared_across="telescope_channels"),
            ],
            [_gaussian(0.5, "channel")],
        ),
    )
    assert parameters["fadc_pedestal"]["value"] == pytest.approx(400.0)
    assert parameters["fadc_var_pedestal"]["value"] == pytest.approx(0.4)
    assert parameters["fadc_dev_pedestal"]["value"] == pytest.approx(0.2)
    assert parameters["fadc_sysvar_pedestal"]["value"] == pytest.approx(0.04)
    assert parameters["fadc_err_pedestal"]["value"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("variations", "calibration_errors", "message"),
    [
        (
            [{**_gaussian(0.4, "channel"), "relative": True}],
            None,
            "only an absolute gaussian pedestal variation",
        ),
        (
            [
                {
                    **_gaussian(0.4, "channel"),
                    "distribution": {"type": "uniform", "width": 1.0, "unit": "count"},
                }
            ],
            None,
            "only an absolute gaussian pedestal variation",
        ),
        (
            [_gaussian(0.4, "channel"), _gaussian(0.1, "channel")],
            None,
            "more than one variation maps to fadc_var_pedestal",
        ),
        ([_gaussian(0.04, "event")], None, "has no sim_telarray equivalent"),
        ([_gaussian(0.04, "run")], None, "has no sim_telarray equivalent"),
        ([_gaussian(0.2, "channel", lifetime="setup")], None, "has no sim_telarray equivalent"),
        (
            [],
            [_gaussian(0.5, "channel"), _gaussian(0.1, "channel")],
            "one pedestal calibration error",
        ),
        ([], [_gaussian(0.5, "event")], "calibration error must have scope 'channel'"),
    ],
)
def test_unrepresentable_pedestal_is_rejected(
    tmp_test_directory, bundles, variations, calibration_errors, message
):
    with pytest.raises(export_common.ModelExportError, match=message):
        _convert_pedestal(
            tmp_test_directory,
            bundles,
            "pedestal-rejected",
            _pedestal_parameters(variations, calibration_errors),
        )


def test_grouped_trigger_records_export_sim_telarray_entries(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    owner = "LSTN-design"
    parameters_in["telescope.camera.trigger.analog_sum"] = record(
        owner,
        {
            "threshold": {"unit": "mV", "value": 270.0},
            "clipping": {"unit": "mV", "value": 9999.0},
            "offset": {"unit": "ns", "value": 2.0},
            "shaping": {"value": None},
        },
    )
    parameters_in["telescope.camera.trigger.sector_output"] = record(
        owner,
        {
            "minimum_time": {"unit": "ns", "value": 0.5},
            "minimum_signal_sum": {"unit": "mV ns", "value": 7.8},
        },
    )
    parameters_in["telescope.camera.trigger.stereo"] = record(
        owner,
        {
            "muon_threshold": {"enabled": True, "minimum_triggered_groups": {"value": 3}},
            "random_mono_fraction": {"value": 0.25},
        },
    )
    directory = Path(tmp_test_directory) / "grouped_trigger"
    write_bundle(directory, "LSTN-01", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["asum_threshold"]["value"] == pytest.approx(270.0)
    assert parameters["asum_offset"]["value"] == pytest.approx(2.0)
    assert parameters["asum_shaping"]["value"] is None
    assert parameters["teltrig_min_time"]["value"] == pytest.approx(0.5)
    assert parameters["teltrig_min_sigsum"]["value"] == pytest.approx(7.8)
    assert parameters["random_mono_probability"]["value"] == pytest.approx(0.25)
    assert parameters["muon_mono_threshold"]["value"] == [3, 0]


def test_nested_trigger_tables_export_as_sim_telarray_files(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    owner = "LSTN-design"
    shaping_ecsv = "dsum_shaping-1.0.0.ecsv"
    shaping_path = f"assets/{owner}/telescope.camera.trigger.digital_sum/{shaping_ecsv}"
    buffer = io.StringIO()
    Table({"sample": [0, 1, 2], "coefficient": [1.0, 2.0, 1.0]}).write(buffer, format="ascii.ecsv")
    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.trigger.algorithm"] = record(owner, {"selected": "digital_sum"})
    parameters_in["telescope.camera.trigger.digital_sum"] = record(
        owner,
        {
            "threshold": {"unit": "count", "value": 62},
            "clipping": {"unit": "count", "value": 85},
            "input_threshold": {"unit": "count", "value": 0},
            "offset": {"unit": "ns", "value": 0.0},
            "pedestal_subtraction": {"value": True},
            "pre_clipping": {"unit": "count", "value": 1000},
            "prescale": {"multiplier": {"value": 84.0}, "divisor": {"value": 256.0}},
            "presummation_limit": {"value": 4},
            "presummation_shift": {"value": 0},
            "shaping": {"table": shaping_path},
            "shaping_normalisation": {"value": False},
            "zero_clipping": {"value": "after_shaping"},
        },
    )
    directory = Path(tmp_test_directory) / "nested_trigger"
    write_bundle(directory, "LSTN-01", parameters_in, assets={shaping_path: buffer.getvalue()})
    parameters, tables = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["dsum_threshold"]["value"] == 62
    assert parameters["dsum_prescale"]["value"] == [84.0, 256.0]
    assert parameters["dsum_zero_clip"]["value"] == 1
    assert parameters["dsum_shaping"]["file"] is True
    assert shaping_ecsv in tables


def test_majority_and_pixel_signal_records_export_sim_telarray_entries(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    owner = "LSTN-design"
    pulse_path = f"assets/{owner}/telescope.camera.trigger.pixel.signal/pulse_shape.ecsv"
    buffer = io.StringIO()
    Table({"time": [0.0, 1.0], "amplitude": [0.0, 1.0]}).write(buffer, format="ascii.ecsv")

    def sigma(scope, value):
        return {
            "scope": scope,
            "relative": False,
            "distribution": {"type": "gaussian", "sigma": value},
        }

    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.trigger.algorithm"] = record(owner, {"selected": "majority"})
    parameters_in["telescope.camera.trigger.majority"] = record(
        owner,
        {
            "threshold": {
                "unit": "mV",
                "value": 7.45,
                "variations": [sigma("channel", 0.25)],
            },
            "threshold_scaling": {"value": 1.0},
            "gate_length": {
                "unit": "ns",
                "value": 6.0,
                "strict": True,
                "variations": [sigma("channel", 0.07)],
            },
            "hysteresis": {"unit": "mV", "value": 0.0},
            "time_over_threshold": {
                "unit": "ns",
                "value": 0.15,
                "variations": [sigma("channel", 0.01)],
            },
            "signal_integral_threshold": {
                "unit": "mV ns",
                "value": 0.0,
                "variations": [],
            },
            "output_amplitude": {
                "unit": "mV",
                "value": 1.0,
                "variations": [sigma("channel", 0.1)],
            },
            "rise_time": {"unit": "ns", "value": 0.0},
            "fall_time": {"unit": "ns", "value": 0.0},
            "multiplicity_offset": {"value": -0.5},
        },
    )
    parameters_in["telescope.camera.trigger.pixel.signal"] = record(
        owner,
        {
            "amplitude": {"unit": "mV", "value": 6.5},
            "coupling": {"value": True},
            "pulse_shape": {"table": pulse_path},
        },
    )
    directory = Path(tmp_test_directory) / "majority_trigger"
    write_bundle(directory, "LSTN-01", parameters_in, assets={pulse_path: buffer.getvalue()})
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["discriminator_threshold"]["value"] == pytest.approx(7.45)
    assert parameters["discriminator_gate_length"]["value"] == pytest.approx(-6.0)
    assert parameters["discriminator_var_threshold"]["value"] == pytest.approx(0.25)
    assert parameters["discriminator_output_var_percent"]["value"] == pytest.approx(10.0)
    assert parameters["multiplicity_offset"]["value"] == pytest.approx(-0.5)
    assert parameters["disc_ac_coupled"]["value"] is True
    assert parameters["discriminator_amplitude"]["value"] == pytest.approx(6.5)
    assert parameters["discriminator_pulse_shape"]["file"] is True


def test_disabled_muon_threshold_exports_zero_groups_and_regions(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.trigger.stereo"] = record(
        "LSTN-design",
        {"muon_threshold": {"enabled": False}, "random_mono_fraction": {"value": 0.0}},
    )
    directory = Path(tmp_test_directory) / "disabled_muon"
    write_bundle(directory, "LSTN-01", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["muon_mono_threshold"]["value"] == [0, 0]


def test_variation_sigma_converts_absolute_sigma_with_nominal_unit():
    variation = {"distribution": {"sigma": 0.5}, "relative": False}

    sigma = export_camera._variation_sigma(variation, {"unit": "us"}, "transit_time_jitter")

    assert sigma == pytest.approx(500.0)


def test_variation_sigma_keeps_relative_sigma_dimensionless():
    variation = {"distribution": {"sigma": 0.03}, "relative": True}

    assert export_camera._variation_sigma(variation, {"unit": "us"}, "gain_variation") == (
        pytest.approx(0.03)
    )
