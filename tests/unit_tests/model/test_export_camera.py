"""Unit tests of export_camera (conversion of model bundles to sim_telarray)."""

import io
from pathlib import Path

import numpy as np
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
        channel["calibration_uncertainty"] = calibration_errors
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


OWNER = "LSTN-design"
_TABLE = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: x, datatype: float64}\nx\n1.0\n"


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _ecsv(columns):
    """Return the ECSV text of a one-row table of the named integer columns."""
    table = Table({name: [1] for name in columns})
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue()


def _table(path, name="table-1.0.0.ecsv", text=_TABLE):
    """Return a table record at a path and its asset."""
    return {path: {"table": f"assets/{OWNER}/{path}/{name}"}}, {
        f"assets/{OWNER}/{path}/{name}": text
    }


def _export(tmp_test_directory, bundles, parameters, assets=None, name="export", replace=()):
    """Export a telescope bundle of the standard records plus (or replacing) the given records."""
    _, site, global_dir = bundles
    records = telescope_parameters()
    for path in replace:
        records.pop(path, None)
    records.update({path: record(OWNER, value) for path, value in parameters.items()})
    directory = Path(tmp_test_directory) / name
    write_bundle(directory, "LSTN-01", records, assets=assets)
    return model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_camera_body_hexagon_and_entrance_records(tmp_test_directory, bundles):
    degradation = "telescope.camera.entrance.degradation"
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.body": {
                "shape": {"type": "hexagon", "rotation": _quantity(30.0, "deg")},
                "diameter": _quantity(2.0, "m"),
                "depth": _quantity(0.5, "m"),
            },
            "telescope.camera.entrance.transmission": {"value": 0.9},
            degradation: {"factor": {"value": 0.8}, "map": {"value": None}},
        },
    )

    assert parameters["camera_body_shape"]["value"] == 1
    assert parameters["camera_body_diameter"]["value"] == pytest.approx(200.0)
    assert parameters["camera_depth"]["value"] == pytest.approx(50.0)
    assert parameters["camera_transmission"]["value"] == pytest.approx(0.9)
    assert parameters["camera_degraded_efficiency"]["value"] == pytest.approx(0.8)
    assert parameters["camera_degraded_map"]["value"] is None


def test_degradation_map_table_is_exported(tmp_test_directory, bundles):
    path = "telescope.camera.entrance.degradation"
    name = f"assets/{OWNER}/{path}/map-1.0.0.ecsv"
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {path: {"factor": {"value": 0.8}, "map": {"value": name}}},
        {name: _TABLE},
    )

    assert parameters["camera_degraded_map"]["value"] == "map-1.0.0.ecsv"
    assert "map-1.0.0.ecsv" in tables


def test_window_selection_without_sim_telarray_form_is_rejected(tmp_test_directory, bundles):
    with pytest.raises(export_common.ModelExportError, match="has no sim_telarray form"):
        _export(
            tmp_test_directory,
            bundles,
            {"telescope.camera.entrance.window.type": {"selected": "mixed"}},
        )


def test_pixel_layout_types_rotation_and_lightguide_angle_table(tmp_test_directory, bundles):
    layout, layout_assets = _table("telescope.camera.pixels.layout", "layout-1.0.0.ecsv")
    angle, angle_assets = _table(
        "telescope.camera.pixels.lightguide_response.incidence_angle", "angle-1.0.0.ecsv"
    )
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            **layout,
            **angle,
            "telescope.camera.pixels.rotation": _quantity(0.5, "rad"),
            "telescope.camera.pixels.types": {
                "value": [
                    {
                        "cathode_diameter": _quantity(0.025, "m"),
                        "cathode_shape": {"type": "circle"},
                        "funnel_diameter": _quantity(0.05, "m"),
                        "funnel_depth": _quantity(0.02, "m"),
                        "funnel_shape": {"type": "hexagon", "rotation": _quantity(0.0, "deg")},
                        "lightguide_response": {"incidence_angle": {}, "wavelength": {}},
                        "pixel_type": 1,
                    },
                    {"lightguide_response": {"incidence_angle": {}}},
                    {"lightguide_response": {}},
                ]
            },
        },
        {**layout_assets, **angle_assets},
    )

    first, second, third = parameters["camera_pixel_types"]["value"]
    assert first["cathode_diameter_cm"] == pytest.approx(2.5)
    assert first["funnel_diameter_cm"] == pytest.approx(5.0)
    assert first["funnel_depth_cm"] == pytest.approx(2.0)
    assert (first["cathode_shape"], first["funnel_shape"]) == (0, 3)
    assert first["lightguide_angle_parameter"] == "lightguide_efficiency_vs_incidence_angle"
    assert first["lightguide_wavelength_parameter"] == "lightguide_efficiency_vs_wavelength"
    assert first["pixel_type"] == 1
    assert first["pmt_type"] == 0
    assert "lightguide_wavelength_parameter" not in second
    assert "lightguide_angle_parameter" not in third
    assert parameters["camera_rotate"]["value"] == pytest.approx(np.rad2deg(0.5))
    assert parameters["camera_pixel_layout"]["file"] is True
    assert parameters["lightguide_efficiency_vs_incidence_angle"]["file"] is True
    assert {"layout-1.0.0.ecsv", "angle-1.0.0.ecsv"} <= set(tables)


def test_readout_records_with_enabled_windows(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.digitiser.channels_per_chip": {"value": 4},
            "telescope.camera.readout.window": {"bins": {"value": 3}, "offset": {"value": 2}},
            "telescope.camera.readout.long_window": {
                "enabled": True,
                "bins": {"value": 12},
                "offset": {"value": 5},
            },
            "telescope.camera.readout.long_event_threshold": {
                "enabled": True,
                "minimum_triggered_groups": {"value": 7},
            },
        },
    )

    assert parameters["channels_per_chip"]["value"] == 4
    assert parameters["fadc_sum_bins"]["value"] == 3
    assert parameters["fadc_sum_offset"]["value"] == 2
    assert parameters["fadc_long_sum_bins"]["value"] == 12
    assert parameters["fadc_long_sum_offset"]["value"] == 5
    assert parameters["fadc_long_event_threshold"]["value"] == 7


def test_readout_records_with_disabled_windows(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.readout.long_window": {"enabled": False},
            "telescope.camera.readout.long_event_threshold": {"enabled": False},
        },
    )

    assert parameters["fadc_long_sum_bins"]["value"] == 0
    assert parameters["fadc_long_sum_offset"]["value"] == 0
    assert parameters["fadc_long_event_threshold"]["value"] == 0


def test_signal_chain_records_of_a_single_gain_channel(tmp_test_directory, bundles):
    chain = "telescope.camera.signal_chain"
    pulse, assets = _table(f"{chain}.pulse_shape", "pulse-1.0.0.ecsv")
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            **pulse,
            f"{chain}.gain_channels": ["high_gain"],
            f"{chain}.amplitude": {"channels": {"high_gain": _quantity(5.6, "ct")}},
            f"{chain}.noise": {"channels": {"high_gain": _quantity(0.3, "ct")}},
            f"{chain}.sensitivity": {
                "channels": {
                    "high_gain": {
                        "value": 1.0,
                        "variations": [{"relative": True, "distribution": {"sigma": 0.03}}],
                    },
                    "low_gain": {"value": 0.1},
                }
            },
            f"{chain}.coupling": {"value": True},
            f"{chain}.photon_delay": _quantity(1.5, "ns"),
            f"{chain}.gain_correlation": {"value": 0.2},
            f"{chain}.transit_time_compensation": {
                "error": _quantity(0.5, "ns"),
                "step": _quantity(0.25, "ns"),
            },
        },
        assets,
    )

    assert parameters["num_gains"]["value"] == 1
    assert parameters["fadc_amplitude"]["value"] == pytest.approx(5.6)
    assert parameters["fadc_noise"]["value"] == pytest.approx(0.3)
    assert parameters["fadc_sensitivity"]["value"] == pytest.approx(1.0)
    assert parameters["fadc_var_sensitivity"]["value"] == pytest.approx(0.03)
    assert "fadc_lg_sensitivity" not in parameters
    assert parameters["fadc_ac_coupled"]["value"] is True
    assert parameters["photon_delay"]["value"] == pytest.approx(1.5)
    assert parameters["hg_lg_variation"]["value"] == pytest.approx(0.2)
    assert parameters["transit_time_compensate_error"]["value"] == pytest.approx(0.5)
    assert parameters["transit_time_compensate_step"]["value"] == pytest.approx(0.25)
    assert parameters["fadc_pulse_shape"]["file"] is True
    assert "pulse-1.0.0.ecsv" in tables


def test_low_gain_channel_without_sensitivity_record_is_skipped(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {"telescope.camera.signal_chain.sensitivity": {"channels": {"high_gain": {"value": 1.0}}}},
    )

    assert parameters["fadc_sensitivity"]["value"] == pytest.approx(1.0)
    assert "fadc_var_sensitivity" not in parameters
    assert "fadc_lg_sensitivity" not in parameters


def test_distinct_low_gain_sum_saturation_is_written(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.readout.sum_saturation": {
                "channels": {"high_gain": {"value": 1000}, "low_gain": {"value": 2000}}
            }
        },
    )

    assert parameters["fadc_max_sum"]["value"] == 1000
    assert parameters["fadc_lg_max_sum"]["value"] == 2000


def _pedestal_channels(high=None, low=None):
    nominal = {"nominal": _quantity(400.0, "ct")}
    return {
        "per": "sample",
        "channels": {
            "high_gain": {**nominal, **(high or {})},
            "low_gain": {**nominal, **(low or {})},
        },
    }


def test_pedestal_compensation_disabled_and_missing_channel(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {"telescope.camera.signal_chain.pedestal": _pedestal_channels()},
    )

    assert parameters["fadc_compensate_pedestal"]["value"] == -1
    assert parameters["fadc_err_compensate_pedestal"]["value"] == pytest.approx(0.0)
    assert parameters["fadc_lg_err_compensate_pedestal"]["value"] == pytest.approx(-1.0)


def test_pedestal_of_one_channel_only(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.signal_chain.pedestal": {
                "per": "sample",
                "channels": {"high_gain": {"nominal": _quantity(400.0, "ct")}},
            }
        },
    )

    assert parameters["fadc_pedestal"]["value"] == pytest.approx(400.0)
    assert "fadc_lg_pedestal" not in parameters


def test_pedestal_compensation_with_and_without_uncertainty(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.signal_chain.pedestal": _pedestal_channels(
                high={
                    "compensation": {
                        "mode": "target",
                        "target": _quantity(100.0, "ct"),
                        "uncertainty": _gaussian(0.5, "channel"),
                    }
                },
                low={"compensation": {"mode": "target", "target": _quantity(50.0, "ct")}},
            )
        },
    )

    assert parameters["fadc_compensate_pedestal"]["value"] == pytest.approx(100.0)
    assert parameters["fadc_err_compensate_pedestal"]["value"] == pytest.approx(0.5)
    assert parameters["fadc_lg_compensate_pedestal"]["value"] == pytest.approx(50.0)
    assert parameters["fadc_lg_err_compensate_pedestal"]["value"] == pytest.approx(-1.0)


def test_trigger_scalar_records(tmp_test_directory, bundles):
    trigger = "telescope.camera.trigger"
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            f"{trigger}.group.default_multiplicity": {"value": 3},
            f"{trigger}.pixel.current_limit": _quantity(0.002, "mA"),
            f"{trigger}.pixel.time_step": _quantity(0.5, "ns"),
            f"{trigger}.delay_compensation": {
                "majority": _quantity(1.0, "ns"),
                "analog_sum": _quantity(2.0, "ns"),
                "digital_sum": _quantity(3.0, "ns"),
            },
        },
    )

    assert parameters["trigger_pixels"]["value"] == 3
    assert parameters["trigger_current_limit"]["value"] == pytest.approx(2.0)
    assert parameters["pixeltrg_time_step"]["value"] == pytest.approx(0.5)
    assert parameters["trigger_delay_compensation"]["value"] == pytest.approx([1.0, 2.0, 3.0, 0.0])


def test_trigger_group_tables_are_exported_with_their_columns(tmp_test_directory, bundles):
    trigger = "telescope.camera.trigger.group"
    groups, group_assets = _table(
        f"{trigger}.definition",
        "groups-1.0.0.ecsv",
        _ecsv(["group_id", "group_order", "kind", "use_default_multiplicity", "multiplicity"]),
    )
    members, member_assets = _table(
        f"{trigger}.members",
        "members-1.0.0.ecsv",
        _ecsv(["group_id", "member_order", "pixel_order", "pixel_id", "required"]),
    )
    parameters, tables = _export(
        tmp_test_directory, bundles, {**groups, **members}, {**group_assets, **member_assets}
    )

    assert parameters["camera_trigger_groups"]["value"] == "groups-1.0.0.ecsv"
    assert parameters["camera_trigger_members"]["value"] == "members-1.0.0.ecsv"
    assert {"groups-1.0.0.ecsv", "members-1.0.0.ecsv"} <= set(tables)


def test_trigger_group_table_with_other_columns_is_rejected(tmp_test_directory, bundles):
    groups, assets = _table("telescope.camera.trigger.group.definition", text=_ecsv(["group_id"]))

    with pytest.raises(export_common.ModelExportError, match="trigger group columns"):
        _export(tmp_test_directory, bundles, groups, assets)


def test_analog_sum_shaping_table_is_exported(tmp_test_directory, bundles):
    path = "telescope.camera.trigger.analog_sum"
    name = f"assets/{OWNER}/{path}/shaping-1.0.0.ecsv"
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            path: {
                "threshold": _quantity(270.0, "mV"),
                "clipping": _quantity(9999.0, "mV"),
                "offset": _quantity(2.0, "ns"),
                "shaping": {"table": name},
            }
        },
        {name: _TABLE},
    )

    assert parameters["asum_shaping"]["value"] == "shaping-1.0.0.ecsv"
    assert "shaping-1.0.0.ecsv" in tables


def test_digital_sum_without_shaping_table_writes_file_parameter_without_table(
    tmp_test_directory, bundles
):
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.trigger.digital_sum": {
                "threshold": _quantity(62, "count"),
                "clipping": _quantity(85, "count"),
                "input_threshold": _quantity(0, "count"),
                "offset": _quantity(0.0, "ns"),
                "pedestal_subtraction": {"value": True},
                "pre_clipping": _quantity(1000, "count"),
                "prescale": {"multiplier": {"value": 84.0}, "divisor": {"value": 256.0}},
                "presummation_limit": {"value": 4},
                "presummation_shift": {"value": 0},
                "shaping": {"table": None},
                "shaping_normalisation": {"value": False},
                "zero_clipping": {"value": "none"},
            }
        },
    )

    assert parameters["dsum_shaping"]["value"] is None
    assert parameters["dsum_shaping"]["file"] is True
    assert parameters["dsum_zero_clip"]["value"] == 0
    assert tables == {}


def test_photodetector_tables_and_scalars(tmp_test_directory, bundles):
    detector = "telescope.camera.photodetector"
    efficiency, efficiency_assets = _table(f"{detector}.detection_efficiency", "qe-1.0.0.ecsv")
    efficiency[f"{detector}.detection_efficiency"]["variations"] = [
        {"scope": "channel", "relative": True, "distribution": {"sigma": 0.02}},
        {"scope": "pixel", "relative": True, "distribution": {"sigma": 0.5}},
    ]
    response, response_assets = _table(f"{detector}.single_pe_response", "spe-1.0.0.ecsv")
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            **efficiency,
            **response,
            f"{detector}.collection_efficiency": {"value": 0.95},
            f"{detector}.pmt.gain_voltage_response": {"value": 7.0},
            f"{detector}.sipm.cell_count": {"value": 14400},
            f"{detector}.nsb_gain_drop.scale": _quantity(1000.0, "MHz"),
        },
        {**efficiency_assets, **response_assets},
    )

    assert parameters["quantum_efficiency"]["file"] is True
    assert parameters["qe_variation"]["value"] == pytest.approx(0.02)
    assert parameters["pm_photoelectron_spectrum"]["file"] is True
    assert parameters["pm_collection_efficiency"]["value"] == pytest.approx(0.95)
    assert parameters["pm_gain_index"]["value"] == pytest.approx(7.0)
    assert parameters["pixel_cells"]["value"] == 14400
    assert parameters["nsb_gain_drop_scale"]["value"] == pytest.approx(1.0)
    assert {"qe-1.0.0.ecsv", "spe-1.0.0.ecsv"} <= set(tables)


def test_photodetector_gain_plain_and_nested(tmp_test_directory, bundles):
    path = "telescope.camera.photodetector.gain"
    variation = {"relative": True, "distribution": {"sigma": 0.1}}
    plain, _ = _export(
        tmp_test_directory,
        bundles,
        {path: {"value": 4.0, "variations": [variation]}},
        name="gain-plain",
    )
    nested, _ = _export(
        tmp_test_directory,
        bundles,
        {path: {"value": {"value": 5.0, "variations": [variation]}}},
        name="gain-nested",
    )
    without_value, _ = _export(
        tmp_test_directory, bundles, {path: {"variations": []}}, name="gain-empty"
    )

    assert plain["pm_average_gain"]["value"] == pytest.approx(4.0)
    assert plain["gain_variation"]["value"] == pytest.approx(0.1)
    assert nested["pm_average_gain"]["value"] == pytest.approx(5.0)
    assert "pm_average_gain" not in without_value


@pytest.mark.parametrize(
    ("nominal", "expected"),
    [
        (
            {
                "total": _quantity(40.0, "ns"),
                "cathode_to_first_dynode": _quantity(10.0, "ns"),
                "first_dynode_voltage_fraction": {"value": 0.2},
            },
            [40.0, 10.0, 0.2, 0.0],
        ),
        (
            {
                "total": _quantity(40.0, "ns"),
                "first_dynode_voltage": _quantity(100.0, "V"),
                "total_voltage": _quantity(1000.0, "V"),
            },
            [40.0, 0.0, 100.0, 1000.0],
        ),
        ({"total": _quantity(40.0, "ns")}, [40.0, 0.0, 0.0, 0.0]),
    ],
)
def test_pmt_transit_time_variants(tmp_test_directory, bundles, nominal, expected):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.photodetector.pmt.transit_time": {
                "nominal": nominal,
                "voltage_variation": {"value": 0.05},
            }
        },
    )

    assert parameters["pm_transit_time"]["value"] == pytest.approx(expected)
    assert parameters["pm_voltage_variation"]["value"] == pytest.approx(0.05)


def test_pmt_transit_time_without_voltage_variation(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.photodetector.pmt.transit_time": {
                "nominal": {"total": _quantity(40.0, "ns")}
            }
        },
    )

    assert "pm_voltage_variation" not in parameters


def test_photodetector_timing_variations(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.photodetector.timing": {
                "measurement_error": _quantity(0.1, "ns"),
                "calibration_error": _quantity(0.2, "ns"),
                "variations": [
                    {"scope": "photon", "relative": False, "distribution": {"sigma": 0.3}},
                    {"scope": "pixel", "relative": False, "distribution": {"sigma": 0.4}},
                ],
            }
        },
    )

    assert parameters["transit_time_error"]["value"] == pytest.approx(0.1)
    assert parameters["transit_time_calib_error"]["value"] == pytest.approx(0.2)
    assert parameters["transit_time_jitter"]["value"] == pytest.approx(0.3)
    assert parameters["transit_time_random"]["value"] == pytest.approx(0.4)


def test_night_sky_off_axis_response_functions(tmp_test_directory, bundles):
    path = "telescope.camera.night_sky.off_axis_response"
    none, _ = _export(tmp_test_directory, bundles, {path: {"function": "none"}}, name="nsb-none")
    other, _ = _export(
        tmp_test_directory,
        bundles,
        {
            path: {
                "function": "power",
                "amplitude": {"value": 0.5},
                "reference_radius": _quantity(1.0, "m"),
                "power": {"value": 2.0},
                "outer_power": {"value": 1.0},
            }
        },
        name="nsb-power",
    )

    assert none["nsb_offaxis"]["value"] == [0, 0, 0, 0, 0]
    assert other["nsb_offaxis"]["value"] == pytest.approx([1, 0.5, 100.0, 2.0, 0.0])


def test_outer_exponent_keeps_other_values():
    assert export_camera.outer_exponent(1.0) == pytest.approx(0.0)
    assert export_camera.outer_exponent(2.5) == pytest.approx(2.5)


def test_surface_coefficients_in_index_order():
    surface = {"coefficients": {f"p{index}": {"value": float(index)} for index in range(20)}}

    assert export_camera.surface_coefficients(surface) == [float(index) for index in range(20)]


def test_majority_trigger_variations_of_all_fields(tmp_test_directory, bundles):
    def field(value, unit, variation=None):
        node = {"value": value, "unit": unit}
        if variation is not None:
            node["variations"] = [
                {"scope": "channel", "relative": False, "distribution": {"sigma": variation}}
            ]
        return node

    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.camera.trigger.majority": {
                "threshold": field(7.0, "mV"),
                "threshold_scaling": {"value": 1.0},
                "gate_length": field(6.0, "ns", 0.1),
                "hysteresis": field(0.0, "mV"),
                "time_over_threshold": field(0.1, "ns"),
                "signal_integral_threshold": field(1.0, "mV ns", 0.2),
                "output_amplitude": field(1.0, "mV"),
                "rise_time": field(0.0, "ns"),
                "fall_time": field(0.0, "ns"),
                "multiplicity_offset": {"value": 0.0},
            }
        },
    )

    assert parameters["discriminator_gate_length"]["value"] == pytest.approx(6.0)
    assert parameters["discriminator_var_gate_length"]["value"] == pytest.approx(0.1)
    assert parameters["discriminator_var_sigsum_over_threshold"]["value"] == pytest.approx(0.2)
    assert "discriminator_output_var_percent" not in parameters
