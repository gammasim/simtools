"""Synthetic camera parameters, tables and export helpers for the obdeect camera configuration tests."""

import astropy.units as u
import numpy as np
from astropy.table import Table

from simtools.camera.backends.obdeect import model as obdeect_model

HEX_PITCH_CM = 5.0
HEX_DIAMETER_CM = 5.0
ANALOG_STEP_NS = 0.5
TRACE_START_NS = 0.0
TRACE_LENGTH_NS = 75.0 / 1.024
PIXEL_IDS = [7, 0, 1, 2, 3, 4, 5]
BASE_IGNORED = ()


def file_entry(name):
    """Return a parameter entry that refers to a table file."""
    return {
        "value": name,
        "unit": None,
        "instrument": "LSTN-01",
        "parameter_version": "1.0.0",
        "file": True,
    }


def scalar_entry(value, unit=None, instrument="LSTN-01"):
    """Return a parameter entry with a scalar value."""
    return {"value": value, "unit": unit, "instrument": instrument, "parameter_version": "1.0.0"}


def with_units(columns, units):
    """Return an astropy table with the given column units."""
    table = Table(columns)
    for name, unit in units.items():
        table[name].unit = unit
    return table


def layout_table():
    """Return a 7-pixel hexagonal layout (flat camera, one ring around the centre)."""
    angles = np.deg2rad(np.arange(6) * 60.0)
    ring_x = HEX_PITCH_CM * np.cos(angles)
    ring_y = HEX_PITCH_CM * np.sin(angles)
    x = np.concatenate([[0.0], ring_x])
    y = np.concatenate([[0.0], ring_y])
    count = len(PIXEL_IDS)
    columns = {
        "pixel_id": PIXEL_IDS,
        "type_id": [1] * count,
        "x_cm": x,
        "y_cm": y,
        "module": [1] * count,
        "board": [0] * count,
        "channel": list(range(count)),
        "module_id": ["m1"] * count,
        "enabled": [1] * count,
        "relative_qe": [1.0] * count,
        "relative_gain": [1.0] * count,
        "z_offset_cm": [0.0] * count,
        "rotation_deg": [0.0] * count,
        "normal_x": [0.0] * count,
        "normal_y": [0.0] * count,
    }
    return with_units(
        columns,
        {"x_cm": u.cm, "y_cm": u.cm, "z_offset_cm": u.cm, "rotation_deg": u.deg},
    )


def trigger_groups_table(kind="analogsum"):
    """Return two trigger groups of one kind; group 0 uses the default multiplicity."""
    return Table(
        {
            "group_id": [0, 1],
            "group_order": [0, 1],
            "kind": [kind, kind],
            "use_default_multiplicity": [1, 0],
            "multiplicity": [0, 2],
        }
    )


def trigger_members_table():
    """Return the members: group 0 holds pixels 7, 0, 1; group 1 holds pixels 2, 3."""
    rows = [(0, 0, 7, 1), (0, 1, 0, 0), (0, 2, 1, 0), (1, 0, 2, 0), (1, 1, 3, 0)]
    group_ids, member_orders, pixel_ids, required = zip(*rows, strict=True)
    return Table(
        {
            "group_id": list(group_ids),
            "member_order": list(member_orders),
            "pixel_order": [0] * len(rows),
            "pixel_id": list(pixel_ids),
            "required": list(required),
        }
    )


def camera_tables(kind="analogsum"):
    """Return the tables keyed by file name, as seen through read_table."""
    tables = base_camera_tables(kind)
    if kind == "digitalsum":
        members = tables["camera_trigger_members.ecsv"]
        members["required"] = [0] * len(members)
    return tables


def base_camera_tables(kind):
    """Return the tables shared by all trigger kinds."""
    return {
        "camera_pixel_layout.ecsv": layout_table(),
        "camera_trigger_groups.ecsv": trigger_groups_table(kind),
        "camera_trigger_members.ecsv": trigger_members_table(),
        "quantum_efficiency.ecsv": with_units(
            {"wavelength": [300.0, 400.0, 500.0], "efficiency": [0.2, 0.3, 0.25]},
            {"wavelength": u.nm},
        ),
        "lightguide.ecsv": with_units(
            {"incidence_angle": [0.0, 30.0, 60.0], "efficiency": [1.0, 0.9, 0.5]},
            {"incidence_angle": u.deg},
        ),
        "pm_photoelectron_spectrum.ecsv": Table(
            {
                "amplitude": [0.0, 1.0, 2.0],
                "response": [0.25, 0.5, 0.25],
                "response_with_ap": [0.25, 0.4, 0.35],
            }
        ),
        "fadc_pulse_shape.ecsv": Table(
            {
                "time": [0.0, 1.0, 2.0, 3.0],
                "amplitude": [0.0, 1.0, 0.5, 0.1],
                "amplitude_low_gain": [0.0, 2.0, 1.0, 0.0],
            }
        ),
        "discriminator_pulse_shape.ecsv": Table(
            {"time": [0.0, 1.0, 2.0, 3.0], "amplitude": [0, 2, 4, 1]}
        ),
    }


def camera_pixel_types(funnel_shape=3, funnel_diameter_cm=HEX_DIAMETER_CM):
    """Return the camera pixel types with a light guide reference."""
    return [
        {
            "type_id": 1,
            "pmt_type": 0,
            "cathode_shape": 0,
            "cathode_diameter_cm": 2.5,
            "funnel_shape": funnel_shape,
            "funnel_diameter_cm": funnel_diameter_cm,
            "funnel_depth_cm": 5.1,
            "lightguide_angle_parameter": "lightguide",
        }
    ]


def camera_parameters():
    """Return a complete synthetic parameter set for one 7-pixel analog-sum telescope.

    Variations are inactive except where a test sets them. Low-gain sentinels (-1) follow
    sim_telarray: the low-gain value takes the high-gain value.
    """
    return {
        "nsb_sky_map": scalar_entry("none"),
        "nsb_offaxis": scalar_entry([0.0, 0.0, 0.0, 0.0, 0.0]),
        "mirror_degraded_reflection": scalar_entry(1.0),
        "secondary_mirror_degraded_reflection": scalar_entry(1.0),
        "camera_degraded_efficiency": scalar_entry(1.0),
        "nsb_scaling_factor": scalar_entry(1.0),
        "nsb_autoscale_airmass": scalar_entry([0.0, 0.15]),
        "fadc_sensitivity": scalar_entry(1.0),
        "pm_average_gain": scalar_entry(40000.0),
        "adjust_gain": scalar_entry(1.0),
        "disc_bins": scalar_entry(20),
        "photon_delay": scalar_entry(0.0, "ns"),
        "min_photons": scalar_entry(0.0),
        "min_photoelectrons": scalar_entry(0),
        "discriminator_output_var_percent": scalar_entry(10.0, "%"),
        "mirror_class": scalar_entry(1, instrument="LSTN-design"),
        "camera_pixels": scalar_entry(len(PIXEL_IDS), instrument="LSTN-design"),
        "focal_length": scalar_entry(2800.0, "cm", instrument="LSTN-design"),
        "effective_focal_length": scalar_entry(
            [2923.7, 0.0, 0.0, 0.0, 0.0], "cm", instrument="LSTN-design"
        ),
        "camera_pixel_layout": file_entry("camera_pixel_layout.ecsv"),
        "camera_pixel_types": {
            "value": camera_pixel_types(),
            "instrument": "LSTN-01",
            "parameter_version": "1.0.0",
            "unit": None,
        },
        "camera_rotate": scalar_entry(30.0, unit="deg"),
        "camera_trigger_groups": file_entry("camera_trigger_groups.ecsv"),
        "camera_trigger_members": file_entry("camera_trigger_members.ecsv"),
        "lightguide": file_entry("lightguide.ecsv"),
        "quantum_efficiency": file_entry("quantum_efficiency.ecsv"),
        "pm_collection_efficiency": scalar_entry(0.9),
        "pm_photoelectron_spectrum": file_entry("pm_photoelectron_spectrum.ecsv"),
        "pm_transit_time": scalar_entry([24.74, 9.0, 350.0, 1066.0], unit=["ns", "ns", "V", "V"]),
        "pm_gain_index": scalar_entry(4.5),
        "pm_voltage_variation": scalar_entry(0.0),
        "transit_time_jitter": scalar_entry(0.7, unit="ns"),
        "transit_time_random": scalar_entry(0.0, unit="ns"),
        "nsb_pixel_rate": scalar_entry([0.2] * len(PIXEL_IDS), unit="GHz"),
        "fadc_mhz": scalar_entry(1024.0, unit="MHz"),
        "fadc_bins": scalar_entry(75),
        "fadc_pulse_shape": file_entry("fadc_pulse_shape.ecsv"),
        "num_gains": scalar_entry(2),
        "fadc_amplitude": scalar_entry(25.0, unit="ct"),
        "fadc_pedestal": scalar_entry(400.0, unit="ct"),
        "fadc_noise": scalar_entry(6.7, unit="ct"),
        "fadc_max_signal": scalar_entry(4249, unit="ct"),
        "fadc_lg_amplitude": scalar_entry(1.28, unit="ct"),
        "fadc_lg_pedestal": scalar_entry(400.0, unit="ct"),
        "fadc_lg_noise": scalar_entry(5.7, unit="ct"),
        "fadc_lg_max_signal": scalar_entry(4288, unit="ct"),
        "fadc_var_pedestal": scalar_entry(0.0, unit="ct"),
        "fadc_lg_var_pedestal": scalar_entry(-1.0, unit="ct"),
        "fadc_sysvar_pedestal": scalar_entry(0.0, unit="ct"),
        "fadc_lg_sysvar_pedestal": scalar_entry(-1.0, unit="ct"),
        "fadc_var_sensitivity": scalar_entry(0.0),
        "fadc_lg_var_sensitivity": scalar_entry(-1.0),
        "fadc_lg_sensitivity": scalar_entry(-1.0, unit="ct / mV"),
        "fadc_sum_bins": scalar_entry(40),
        "fadc_sum_offset": scalar_entry(9),
        "fadc_ac_coupled": scalar_entry(True),
        "disc_ac_coupled": scalar_entry(True),
        "flatfielding": scalar_entry(True),
        "trigger_pixels": scalar_entry(3),
        "trigger_delay_compensation": scalar_entry(
            [0.0, 0.0, 0.0, 0.0], unit=["ns", "ns", "ns", "ns"]
        ),
        "default_trigger": scalar_entry("AnalogSum"),
        "asum_shaping": {"value": None, "instrument": "LSTN-design", "parameter_version": "1.0.0"},
        "discriminator_pulse_shape": file_entry("discriminator_pulse_shape.ecsv"),
        "asum_threshold": scalar_entry(200.0, unit="mV"),
        "asum_clipping": scalar_entry(9999.0, unit="mV"),
        "asum_offset": scalar_entry(0.0, unit="ns"),
        "discriminator_amplitude": scalar_entry(6.5, unit="mV"),
        "discriminator_gate_length": scalar_entry(2.0, unit="ns"),
        "discriminator_hysteresis": scalar_entry(0.0, unit="mV"),
        "discriminator_scale_threshold": scalar_entry(1.0),
        "discriminator_var_threshold": scalar_entry(0.0, unit="mV"),
        "discriminator_var_gate_length": scalar_entry(0.0, unit="ns"),
        "discriminator_var_time_over_threshold": scalar_entry(0.0, unit="ns"),
        "discriminator_var_sigsum_over_threshold": scalar_entry(0.0, unit="mV ns"),
        "fadc_long_sum_bins": scalar_entry(0),
        "fadc_long_sum_offset": scalar_entry(0),
        "fadc_long_event_threshold": scalar_entry(0),
        "camera_transmission": scalar_entry(1.0),
        "hg_lg_variation": scalar_entry(0.0),
        "transit_time_error": scalar_entry(0.0, unit="ns"),
        "transit_time_calib_error": scalar_entry(0.0, unit="ns"),
        "transit_time_compensate_error": scalar_entry(0.0, unit="ns"),
        "transit_time_compensate_step": scalar_entry(0.0, unit="ns"),
        "pixeltrg_time_step": scalar_entry(0.0, unit="ns"),
        "disc_start": scalar_entry(0),
        "trigger_current_limit": scalar_entry(20.0, unit="uA"),
        "gain_variation": scalar_entry(0.0),
        "qe_variation": scalar_entry(0.0),
    }


def majority_parameters():
    """Return the parameters of a majority-trigger telescope (values as in SSTS-01 and MSTN-02)."""
    parameters = camera_parameters()
    parameters.update(
        {
            "default_trigger": scalar_entry("Majority"),
            "discriminator_threshold": scalar_entry(28.6, unit="mV"),
            "discriminator_gate_length": scalar_entry(-3.0, unit="ns"),
            "discriminator_time_over_threshold": scalar_entry(2.0, unit="ns"),
            "discriminator_sigsum_over_threshold": scalar_entry(0.0, unit="mV ns"),
            "discriminator_output_amplitude": scalar_entry(525.0, unit="mV"),
            "discriminator_rise_time": scalar_entry(0.8, unit="ns"),
            "discriminator_fall_time": scalar_entry(0.75, unit="ns"),
            "discriminator_output_var_percent": scalar_entry(0.0),
            "multiplicity_offset": scalar_entry(-0.5),
            "teltrig_min_time": scalar_entry(1.0, unit="ns"),
            "teltrig_min_sigsum": scalar_entry(0.0, unit="mV ns"),
        }
    )
    return parameters


def digital_parameters():
    """Return the parameters of a digital-sum telescope (values as in MSTS-02, 250 MHz)."""
    parameters = camera_parameters()
    parameters.update(
        {
            "default_trigger": scalar_entry("DigitalSum"),
            "fadc_mhz": scalar_entry(250.0, unit="MHz"),
            "dsum_threshold": scalar_entry(55, unit="ct"),
            "dsum_pre_clipping": scalar_entry(0, unit="ct"),
            "dsum_clipping": scalar_entry(0, unit="ct"),
            "dsum_pedsub": scalar_entry(False),
            "dsum_ignore_below": scalar_entry(0, unit="ct"),
            "dsum_zero_clip": scalar_entry(0),
            "dsum_prescale": scalar_entry([0.0, 0.0], unit=["null", "null"]),
            "dsum_shaping": scalar_entry(None),
            "dsum_offset": scalar_entry(0.0, unit="ns"),
            "dsum_presum_max": scalar_entry(16777215),
            "dsum_presum_shift": scalar_entry(0),
        }
    )
    return parameters


def read_table_stub(tables):
    """Return a read_table stub that resolves file names in the table mapping."""

    def read(parameter_data):
        return tables[parameter_data["value"]]

    return read


def trace_length_for(params):
    """Return fadc_bins / sampling rate in ns; the default when they cannot be read in MHz/GHz."""
    mhz = params.get("fadc_mhz", {})
    bins = params.get("fadc_bins", {})
    scale_to_ghz = {"MHz": 1e-3, "GHz": 1.0}.get(mhz.get("unit"))
    if scale_to_ghz is None or "value" not in mhz or "value" not in bins:
        return TRACE_LENGTH_NS
    return float(bins["value"]) / (float(mhz["value"]) * scale_to_ghz)


def export_camera_model(parameters=None, tables=None, ignore=BASE_IGNORED, **overrides):
    """Export the synthetic camera with the default simulation steps.

    The trace length is fadc_bins / sampling rate of the parameters unless overridden.
    """
    params = camera_parameters() if parameters is None else parameters
    steps = {
        "analog_step_ns": ANALOG_STEP_NS,
        "trace_start_ns": TRACE_START_NS,
        "trace_length_ns": trace_length_for(params),
    }
    steps.update(overrides)
    return obdeect_model.export_camera_model(
        params,
        read_table_stub(camera_tables() if tables is None else tables),
        "LSTN-01",
        "7.0.0",
        ignore_unsupported=ignore,
        **steps,
    )


def digital_with_members(members, kind="digitalsum", **parameter_updates):
    """Return (parameters, tables) of a digital-sum camera with replaced trigger members."""
    parameters = digital_parameters()
    parameters.update(parameter_updates)
    tables = camera_tables(kind)
    tables["camera_trigger_members.ecsv"] = Table(
        {
            "group_id": [row[0] for row in members],
            "member_order": [row[1] for row in members],
            "pixel_order": [row[2] for row in members],
            "pixel_id": [row[3] for row in members],
            "required": [row[4] for row in members],
        }
    )
    return parameters, tables
