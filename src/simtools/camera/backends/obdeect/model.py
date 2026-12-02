"""Export resolved camera model parameters to the obdeect camera configuration.

The output follows the ``obdeect.camera.model`` schema (version 0.1.0), documented in
``obdeect/docs/camera/model.md``. The mapping from simulation-model parameters to that schema,
with the sim_telarray references and the unconfirmed assumptions, is in
``docs/source/api-reference/camera.md`` (section "Obdeect camera configuration export").
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np

from simtools.camera.backends.obdeect.model_geometry import (
    mirror_class,
    module_tilt,
    module_tilt_applies,
    normal_z,
    pixel_shape,
    rotated,
)
from simtools.camera.backends.obdeect.model_optics import camera_transmission, optics_section
from simtools.camera.backends.obdeect.model_spe import achieved_spe_norm, minimum_count

NATIVE_CAMERA_SCHEMA = "obdeect.camera.model"
NATIVE_CAMERA_SCHEMA_VERSION = "0.1.0"

# Discriminator sub-bins per FADC sample (sim_telarray common/mc_aux.h, DISC_BITS_4).
DISC_BITS_PER_BIN = 4
# sim_telarray dsum_presum_max default meaning "no presum limit" (sim_config.c, DSUM_PRESUM_MAX).
_DSUM_PRESUM_NONE = 16777215
# sim_telarray elementary charge used for the pixel DC current (sim_signal.c:889-890).
ELEMENTARY_CHARGE_C = 1.609e-19
# sim_telarray maximum shape length in FADC samples (common/mc_aux.h:106).
MAX_SHAPE_LENGTH = 500

# Unsupported setting name for pre-summed pixels of analog-sum and majority groups (sim_telarray
# analog pre-summation before the discriminator, common/sim_imaging.c:6810-6850).
PRESUM_SETTING = "camera_trigger_presum"

SIM_DEFAULT_SOURCE = "sim_telarray default"
SIM_CONSTANT_SOURCE = "sim_telarray constant"

_UNIT_ALIASES = {"ct": "count", "%": "percent"}
_TRIGGER_KINDS = {"analogsum": "analog_sum", "majority": "majority", "digitalsum": "digital_sum"}
# Index into trigger_delay_compensation per kind (sim_signal.c:3424-3425, 3503-3504, 3676).
_DELAY_COMPENSATION_INDEX = {"majority": 0, "analog_sum": 1, "digital_sum": 2}

_COMMON_SCALARS = (
    "focal_length",
    "effective_focal_length",
    "camera_pixels",
    "camera_rotate",
    "pm_collection_efficiency",
    "transit_time_jitter",
    "fadc_mhz",
    "fadc_bins",
    "fadc_sum_bins",
    "fadc_sum_offset",
    "num_gains",
    "fadc_amplitude",
    "fadc_pedestal",
    "fadc_noise",
    "fadc_max_signal",
    "trigger_pixels",
    "default_trigger",
    "trigger_delay_compensation",
    "pm_transit_time",
    "pm_gain_index",
    "pm_voltage_variation",
    "nsb_pixel_rate",
    "fadc_ac_coupled",
    "disc_ac_coupled",
    "flatfielding",
    "gain_variation",
    "qe_variation",
    "transit_time_random",
    "fadc_var_pedestal",
    "fadc_sysvar_pedestal",
    "fadc_var_sensitivity",
    "discriminator_var_threshold",
    "discriminator_scale_threshold",
    "discriminator_var_gate_length",
    "discriminator_var_time_over_threshold",
)
_COMMON_TABLES = (
    "camera_pixel_layout",
    "camera_pixel_types",
    "camera_trigger_groups",
    "camera_trigger_members",
    "quantum_efficiency",
    "pm_photoelectron_spectrum",
    "fadc_pulse_shape",
)
_COMMON_REQUIRED = (*_COMMON_SCALARS, *_COMMON_TABLES)
_LOW_GAIN_REQUIRED = (
    "fadc_lg_amplitude",
    "fadc_lg_pedestal",
    "fadc_lg_noise",
    "fadc_lg_max_signal",
    "fadc_lg_var_pedestal",
    "fadc_lg_sysvar_pedestal",
    "fadc_lg_var_sensitivity",
    "fadc_lg_sensitivity",
)
_KIND_REQUIRED = {
    "analog_sum": (
        "asum_threshold",
        "asum_clipping",
        "asum_offset",
        "discriminator_amplitude",
        "discriminator_gate_length",
        "discriminator_hysteresis",
        "discriminator_pulse_shape",
    ),
    "majority": (
        "discriminator_threshold",
        "discriminator_amplitude",
        "discriminator_gate_length",
        "discriminator_hysteresis",
        "discriminator_time_over_threshold",
        "discriminator_sigsum_over_threshold",
        "discriminator_output_amplitude",
        "discriminator_rise_time",
        "discriminator_fall_time",
        "teltrig_min_time",
        "teltrig_min_sigsum",
        "discriminator_pulse_shape",
    ),
    "digital_sum": ("dsum_threshold",),
}

# sim_telarray defaults (hess/cta_defaults.h, the CTA build selected by CTA_DEFAULTS in
# common/sim_config.c:602-603) for parameters that a camera may lack in the model. Each entry
# is (value, unit, line of the entry in cta_defaults.h). simtools writes only the parameters it
# has (simtel_config_writer._get_parameters_for_sim_telarray), so sim_telarray uses these values.
_SIM_TELARRAY_DEFAULTS = {
    "adjust_gain": (1.0, None, 189),
    "camera_degraded_efficiency": (1.0, None, 175),
    "mirror_degraded_reflection": (1.0, None, 118),
    "nsb_offaxis": ([0.0, 0.0, 0.0, 0.0, 0.0], None, 393),
    "nsb_sky_map": ("none", None, 403),
    "nsb_scaling_factor": (1.0, None, 398),
    "nsb_autoscale_airmass": ([0.0, 0.15], None, 400),
    "secondary_mirror_degraded_reflection": (1.0, None, 121),
    "asum_shaping": (None, None, 246),
    "camera_transmission": (1.0, None, 170),
    "disc_bins": (20, None, 314),
    "disc_start": (0, None, 316),
    "discriminator_output_var_percent": (10.0, "%", 311),
    "discriminator_var_sigsum_over_threshold": (0.0, None, 300),
    "dsum_clipping": (0, None, 258),
    "dsum_offset": (0.0, "ns", 254),
    "dsum_pedsub": (True, None, 250),
    "dsum_pre_clipping": (0, None, 251),
    "dsum_presum_max": (0, None, 259),
    "dsum_presum_shift": (0, None, 260),
    "dsum_prescale": ([0, 0], None, 257),
    "dsum_shaping": (None, None, 252),
    "dsum_shaping_renormalize": (False, None, 253),
    "dsum_ignore_below": (0, None, 255),
    "dsum_zero_clip": (0, None, 256),
    "fadc_long_event_threshold": (0, None, 266),
    "fadc_long_sum_bins": (0, None, 373),
    "fadc_long_sum_offset": (0, None, 374),
    "fadc_lg_sensitivity": (-1.0, "ct / mV", 380),
    "fadc_per_channel": (1, None, 327),
    "fadc_sensitivity": (1.0, None, 367),
    "hg_lg_variation": (0.0, None, 339),
    "min_photoelectrons": (-1, None, 451),
    "min_photons": (-1.0, None, 450),
    "pixeltrg_time_step": (0.0, "ns", 317),
    "pm_average_gain": (40000.0, None, 187),
    "pm_collection_efficiency": (1.0, None, 183),
    "pm_gain_index": (4.0, None, 191),
    "photon_delay": (0.0, "ns", 217),
    "pm_transit_time": ([20.0, 9.7, 300.0, 1100.0], ["ns", "ns", "V", "V"], 198),
    "pm_voltage_variation": (0.03, None, 196),
    "transit_time_calib_error": (0.0, "ns", 203),
    "transit_time_compensate_error": (0.0, "ns", 207),
    "transit_time_compensate_step": (0.0, "ns", 205),
    "transit_time_error": (0.0, "ns", 201),
    "trigger_current_limit": (20.0, "uA", 230),
}


def _nonzero(value):
    return value != 0


def _positive(value):
    return value > 0


def _above_one(value):
    return value > 1


def _uniform_transit_error(value):
    """sim_telarray TRANSIT_TIME_ERROR = -1: uniform error within one FADC bin."""
    return value == -1


def _is_true(value):
    return bool(value)


def _is_shaping_file(value):
    return str(value).lower() != "none"


_COMMON_RULES = (
    ("fadc_long_event_threshold", _nonzero),
    ("fadc_long_sum_bins", _nonzero),
    ("fadc_long_sum_offset", _nonzero),
    ("fadc_per_channel", _above_one),
    ("hg_lg_variation", _nonzero),
    ("transit_time_calib_error", _nonzero),
    ("transit_time_error", _uniform_transit_error),
    ("discriminator_var_sigsum_over_threshold", _nonzero),
    ("pixeltrg_time_step", _positive),
)
_KIND_RULES = {
    "analog_sum": (("asum_shaping", _is_shaping_file),),
    "majority": (),
    "digital_sum": (
        ("disc_start", _nonzero),
        ("dsum_shaping_renormalize", _is_true),
    ),
}


def _unit(text, parameter_name):
    """Return the astropy unit for a parameter unit string (None means dimensionless)."""
    if text in (None, "", "null", "dimensionless"):
        return u.dimensionless_unscaled
    try:
        return u.Unit(_UNIT_ALIASES.get(text, text))
    except ValueError as exc:
        raise ValueError(f"Unknown unit {text!r} for parameter {parameter_name}") from exc


def _digest(payload):
    """Return the SHA-256 of a JSON-serialised payload."""
    text = json.dumps(payload, sort_keys=True, default=lambda obj: np.asarray(obj).tolist())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Source:
    """Read parameter values and tables, and record the provenance of each use."""

    def __init__(self, parameters, read_table):
        self.parameters = parameters
        self.read_table = read_table
        self.used = {}

    def _lookup(self, name):
        """Return the model entry of a parameter, or its sim_telarray default entry."""
        if name in self.parameters:
            return self.parameters[name]
        value, unit, line = _SIM_TELARRAY_DEFAULTS[name]
        return {"value": copy.deepcopy(value), "unit": unit, "default_line": line}

    def _record(self, name, entry, digest):
        if "default_line" in entry:
            self.used[name] = {
                "source": SIM_DEFAULT_SOURCE,
                "ref": f"cta_defaults.h:{entry['default_line']}",
                "value": entry["value"],
            }
            return
        self.used[name] = {
            "instrument": entry.get("instrument"),
            "version": entry.get("parameter_version"),
            "unit": entry.get("unit"),
            "sha256": digest,
        }

    def value(self, name):
        """Return the raw value of a parameter and record its provenance."""
        entry = self._lookup(name)
        self._record(name, entry, _digest(entry.get("value")))
        return entry.get("value")

    def setting(self, name):
        """Return a checked setting; None when neither the model nor sim_telarray defines it."""
        if name in self.parameters or name in _SIM_TELARRAY_DEFAULTS:
            return self.value(name)
        return None

    def constant(self, name, value, ref):
        """Record a sim_telarray constant that the export uses and return it."""
        self.used[name] = {"source": SIM_CONSTANT_SOURCE, "ref": ref, "value": value}
        return value

    def scalar(self, name, target, index=0):
        """Return a scalar parameter converted to ``target`` (a unit object)."""
        entry = self._lookup(name)
        raw = entry.get("value")
        unit_text = entry.get("unit")
        if isinstance(raw, list | tuple):
            raw = raw[index]
            unit_text = unit_text[index] if isinstance(unit_text, list | tuple) else unit_text
        if raw is None:
            raise ValueError(f"Camera parameter {name} has no value")
        quantity = float(raw) * _unit(unit_text, name)
        self._record(name, entry, _digest({"value": raw, "unit": unit_text}))
        return float(quantity.to_value(target))

    def table(self, name):
        """Return the astropy table of a file parameter and record its provenance."""
        entry = self.parameters.get(name)
        if entry is None or entry.get("value") is None:
            raise ValueError(f"Camera table parameter {name} has no file")
        table = self.read_table(entry)
        content = {column: np.asarray(table[column]).tolist() for column in table.colnames}
        self._record(name, entry, _digest(content))
        return table

    def column(self, table, parameter_name, column_name, target):
        """Return a table column converted to ``target``.

        A column without a declared unit is taken to be in the target unit.
        """
        if column_name not in table.colnames:
            raise ValueError(f"Column {column_name} is missing in table {parameter_name}")
        column = table[column_name]
        values = np.asarray(column, dtype=float)
        if column.unit is None:
            return values
        return (values * column.unit).to_value(target)


def _check_missing(parameters, required):
    """Raise when a required parameter is absent and has no sim_telarray default."""
    missing = sorted(
        name for name in required if name not in parameters and name not in _SIM_TELARRAY_DEFAULTS
    )
    if missing:
        raise ValueError(f"Camera parameters are missing: {missing}")


def _sensitivity_shared(source, num_gains):
    """Return True when sim_telarray draws one sensitivity for both gains (sim_signal.c:783-785).

    The low-gain sensitivity is the sim_telarray default -1 (equal to the high gain) or the
    value of ``fadc_lg_sensitivity``. The condition is evaluated on the raw values, as sim_telarray
    does before it replaces them.
    """
    if num_gains != 2:
        return False
    lg_variation = float(source.value("fadc_lg_var_sensitivity"))
    lg_sensitivity = float(source.value("fadc_lg_sensitivity"))
    high_sensitivity = float(source.setting("fadc_sensitivity"))
    if lg_sensitivity < 0 and lg_variation < 0:
        return True
    return lg_sensitivity == high_sensitivity and lg_variation == -2


def _low_gain_mean_setting(source, num_gains):
    """Return a positive low-gain sensitivity mean that differs from the high gain, else None.

    sim_telarray uses this mean for the low-gain amplitude (sim_signal.c:779-789). The native
    model has no low-gain sensitivity mean, so such a value is an unsupported setting.
    """
    if num_gains != 2:
        return None
    lg_sensitivity = float(source.value("fadc_lg_sensitivity"))
    high_sensitivity = float(source.setting("fadc_sensitivity"))
    if lg_sensitivity >= 0 and lg_sensitivity != high_sensitivity:
        return lg_sensitivity
    return None


def _has_analog_presum(source, kind):
    """Return True when an analog-sum trigger group pre-sums pixels (sim_telarray head[a,b])."""
    if kind != "analog_sum":
        return False
    members = _member_rows_by_group(source.table("camera_trigger_members"))
    return any(len(rows) > 1 for by_order in members.values() for rows in by_order.values())


def _active_settings(source, kind, num_gains):
    """Return {name: value} for active settings that the native schema cannot represent."""
    active = {}
    for name, is_active in (*_COMMON_RULES, *_KIND_RULES[kind]):
        value = source.setting(name)
        if value is not None and is_active(value):
            active[name] = value
    low_gain_mean = _low_gain_mean_setting(source, num_gains)
    if low_gain_mean is not None:
        active["fadc_lg_sensitivity"] = low_gain_mean
    if _has_analog_presum(source, kind):
        active[PRESUM_SETTING] = True
    sky_map = source.value("nsb_sky_map")
    if sky_map not in (None, "", "none"):
        active["nsb_sky_map"] = sky_map
    return active


def _resolve_unsupported(active, ignore_unsupported):
    """Raise for unignored unsupported settings; return the ignored ones for provenance.

    Every ignored name must be an active unsupported setting. Nothing is ignored by default.
    """
    if isinstance(ignore_unsupported, str):
        ignore_unsupported = (ignore_unsupported,)
    ignored = sorted(set(ignore_unsupported))
    not_active = sorted(set(ignored) - set(active))
    if not_active:
        raise ValueError(
            f"ignore_unsupported names are not active unsupported settings: {not_active}"
        )
    remaining = sorted(f"{name}={value}" for name, value in active.items() if name not in ignored)
    if remaining:
        raise ValueError(
            "Unsupported active camera settings (not representable in obdeect.camera.model): "
            + ", ".join(remaining)
        )
    return [{"name": name, "value": active[name]} for name in ignored]


def _pixel_type_entries(source):
    """Return the camera pixel types keyed by type_id."""
    types = {}
    for entry in source.value("camera_pixel_types"):
        types[int(entry["type_id"])] = entry
    return types


def _int_column(source, table, parameter_name, column_name):
    """Return an integer table column as a list."""
    values = source.column(table, parameter_name, column_name, u.dimensionless_unscaled)
    return np.rint(values).astype(int).tolist()


def _nsb_offaxis_factors(source, x_cm, y_cm):
    """Return the per-pixel NSB off-axis factors (sim_config.c:5969-5984); see module doc."""
    values = source.value("nsb_offaxis")
    function = int(values[0])
    if function == 0:
        return np.ones(len(x_cm))
    if function != 1:
        raise ValueError(f"Unsupported nsb_offaxis function {function}; sim_telarray has 0 and 1")
    p1, p3, p4 = (float(values[index]) for index in (1, 3, 4))
    p2 = source.scalar("nsb_offaxis", u.cm, index=2)
    radius = np.hypot(x_cm, y_cm)
    factor = 1.0 / (1.0 + p1 * (radius / p2) ** p3)
    return factor**p4 if p4 else factor


def _nsb_rates(source, n_pixels, enabled, offaxis):
    """Return the per-pixel NSB rates in GHz, sim_telarray's nightsky rate (see module doc)."""
    entry = source.parameters["nsb_pixel_rate"]
    rates = np.asarray(source.value("nsb_pixel_rate"), dtype=float)
    if rates.shape != (n_pixels,):
        raise ValueError(f"nsb_pixel_rate has {rates.size} values, expected {n_pixels}")
    rates = (rates * _unit(entry.get("unit"), "nsb_pixel_rate")).to_value(u.GHz)
    degradation = (
        source.scalar("mirror_degraded_reflection", u.dimensionless_unscaled)
        * source.scalar("secondary_mirror_degraded_reflection", u.dimensionless_unscaled)
        * source.scalar("camera_degraded_efficiency", u.dimensionless_unscaled)
        * source.scalar("nsb_scaling_factor", u.dimensionless_unscaled)
    )
    return (rates * degradation * np.asarray(enabled, dtype=float) * offaxis).tolist()


def _pixels_section(source):
    """Return the pixel section, the pixel ID to index mapping and the pixel types.

    Mirror class 2 rotates the pixel centres 180 degrees about x. The plane normal is
    then oriented towards +z, the receiving direction in the obdeect camera frame.
    """
    mirrored = mirror_class(source) == 2
    layout = source.table("camera_pixel_layout")
    name = "camera_pixel_layout"
    expected = int(source.scalar("camera_pixels", u.dimensionless_unscaled))
    ids = np.asarray(_int_column(source, layout, name, "pixel_id"), dtype=int)
    if len(ids) != expected:
        raise ValueError(f"camera_pixels={expected} does not match layout rows={len(ids)}")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("camera_pixel_layout contains duplicate pixel_id values")
    type_ids = _int_column(source, layout, name, "type_id")
    pixel_types = _pixel_type_entries(source)
    shape, pixel_size, base_deg = pixel_shape(type_ids, pixel_types)

    theta_deg = source.scalar("camera_rotate", u.deg)
    x, y = rotated(
        source.column(layout, name, "x_cm", u.m),
        source.column(layout, name, "y_cm", u.m),
        np.deg2rad(theta_deg),
    )
    nx, ny = rotated(
        source.column(layout, name, "normal_x", u.dimensionless_unscaled),
        source.column(layout, name, "normal_y", u.dimensionless_unscaled),
        np.deg2rad(theta_deg),
    )
    z = source.column(layout, name, "z_offset_cm", u.m)
    if module_tilt_applies(source):
        tilt_nx, tilt_ny, tilt_z = module_tilt(
            source,
            source.column(layout, name, "x_cm", u.cm),
            source.column(layout, name, "y_cm", u.cm),
            _int_column(source, layout, name, "module"),
        )
        tilt_nx, tilt_ny = rotated(tilt_nx, tilt_ny, np.deg2rad(theta_deg))
        nx, ny = nx + tilt_nx, ny + tilt_ny
        z = np.asarray(z, dtype=float) + tilt_z
    if mirrored:
        y, z, nx = -y, -z, -nx
    nz = normal_z(nx, ny)
    enabled = [int(value != 0) for value in _int_column(source, layout, name, "enabled")]
    offaxis = _nsb_offaxis_factors(
        source,
        source.column(layout, name, "x_cm", u.cm),
        source.column(layout, name, "y_cm", u.cm),
    )
    nsb = _nsb_rates(source, len(ids), enabled, offaxis)
    columns = {
        "x": x.tolist(),
        "y": y.tolist(),
        "z": z.tolist(),
        "nx": nx.tolist(),
        "ny": ny.tolist(),
        "nz": nz.tolist(),
        "id": ids.tolist(),
        "module": _int_column(source, layout, name, "module"),
        "enabled": enabled,
        "qe_scale": source.column(layout, name, "relative_qe", u.dimensionless_unscaled).tolist(),
        "gain_scale": source.column(
            layout, name, "relative_gain", u.dimensionless_unscaled
        ).tolist(),
        "nsb_rate": nsb,
        "time_offset": [0.0] * len(ids),
    }
    section = {
        "pixel_shape": shape,
        "pixel_size": pixel_size,
        "pixel_rotation": float(np.deg2rad((-1.0 if mirrored else 1.0) * (base_deg + theta_deg))),
        "pixels": columns,
    }
    return section, {int(pixel_id): index for index, pixel_id in enumerate(ids)}, pixel_types


def _curve(x, y, name):
    """Return a curve dict after checking that x is strictly increasing."""
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.all(np.diff(x) > 0):
        raise ValueError(f"Curve {name} needs strictly increasing x values")
    return {"x": x.tolist(), "y": np.asarray(y, dtype=float).tolist()}


def _quantum_efficiency(source):
    """Return the quantum efficiency curve over wavelength in nm."""
    table = source.table("quantum_efficiency")
    wavelength = source.column(table, "quantum_efficiency", "wavelength", u.nm)
    efficiency = source.column(table, "quantum_efficiency", "efficiency", u.dimensionless_unscaled)
    return _curve(wavelength, efficiency, "quantum_efficiency")


def _light_guide(source, pixel_types):
    """Return the light-guide curve over incidence angle in rad, or None when absent."""
    names = {entry.get("lightguide_angle_parameter") for entry in pixel_types.values()}
    names.discard(None)
    if not names:
        return None
    if len(names) > 1:
        raise ValueError(f"Pixel types refer to several light guides: {sorted(names)}")
    name = names.pop()
    table = source.table(name)
    angle = source.column(table, name, "incidence_angle", u.rad)
    efficiency = source.column(table, name, "efficiency", u.dimensionless_unscaled)
    return _curve(angle, efficiency, name)


def _filter_table_2d(wavelength, angle, transmission):
    """Return the 2-D filter {u: rad, v: nm, values: row-major [u][v]} from long-form rows."""
    wavelength, angle, transmission = (
        np.asarray(x, dtype=float) for x in (wavelength, angle, transmission)
    )
    waves, wave_index = np.unique(wavelength, return_inverse=True)
    angles, angle_index = np.unique(angle, return_inverse=True)
    grid = np.full((angles.size, waves.size), np.nan)
    grid[angle_index, wave_index] = transmission
    if wavelength.size != grid.size or np.isnan(grid).any():
        raise ValueError("camera_filter needs one row per wavelength and incidence angle pair")
    return {"u": angles.tolist(), "v": waves.tolist(), "values": grid.ravel().tolist()}


def _filter_section(source):
    """Return (filter table, filter_angle), or (None, None) without a camera filter."""
    if (source.parameters.get("camera_filter") or {}).get("value") is None:
        return None, None
    table = source.table("camera_filter")
    wavelength = source.column(table, "camera_filter", "wavelength", u.nm)
    transmission = source.column(table, "camera_filter", "transmission", u.dimensionless_unscaled)
    if "incidence_angle" not in table.colnames:
        _curve(wavelength, transmission, "camera_filter")
        values = transmission.tolist() * 2
        return {"u": [0.0, np.pi / 2], "v": wavelength.tolist(), "values": values}, None
    angle = source.column(table, "camera_filter", "incidence_angle", u.rad)
    return _filter_table_2d(wavelength, angle, transmission), "camera_axis"


def _detection_section(source, pixel_types):
    """Return the detection section."""
    detection = {
        "quantum_efficiency": _quantum_efficiency(source),
        "collection_efficiency": source.scalar(
            "pm_collection_efficiency", u.dimensionless_unscaled
        ),
        "camera_transmission": camera_transmission(source),
    }
    light_guide = _light_guide(source, pixel_types)
    if light_guide is not None:
        detection["light_guide"] = light_guide
    camera_filter, filter_angle = _filter_section(source)
    if camera_filter is not None and module_tilt_applies(source):
        # sim_telarray measures the filter angle in the pixel frame (sim_telarray.c:3166-3171)
        filter_angle = "pixel_normal"
    if camera_filter is not None:
        detection["filter"] = camera_filter
    if filter_angle is not None:
        detection["filter_angle"] = filter_angle
    return detection


def _spe_section(source):
    """Return the single-photoelectron section."""
    table = source.table("pm_photoelectron_spectrum")
    name = "pm_photoelectron_spectrum"
    amplitude = source.column(table, name, "amplitude", u.dimensionless_unscaled)
    response = source.column(table, name, "response", u.dimensionless_unscaled)
    section = {
        "amplitude_pdf": _curve(amplitude, response, name),
        "time_jitter": source.scalar("transit_time_jitter", u.ns),
    }
    if "response_with_ap" in table.colnames:
        with_ap = source.column(table, name, "response_with_ap", u.dimensionless_unscaled)
        section["amplitude_pdf_nsb"] = _curve(amplitude, with_ap, name)
    return section


def _peak_normalised(values):
    """Return values divided by their maximum, so the peak is 1."""
    peak = float(np.max(values))
    if peak <= 0:
        raise ValueError("Pulse shape has no positive peak to normalise")
    return np.asarray(values, dtype=float) / peak


def _gain_entries(source, num_gains):
    """Return the high-gain and, for two gains, the low-gain descriptions."""
    table = source.table("fadc_pulse_shape")
    time = source.column(table, "fadc_pulse_shape", "time", u.ns)
    channels = [("fadc_", "amplitude")]
    if num_gains == 2:
        channels.append(("fadc_lg_", "amplitude_low_gain"))
    high_max_signal = source.scalar("fadc_max_signal", u.count)
    gains = []
    for index, (prefix, column) in enumerate(channels):
        shape = source.column(table, "fadc_pulse_shape", column, u.dimensionless_unscaled)
        max_signal = source.scalar(f"{prefix}max_signal", u.count)
        if index > 0 > max_signal:
            # sim_telarray: a negative low-gain maximum takes the high-gain limit
            # (sim_config.c:5298-5299).
            max_signal = high_max_signal
        gains.append(
            {
                "pulse_shape": _curve(time, _peak_normalised(shape), "fadc_pulse_shape"),
                "amplitude": source.scalar(f"{prefix}amplitude", u.count),
                "pedestal": source.scalar(f"{prefix}pedestal", u.count),
                "noise": source.scalar(f"{prefix}noise", u.count),
                "max_signal": max_signal,
            }
        )
    return gains


def _flag(source, name):
    """Return a boolean parameter; other values raise."""
    raw = source.value(name)
    if not isinstance(raw, bool):
        raise ValueError(f"Camera parameter {name} must be true or false, found {raw!r}")
    return raw


def _num_gains(source):
    """Return the number of FADC gain channels (1 or 2)."""
    num_gains = int(source.scalar("num_gains", u.dimensionless_unscaled))
    if num_gains not in (1, 2):
        raise ValueError(f"num_gains={num_gains} is not supported; use 1 or 2")
    return num_gains


def _spe_norm(source):
    """Return the achieved mean single-p.e. amplitude of the camera (sim spe_norm)."""
    name = "pm_photoelectron_spectrum"
    table = source.table(name)
    amplitude = source.column(table, name, "amplitude", u.dimensionless_unscaled)
    response = source.column(table, name, "response", u.dimensionless_unscaled)
    return achieved_spe_norm(amplitude, response)


def _pixel_current(source):
    """Return the pixel DC-current limit (sim_signal.c:885-896, sim_config.c:5927)."""
    dimensionless = u.dimensionless_unscaled
    pm_gain = source.scalar("pm_average_gain", dimensionless) * source.scalar(
        "adjust_gain", dimensionless
    )
    return {
        "limit_ua": source.scalar("trigger_current_limit", u.uA),
        "pm_gain": pm_gain,
        "spe_norm": _spe_norm(source),
        "elementary_charge_c": source.constant(
            "elementary_charge_c", ELEMENTARY_CHARGE_C, "sim_signal.c:889-890"
        ),
    }


def _check_discriminator_window(source, trace_bins):
    """Raise when the discriminator window is longer than the trace (obdeect trigger window)."""
    disc_bins = int(source.scalar("disc_bins", u.dimensionless_unscaled))
    if disc_bins > trace_bins:
        raise ValueError(
            f"disc_bins={disc_bins} exceeds fadc_bins={trace_bins}: the trigger window of "
            "obdeect is the trace length and cannot cover the longer sim_telarray window"
        )


def _trigger_path_offset(source, sampling_rate):
    """Return the start of the discriminator window relative to the trace in ns.

    sim_telarray starts the discriminator window disc_start FADC bins before the readout window
    (``sim_signal.c:1479``, ``sim_config.c:5260-5268``).
    """
    disc_start = source.scalar("disc_start", u.dimensionless_unscaled)
    return 0.0 - disc_start / sampling_rate


def _sampling_sections(source, simulation_steps, num_gains):
    """Return the sampling, readout and gain fields of the electronics section."""
    sampling_rate = source.scalar("fadc_mhz", u.GHz)
    trace_bins = int(source.scalar("fadc_bins", u.dimensionless_unscaled))
    sum_bins = int(source.scalar("fadc_sum_bins", u.dimensionless_unscaled))
    sum_offset = int(source.scalar("fadc_sum_offset", u.dimensionless_unscaled))
    if sum_bins > trace_bins:
        raise ValueError(
            f"fadc_sum_bins={sum_bins} exceeds fadc_bins={trace_bins}; "
            "the readout window does not fit in the sampled trace"
        )
    _check_trace_length(simulation_steps["trace_length_ns"], sampling_rate, trace_bins)
    return {
        "sampling_rate": sampling_rate,
        "n_samples": sum_bins,
        # sim_telarray reads fadc_sum_bins samples starting fadc_sum_offset bins before the
        # telescope trigger time.
        "readout_offset": -sum_offset / sampling_rate,
        "analog_step": simulation_steps["analog_step_ns"],
        "trace_start": simulation_steps["trace_start_ns"],
        "trace_length": simulation_steps["trace_length_ns"],
        "photon_delay": source.scalar("photon_delay", u.ns),
        "gains": _gain_entries(source, num_gains),
        "fadc_ac_coupled": _flag(source, "fadc_ac_coupled"),
        "disc_ac_coupled": _flag(source, "disc_ac_coupled"),
    }


def _check_trace_length(trace_length_ns, sampling_rate, trace_bins):
    """Raise unless trace_length x sampling_rate is the whole number fadc_bins of FADC bins."""
    bins = trace_length_ns * sampling_rate
    if not math.isclose(bins, trace_bins, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(
            f"trace_length {trace_length_ns} ns x sampling_rate {sampling_rate} GHz is {bins} "
            f"FADC bins; it must be the whole number fadc_bins={trace_bins}"
        )


def _nsb_autoscale_airmass(source):
    """Return electronics.nsb_autoscale_airmass [airglow fraction a, extinction e].

    sim_telarray applies the zenith auto-scale only for a manual scaling factor of exactly 1
    (sim_config.c:4036-4040, 5933-5938). Any other factor is already in nsb_rate, so [0, 0]
    (auto-scale off) is written then.
    """
    values = source.value("nsb_autoscale_airmass")
    if not isinstance(values, list | tuple) or len(values) != 2:
        raise ValueError(
            "nsb_autoscale_airmass needs two values (airglow fraction, extinction coefficient)"
        )
    airglow, extinction = (float(item) for item in values)
    # Exact comparison, as sim_telarray (sim_config.c:4037, 5934).
    factor = source.scalar("nsb_scaling_factor", u.dimensionless_unscaled)
    if not math.isclose(factor, 1.0, rel_tol=0.0, abs_tol=0.0):
        return [0.0, 0.0]
    return [airglow, extinction]


def _electronics_section(source, simulation_steps, num_gains, kind):
    """Return the electronics section; simulation steps come from keyword arguments."""
    section = _sampling_sections(source, simulation_steps, num_gains)
    section["pixel_current"] = _pixel_current(source)
    section["nsb_autoscale_airmass"] = _nsb_autoscale_airmass(source)
    if kind != "digital_sum":
        _check_discriminator_window(source, _trace_bins(source))
        section["trigger_path_offset"] = _trigger_path_offset(source, section["sampling_rate"])
    return section


def _trace_bins(source):
    """Return fadc_bins as an integer."""
    return int(source.scalar("fadc_bins", u.dimensionless_unscaled))


def _trigger_kind(source):
    """Return the single trigger kind and the group table."""
    default = source.value("default_trigger")
    default_kind = _TRIGGER_KINDS.get(str(default).lower().replace("_", ""))
    groups = source.table("camera_trigger_groups")
    kinds = {str(kind).lower().replace("_", "") for kind in groups["kind"]}
    if len(kinds) != 1:
        raise ValueError(f"Camera uses more than one trigger kind: {sorted(kinds)}")
    group_kind = _TRIGGER_KINDS.get(kinds.pop())
    if group_kind is None or default_kind is None or group_kind != default_kind:
        raise ValueError(
            f"Trigger kind mismatch or unknown kind: default_trigger={default!r}, "
            f"group kind={group_kind!r}"
        )
    return group_kind, groups


def _member_pixel(row, group_id, pixel_index):
    """Return the pixel index of a trigger member row."""
    pixel_id = int(row["pixel_id"])
    if pixel_id not in pixel_index:
        raise ValueError(f"Trigger group {group_id} refers to unknown pixel {pixel_id}")
    return pixel_index[pixel_id]


def _member_rows_by_group(members):
    """Return {group_id: {member_order: rows sorted by pixel_order}} of the member table."""
    grouped = {}
    for member in members:
        by_order = grouped.setdefault(int(member["group_id"]), {})
        by_order.setdefault(int(member["member_order"]), []).append(member)
    return {
        group_id: {
            order: sorted(rows, key=lambda item: int(item["pixel_order"]))
            for order, rows in sorted(by_order.items())
        }
        for group_id, by_order in grouped.items()
    }


def _trigger_members(group_id, kind, members_by_order, pixel_index, dropped):
    """Return (pixels, required, presum_from); pre-summed rows follow the member pixel.

    Analog-sum pre-summed pixels are dropped only when ``dropped`` names them.
    """
    pixels = []
    required = []
    presum = []
    for rows in members_by_order.values():
        head, summed = rows[0], rows[1:]
        is_required = int(head["required"]) != 0
        if summed and kind == "analog_sum":
            if PRESUM_SETTING not in dropped:
                raise ValueError(
                    f"Trigger group {group_id} pre-sums pixels, which sim_telarray does not "
                    "support for analog sums"
                )
            summed = []
        if is_required and kind == "digital_sum":
            raise ValueError(
                f"Trigger group {group_id} requires a member, which sim_telarray only accepts "
                "for majority triggers"
            )
        pixels.append(_member_pixel(head, group_id, pixel_index))
        required.append(int(is_required))
        presum.append([_member_pixel(row, group_id, pixel_index) for row in summed])
    return pixels, required, presum


def _trigger_groups(source, groups, pixel_index, kind, dropped):
    """Return the trigger groups with pixel indices, required flags and pre-summation."""
    members = _member_rows_by_group(source.table("camera_trigger_members"))
    trigger_pixels = int(source.scalar("trigger_pixels", u.dimensionless_unscaled))
    result = []
    for row in sorted(groups, key=lambda item: int(item["group_order"])):
        group_id = int(row["group_id"])
        members_by_order = members.get(group_id, {})
        pixels, required, presum = _trigger_members(
            group_id, kind, members_by_order, pixel_index, dropped
        )
        multiplicity = (
            trigger_pixels if int(row["use_default_multiplicity"]) else int(row["multiplicity"])
        )
        group = {"pixels": pixels, "required": required, "multiplicity": multiplicity}
        if any(presum):
            group["presum_from"] = presum
        result.append(group)
    return result


def _discriminator_pulse_shape(source):
    """Return the discriminator pulse shape (time in ns, peak 1) of the analog paths."""
    table = source.table("discriminator_pulse_shape")
    time = source.column(table, "discriminator_pulse_shape", "time", u.ns)
    amplitude = source.column(
        table, "discriminator_pulse_shape", "amplitude", u.dimensionless_unscaled
    )
    return _curve(time, _peak_normalised(amplitude), "discriminator_pulse_shape")


def _gate(source):
    """Return (gate length in ns, strict gate) from discriminator_gate_length.

    A negative value selects the strict gate (sim_telarray negative DISCRIMINATOR_GATE_LENGTH).
    """
    raw = source.scalar("discriminator_gate_length", u.ns)
    return abs(raw), raw < 0


def _analog_sum_trigger(source):
    """Return the analog-sum specific trigger fields."""
    gate_length, _ = _gate(source)
    return {
        "pulse_shape": _discriminator_pulse_shape(source),
        "amplitude": source.scalar("discriminator_amplitude", u.mV),
        "threshold": source.scalar("asum_threshold", u.mV),
        "clipping": source.scalar("asum_clipping", u.mV),
        "gate_length": gate_length,
        "hysteresis": source.scalar("discriminator_hysteresis", u.mV),
        "delay": 0.0
        - source.scalar(
            "trigger_delay_compensation", u.ns, index=_DELAY_COMPENSATION_INDEX["analog_sum"]
        ),
        "asum_shape": [],
        "asum_offset": source.scalar("asum_offset", u.ns),
    }


def _multiplicity_offset(source):
    """Return {multiplicity_offset} when the parameter exists; otherwise nothing (default)."""
    if "multiplicity_offset" not in source.parameters:
        return {}
    return {"multiplicity_offset": source.scalar("multiplicity_offset", u.dimensionless_unscaled)}


def _majority_trigger(source):
    """Return the majority specific trigger fields."""
    gate_length, gate_strict = _gate(source)
    return {
        "pulse_shape": _discriminator_pulse_shape(source),
        "amplitude": source.scalar("discriminator_amplitude", u.mV),
        "threshold": source.scalar("discriminator_threshold", u.mV),
        "threshold_scale": source.scalar("discriminator_scale_threshold", u.dimensionless_unscaled),
        "clipping": 0.0,
        "gate_length": gate_length,
        "gate_strict": gate_strict,
        "hysteresis": source.scalar("discriminator_hysteresis", u.mV),
        "time_over_threshold": source.scalar("discriminator_time_over_threshold", u.ns),
        "sigsum_over_threshold": source.scalar("discriminator_sigsum_over_threshold", u.mV * u.ns),
        "output_amplitude": source.scalar("discriminator_output_amplitude", u.mV),
        "output_rise_time": source.scalar("discriminator_rise_time", u.ns),
        "output_fall_time": source.scalar("discriminator_fall_time", u.ns),
        "min_time": source.scalar("teltrig_min_time", u.ns),
        "min_sigsum": source.scalar("teltrig_min_sigsum", u.mV * u.ns),
        "delay": 0.0
        - source.scalar(
            "trigger_delay_compensation", u.ns, index=_DELAY_COMPENSATION_INDEX["majority"]
        ),
        **_multiplicity_offset(source),
    }


def _integer_count(value, name):
    """Return a FADC count value as an integer; a non-integer value raises."""
    if not float(value).is_integer():
        raise ValueError(f"{name} must be an integer count, found {value}")
    return int(value)


def _rebinned_shape(time, coefficient):
    """Return (taps, centre) of a shaping table as sim_telarray read_shape computes them.

    The table times are in FADC samples (sim_config.c:5391, timestep 1). The taps are the
    values at t[0] + i (linear interpolation, constant extension at the ends). The centre is
    ``(int)(sum i x tap / sum tap)`` (``sim_signal.c:4505-4507``), 0 when the taps sum to zero.
    """
    t = np.asarray(time, dtype=float)
    s = np.asarray(coefficient, dtype=float)
    if t.size == 1:
        return [1], 0
    bound = int((t[-1] - t[0]) / 1.0) + 1
    if bound >= MAX_SHAPE_LENGTH:
        raise ValueError(
            f"dsum_shaping spans {bound} samples; sim_telarray then restricts it around the "
            f"peak (limit {MAX_SHAPE_LENGTH}), which is not represented"
        )
    samples = []
    ti = t[0]
    while len(samples) < bound and ti < t[-1] + 0.5:
        samples.append(float(np.interp(ti, t, s)))
        ti += 1.0
    taps = np.asarray(samples)
    total = float(taps.sum())
    positive = float(taps[taps > 0].sum())
    if total == 0 and positive == 0:
        raise ValueError("dsum_shaping is all zero and cannot be rebinned")
    centre = 0
    if total != 0:
        centre = int(float(np.sum(np.arange(taps.size) * taps)) / total)
    return [_integer_count(value, "dsum_shaping tap") for value in taps], centre


def _digital_shape(source):
    """Return (taps, centre) of the digital-sum shaping; empty taps mean no shaping."""
    if not _is_shaping_file(source.setting("dsum_shaping")):
        return [], 0
    name = "dsum_shaping"
    table = source.table(name)
    if len(table.colnames) < 2:
        raise ValueError("dsum_shaping needs a sample column and a coefficient column")
    time = source.column(table, name, table.colnames[0], u.dimensionless_unscaled)
    coefficient = source.column(table, name, table.colnames[1], u.dimensionless_unscaled)
    return _rebinned_shape(time, coefficient)


def _digital_prescale(source):
    """Return [numerator, denominator]; equal entries are written as [1, 1] (not applied)."""
    values = source.setting("dsum_prescale")
    numerator = _integer_count(values[0], "dsum_prescale numerator")
    denominator = _integer_count(values[1], "dsum_prescale denominator")
    if numerator == denominator:
        return [1, 1]
    return [numerator, denominator]


def _digital_presum_max(source):
    """Return dsum_presum_max with 0 meaning no limit (sim_telarray 16777215 or <= 0)."""
    value = _integer_count(source.setting("dsum_presum_max"), "dsum_presum_max")
    return value if 0 < value < _DSUM_PRESUM_NONE else 0


def _digital_sum_trigger(source):
    """Return the digital-sum specific trigger fields (sim_telarray DSUM_* parameters).

    gate_length and hysteresis have no meaning for the digital sum and are written as zero,
    because the schema requires the keys.
    """
    taps, centre = _digital_shape(source)
    return {
        "threshold": _integer_count(source.scalar("dsum_threshold", u.count), "dsum_threshold"),
        "clipping": _integer_count(source.scalar("dsum_clipping", u.count), "dsum_clipping"),
        "gate_length": 0.0,
        "hysteresis": 0.0,
        "delay": 0.0
        - source.scalar(
            "trigger_delay_compensation", u.ns, index=_DELAY_COMPENSATION_INDEX["digital_sum"]
        ),
        "dsum_pedsub": bool(source.setting("dsum_pedsub")),
        "dsum_pre_clipping": _integer_count(
            source.scalar("dsum_pre_clipping", u.count), "dsum_pre_clipping"
        ),
        "dsum_shape": taps,
        "dsum_shape_offset": centre,
        "dsum_offset": source.scalar("dsum_offset", u.ns),
        "dsum_ignore_below": _integer_count(
            source.scalar("dsum_ignore_below", u.count), "dsum_ignore_below"
        ),
        "dsum_zero_clip": _integer_count(
            source.scalar("dsum_zero_clip", u.dimensionless_unscaled), "dsum_zero_clip"
        ),
        "dsum_prescale": _digital_prescale(source),
        "dsum_presum_shift": _integer_count(
            source.scalar("dsum_presum_shift", u.dimensionless_unscaled), "dsum_presum_shift"
        ),
        "dsum_presum_max": _digital_presum_max(source),
    }


def _trigger_time_step(sampling_rate, kind):
    """Return the trigger evaluation step in ns (sampling rate in GHz)."""
    if kind == "digital_sum":
        return 1.0 / sampling_rate
    return 1.0 / (sampling_rate * DISC_BITS_PER_BIN)


def _trigger_section(source, kind, groups, pixel_index, sampling_rate, dropped):
    """Return the trigger section for the trigger kind; ``dropped`` names ignored settings."""
    specific = {
        "analog_sum": _analog_sum_trigger,
        "majority": _majority_trigger,
        "digital_sum": _digital_sum_trigger,
    }[kind](source)
    return {
        "kind": kind,
        "groups": _trigger_groups(source, groups, pixel_index, kind, dropped),
        "time_step": _trigger_time_step(sampling_rate, kind),
        "min_photons": minimum_count(source.value("min_photons"), float),
        "min_photoelectrons": minimum_count(source.value("min_photoelectrons"), int),
        **specific,
    }


def _per_gain(source, high_name, low_name, num_gains, target):
    """Return one value per gain channel; a negative low-gain value means the high gain."""
    high = source.scalar(high_name, target)
    if num_gains == 1:
        return [high]
    low = source.scalar(low_name, target)
    return [high, high if low < 0 else low]


def _threshold_sigma(source):
    """Return the discriminator threshold sigma: var x scale (sim_telarray sim_signal.c:1142)."""
    variation = source.scalar("discriminator_var_threshold", u.mV)
    scale = source.scalar("discriminator_scale_threshold", u.dimensionless_unscaled)
    return variation * scale


def _voltage_relation(source):
    """Return the PM voltage relation (sim_config.c:6080-6081)."""
    numerator = source.scalar("pm_transit_time", u.V, index=2)
    denominator = source.scalar("pm_transit_time", u.V, index=3)
    fraction = numerator / denominator if denominator > 0 else numerator
    return {
        "transit_time": source.scalar("pm_transit_time", u.ns, index=0),
        "transit_time_first_dynode": source.scalar("pm_transit_time", u.ns, index=1),
        "first_dynode_fraction": fraction,
        "gain_index": source.scalar("pm_gain_index", u.dimensionless_unscaled),
    }


def _transit_time_error(source):
    """Return the Gaussian transit-time error in ns (sim_signal.c:906-946).

    sim_telarray applies a Gaussian only for positive values; other values except -1 are
    ignored. The special value -1 is an unsupported setting (see _COMMON_RULES) and is written
    as 0 only when it is ignored on request.
    """
    value = source.scalar("transit_time_error", u.ns)
    return value if value > 0 else 0.0


def _variations_section(source, num_gains):
    """Return the channel variations (docs/camera/model.md, section variations)."""
    dimensionless = u.dimensionless_unscaled
    return {
        "qe_relative_sigma": source.scalar("qe_variation", dimensionless),
        "gain_relative_sigma": source.scalar("gain_variation", dimensionless),
        "voltage_relative_sigma": source.scalar("pm_voltage_variation", dimensionless),
        "sensitivity_relative_sigma": _per_gain(
            source, "fadc_var_sensitivity", "fadc_lg_var_sensitivity", num_gains, dimensionless
        ),
        "pedestal_sigma": _per_gain(
            source, "fadc_var_pedestal", "fadc_lg_var_pedestal", num_gains, u.count
        ),
        "discriminator_threshold_sigma": _threshold_sigma(source),
        "discriminator_gate_length_sigma": source.scalar("discriminator_var_gate_length", u.ns),
        "discriminator_time_over_threshold_sigma": source.scalar(
            "discriminator_var_time_over_threshold", u.ns
        ),
        "transit_time_sigma": source.scalar("transit_time_random", u.ns),
        "pedestal_event_sigma": _per_gain(
            source, "fadc_sysvar_pedestal", "fadc_lg_sysvar_pedestal", num_gains, u.count
        ),
        "flatfielding": _flag(source, "flatfielding"),
        "voltage": _voltage_relation(source),
        "sensitivity_shared_between_gains": _sensitivity_shared(source, num_gains),
        "transit_time_error": _transit_time_error(source),
        "transit_time_compensate_step": max(
            0.0, source.scalar("transit_time_compensate_step", u.ns)
        ),
        "transit_time_compensate_error": source.scalar("transit_time_compensate_error", u.ns),
        "discriminator_output_var_percent": source.scalar(
            "discriminator_output_var_percent", u.percent
        ),
    }


def export_camera_model(
    parameters,
    read_table,
    telescope_name,
    model_version,
    *,
    analog_step_ns,
    trace_start_ns,
    trace_length_ns,
    ignore_unsupported=(),
):
    """Return the obdeect camera configuration for one telescope as a JSON-ready dict.

    Parameters
    ----------
    parameters : dict
        Resolved model parameters of the telescope, keyed by name. Each entry has
        ``value``, ``unit``, ``instrument`` and ``parameter_version``.
    read_table : callable
        Function returning an astropy Table for a parameter entry.
    telescope_name : str
        Telescope name written to the model and provenance.
    model_version : str
        Simulation model version written to the provenance.
    analog_step_ns, trace_start_ns, trace_length_ns : float
        Simulation steps with no model counterpart, in ns. The trigger time step is derived
        from the sampling rate (see the module documentation).
    ignore_unsupported : iterable of str, optional
        Names of active unsupported settings to drop on purpose. Each name must be an active
        unsupported setting; nothing is ignored by default. The dropped settings are listed in
        provenance["ignored"].

    Returns
    -------
    dict
        Obdeect camera configuration.

    Raises
    ------
    ValueError
        When required parameters are missing, an active setting cannot be represented,
        or a value cannot be mapped (the message names the parameter).
    """
    source = _Source(parameters, read_table)
    _check_missing(parameters, _COMMON_REQUIRED)
    num_gains = _num_gains(source)
    _check_missing(parameters, _LOW_GAIN_REQUIRED if num_gains == 2 else ())
    kind, groups = _trigger_kind(source)
    _check_missing(parameters, _KIND_REQUIRED[kind])
    ignored = _resolve_unsupported(_active_settings(source, kind, num_gains), ignore_unsupported)
    pixels, pixel_index, pixel_types = _pixels_section(source)
    simulation_steps = {
        "analog_step_ns": analog_step_ns,
        "trace_start_ns": trace_start_ns,
        "trace_length_ns": trace_length_ns,
    }
    electronics = _electronics_section(source, simulation_steps, num_gains, kind)
    dropped = {entry["name"] for entry in ignored}
    model = {
        "schema": NATIVE_CAMERA_SCHEMA,
        "schema_version": NATIVE_CAMERA_SCHEMA_VERSION,
        "name": telescope_name,
        **pixels,
        "detection": _detection_section(source, pixel_types),
        "spe": _spe_section(source),
        "electronics": electronics,
        "trigger": _trigger_section(
            source, kind, groups, pixel_index, electronics["sampling_rate"], dropped
        ),
        "variations": _variations_section(source, num_gains),
        "optics": optics_section(source),
    }
    model["provenance"] = {
        "model_version": model_version,
        "telescope": telescope_name,
        "parameters": dict(sorted(source.used.items())),
        "ignored": ignored,
    }
    return model


def write_camera_model(model, path):
    """Write the obdeect camera configuration as JSON with sorted keys and indent 1."""
    Path(path).write_text(json.dumps(model, sort_keys=True, indent=1) + "\n", encoding="utf-8")
