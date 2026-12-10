"""Convert the resolved model of a telescope into sim_telarray parameters and tables.

Input are bundles (:class:`simtools.model_repository.bundle.Bundle`, or bundle directories)
of the instrument, its site and the global records. Output are sim_telarray parameter
entries (name, value, unit, type, file flag) and the ECSV tables that file parameters
reference. This module is the only place in simtools that uses sim_telarray parameter names.

Conventions:

- sim_telarray names, types and units are listed in ``SIM_TELARRAY``
  (name -> type, unit, file flag).
- Model quantities are converted to the sim_telarray unit of each parameter.
- Named model values are converted to sim_telarray integer codes, lists and sentinels as
  documented next to each mapping.

sim_telarray references used for the inverse conventions:

- ``common/sim_config.c``: ``fadc_max_sum`` is applied only when
  ``0 < limit <= max_signal * sum_bins``; the sim_telarray "no limit" value is 16777215.
- ``common/sim_config.c``: a negative ``fadc_lg_*`` value inherits the high-gain value.
- ``common/sim_signal.c``: digital-sum trigger inputs are not used by analog-sum or
  majority triggers and vice versa.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

from astropy.table import Column, Table

from simtools.data_model import schema
from simtools.io import ascii_handler
from simtools.model_repository.bundle import Bundle

# sim_telarray parameter metadata: name -> (type, unit, file). Taken from the
# model records of simulation-models revision 1cf747c8 (7.0.0, 7.0.1, 8.0.0).
SIM_TELARRAY: dict[str, tuple[str, Any, bool]] = {
    "adjust_gain": ("float64", None, False),
    "array_element_position_ground": ("float64", "m", False),
    "array_element_position_utm": ("float64", "m", False),
    "array_layouts": ("dict", None, False),
    "array_triggers": ("dict", None, False),
    "array_window": ("float64", "ns", False),
    "asum_clipping": ("float64", "mV", False),
    "asum_offset": ("float64", "ns", False),
    "asum_shaping": ("file", None, True),
    "asum_threshold": ("float64", "mV", False),
    "atmospheric_profile": ("file", None, True),
    "atmospheric_transmission": ("file", None, True),
    "axes_offsets": ("float64", "cm", False),
    "calibration_devices": ("dict", None, False),
    "camera_body_diameter": ("float64", "cm", False),
    "camera_body_shape": ("int64", None, False),
    "camera_degraded_efficiency": ("float64", None, False),
    "camera_degraded_map": ("file", None, True),
    "camera_depth": ("float64", "cm", False),
    "camera_filter": ("file", None, True),
    "camera_filter_photon_incident_angle": ("file", None, True),
    "camera_pixel_layout": ("file", None, True),
    "camera_pixel_types": ("dict", None, False),
    "camera_pixels": ("int64", None, False),
    "camera_rotate": ("float64", "deg", False),
    "camera_transmission": ("float64", None, False),
    "camera_trigger_groups": ("file", None, True),
    "camera_trigger_members": ("file", None, True),
    "channels_per_chip": ("int64", None, False),
    "correct_nsb_spectrum_to_telescope_altitude": ("file", None, True),
    "corsika_cherenkov_photon_bunch_size": ("float64", None, False),
    "corsika_cherenkov_photon_wavelength_range": ("float64", "nm", False),
    "corsika_first_interaction_height": ("float64", "cm", False),
    "corsika_iact_io_buffer": ("int64", "Mbyte", False),
    "corsika_iact_max_bunches": ("int64", None, False),
    "corsika_iact_split_auto": ("int64", None, False),
    "corsika_longitudinal_shower_development": ("float64", "g / cm2", False),
    "corsika_observation_level": ("float64", "m", False),
    "corsika_particle_kinetic_energy_cutoff": ("float64", "GeV", False),
    "corsika_starting_grammage": ("dict", "g/cm2", False),
    "default_trigger": ("string", None, False),
    "disc_ac_coupled": ("boolean", None, False),
    "disc_bins": ("int64", None, False),
    "disc_start": ("int64", None, False),
    "discriminator_amplitude": ("float64", "mV", False),
    "discriminator_fall_time": ("float64", "ns", False),
    "discriminator_gate_length": ("float64", "ns", False),
    "discriminator_hysteresis": ("float64", "mV", False),
    "discriminator_output_amplitude": ("float64", "mV", False),
    "discriminator_output_var_percent": ("float64", "%", False),
    "discriminator_pulse_shape": ("file", None, True),
    "discriminator_rise_time": ("float64", "ns", False),
    "discriminator_scale_threshold": ("float64", None, False),
    "discriminator_sigsum_over_threshold": ("float64", "mV ns", False),
    "discriminator_threshold": ("float64", "mV", False),
    "discriminator_time_over_threshold": ("float64", "ns", False),
    "discriminator_var_gate_length": ("float64", "ns", False),
    "discriminator_var_sigsum_over_threshold": ("float64", "mV ns", False),
    "discriminator_var_threshold": ("float64", "mV", False),
    "discriminator_var_time_over_threshold": ("float64", "ns", False),
    "dish_shape_length": ("float64", "cm", False),
    "dsum_clipping": ("int64", "ct", False),
    "dsum_ignore_below": ("int64", "ct", False),
    "dsum_offset": ("float64", "ns", False),
    "dsum_pedsub": ("boolean", None, False),
    "dsum_pre_clipping": ("int64", "ct", False),
    "dsum_prescale": ("int64", None, False),
    "dsum_presum_max": ("int64", None, False),
    "dsum_presum_shift": ("int64", None, False),
    "dsum_shaping": ("file", None, True),
    "dsum_shaping_renormalize": ("boolean", None, False),
    "dsum_threshold": ("int64", "ct", False),
    "dsum_zero_clip": ("int64", None, False),
    "effective_focal_length": ("float64", "cm", False),
    "epsg_code": ("int64", None, False),
    "fadc_ac_coupled": ("boolean", None, False),
    "fadc_amplitude": ("float64", "ct", False),
    "fadc_bins": ("int64", None, False),
    "fadc_compensate_pedestal": ("int64", None, False),
    "fadc_dev_pedestal": ("float64", None, False),
    "fadc_err_compensate_pedestal": ("float64", None, False),
    "fadc_err_pedestal": ("float64", "ct", False),
    "fadc_lg_amplitude": ("float64", "ct", False),
    "fadc_lg_compensate_pedestal": ("int64", None, False),
    "fadc_lg_dev_pedestal": ("float64", None, False),
    "fadc_lg_err_compensate_pedestal": ("float64", None, False),
    "fadc_lg_err_pedestal": ("float64", "ct", False),
    "fadc_lg_max_signal": ("int64", "ct", False),
    "fadc_lg_max_sum": ("int64", "ct", False),
    "fadc_lg_noise": ("float64", "ct", False),
    "fadc_lg_pedestal": ("float64", "ct", False),
    "fadc_lg_sensitivity": ("float64", "ct / mV", False),
    "fadc_lg_sysvar_pedestal": ("float64", "ct", False),
    "fadc_lg_var_pedestal": ("float64", "ct", False),
    "fadc_lg_var_sensitivity": ("float64", None, False),
    "fadc_long_event_threshold": ("int64", None, False),
    "fadc_long_sum_bins": ("int64", None, False),
    "fadc_long_sum_offset": ("int64", None, False),
    "fadc_max_signal": ("uint64", "ct", False),
    "fadc_max_sum": ("uint32", "ct", False),
    "fadc_mhz": ("float64", "MHz", False),
    "fadc_noise": ("float64", "ct", False),
    "fadc_pedestal": ("float64", "ct", False),
    "fadc_pulse_shape": ("file", None, True),
    "fadc_sensitivity": ("float64", "ct / mV", False),
    "fadc_sum_bins": ("int64", None, False),
    "fadc_sum_offset": ("int64", None, False),
    "fadc_sysvar_pedestal": ("float64", "ct", False),
    "fadc_var_pedestal": ("float64", "ct", False),
    "fadc_var_sensitivity": ("float64", None, False),
    "flatfielding": ("boolean", None, False),
    "focal_length": ("float64", "cm", False),
    "focal_surface_parameters": ("float64", "cm", False),
    "focal_surface_ref_radius": ("float64", "cm", False),
    "focus_offset": ("float64", ["cm", "deg", None, None], False),
    "gain_variation": ("float64", None, False),
    "geomag_horizontal": ("float64", "uT", False),
    "geomag_rotation": ("float64", "deg", False),
    "geomag_vertical": ("float64", "uT", False),
    "flasher_angular_distribution": ("string", None, False),
    "flasher_angular_distribution_width": ("float64", "deg", False),
    "flasher_bunch_size": ("float64", None, False),
    "flasher_external_trigger": ("boolean", None, False),
    "flasher_photons": ("int64", None, False),
    "flasher_photons_at_pixel": ("int64", None, False),
    "flasher_position": ("list", ["cm", "cm", "cm", None], False),
    "flasher_pulse_offset": ("float64", "ns", False),
    "flasher_pulse_shape": ("list", [None, "ns", "ns"], False),
    "flasher_type": ("string", None, False),
    "flasher_var_photons": ("float64", None, False),
    "flasher_var_photons_at_pixel": ("float64", None, False),
    "flasher_wavelength": ("float64", "nm", False),
    "hg_lg_variation": ("float64", None, False),
    "illuminator_telescope_visibility": ("file", None, True),
    "illuminator_tower_height": ("float64", "m", False),
    "iobuf_maximum": ("int64", "byte", False),
    "iobuf_output_maximum": ("int64", "byte", False),
    "lightguide_efficiency_vs_incidence_angle": ("file", None, True),
    "min_photoelectrons": ("int64", None, False),
    "min_photons": ("float64", None, False),
    "mirror_align_random_distance": ("float64", "cm", False),
    "mirror_align_random_horizontal": ("float64", ["deg", "deg", None, None], False),
    "mirror_align_random_vertical": ("float64", ["deg", "deg", None, None], False),
    "mirror_class": ("int64", None, False),
    "mirror_degraded_reflection": ("float64", None, False),
    "mirror_focal_length": ("float64", "cm", False),
    "mirror_list": ("file", None, True),
    "mirror_offset": ("float64", "cm", False),
    "mirror_reflection_random_angle": ("float64", ["deg", None, "deg"], False),
    "mirror_reflectivity": ("file", None, True),
    "multiplicity_offset": ("float64", None, False),
    "muon_mono_threshold": ("int64", None, False),
    "nsb_autoscale_airmass": ("float64", None, False),
    "nsb_gain_drop_scale": ("float64", "GHz", False),
    "nsb_offaxis": ("float64", [None, None, "cm", None, None], False),
    "nsb_pixel_rate": ("float64", "GHz", False),
    "nsb_reference_spectrum": ("file", None, True),
    "nsb_reference_value": ("float64", "1 / (ns sr cm2)", False),
    "nsb_scaling_factor": ("float64", None, False),
    "nsb_sky_map": ("string", None, True),
    "nsb_spectrum": ("file", None, True),
    "num_gains": ("int64", None, False),
    "only_triggered_telescopes": ("boolean", None, False),
    "optics_properties": ("file", None, True),
    "parabolic_dish": ("boolean", None, False),
    "photon_delay": ("float64", "ns", False),
    "pixel_cells": ("int64", None, False),
    "pixels_parallel": ("int64", None, False),
    "pixeltrg_time_step": ("float64", "ns", False),
    "pm_average_gain": ("float64", None, False),
    "pm_collection_efficiency": ("float64", None, False),
    "pm_gain_index": ("float64", None, False),
    "pm_photoelectron_spectrum": ("file", None, True),
    "pm_transit_time": ("float64", ["ns", "ns", "V", "V"], False),
    "pm_voltage_variation": ("float64", None, False),
    "primary_mirror_degraded_map": ("file", None, True),
    "primary_mirror_diameter": ("float64", "cm", False),
    "primary_mirror_hole_diameter": ("float64", "cm", False),
    "primary_mirror_incidence_angle": ("file", None, True),
    "primary_mirror_parameters": ("float64", "cm", False),
    "primary_mirror_ref_radius": ("float64", "cm", False),
    "primary_mirror_segmentation": ("dict", None, False),
    "qe_variation": ("float64", None, False),
    "quantum_efficiency": ("file", None, True),
    "random_focal_length": ("float64", "cm", False),
    "random_generator": ("string", None, False),
    "random_mono_probability": ("float64", None, False),
    "reference_point_altitude": ("float64", "m", False),
    "reference_point_latitude": ("float64", "deg", False),
    "reference_point_longitude": ("float64", "deg", False),
    "reference_point_utm_east": ("float64", "m", False),
    "reference_point_utm_north": ("float64", "m", False),
    "sampled_output": ("boolean", None, False),
    "save_pe_with_amplitude": ("boolean", None, False),
    "secondary_mirror_baffle": ("float64", "cm", False),
    "secondary_mirror_degraded_map": ("file", None, True),
    "secondary_mirror_degraded_reflection": ("float64", None, False),
    "secondary_mirror_diameter": ("float64", "cm", False),
    "secondary_mirror_hole_diameter": ("float64", "cm", False),
    "secondary_mirror_incidence_angle": ("file", None, True),
    "secondary_mirror_parameters": ("float64", "cm", False),
    "secondary_mirror_ref_radius": ("float64", "cm", False),
    "secondary_mirror_reflectivity": ("file", None, True),
    "secondary_mirror_segmentation": ("dict", None, False),
    "secondary_mirror_shadow_diameter": ("float64", "cm", False),
    "secondary_mirror_shadow_offset": ("float64", "cm", False),
    "stars": ("string", None, True),
    "store_photoelectrons": ("int64", None, False),
    "tailcut_scale": ("float64", None, False),
    "telescope_axis_height": ("float64", "m", False),
    "telescope_random_angle": ("float64", "deg", False),
    "telescope_random_error": ("float64", "deg", False),
    "telescope_sphere_radius": ("float64", "m", False),
    "telescope_structure": ("file", None, True),
    "telescope_transmission": ("float64", None, False),
    "teltrig_min_sigsum": ("float64", "mV ns", False),
    "teltrig_min_time": ("float64", "ns", False),
    "transit_time_calib_error": ("float64", "ns", False),
    "transit_time_compensate_error": ("float64", "ns", False),
    "transit_time_compensate_step": ("float64", "ns", False),
    "transit_time_error": ("float64", "ns", False),
    "transit_time_jitter": ("float64", "ns", False),
    "transit_time_random": ("float64", "ns", False),
    "trigger_current_limit": ("float64", "uA", False),
    "trigger_delay_compensation": ("float64", "ns", False),
    "trigger_pixels": ("int64", None, False),
}

# Unit conversions between model and sim_telarray units: (model, sim_telarray) -> factor.
_CONVERSIONS: dict[tuple[str, str], float] = {
    ("m", "cm"): 100.0,
    ("cm", "m"): 0.01,
    ("GHz", "MHz"): 1000.0,
    ("MHz", "GHz"): 0.001,
    ("count", "ct"): 1.0,
    ("ct", "count"): 1.0,
    ("\u00b5T", "uT"): 1.0,
    ("MB", "Mbyte"): 1.0,
    ("1/(sr*ns*cm**2)", "1 / (ns sr cm2)"): 1.0,
    ("g/cm2", "g / cm2"): 1.0,
}

SITE_NAMES = {"OBS-North": "North", "OBS-South": "South"}

TRIGGER_TYPE_NAMES = {
    "majority": "Majority",
    "analog_sum": "AnalogSum",
    "digital_sum": "DigitalSum",
}

_ANALOG_SUM = ["asum_clipping", "asum_offset", "asum_shaping", "asum_threshold"]
_DIGITAL_SUM = [
    "dsum_clipping",
    "dsum_ignore_below",
    "dsum_offset",
    "dsum_pedsub",
    "dsum_pre_clipping",
    "dsum_prescale",
    "dsum_presum_max",
    "dsum_presum_shift",
    "dsum_shaping",
    "dsum_shaping_renormalize",
    "dsum_threshold",
    "dsum_zero_clip",
]
_MAJORITY = [
    "discriminator_fall_time",
    "discriminator_gate_length",
    "discriminator_hysteresis",
    "discriminator_output_amplitude",
    "discriminator_output_var_percent",
    "discriminator_rise_time",
    "discriminator_scale_threshold",
    "discriminator_sigsum_over_threshold",
    "discriminator_threshold",
    "discriminator_time_over_threshold",
    "discriminator_var_gate_length",
    "discriminator_var_sigsum_over_threshold",
    "discriminator_var_threshold",
    "discriminator_var_time_over_threshold",
    "multiplicity_offset",
]
_LOW_GAIN = [
    "fadc_lg_amplitude",
    "fadc_lg_sensitivity",
    "fadc_lg_var_sensitivity",
    "fadc_lg_noise",
    "fadc_lg_max_signal",
    "fadc_lg_pedestal",
    "fadc_lg_var_pedestal",
    "fadc_lg_sysvar_pedestal",
    "fadc_lg_err_pedestal",
    "fadc_lg_compensate_pedestal",
    "fadc_lg_err_compensate_pedestal",
]


def is_format_equivalent(name):
    """Return whether a sim_telarray name is a format-equivalent difference.

    Format-equivalent differences are listed in ``KNOWN_DIFFERENCES``.
    """
    return any(
        entry.get("kind") == "format-equivalent" and name in entry["names"]
        for entry in KNOWN_DIFFERENCES
    )


def values_equivalent(name, sim_telarray, model):
    """Return whether a sim_telarray value and a model value of ``name`` agree.

    Numbers agree within 1e-9 relative tolerance (NaN agrees with NaN). Lists must have the same
    length, except for format-equivalent names, whose shorter list is zero-padded first.
    """
    if isinstance(sim_telarray, list) and isinstance(model, list):
        if is_format_equivalent(name):
            length = max(len(sim_telarray), len(model))
            sim_telarray = [*sim_telarray, *[0.0] * (length - len(sim_telarray))]
            model = [*model, *[0.0] * (length - len(model))]
        return len(sim_telarray) == len(model) and all(
            values_equivalent(name, first, second) for first, second in zip(sim_telarray, model)
        )
    if isinstance(sim_telarray, bool) or isinstance(model, bool):
        return isinstance(sim_telarray, bool) and isinstance(model, bool) and sim_telarray == model
    if isinstance(sim_telarray, (int, float)) and isinstance(model, (int, float)):
        if math.isnan(sim_telarray) or math.isnan(model):
            return math.isnan(sim_telarray) and math.isnan(model)
        return math.isclose(float(sim_telarray), float(model), rel_tol=1e-9, abs_tol=1e-12)
    return sim_telarray == model


def _gain_class(bundle):
    channels = bundle.value("telescope.camera.signal_chain.gain_channels") or []
    return "gain:single" if len(channels) == 1 else "gain:dual"


def instrument_classes(telescope_bundle_dir):
    """Return the class labels of a telescope, design or light-source bundle.

    Labels select the sim_telarray names that the model model does not carry for the bundle
    (``KNOWN_DIFFERENCES``). Labels: ``element:<type>`` (LST, MST, SST, SCT, light sources),
    ``trigger:<algorithm>``, ``primary:<type>``, ``gain:single|dual``,
    ``photodetector:<type>`` and ``obscuration:structure|parametrised``.
    """
    bundle = load_bundle(telescope_bundle_dir)
    if bundle.instrument in SITE_NAMES:
        return frozenset({"site"})
    labels = {f"element:{bundle.instrument[:3]}"}
    if bundle.has("light_source.type"):
        labels.add("light_source")
        return frozenset(labels)
    labels.add(_gain_class(bundle))
    for path, label in (
        ("telescope.camera.trigger.algorithm", "trigger"),
        ("telescope.optics.primary.type", "primary"),
        ("telescope.camera.photodetector.type", "photodetector"),
    ):
        if bundle.has(path):
            labels.add(f"{label}:{bundle.value(path)['selected']}")
    if any(path.startswith("telescope.optics.obscuration.structure") for path in bundle.parameters):
        labels.add("obscuration:structure")
    elif bundle.has("telescope.optics.obscuration.parametrised.transmission"):
        labels.add("obscuration:parametrised")
    return frozenset(labels)


_PIXEL_SIGNAL_DIGITAL_SUM = [
    "disc_ac_coupled",
    "discriminator_amplitude",
    "discriminator_pulse_shape",
]
_SEGMENTED_ONLY_ASPHERIC = [
    "mirror_align_random_horizontal",
    "mirror_align_random_vertical",
    "mirror_list",
    "parabolic_dish",
    "dish_shape_length",
]

# sim_telarray names that the model model does not carry, or carries with a different value, for
# some instruments. Entries without ``kind`` (default ``absent``) allow a sim_telarray name to be
# absent
# from the output for an instrument with one of the ``classes`` labels (``instrument_classes``).
# Entries with ``kind: value`` allow the adapter to write a value that differs from the sim_telarray
# value of that name for such an instrument; the name is still written, with its unit and schema.
# Entries with ``kind: format-equivalent`` mark a sim_telarray value that has another length than
# the
# adapter value; both are compared with ``values_equivalent`` (zero-padded lists).
# sim_telarray names without a model record. sim_telarray falls back to its defaults
# (no sky map, no stars; the config writer sets ``stars = none``).
DROPPED_SIM_TELARRAY_NAMES: dict[str, str] = {
    "nsb_sky_map": "unused in productions; not a model parameter (decision 2026-12-08)",
    "stars": "unused in productions; run-time input, not a model parameter (decision 2026-12-08)",
}

KNOWN_DIFFERENCES: list[dict[str, Any]] = [
    {
        "classes": ["trigger:digital_sum", "trigger:majority"],
        "names": _ANALOG_SUM,
        "reason": "Analog-sum trigger parameters apply only to the AnalogSum trigger type "
        "(sim_imaging.c:6692-6696; sim_config.c:5351).",
    },
    {
        "classes": ["trigger:majority"],
        "names": _DIGITAL_SUM,
        "reason": "Digital-sum trigger parameters apply only to the DigitalSum trigger type "
        "(sim_imaging.c:6692-6696; sim_config.c:5369).",
    },
    {
        "classes": ["trigger:analog_sum", "trigger:digital_sum"],
        "names": _MAJORITY,
        "reason": "Majority (discriminator) trigger parameters apply only to the Majority trigger "
        "type (sim_imaging.c:6692-6696).",
    },
    {
        "classes": ["trigger:digital_sum"],
        "names": _PIXEL_SIGNAL_DIGITAL_SUM,
        "reason": "Pixel-trigger signal inputs are masked for digital-sum triggers "
        "(migration codes.py TRIGGER_BRANCH_INAPPLICABLE; sim_signal.c lines 1438, 1477, 1762, "
        "2276).",
    },
    {
        "classes": ["primary:aspheric"],
        "names": _SEGMENTED_ONLY_ASPHERIC,
        "reason": "Segmented primary mirror inputs are inapplicable for an aspheric primary "
        "(migration README, primary mirror alternatives; migration physical.py).",
    },
    {
        "classes": ["gain:single"],
        "names": _LOW_GAIN,
        "reason": "Low-gain inputs of single-gain cameras are inactive and omitted (migration "
        "README, representation conventions).",
    },
    {
        "classes": ["obscuration:structure"],
        "names": ["telescope_transmission"],
        "reason": "The detailed structure is selected and the parametrised transmission is "
        "inapplicable (migration README, MST structure decision 2026-12-06).",
    },
    {
        "classes": ["element:SCT"],
        "names": ["pm_gain_index", "pm_transit_time", "pm_voltage_variation"],
        "reason": "PMT-only records are masked for SiPM cameras (migration README, decision "
        "2026-12-06).",
    },
    {
        "classes": ["element:SCT"],
        "names": ["fadc_lg_dev_pedestal", "fadc_lg_max_sum"],
        "reason": "Single-gain SCT camera: low-gain inputs are inapplicable (migration README, "
        "single-gain and dual-mirror inapplicability; sim_signal.c:1088-1091, sim_config.c:5304).",
    },
    {
        "classes": ["element:SCT"],
        "names": [
            "mirror_align_random_distance",
            "mirror_focal_length",
            "random_focal_length",
        ],
        "reason": "Dual-mirror SCT: the focal lengths and random distance of the primary setup are "
        "inapplicable (migration README; sim_imaging.c:2255-2262, sim_config.c:5150).",
    },
    {
        "classes": ["element:MSF"],
        "names": ["flasher_pulse_width", "flasher_pulse_exp_decay"],
        "reason": "Deprecated records replaced by flasher_pulse_shape (migration README, flasher "
        "pulse shape). The sim_telarray writers take width and decay from flasher_pulse_shape and "
        "pop "
        "these records (simtel_config_writer.py:477-496).",
    },
    {
        "kind": "format-equivalent",
        "classes": ["element:SST"],
        "names": ["telescope_transmission"],
        "reason": "SSTS-design has five telescope_transmission values; sim_telarray stores "
        "MAX_TELTRANS = 6 coefficients (mc_aux.h:761, sim_config.c:247) and the adapter writes six "
        "with a trailing 0.0. The values are equal after zero-padding the sim_telarray list "
        "(values_equivalent).",
    },
    {
        "kind": "value",
        "classes": ["element:SCT"],
        "names": ["nsb_autoscale_airmass"],
        "reason": "The SCT sim_telarray value (0.83, 0.20) is a leftover; the "
        "telescope-independent "
        "site "
        "value (0.84, 0.29) is written (data issue: SCT NSB airmass scaling is a leftover value).",
    },
    {
        "kind": "value",
        "classes": ["element:SST"],
        "names": ["nsb_autoscale_airmass"],
        "reason": "The SST sim_telarray value (0.83, 0.20) of the first production tables is a "
        "leftover; the telescope-independent site value (0.84, 0.29) is written (data issue: "
        "SST NSB airmass scaling is a leftover value).",
    },
]

_FACET_COLUMNS = [
    "mirror_x",
    "mirror_y",
    "mirror_diameter",
    "focal_length",
    "shape_type",
    "mirror_z",
    "mirror_panel_id",
]
_GROUP_COLUMNS = ["group_id", "group_order", "kind", "use_default_multiplicity", "multiplicity"]
_MEMBER_COLUMNS = ["group_id", "member_order", "pixel_order", "pixel_id", "required"]


class ModelExportError(ValueError):
    """The model bundle cannot be converted without guessing."""


# ----------------------------------------------------------------------------
# Bundle access
# ----------------------------------------------------------------------------


def load_bundle(source):
    """Return a bundle from a :class:`Bundle` or a bundle directory."""
    return source if isinstance(source, Bundle) else Bundle.from_directory(source)


def bundle_table_text(bundle, path):
    """Return the ECSV text of a table-valued path (file reference or inline table)."""
    value = bundle.value(path)
    if isinstance(value, dict) and "table" in value:
        return bundle.table_text(path)
    inline = value.get("value") if isinstance(value, dict) else None
    if isinstance(inline, dict) and "columns" in inline:
        return _inline_table_text(inline)
    raise ModelExportError(f"{path} does not reference a table")


# ----------------------------------------------------------------------------
# Value helpers
# ----------------------------------------------------------------------------


def convert_unit(value, source_unit, target_unit):
    """Convert a number from a model to a sim_telarray unit."""
    if value is None or source_unit in (None, target_unit) or target_unit is None:
        return value
    key = (source_unit, target_unit)
    if key not in _CONVERSIONS:
        raise ModelExportError(f"no conversion from {source_unit!r} to {target_unit!r}")
    return float(value) * _CONVERSIONS[key]


def quantity_value(node, target_unit=None):
    """Return the number of a model quantity node in the sim_telarray unit."""
    if node is None:
        return None
    if not isinstance(node, dict) or "value" not in node:
        raise ModelExportError(f"expected a quantity with a value, got {node!r}")
    return convert_unit(node["value"], node.get("unit"), target_unit)


def _quantities(nodes, target_units):
    """Return a list of quantities converted to per-element sim_telarray units."""
    result = []
    for index, node in enumerate(nodes):
        unit = target_units[index] if isinstance(target_units, list) else target_units
        result.append(quantity_value(node, unit))
    return result


def raw_value(node):
    """Return the scalar of a node that is either ``{"value": x}`` or a bare value."""
    if isinstance(node, dict) and "value" in node:
        return node["value"]
    return node


def _cast(sim_telarray_type, value):
    """Cast a value to the sim_telarray record type."""
    if value is None:
        return None
    if isinstance(value, list):
        return [_cast(sim_telarray_type, item) for item in value]
    if sim_telarray_type.startswith(("int", "uint")):
        return round(float(value))
    if sim_telarray_type == "float64":
        return float(value)
    if sim_telarray_type == "boolean":
        return bool(value)
    return value


def _shape_code(shape_type, rotation=0.0):
    """Return the sim_telarray geometry code of a named shape (codes.shape inverse)."""
    if shape_type == "circle":
        return 0
    if shape_type == "square":
        return 2
    if shape_type == "hexagon":
        angle = float(rotation or 0.0) % 60.0
        if abs(angle) < 1e-9:
            return 3
        if abs(angle - 30.0) < 1e-9:
            return 1
        raise ModelExportError(f"hexagon rotation {rotation!r} has no sim_telarray code")
    raise ModelExportError(f"unknown shape type {shape_type!r}")


def shape_code_from_node(node):
    """Return the code of a model shape node ``{type, rotation}``."""
    rotation = quantity_value(node.get("rotation")) if node.get("rotation") else 0.0
    return _shape_code(node["type"], rotation)


PIXEL_ORIENTATION_CODES = {
    "focal_surface_normal": 0,
    "optical_axis": 1,
    "module_focal_surface_normal": 2,
    "module_optical_axis": 3,
}

ZERO_CLIPPING_CODES = {"none": 0, "after_shaping": 1, "after_presummation": -1}


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def _read_ecsv(text):
    return Table.read(text.splitlines(), format="ascii.ecsv")


def _write_ecsv(table):
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    return buffer.getvalue()


def _inline_table_text(inline):
    """Return ECSV text of an inline model table (columns, column_units, rows)."""
    table = Table(rows=inline["rows"], names=inline["columns"])
    for column, unit in zip(inline["columns"], inline["column_units"]):
        if unit not in (None, "dimensionless"):
            table[column].unit = unit
    return _write_ecsv(table)


def facets_table(text):
    """Canonical facets to sim_telarray mirror list (shape codes, source row order, no facet_id)."""
    table = _read_ecsv(text)
    out = Table()
    for name in ("mirror_x", "mirror_y", "mirror_diameter", "focal_length"):
        out[name] = table[name]
    codes = [
        _shape_code(str(shape), rotation)
        for shape, rotation in zip(table["shape"], table["shape_rotation"])
    ]
    out["shape_type"] = Column(codes, name="shape_type", dtype="int64")
    out["mirror_z"] = table["mirror_z"]
    out["mirror_panel_id"] = table["mirror_panel_id"]
    if list(out.colnames) != _FACET_COLUMNS:
        raise ModelExportError(f"facet columns {out.colnames} do not match the sim_telarray list")
    return _write_ecsv(out)


def trigger_groups_table(text):
    """Canonical groups to sim_telarray groups with explicit multiplicity (use_default = 0)."""
    table = _read_ecsv(text)
    group_ids = [int(value) for value in table["group_id"]]
    out = Table()
    out["group_id"] = Column(group_ids, dtype="int64")
    out["group_order"] = Column(group_ids, dtype="int64")
    out["kind"] = Column([str(kind) for kind in table["kind"]], dtype=str)
    out["use_default_multiplicity"] = Column([0] * len(group_ids), dtype="int64")
    out["multiplicity"] = Column([int(value) for value in table["multiplicity"]], dtype="int64")
    return _write_ecsv(out)


def trigger_members_table(text):
    """Canonical members (head and presummed roles) to sim_telarray member_order/pixel_order."""
    table = _read_ecsv(text)
    rows = [
        (int(g), int(m), str(role), int(p), bool(req))
        for g, m, role, p, req in zip(
            table["group_id"],
            table["member_id"],
            table["role"],
            table["pixel_id"],
            table["required"],
        )
    ]
    rows.sort(key=lambda row: (row[0], row[1], row[2] != "head", row[3]))
    pixel_order: dict[tuple[int, int], int] = {}
    out_rows = []
    for group_id, member_id, role, pixel_id, required in rows:
        key = (group_id, member_id)
        order = 0 if role == "head" else pixel_order.get(key, 0) + 1
        pixel_order[key] = order
        out_rows.append((group_id, member_id, order, pixel_id, int(required and role == "head")))
    out = Table(rows=out_rows, names=_MEMBER_COLUMNS, dtype=["int64"] * 5)
    return _write_ecsv(out)


# ----------------------------------------------------------------------------
# Output collector
# ----------------------------------------------------------------------------


_TYPE_CHECKS = {
    "boolean": lambda value: isinstance(value, bool),
    "dict": lambda value: isinstance(value, dict),
    "float64": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "int64": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "string": lambda value: isinstance(value, str),
    "uint64": lambda value: isinstance(value, int) and not isinstance(value, bool) and value >= 0,
}


def _schema_documents(name):
    """Return the schema documents of a sim_telarray parameter, latest version first."""
    path = schema.get_model_parameter_schema_file(name)
    documents = ascii_handler.collect_data_from_file(file_name=path)
    return documents if isinstance(documents, list) else [documents]


def _format_matches(document, value, table_columns):
    """Return whether a schema document describes the format of an emitted value.

    Table values (``table_columns`` given) need a ``file`` declaration whose declared columns,
    when listed, are exactly the emitted columns. Other values match the declared data types
    element by element.
    """
    entries = document.get("data", [])
    if table_columns is not None:
        return _table_format_matches(entries, table_columns)
    if value is None:
        return [entry.get("type") for entry in entries] == ["file"]
    if not isinstance(value, list):
        return len(entries) == 1 and _entry_matches(entries[0], value)
    if len(entries) == 1:
        return all(_entry_matches(entries[0], item) for item in value)
    return len(entries) == len(value) and all(
        _entry_matches(entry, item) for entry, item in zip(entries, value)
    )


def _table_format_matches(entries, table_columns):
    """Return whether a ``file`` declaration accepts a table with the emitted columns."""
    if [entry.get("type") for entry in entries] != ["file"]:
        return False
    declared = entries[0].get("table_columns")
    if declared is None:
        return True
    required = {column["name"] for column in declared if column.get("required", False)}
    allowed = {column["name"] for column in declared}
    return required <= set(table_columns) <= allowed


def _entry_matches(entry, value):
    """Return whether one emitted value has the declared type of a schema data entry."""
    return _TYPE_CHECKS.get(entry.get("type"), lambda _value: False)(value)


def compatible_schema_versions(name, value, table_columns=None):
    """Return the schema versions of ``name`` whose format the emitted value satisfies.

    Versions are listed latest first; the first entry is the version an entry is pinned to.
    ``table_columns`` gives the column names of an emitted ECSV table.
    """
    return [
        document["schema_version"]
        for document in _schema_documents(name)
        if _format_matches(document, value, table_columns)
    ]


def _schema_version(name, value, table_columns=None):
    """Return the latest schema version of ``name`` whose format the emitted value satisfies."""
    versions = compatible_schema_versions(name, value, table_columns)
    if not versions:
        raise ModelExportError(f"{name}: no sim_telarray schema version matches the emitted format")
    return versions[0]


def _schema_document(name, version):
    """Return the schema document of a parameter in a given schema version."""
    for document in _schema_documents(name):
        if document["schema_version"] == version:
            return document
    raise ModelExportError(f"{name}: schema version {version} not found")


def _table_with_metadata(text, name, entry, document):
    """Return ECSV text with the sim_telarray table identity and column descriptions."""
    table = _read_ecsv(text)
    table.meta.update(
        {
            "parameter_name": name,
            "parameter_version": entry["parameter_version"],
            "model_parameter_schema_version": entry["model_parameter_schema_version"],
            "instrument": entry["instrument"],
            "site": entry["site"],
        }
    )
    declared = {
        column["name"]: column
        for data in document.get("data", [])
        for column in data.get("table_columns", [])
    }
    for column_name in table.colnames:
        if column_name in declared:
            table[column_name].info.description = declared[column_name].get("description")
    return _write_ecsv(table)


class Output:
    """Collects sim_telarray entries and table texts for one owner scope."""

    def __init__(self):
        self.parameters: dict[str, dict[str, Any]] = {}
        self.tables: dict[str, str] = {}

    def put(self, name, value, bundle, path, *, site=None, file=None, table_columns=None):
        """Add one sim_telarray entry; ``path`` names the model record it comes from."""
        if name not in SIM_TELARRAY:
            raise ModelExportError(f"sim_telarray name {name!r} has no metadata")
        if name in self.parameters:
            raise ModelExportError(f"sim_telarray name {name!r} produced twice")
        sim_telarray_type, unit, is_file = SIM_TELARRAY[name]
        record = bundle.record(path)
        entry_value = file if file is not None else _cast(sim_telarray_type, value)
        self.parameters[name] = {
            "file": bool(is_file),
            "instrument": record["owner"],
            "model_parameter_schema_version": _schema_version(name, entry_value, table_columns),
            "parameter": name,
            "parameter_version": record["parameter_version"],
            "schema_version": record["schema_version"],
            "site": site,
            "type": sim_telarray_type,
            "unique_id": None,
            "unit": unit,
            "value": entry_value,
        }

    def put_file(self, name, text, bundle, path, *, site=None):
        """Add a file parameter and its ECSV table, or an inline table as a dict parameter."""
        value = bundle.value(path)
        inline = value.get("value") if isinstance(value, dict) else None
        if isinstance(inline, dict) and "columns" in inline:
            self.put(name, inline, bundle, path, site=site)
            self.parameters[name].update(
                {
                    "file": False,
                    "model_parameter_schema_version": _schema_version(name, inline),
                    "type": "dict",
                }
            )
            return
        if isinstance(value, dict) and "table" in value:
            file_name = Path(value["table"]).name
        else:
            file_name = f"{name}-{bundle.record(path)['parameter_version']}.ecsv"
        columns = list(_read_ecsv(text).colnames)
        self.put(name, None, bundle, path, site=site, file=file_name, table_columns=columns)
        entry = self.parameters[name]
        document = _schema_document(name, entry["model_parameter_schema_version"])
        self.tables[file_name] = _table_with_metadata(text, name, entry, document)


def merge_outputs(outputs):
    """Merge scope outputs into one parameter dictionary and table dictionary."""
    parameters: dict[str, dict[str, Any]] = {}
    tables: dict[str, str] = {}
    for output in outputs:
        duplicates = sorted(set(parameters) & set(output.parameters))
        if duplicates:
            raise ModelExportError(f"sim_telarray names produced in two scopes: {duplicates}")
        parameters.update(output.parameters)
        tables.update(output.tables)
    return parameters, tables


def site_name_of(bundle):
    """Return the sim_telarray site name of a site or telescope bundle."""
    instrument = bundle.instrument
    if instrument in SITE_NAMES:
        return SITE_NAMES[instrument]
    return None
