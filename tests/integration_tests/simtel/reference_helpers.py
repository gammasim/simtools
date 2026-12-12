"""Comparison helpers for sim_telarray reference tests.

Numbers are compared within 1e-9 relative tolerance; ECSV table columns row by row.
A difference between the generated and the reference configuration is accepted only when
``KNOWN_DIFFERENCES`` lists the parameter for a class of the telescope (``instrument_classes``).
"""

import math
from typing import Any

from simtools.model_repository.bundle import Bundle

TABLE_COLUMNS_NOT_COMPARED = {
    "use_default_multiplicity",
    "group_order",
    "pixel_order",
    "member_order",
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

# sim_telarray names without a model record for some instruments. Entries without ``kind``
# allow a sim_telarray name to be absent from the output for an instrument with one of the
# ``classes`` labels. Entries with ``kind: value`` allow a written value that differs from the
# reference; ``kind: format-equivalent`` marks a reference list with another length.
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
        "(sim_signal.c lines 1438, 1477, 1762, 2276).",
    },
    {
        "classes": ["primary:aspheric"],
        "names": _SEGMENTED_ONLY_ASPHERIC,
        "reason": "Segmented primary mirror inputs are inapplicable for an aspheric primary.",
    },
    {
        "classes": ["gain:single"],
        "names": _LOW_GAIN,
        "reason": "Low-gain inputs of single-gain cameras are inactive and omitted.",
    },
    {
        "classes": ["obscuration:structure"],
        "names": ["telescope_transmission"],
        "reason": "The detailed structure is selected and the parametrised transmission is "
        "inapplicable (MST structure decision 2026-12-06).",
    },
    {
        "classes": ["element:SCT"],
        "names": ["pm_gain_index", "pm_transit_time", "pm_voltage_variation"],
        "reason": "PMT-only records are masked for SiPM cameras (decision 2026-12-06).",
    },
    {
        "classes": ["element:SCT"],
        "names": ["fadc_lg_dev_pedestal", "fadc_lg_max_sum"],
        "reason": "Single-gain SCT camera: low-gain inputs are inapplicable "
        "(sim_signal.c:1088-1091, sim_config.c:5304).",
    },
    {
        "classes": ["element:SCT"],
        "names": [
            "mirror_align_random_distance",
            "mirror_focal_length",
            "random_focal_length",
        ],
        "reason": "Dual-mirror SCT: the focal lengths and random distance of the primary setup are "
        "inapplicable (sim_imaging.c:2255-2262, sim_config.c:5150).",
    },
    {
        "classes": ["element:MSF"],
        "names": ["flasher_pulse_width", "flasher_pulse_exp_decay"],
        "reason": "Deprecated records replaced by flasher_pulse_shape.",
    },
    {
        "kind": "format-equivalent",
        "classes": ["element:SST"],
        "names": ["telescope_transmission"],
        "reason": "SSTS-design has five telescope_transmission values; sim_telarray stores "
        "MAX_TELTRANS = 6 coefficients (mc_aux.h:761, sim_config.c:247) and the adapter writes six "
        "with a trailing 0.0.",
    },
    {
        "kind": "value",
        "classes": ["element:SCT"],
        "names": ["nsb_autoscale_airmass"],
        "reason": "The SCT sim_telarray value (0.83, 0.20) is a leftover; the telescope-independent "
        "site value (0.84, 0.29) is written (data issue: SCT NSB airmass scaling).",
    },
    {
        "kind": "value",
        "classes": ["element:SST"],
        "names": ["nsb_autoscale_airmass"],
        "reason": "The SST sim_telarray value (0.83, 0.20) of the first production tables is a "
        "leftover; the telescope-independent site value (0.84, 0.29) is written (data issue).",
    },
]


def close_number(actual, expected):
    """Return whether two numbers agree within 1e-9 relative; NaN matches NaN."""
    if math.isnan(actual) or math.isnan(expected):
        return math.isnan(actual) and math.isnan(expected)
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def is_format_equivalent(name):
    """Return whether a sim_telarray name is a format-equivalent difference."""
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
        return close_number(float(sim_telarray), float(model))
    return sim_telarray == model


def _gain_class(bundle):
    channels = bundle.value("telescope.camera.signal_chain.gain_channels") or []
    return "gain:single" if len(channels) == 1 else "gain:dual"


def instrument_classes(bundle: Bundle):
    """Return the class labels of a telescope, design or light-source bundle.

    Labels select the sim_telarray names that the model does not carry for the bundle
    (``KNOWN_DIFFERENCES``). Labels: ``element:<type>`` (LST, MST, SST, SCT, light sources),
    ``trigger:<algorithm>``, ``primary:<type>``, ``gain:single|dual``,
    ``photodetector:<type>`` and ``obscuration:structure|parametrised``.
    """
    if bundle.instrument in ("OBS-North", "OBS-South"):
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


def resolve_default_multiplicity(reference, default_multiplicity):
    """Replace reference ``use_default_multiplicity`` groups by their resolved multiplicity."""
    if "use_default_multiplicity" not in reference.colnames or default_multiplicity is None:
        return reference
    resolved = reference.copy()
    resolved["multiplicity"] = [
        default_multiplicity if flag else value
        for flag, value in zip(
            reference["use_default_multiplicity"].tolist(),
            reference["multiplicity"].tolist(),
            strict=True,
        )
    ]
    return resolved
