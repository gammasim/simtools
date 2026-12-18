"""Camera, trigger, photodetector, timing and night-sky conversion to sim_telarray."""

from __future__ import annotations

import math

from astropy.table import Table

from simtools.model.export_common import (
    TRIGGER_TYPE_NAMES,
    ZERO_CLIPPING_CODES,
    ModelExportError,
    bundle_table_text,
    convert_unit,
    put_degradation_map,
    quantity_value,
    raw_value,
    shape_code_from_node,
    sim_telarray_unit,
    trigger_groups_table,
    trigger_members_table,
)


def convert_camera(bundle, out):
    """Inverse of camera.py for the telescope camera."""
    # Body and window optics.
    if bundle.has("telescope.camera.body"):
        path = "telescope.camera.body"
        body = bundle.value(path)
        out.put("camera_body_diameter", quantity_value(body["diameter"], "cm"), bundle, path)
        out.put("camera_body_shape", shape_code_from_node(body["shape"]), bundle, path)
        out.put("camera_depth", quantity_value(body["depth"], "cm"), bundle, path)
    _convert_camera_window(bundle, out)
    if bundle.has("telescope.camera.window.global_transmission"):
        out.put(
            "camera_transmission",
            bundle.value("telescope.camera.window.global_transmission")["value"],
            bundle,
            "telescope.camera.window.global_transmission",
        )
    if bundle.has("telescope.camera.window.degradation"):
        degradation = bundle.value("telescope.camera.window.degradation")
        path = "telescope.camera.window.degradation"
        out.put("camera_degraded_efficiency", raw_value(degradation["factor"]), bundle, path)
        put_degradation_map(out, bundle, path, "camera_degraded_map")

    _convert_camera_pixels(bundle, out)
    _convert_camera_readout(bundle, out)
    _convert_camera_signal_chain(bundle, out)


def _convert_camera_window(bundle, out):
    """Camera window: the filter representation only.

    sim_telarray cannot trace a camera window, so it always uses the filter transmission and its
    incidence-angle table, whichever representation ``window.model`` selects; the traced
    records are not written. A traced window without a filter transmission is rejected.
    """
    type_path = "telescope.camera.window.model"
    if not bundle.has(type_path):
        if any(path.startswith("telescope.camera.window.") for path in bundle.parameters):
            raise ModelExportError(f"{type_path} is missing for {bundle.instrument}")
        return
    selected = bundle.value(type_path)["selected"]
    if selected not in ("filter", "traced"):
        raise ModelExportError(f"{type_path} selects {selected!r}, which has no sim_telarray form")
    filter_path = "telescope.camera.window.filter.transmission"
    if selected == "traced" and not bundle.has(filter_path):
        raise ModelExportError(
            f"{bundle.instrument}: telescope.camera.window is traced and has no {filter_path}; "
            "sim_telarray cannot trace a camera window and needs the filter transmission."
        )
    if bundle.has(filter_path):
        out.put_file("camera_filter", bundle_table_text(bundle, filter_path), bundle, filter_path)
    angle_path = "telescope.camera.window.filter.incidence_angle"
    if bundle.has(angle_path):
        out.put_file(
            "camera_filter_photon_incident_angle",
            bundle_table_text(bundle, angle_path),
            bundle,
            angle_path,
        )


LIGHT_GUIDE_EFFICIENCY = "telescope.camera.pixel.light_guide_efficiency"
_PIXEL_TYPE_KEYS = {
    "photocathode_diameter": "photocathode_diameter_cm",
    "light_guide_diameter": "light_guide_diameter_cm",
    "light_guide_depth": "light_guide_depth_cm",
}
_PIXEL_TABLES = (
    (
        "camera_pixel_relative_detection_efficiency",
        "telescope.camera.photodetector.relative_detection_efficiency",
    ),
    ("camera_pixel_relative_gain", "telescope.camera.photodetector.relative_gain"),
    ("camera_pixel_enabled", "telescope.camera.pixel.enabled"),
)


def _convert_camera_pixels(bundle, out):
    """sim_telarray entries of one section of the model record."""
    # Pixels.
    if bundle.has("telescope.camera.pixel.layout"):
        out.put_file(
            "camera_pixel_layout",
            bundle_table_text(bundle, "telescope.camera.pixel.layout"),
            bundle,
            "telescope.camera.pixel.layout",
        )
    if bundle.has("telescope.camera.pixel.geometry"):
        out.put(
            "camera_pixel_types",
            _pixel_types(bundle),
            bundle,
            "telescope.camera.pixel.geometry",
        )
    if bundle.has("telescope.camera.number_of_pixels"):
        out.put(
            "camera_pixels",
            bundle.value("telescope.camera.number_of_pixels")["value"],
            bundle,
            "telescope.camera.number_of_pixels",
        )
    if bundle.has("telescope.camera.rotation"):
        out.put(
            "camera_rotate",
            quantity_value(bundle.value("telescope.camera.rotation"), "deg"),
            bundle,
            "telescope.camera.rotation",
        )
    if bundle.has(LIGHT_GUIDE_EFFICIENCY):
        _convert_light_guide_efficiency(bundle, out)
    for name, path in _PIXEL_TABLES:
        if bundle.has(path):
            out.put_file(name, bundle_table_text(bundle, path), bundle, path)


def _convert_light_guide_efficiency(bundle, out):
    """Light guide efficiency table; a single efficiency value has no sim_telarray form yet."""
    if "table" not in bundle.value(LIGHT_GUIDE_EFFICIENCY):
        raise ModelExportError(
            f"{LIGHT_GUIDE_EFFICIENCY} of {bundle.instrument} is a single value; sim_telarray "
            "form not defined (use a table of efficiency versus incidence angle)"
        )
    out.put_file(
        "lightguide_efficiency_vs_incidence_angle",
        bundle_table_text(bundle, LIGHT_GUIDE_EFFICIENCY),
        bundle,
        LIGHT_GUIDE_EFFICIENCY,
    )


def _convert_camera_readout(bundle, out):
    """sim_telarray entries of one section of the model record."""
    # Readout.
    if bundle.has("telescope.camera.readout.channels_per_chip"):
        out.put(
            "channels_per_chip",
            bundle.value("telescope.camera.readout.channels_per_chip")["value"],
            bundle,
            "telescope.camera.readout.channels_per_chip",
        )
    if bundle.has("telescope.camera.signal_chain.sampling_rate"):
        out.put(
            "fadc_mhz",
            quantity_value(bundle.value("telescope.camera.signal_chain.sampling_rate"), "MHz"),
            bundle,
            "telescope.camera.signal_chain.sampling_rate",
        )
    if bundle.has("telescope.camera.readout.window"):
        window = bundle.value("telescope.camera.readout.window")
        path = "telescope.camera.readout.window"
        out.put("fadc_sum_bins", window["bins"]["value"], bundle, path)
        out.put("fadc_sum_offset", window["offset"]["value"], bundle, path)
    if bundle.has("telescope.camera.readout.long_event_window"):
        path = "telescope.camera.readout.long_event_window"
        bins, offset, groups = _long_event_window_values(bundle.value(path))
        out.put("fadc_long_sum_bins", bins, bundle, path)
        out.put("fadc_long_sum_offset", offset, bundle, path)
        out.put("fadc_long_event_threshold", groups, bundle, path)


def _long_event_window_values(window):
    """Bins, offset and minimum triggered groups of the long readout window (zeros if disabled)."""
    if window["enabled"] is False:
        return 0, 0, 0
    return (
        window["bins"]["value"],
        window["offset"]["value"],
        window["minimum_triggered_groups"]["value"],
    )


def _convert_camera_signal_chain(bundle, out):
    """sim_telarray entries of one section of the model record."""
    # Signal chain (per gain channel).
    gain_channels = bundle.value("telescope.camera.signal_chain.gain_channels")
    if gain_channels is not None:
        out.put(
            "num_gains",
            len(gain_channels),
            bundle,
            "telescope.camera.signal_chain.gain_channels",
        )
    _convert_channels(bundle, out, gain_channels)
    _write_low_gain_equal_to_high_gain(out)
    _convert_sensitivity(bundle, out, gain_channels)

    if bundle.has("telescope.camera.signal_chain.ac_coupled"):
        out.put(
            "fadc_ac_coupled",
            bundle.value("telescope.camera.signal_chain.ac_coupled")["value"],
            bundle,
            "telescope.camera.signal_chain.ac_coupled",
        )
    if bundle.has("telescope.camera.signal_chain.gain_ratio_variation"):
        out.put(
            "hg_lg_variation",
            bundle.value("telescope.camera.signal_chain.gain_ratio_variation")["value"],
            bundle,
            "telescope.camera.signal_chain.gain_ratio_variation",
        )
    if bundle.has("telescope.camera.signal_chain.pulse_shape"):
        out.put_file(
            "fadc_pulse_shape",
            bundle_table_text(bundle, "telescope.camera.signal_chain.pulse_shape"),
            bundle,
            "telescope.camera.signal_chain.pulse_shape",
        )

    _convert_trigger(bundle, out)
    _convert_photodetector(bundle, out)
    _convert_night_sky(bundle, out)


def _pixel_types(bundle):
    """Canonical pixel types to sim_telarray rows (cm sizes, shape codes, pmt_type 0)."""
    has_light_guide_table = bundle.has(LIGHT_GUIDE_EFFICIENCY)
    return [
        _pixel_type_row(row, has_light_guide_table)
        for row in bundle.value("telescope.camera.pixel.geometry")["value"]
    ]


def _pixel_type_row(row, has_light_guide_table):
    """sim_telarray row of one pixel type (pmt_type 0)."""
    sim_telarray = {}
    for key, node in row.items():
        if key in _PIXEL_TYPE_KEYS:
            sim_telarray[_PIXEL_TYPE_KEYS[key]] = quantity_value(node, "cm")
        elif key in ("photocathode_shape", "light_guide_shape"):
            sim_telarray[key] = shape_code_from_node(node)
        else:
            sim_telarray[key] = node
    if has_light_guide_table:
        sim_telarray["lightguide_angle_parameter"] = "lightguide_efficiency_vs_incidence_angle"
    sim_telarray["pmt_type"] = 0
    return sim_telarray


def _gain_channel_names(gain_channels):
    """Return the gain channels of the camera (a single-gain camera has no low gain)."""
    if gain_channels is None or "low_gain" in gain_channels:
        return ["high_gain", "low_gain"]
    return ["high_gain"]


def _channel_node(bundle, path, channel_name):
    """Return the record of one gain channel, or None when the record is absent."""
    return bundle.value(path, {}).get("channels", {}).get(channel_name)


def _put_channel_quantity(bundle, out, path, name, channel_name, target_unit):
    """Write one per-channel quantity when the channel record exists."""
    node = _channel_node(bundle, path, channel_name)
    if node is not None:
        out.put(name, quantity_value(node, target_unit), bundle, path)


SENSITIVITY = "telescope.camera.signal_chain.sensitivity"
# sim_telarray: negative low-gain sensitivity and variation give every pixel the high-gain
# sensitivity draw also for its low gain (common/sim_signal.c, same_sens).
SAME_AS_HIGH_GAIN = -1.0


# Low-gain entries written as SAME_AS_HIGH_GAIN when equal to the high-gain value; sim_telarray
# then uses the high-gain value (common/sim_signal.c, common/sim_config.c). This keeps the
# configuration text of these entries in the established form.
_LOW_GAIN_AS_HIGH_GAIN = ("sysvar_pedestal", "err_pedestal", "max_signal")


def _write_low_gain_equal_to_high_gain(out):
    """Replace low-gain values equal to the high-gain value by the sim_telarray marker."""
    for suffix in _LOW_GAIN_AS_HIGH_GAIN:
        low_gain = out.parameters.get(f"fadc_lg_{suffix}")
        high_gain = out.parameters.get(f"fadc_{suffix}")
        if low_gain is None or high_gain is None:
            continue
        if math.isclose(low_gain["value"], high_gain["value"]):
            marker = SAME_AS_HIGH_GAIN
            low_gain["value"] = int(marker) if isinstance(low_gain["value"], int) else marker


def _convert_sensitivity(bundle, out, gain_channels):
    """Nominal sensitivity per gain channel and the pixel variation common to all gains.

    sim_telarray applies a common pixel draw only to equal nominal values of both gains; other
    values are rejected.
    """
    if not bundle.has(SENSITIVITY):
        return
    node = bundle.value(SENSITIVITY)
    high_gain = node["channels"]["high_gain"]
    out.put("fadc_sensitivity", high_gain["value"], bundle, SENSITIVITY)
    variations = node.get("variations", [])
    if variations:
        out.put(
            "fadc_var_sensitivity",
            _variation_sigma(variations[0], high_gain, "fadc_var_sensitivity"),
            bundle,
            SENSITIVITY,
        )
    if "low_gain" not in _gain_channel_names(gain_channels):
        return
    low_gain = node["channels"].get("low_gain")
    if low_gain is None or not math.isclose(low_gain["value"], high_gain["value"]):
        raise ModelExportError(
            f"{bundle.instrument}: {SENSITIVITY} needs a low_gain value equal to the high_gain "
            "value; sim_telarray applies the pixel sensitivity variation to both gains only then."
        )
    out.put("fadc_lg_sensitivity", SAME_AS_HIGH_GAIN, bundle, SENSITIVITY)
    out.put("fadc_lg_var_sensitivity", SAME_AS_HIGH_GAIN, bundle, SENSITIVITY)


def _convert_channels(bundle, out, gain_channels):
    """Named gain channels to the sim_telarray fadc_* and fadc_lg_* records."""
    for channel_name in _gain_channel_names(gain_channels):
        prefix = "fadc_" if channel_name == "high_gain" else "fadc_lg_"
        _put_channel_quantity(
            bundle,
            out,
            "telescope.camera.signal_chain.single_photoelectron_amplitude",
            f"{prefix}amplitude",
            channel_name,
            "ct",
        )
        _put_channel_quantity(
            bundle,
            out,
            "telescope.camera.signal_chain.noise",
            f"{prefix}noise",
            channel_name,
            "ct",
        )
        _put_channel_quantity(
            bundle,
            out,
            "telescope.camera.signal_chain.saturation",
            f"{prefix}max_signal",
            channel_name,
            None,
        )
        if bundle.has("telescope.camera.signal_chain.pedestal"):
            _convert_pedestal(
                bundle, out, channel_name, prefix, "telescope.camera.signal_chain.pedestal"
            )


def _variation_sigma(variation, nominal, name):
    """Return the sigma of a variation in the sim_telarray unit of ``name``.

    A relative sigma is dimensionless. An absolute sigma is in the model unit of its nominal
    value, which is converted like the nominal value itself.
    """
    sigma = variation["distribution"]["sigma"]
    if variation["relative"]:
        return sigma
    return convert_unit(sigma, nominal.get("unit"), sim_telarray_unit(name))


def _absolute_gaussian_sigma(variation, path, what, nominal, name):
    """Return the sigma of an absolute Gaussian variation; reject anything else."""
    distribution = variation["distribution"]
    if distribution["type"] != "gaussian" or variation["relative"]:
        raise ModelExportError(f"{path}: sim_telarray supports only an absolute gaussian {what}")
    return _variation_sigma(variation, nominal, name)


def _pedestal_variation_target(variation, path):
    """Return the sim_telarray pedestal suffix a variation maps to.

    sim_telarray has one offset drawn per ADC at setup (``dev``), one per-sample channel noise
    (``var``) and one event-wise offset drawn once per gain for all pixels (``sysvar``,
    common/sim_signal.c:1712-1721).
    """
    scope = variation["scope"]
    if variation.get("lifetime") == "setup" and scope == "adc":
        return "dev_pedestal"
    if scope == "event" and variation.get("shared_across") == "telescope_channels":
        return "sysvar_pedestal"
    if scope == "channel" and variation.get("lifetime") is None:
        return "var_pedestal"
    raise ModelExportError(
        f"{path}: pedestal variation with scope={scope!r}, "
        f"lifetime={variation.get('lifetime')!r}, "
        f"shared_across={variation.get('shared_across')!r} has no sim_telarray equivalent"
    )


def _convert_pedestal(bundle, out, channel_name, prefix, path):
    """Pedestal nominal, variations, calibration errors and compensation.

    Raises ModelExportError for variations sim_telarray cannot represent, including two
    variations that would map to the same sim_telarray parameter.
    """
    node = bundle.value(path)["channels"].get(channel_name)
    if node is None:
        return
    if "nominal" in node:
        out.put(f"{prefix}pedestal", quantity_value(node["nominal"], "ct"), bundle, path)
    written = set()
    for variation in node.get("variations", []):
        target = _pedestal_variation_target(variation, path)
        if target in written:
            raise ModelExportError(f"{path}: more than one variation maps to {prefix}{target}")
        written.add(target)
        sigma = _absolute_gaussian_sigma(
            variation, path, "pedestal variation", node.get("nominal", {}), f"{prefix}{target}"
        )
        out.put(f"{prefix}{target}", sigma, bundle, path)
    errors = node.get("calibration_uncertainty", [])
    if len(errors) > 1:
        raise ModelExportError(f"{path}: sim_telarray supports one pedestal calibration error")
    for error in errors:
        if error["scope"] != "channel":
            raise ModelExportError(f"{path}: pedestal calibration error must have scope 'channel'")
        sigma = _absolute_gaussian_sigma(
            error,
            path,
            "pedestal calibration error",
            node.get("nominal", {}),
            f"{prefix}err_pedestal",
        )
        out.put(f"{prefix}err_pedestal", sigma, bundle, path)
    compensation = node.get("compensation", {"mode": "disabled"})
    compensate_name = f"{prefix}compensate_pedestal"
    error_name = f"{prefix}err_compensate_pedestal"
    if compensation["mode"] == "disabled":
        out.put(compensate_name, -1, bundle, path)
        out.put(error_name, -1.0 if channel_name == "low_gain" else 0.0, bundle, path)
    else:
        out.put(compensate_name, quantity_value(compensation["target"], "ct"), bundle, path)
        uncertainty = compensation.get("uncertainty")
        out.put(
            error_name,
            (
                _absolute_gaussian_sigma(
                    uncertainty,
                    path,
                    "compensation uncertainty",
                    compensation["target"],
                    error_name,
                )
                if uncertainty
                else -1.0
            ),
            bundle,
            path,
        )


TRIGGER_LOGIC = "telescope.camera.trigger.logic"
MONO_EVENT_SELECTION = "telescope.mono_event_selection"
DELAY_COMPENSATION_INDEX = {"majority": 0, "analog_sum": 1, "digital_sum": 2}
# sim_telarray evaluates every trigger type with an active threshold. Analog- and digital-sum
# thresholds default to 0 (off); the pixel discriminator (majority trigger) is switched off
# by a threshold no signal reaches.
DISABLED_DISCRIMINATOR_THRESHOLD = 99999.0  # mV


def _convert_trigger(bundle, out):
    """Trigger logic of the selected trigger type, groups and mono event selection."""
    if bundle.has(TRIGGER_LOGIC):
        _convert_trigger_logic(bundle, out, bundle.value(TRIGGER_LOGIC))
    if bundle.has("telescope.camera.trigger.group.multiplicity"):
        out.put(
            "trigger_pixels",
            bundle.value("telescope.camera.trigger.group.multiplicity")["value"],
            bundle,
            "telescope.camera.trigger.group.multiplicity",
        )
    if bundle.has("telescope.camera.trigger.pixel.maximum_current"):
        out.put(
            "trigger_current_limit",
            quantity_value(bundle.value("telescope.camera.trigger.pixel.maximum_current"), "uA"),
            bundle,
            "telescope.camera.trigger.pixel.maximum_current",
        )
    _convert_trigger_pixel_signal(bundle, out)
    _convert_mono_event_selection(bundle, out)
    _convert_trigger_groups(bundle, out)


def _convert_trigger_logic(bundle, out, logic):
    """Write the settings of the selected trigger type; the model keeps only that part."""
    trigger_type = logic["type"]
    out.put("default_trigger", TRIGGER_TYPE_NAMES[trigger_type], bundle, TRIGGER_LOGIC)
    delays = [0.0, 0.0, 0.0, 0.0]
    delays[DELAY_COMPENSATION_INDEX[trigger_type]] = quantity_value(
        logic["delay_compensation"], "ns"
    )
    out.put("trigger_delay_compensation", delays, bundle, TRIGGER_LOGIC)
    out.put(
        "teltrig_min_sigsum",
        quantity_value(logic["minimum_signal_sum"], "mV ns"),
        bundle,
        TRIGGER_LOGIC,
    )
    out.put("teltrig_min_time", quantity_value(logic["minimum_time"], "ns"), bundle, TRIGGER_LOGIC)
    if trigger_type == "majority":
        _convert_majority(bundle, out, logic)
        return
    out.put("discriminator_threshold", DISABLED_DISCRIMINATOR_THRESHOLD, bundle, TRIGGER_LOGIC)
    if trigger_type == "analog_sum":
        _convert_analog_sum(bundle, out, logic)
    else:
        _convert_digital_sum(bundle, out, logic)


def _convert_majority(bundle, out, logic):
    """Majority (discriminator) trigger settings."""
    path = TRIGGER_LOGIC
    threshold = logic["threshold"]
    out.put("discriminator_threshold", quantity_value(threshold, "mV"), bundle, path)
    for variation in threshold.get("variations", []):
        out.put(
            "discriminator_var_threshold",
            _variation_sigma(variation, threshold, "discriminator_var_threshold"),
            bundle,
            path,
        )
    for field, name, target in (
        ("fall_time", "discriminator_fall_time", "ns"),
        ("rise_time", "discriminator_rise_time", "ns"),
        ("hysteresis", "discriminator_hysteresis", "mV"),
        ("time_over_threshold", "discriminator_time_over_threshold", "ns"),
        ("signal_integral_threshold", "discriminator_sigsum_over_threshold", "mV ns"),
        ("output_amplitude", "discriminator_output_amplitude", "mV"),
        ("threshold_scaling", "discriminator_scale_threshold", None),
        ("multiplicity_offset", "multiplicity_offset", None),
    ):
        out.put(name, quantity_value(logic[field], target), bundle, path)
    gate_length = logic["gate_length"]
    sign = -1.0 if gate_length.get("strict") else 1.0
    out.put(
        "discriminator_gate_length",
        sign * quantity_value(gate_length, "ns"),
        bundle,
        path,
    )
    for field, name in (
        ("gate_length", "discriminator_var_gate_length"),
        ("signal_integral_threshold", "discriminator_var_sigsum_over_threshold"),
        ("time_over_threshold", "discriminator_var_time_over_threshold"),
    ):
        for variation in logic[field].get("variations", []):
            out.put(name, _variation_sigma(variation, logic[field], name), bundle, path)
    for variation in logic["output_amplitude"].get("variations", []):
        out.put(
            "discriminator_output_var_percent",
            100.0 * variation["distribution"]["sigma"],
            bundle,
            path,
        )


def _convert_analog_sum(bundle, out, logic):
    """Analog-sum trigger settings; without a shaping table sim_telarray applies its default."""
    path = TRIGGER_LOGIC
    out.put("asum_threshold", quantity_value(logic["threshold"], "mV"), bundle, path)
    out.put("asum_clipping", quantity_value(logic["clipping"], "mV"), bundle, path)
    out.put("asum_offset", quantity_value(logic["shaping_offset"], "ns"), bundle, path)
    if "shaping" in logic:
        out.put_file(
            "asum_shaping",
            bundle_table_text(bundle, path, "shaping.table"),
            bundle,
            path,
            field="shaping.table",
        )


def _convert_digital_sum(bundle, out, logic):
    """Digital-sum trigger settings."""
    path = TRIGGER_LOGIC
    dsum_names = {
        "clipping": "dsum_clipping",
        "ignore_below": "dsum_ignore_below",
        "input_clipping": "dsum_pre_clipping",
        "pedestal_subtraction": "dsum_pedsub",
        "shaping_normalization": "dsum_shaping_renormalize",
        "shaping_offset": "dsum_offset",
        "threshold": "dsum_threshold",
    }
    for field, name in dsum_names.items():
        out.put(name, quantity_value(logic[field], sim_telarray_unit(name)), bundle, path)
    out.put("dsum_presum_max", logic["presum"]["maximum"]["value"], bundle, path)
    out.put("dsum_presum_shift", logic["presum"]["bit_shift"]["value"], bundle, path)
    prescale = logic["prescale"]
    out.put(
        "dsum_prescale",
        [prescale["multiplier"]["value"], prescale["divisor"]["value"]],
        bundle,
        path,
    )
    out.put(
        "dsum_zero_clip",
        ZERO_CLIPPING_CODES[logic["zero_clipping"]["value"]],
        bundle,
        path,
    )
    out.put_file(
        "dsum_shaping",
        bundle_table_text(bundle, path, "shaping.table"),
        bundle,
        path,
        field="shaping.table",
    )


def _convert_mono_event_selection(bundle, out):
    """Random mono fraction and muon-ring candidate threshold."""
    if not bundle.has(MONO_EVENT_SELECTION):
        return
    node = bundle.value(MONO_EVENT_SELECTION)
    out.put(
        "random_mono_probability",
        node["random_fraction"]["value"],
        bundle,
        MONO_EVENT_SELECTION,
    )
    out.put(
        "muon_mono_threshold",
        _muon_ring_threshold(node["muon_ring_candidates"]),
        bundle,
        MONO_EVENT_SELECTION,
    )


def _muon_ring_threshold(candidates):
    """Minimum triggered groups and regions of the muon-ring candidates (zeros when disabled)."""
    if candidates["enabled"] is False:
        return [0, 0]
    return [
        candidates["minimum_triggered_groups"]["value"],
        candidates["minimum_triggered_regions"]["value"],
    ]


def _convert_trigger_groups(bundle, out):
    """Trigger group and member tables; the group kind is the camera trigger type."""
    if bundle.has(TRIGGER_LOGIC):
        out.put(
            "camera_trigger_type",
            bundle.value(TRIGGER_LOGIC)["type"],
            bundle,
            TRIGGER_LOGIC,
        )
    if bundle.has("telescope.camera.trigger.group.definition"):
        out.put_file(
            "camera_trigger_groups",
            trigger_groups_table(
                bundle_table_text(bundle, "telescope.camera.trigger.group.definition")
            ),
            bundle,
            "telescope.camera.trigger.group.definition",
        )
    if bundle.has("telescope.camera.trigger.group.members"):
        out.put_file(
            "camera_trigger_members",
            trigger_members_table(
                bundle_table_text(bundle, "telescope.camera.trigger.group.members")
            ),
            bundle,
            "telescope.camera.trigger.group.members",
        )


def _convert_trigger_pixel_signal(bundle, out):
    """Pixel-trigger inputs (analog-sum and majority triggers)."""
    path = "telescope.camera.trigger.pixel.signal"
    if not bundle.has(path):
        return
    node = bundle.value(path)
    out.put("disc_ac_coupled", node["ac_coupled"]["value"], bundle, path)
    out.put(
        "discriminator_amplitude",
        quantity_value(node["amplitude"], "mV"),
        bundle,
        path,
    )
    out.put_file(
        "discriminator_pulse_shape",
        bundle_table_text(bundle, path, "pulse_shape.table"),
        bundle,
        path,
        field="pulse_shape.table",
    )


def _convert_photodetector(bundle, out):
    """Photodetector efficiency, gain, timing and PMT/SiPM records."""
    _convert_quantum_efficiency(bundle, out)
    if bundle.has("telescope.camera.photodetector.single_photoelectron_response"):
        path = "telescope.camera.photodetector.single_photoelectron_response"
        out.put_file("pm_photoelectron_spectrum", bundle_table_text(bundle, path), bundle, path)
    _convert_photodetector_gain(bundle, out)
    _convert_flat_fielding(bundle, out)
    if bundle.has("telescope.camera.photodetector.pmt.collection_efficiency"):
        out.put(
            "pm_collection_efficiency",
            bundle.value("telescope.camera.photodetector.pmt.collection_efficiency")["value"],
            bundle,
            "telescope.camera.photodetector.pmt.collection_efficiency",
        )
    if bundle.has("telescope.camera.photodetector.pmt.gain_voltage_index"):
        out.put(
            "pm_gain_index",
            bundle.value("telescope.camera.photodetector.pmt.gain_voltage_index")["value"],
            bundle,
            "telescope.camera.photodetector.pmt.gain_voltage_index",
        )
    _convert_photodetector_pmt(bundle, out)
    _convert_photodetector_timing(bundle, out)
    _convert_photodetector_delays(bundle, out)


def _convert_quantum_efficiency(bundle, out):
    """Quantum efficiency table and its channel-scope variation."""
    if not bundle.has("telescope.camera.photodetector.detection_efficiency"):
        return
    path = "telescope.camera.photodetector.detection_efficiency"
    node = bundle.value(path)
    out.put_file("quantum_efficiency", bundle_table_text(bundle, path), bundle, path)
    for variation in node.get("variations", []):
        if variation["scope"] == "channel":
            out.put("qe_variation", _variation_sigma(variation, node, "qe_variation"), bundle, path)


def _convert_photodetector_gain(bundle, out):
    """Average gain and its variations."""
    if not bundle.has("telescope.camera.photodetector.gain"):
        return
    path = "telescope.camera.photodetector.gain"
    node = _gain_node(bundle.value(path))
    if "value" in node:
        out.put("pm_average_gain", node["value"], bundle, path)
    for variation in node.get("variations", []):
        out.put("gain_variation", _variation_sigma(variation, node, "gain_variation"), bundle, path)


def _convert_flat_fielding(bundle, out):
    """Flat fielding switch; the sim_telarray adjust_gain (no model parameter) is the default."""
    path = "telescope.camera.photodetector.flat_fielding"
    if bundle.has(path):
        out.put("flatfielding", bundle.value(path)["enabled"], bundle, path)


def _convert_photodetector_pmt(bundle, out):
    """sim_telarray entries of one section of the model record."""
    if bundle.has("telescope.camera.photodetector.pmt.transit_time_voltage_response"):
        _convert_pmt_transit_time(bundle, out)
    _convert_sipm_voltage_response(bundle, out)
    if bundle.has("telescope.camera.photodetector.sipm.cell_count"):
        out.put(
            "pixel_cells",
            bundle.value("telescope.camera.photodetector.sipm.cell_count")["value"],
            bundle,
            "telescope.camera.photodetector.sipm.cell_count",
        )
    if bundle.has("telescope.camera.photodetector.sipm.nsb_half_gain_rate"):
        out.put(
            "nsb_gain_drop_scale",
            quantity_value(
                bundle.value("telescope.camera.photodetector.sipm.nsb_half_gain_rate"), "GHz"
            ),
            bundle,
            "telescope.camera.photodetector.sipm.nsb_half_gain_rate",
        )


def _convert_sipm_voltage_response(bundle, out):
    """SiPM cameras: no PMT voltage dependence of transit time and gain.

    Without these lines sim_telarray applies its PMT defaults (transit time 20 ns from a
    3 % voltage spread and gain index 4), which add a pixel delay spread a SiPM does not have.
    A zero total transit time makes the voltage-dependent pixel delay zero.
    """
    path = "telescope.camera.photodetector.type"
    if not bundle.has(path) or bundle.value(path)["selected"] != "sipm":
        return
    out.put("pm_transit_time", [0.0, 0.0, 0.0, 0.0], bundle, path)
    out.put("pm_voltage_variation", 0.0, bundle, path)
    out.put("pm_gain_index", 0.0, bundle, path)


def _convert_pmt_transit_time(bundle, out):
    """PMT transit time (total, cathode-to-first-dynode, voltages) and voltage variation."""
    path = "telescope.camera.photodetector.pmt.transit_time_voltage_response"
    transit = bundle.value(path)
    total = quantity_value(transit["total"], "ns")
    first = (
        quantity_value(transit["cathode_to_first_dynode"], "ns")
        if "cathode_to_first_dynode" in transit
        else 0.0
    )
    voltage, total_voltage = _pmt_transit_voltages(transit)
    out.put("pm_transit_time", [total, first, voltage, total_voltage], bundle, path)
    if "voltage_variation" in transit:
        out.put(
            "pm_voltage_variation",
            transit["voltage_variation"]["value"],
            bundle,
            path,
        )


def _pmt_transit_voltages(transit):
    """First-dynode voltage and total voltage of a transit time record (0.0 when absent)."""
    voltage = (
        quantity_value(transit["first_dynode_voltage"], "V")
        if "first_dynode_voltage" in transit
        else 0.0
    )
    total_voltage = (
        quantity_value(transit["total_voltage"], "V") if "total_voltage" in transit else 0.0
    )
    return voltage, total_voltage


def surface_coefficients(surface):
    """Return the p0..p19 values in index order (bundle keys are sorted as strings)."""
    coefficients = surface["coefficients"]
    return [coefficients[f"p{index}"]["value"] for index in range(len(coefficients))]


def _gain_node(node):
    """Return the gain quantity; some productions nest it once more under ``value``."""
    if isinstance(node.get("value"), dict):
        return node["value"]
    return node


def _convert_photodetector_timing(bundle, out):
    """Transit-time variation: jitter per photoelectron and per event, pixel offset, calibration."""
    path = "telescope.camera.photodetector.transit_time_variation"
    if not bundle.has(path):
        return
    timing = bundle.value(path)
    out.put("transit_time_error", quantity_value(timing["pixel_offset"], "ns"), bundle, path)
    out.put(
        "transit_time_calib_error",
        quantity_value(timing["calibration_uncertainty"], "ns"),
        bundle,
        path,
    )
    out.put(
        "transit_time_jitter",
        quantity_value(timing["photoelectron_jitter"], "ns"),
        bundle,
        path,
    )
    event_jitter = quantity_value(timing["event_jitter"], "ns")
    if event_jitter:  # sim_telarray default is 0: no configuration line without jitter
        out.put("transit_time_random", event_jitter, bundle, path)


def _convert_photodetector_delays(bundle, out):
    """Photon delay and electronic transit-time compensation of the photodetector."""
    path = "telescope.camera.photodetector.photon_delay"
    if bundle.has(path):
        out.put("photon_delay", quantity_value(bundle.value(path), "ns"), bundle, path)
    path = "telescope.camera.photodetector.transit_time_compensation"
    if bundle.has(path):
        compensation = bundle.value(path)
        out.put(
            "transit_time_compensate_error",
            quantity_value(compensation["uncertainty"], "ns"),
            bundle,
            path,
        )
        out.put(
            "transit_time_compensate_step",
            quantity_value(compensation["step"], "ns"),
            bundle,
            path,
        )


def _convert_night_sky(bundle, out):
    """Night-sky background pixel rates and the off-axis response (zeros when null)."""
    if bundle.has("telescope.camera.nsb.pixel_rate"):
        path = "telescope.camera.nsb.pixel_rate"
        table = Table.read(bundle_table_text(bundle, path).splitlines(), format="ascii.ecsv")
        table.sort("pixel_id")
        rates = [float(rate) for rate in table["pixel_rate"].to("GHz").value]
        out.put("nsb_pixel_rate", rates, bundle, path)
    path = "telescope.camera.nsb.off_axis_response"
    if bundle.has(path):
        response = bundle.value(path)
        if response is None:
            values = [0, 0, 0, 0, 0]
        else:
            values = [
                1,
                response["amplitude"]["value"],
                quantity_value(response["reference_radius"], "cm"),
                response["exponent"]["value"],
                outer_exponent(response["outer_exponent"]["value"]),
            ]
        out.put("nsb_offaxis", values, bundle, path)


def outer_exponent(value):
    """sim_telarray outer exponent: 0 or missing means 1 (sim_config.c), written as 0 for 1."""
    return 0.0 if math.isclose(value, 1.0) else value
