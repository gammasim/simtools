"""Camera, trigger, photodetector, timing and night-sky conversion to sim_telarray."""

from __future__ import annotations

import math

from simtools.model.export_common import (
    SIM_TELARRAY,
    TRIGGER_TYPE_NAMES,
    ZERO_CLIPPING_CODES,
    ModelExportError,
    bundle_table_text,
    quantity_value,
    raw_value,
    shape_code_from_node,
    trigger_groups_table,
    trigger_members_table,
)


def convert_camera(bundle, out, site):
    """Inverse of camera.py for the telescope camera."""
    # Body and entrance optics.
    if bundle.has("telescope.camera.body.diameter"):
        out.put(
            "camera_body_diameter",
            quantity_value(bundle.value("telescope.camera.body.diameter"), "cm"),
            bundle,
            "telescope.camera.body.diameter",
            site=site,
        )
    if bundle.has("telescope.camera.body.shape"):
        shape = bundle.value("telescope.camera.body.shape")
        out.put(
            "camera_body_shape",
            shape_code_from_node(shape),
            bundle,
            "telescope.camera.body.shape",
            site=site,
        )
    if bundle.has("telescope.camera.body.depth"):
        out.put(
            "camera_depth",
            quantity_value(bundle.value("telescope.camera.body.depth"), "cm"),
            bundle,
            "telescope.camera.body.depth",
            site=site,
        )
    _convert_camera_window(bundle, out, site)
    if bundle.has("telescope.camera.entrance.transmission"):
        out.put(
            "camera_transmission",
            bundle.value("telescope.camera.entrance.transmission")["value"],
            bundle,
            "telescope.camera.entrance.transmission",
            site=site,
        )
    if bundle.has("telescope.camera.entrance.degradation"):
        degradation = bundle.value("telescope.camera.entrance.degradation")
        path = "telescope.camera.entrance.degradation"
        out.put(
            "camera_degraded_efficiency", raw_value(degradation["factor"]), bundle, path, site=site
        )
        map_value = degradation.get("map", {}).get("value")
        out.put("camera_degraded_map", map_value, bundle, path, site=site)
        out.parameters["camera_degraded_map"]["file"] = True

    _convert_camera_pixels(bundle, out, site)
    _convert_camera_readout(bundle, out, site)
    _convert_camera_signal_chain(bundle, out, site)


def _convert_camera_window(bundle, out, site):
    """Camera window: the filter representation only.

    sim_telarray cannot trace a camera window, so a traced window (``window.type`` ``traced``)
    is rejected; the user must select the filter representation. The filter transmission and
    its incidence-angle table are written only when ``window.type`` selects ``filter``.
    """
    type_path = "telescope.camera.entrance.window.type"
    if not bundle.has(type_path):
        if any(path.startswith("telescope.camera.entrance.window.") for path in bundle.parameters):
            raise ModelExportError(f"{type_path} is missing for {bundle.instrument}")
        return
    selected = bundle.value(type_path)["selected"]
    if selected == "traced":
        raise ModelExportError(
            f"{bundle.instrument}: telescope.camera.entrance.window is traced; sim_telarray "
            "cannot trace a camera window. Select the filter representation "
            "(telescope.camera.entrance.window.type = filter)."
        )
    if selected != "filter":
        raise ModelExportError(f"{type_path} selects {selected!r}, which has no sim_telarray form")
    filter_path = "telescope.camera.entrance.window.filter.transmission"
    if bundle.has(filter_path):
        out.put_file(
            "camera_filter", bundle_table_text(bundle, filter_path), bundle, filter_path, site=site
        )
    angle_path = "telescope.camera.entrance.window.filter.incidence_angle"
    if bundle.has(angle_path):
        out.put_file(
            "camera_filter_photon_incident_angle",
            bundle_table_text(bundle, angle_path),
            bundle,
            angle_path,
            site=site,
        )


def _convert_camera_pixels(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Pixels.
    if bundle.has("telescope.camera.pixels.layout"):
        out.put_file(
            "camera_pixel_layout",
            bundle_table_text(bundle, "telescope.camera.pixels.layout"),
            bundle,
            "telescope.camera.pixels.layout",
            site=site,
        )
    if bundle.has("telescope.camera.pixels.types"):
        out.put(
            "camera_pixel_types",
            _pixel_types(bundle),
            bundle,
            "telescope.camera.pixels.types",
            site=site,
        )
    if bundle.has("telescope.camera.pixels.count"):
        out.put(
            "camera_pixels",
            bundle.value("telescope.camera.pixels.count")["value"],
            bundle,
            "telescope.camera.pixels.count",
            site=site,
        )
    if bundle.has("telescope.camera.pixels.rotation"):
        out.put(
            "camera_rotate",
            quantity_value(bundle.value("telescope.camera.pixels.rotation"), "deg"),
            bundle,
            "telescope.camera.pixels.rotation",
            site=site,
        )
    lightguide = "telescope.camera.pixels.lightguide_response"
    if bundle.has(f"{lightguide}.incidence_angle"):
        out.put_file(
            "lightguide_efficiency_vs_incidence_angle",
            bundle_table_text(bundle, f"{lightguide}.incidence_angle"),
            bundle,
            f"{lightguide}.incidence_angle",
            site=site,
        )
    if bundle.has(f"{lightguide}.wavelength"):
        out.put_file(
            "lightguide_efficiency_vs_wavelength",
            bundle_table_text(bundle, f"{lightguide}.wavelength"),
            bundle,
            f"{lightguide}.wavelength",
            site=site,
        )


def _convert_camera_readout(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Digitiser and readout.
    if bundle.has("telescope.camera.digitiser.channels_per_chip"):
        out.put(
            "channels_per_chip",
            bundle.value("telescope.camera.digitiser.channels_per_chip")["value"],
            bundle,
            "telescope.camera.digitiser.channels_per_chip",
            site=site,
        )
    if bundle.has("telescope.camera.digitiser.sampling_rate"):
        out.put(
            "fadc_mhz",
            quantity_value(bundle.value("telescope.camera.digitiser.sampling_rate"), "MHz"),
            bundle,
            "telescope.camera.digitiser.sampling_rate",
            site=site,
        )
    if bundle.has("telescope.camera.readout.window"):
        window = bundle.value("telescope.camera.readout.window")
        path = "telescope.camera.readout.window"
        out.put("fadc_sum_bins", window["bins"]["value"], bundle, path, site=site)
        out.put("fadc_sum_offset", window["offset"]["value"], bundle, path, site=site)
    if bundle.has("telescope.camera.readout.long_window"):
        window = bundle.value("telescope.camera.readout.long_window")
        path = "telescope.camera.readout.long_window"
        bins = 0 if window.get("enabled") is False else window["bins"]["value"]
        out.put("fadc_long_sum_bins", bins, bundle, path, site=site)
        out.put(
            "fadc_long_sum_offset",
            0 if bins == 0 else window["offset"]["value"],
            bundle,
            path,
            site=site,
        )
    if bundle.has("telescope.camera.readout.long_event_threshold"):
        threshold = bundle.value("telescope.camera.readout.long_event_threshold")
        path = "telescope.camera.readout.long_event_threshold"
        count = (
            0
            if threshold.get("enabled") is False
            else threshold["minimum_triggered_groups"]["value"]
        )
        out.put("fadc_long_event_threshold", count, bundle, path, site=site)


def _convert_camera_signal_chain(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Signal chain (per gain channel).
    gain_channels = bundle.value("telescope.camera.signal_chain.gain_channels")
    if gain_channels is not None:
        out.put(
            "num_gains",
            len(gain_channels),
            bundle,
            "telescope.camera.signal_chain.gain_channels",
            site=site,
        )
    _convert_channels(bundle, out, site, gain_channels)

    if bundle.has("telescope.camera.signal_chain.coupling"):
        out.put(
            "fadc_ac_coupled",
            bundle.value("telescope.camera.signal_chain.coupling")["value"],
            bundle,
            "telescope.camera.signal_chain.coupling",
            site=site,
        )
    if bundle.has("telescope.camera.signal_chain.photon_delay"):
        out.put(
            "photon_delay",
            quantity_value(bundle.value("telescope.camera.signal_chain.photon_delay"), "ns"),
            bundle,
            "telescope.camera.signal_chain.photon_delay",
            site=site,
        )
    if bundle.has("telescope.camera.signal_chain.gain_correlation"):
        out.put(
            "hg_lg_variation",
            bundle.value("telescope.camera.signal_chain.gain_correlation")["value"],
            bundle,
            "telescope.camera.signal_chain.gain_correlation",
            site=site,
        )
    if bundle.has("telescope.camera.signal_chain.pulse_shape"):
        out.put_file(
            "fadc_pulse_shape",
            bundle_table_text(bundle, "telescope.camera.signal_chain.pulse_shape"),
            bundle,
            "telescope.camera.signal_chain.pulse_shape",
            site=site,
        )
    if bundle.has("telescope.camera.signal_chain.transit_time_compensation"):
        compensation = bundle.value("telescope.camera.signal_chain.transit_time_compensation")
        path = "telescope.camera.signal_chain.transit_time_compensation"
        out.put(
            "transit_time_compensate_error",
            quantity_value(compensation["error"], "ns"),
            bundle,
            path,
            site=site,
        )
        out.put(
            "transit_time_compensate_step",
            quantity_value(compensation["step"], "ns"),
            bundle,
            path,
            site=site,
        )

    _convert_trigger(bundle, out, site)
    _convert_photodetector(bundle, out, site)
    _convert_night_sky(bundle, out, site)


def _pixel_types(bundle):
    """Canonical pixel types to sim_telarray rows (cm sizes, shape codes, pmt_type 0)."""
    return [_pixel_type_row(row) for row in bundle.value("telescope.camera.pixels.types")["value"]]


def _pixel_type_row(row):
    """sim_telarray row of one canonical pixel type (pmt_type 0)."""
    sim_telarray = {}
    for key, node in row.items():
        if key in ("cathode_diameter", "funnel_diameter", "funnel_depth"):
            sim_telarray[f"{key}_cm"] = quantity_value(node, "cm")
        elif key in ("cathode_shape", "funnel_shape"):
            sim_telarray[key] = shape_code_from_node(node)
        elif key == "lightguide_response":
            sim_telarray.update(_lightguide_parameters(node))
        else:
            sim_telarray[key] = node
    sim_telarray["pmt_type"] = 0
    return sim_telarray


def _lightguide_parameters(node):
    """sim_telarray names of the lightguide efficiency tables present in a response record."""
    parameters = {}
    if "incidence_angle" in node:
        parameters["lightguide_angle_parameter"] = "lightguide_efficiency_vs_incidence_angle"
    if "wavelength" in node:
        parameters["lightguide_wavelength_parameter"] = "lightguide_efficiency_vs_wavelength"
    return parameters


def _gain_channel_names(gain_channels):
    """Return the gain channels of the camera (a single-gain camera has no low gain)."""
    if gain_channels is None or "low_gain" in gain_channels:
        return ["high_gain", "low_gain"]
    return ["high_gain"]


def _channel_node(bundle, path, channel_name):
    """Return the record of one gain channel, or None when the record is absent."""
    return bundle.value(path, {}).get("channels", {}).get(channel_name)


def _put_channel_quantity(bundle, out, site, path, name, channel_name, target_unit):
    """Write one per-channel quantity when the channel record exists."""
    node = _channel_node(bundle, path, channel_name)
    if node is not None:
        out.put(name, quantity_value(node, target_unit), bundle, path, site=site)


def _convert_channel_sensitivity(bundle, out, site, channel_name, prefix):
    """Gain and its variation for one gain channel."""
    path = "telescope.camera.signal_chain.sensitivity"
    node = _channel_node(bundle, path, channel_name)
    if node is None:
        return
    out.put(f"{prefix}sensitivity", node["value"], bundle, path, site=site)
    variations = node.get("variations", [])
    if variations:
        out.put(
            f"{prefix}var_sensitivity",
            variations[0]["distribution"]["sigma"],
            bundle,
            path,
            site=site,
        )


def _convert_channel_sum_limit(bundle, out, site, channel_name, prefix):
    """Sum saturation limit of one gain channel (null means no additional limit)."""
    path = "telescope.camera.readout.sum_saturation"
    node = _channel_node(bundle, path, channel_name)
    if node is None or _inherits_high_gain(bundle, path, channel_name):
        return
    limit = node.get("value")
    out.put(f"{prefix}max_sum", 16777215 if limit is None else limit, bundle, path, site=site)


def _convert_channels(bundle, out, site, gain_channels):
    """Named gain channels to the sim_telarray fadc_* and fadc_lg_* records."""
    for channel_name in _gain_channel_names(gain_channels):
        prefix = "fadc_" if channel_name == "high_gain" else "fadc_lg_"
        _put_channel_quantity(
            bundle,
            out,
            site,
            "telescope.camera.signal_chain.amplitude",
            f"{prefix}amplitude",
            channel_name,
            "ct",
        )
        _put_channel_quantity(
            bundle,
            out,
            site,
            "telescope.camera.signal_chain.noise",
            f"{prefix}noise",
            channel_name,
            "ct",
        )
        _put_channel_quantity(
            bundle,
            out,
            site,
            "telescope.camera.signal_chain.saturation",
            f"{prefix}max_signal",
            channel_name,
            None,
        )
        _convert_channel_sensitivity(bundle, out, site, channel_name, prefix)
        if bundle.has("telescope.camera.signal_chain.pedestal"):
            _convert_pedestal(
                bundle, out, site, channel_name, prefix, "telescope.camera.signal_chain.pedestal"
            )
        _convert_channel_sum_limit(bundle, out, site, channel_name, prefix)


def _inherits_high_gain(bundle, path, channel_name):
    """Return whether a low-gain channel equals the high-gain channel (sim_telarray inheritance)."""
    if channel_name != "low_gain":
        return False
    channels = bundle.value(path)["channels"]
    return channels.get("low_gain") == channels.get("high_gain")


def _absolute_gaussian_sigma(variation, path, what):
    """Return the sigma of an absolute Gaussian variation; reject anything else."""
    distribution = variation["distribution"]
    if distribution["type"] != "gaussian" or variation["relative"]:
        raise ModelExportError(f"{path}: sim_telarray supports only an absolute gaussian {what}")
    return distribution["sigma"]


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


def _convert_pedestal(bundle, out, site, channel_name, prefix, path):
    """Pedestal nominal, variations, calibration errors and compensation.

    Raises ModelExportError for variations sim_telarray cannot represent, including two
    variations that would map to the same sim_telarray parameter.
    """
    node = bundle.value(path)["channels"].get(channel_name)
    if node is None:
        return
    if "nominal" in node:
        out.put(f"{prefix}pedestal", quantity_value(node["nominal"], "ct"), bundle, path, site=site)
    written = set()
    for variation in node.get("variations", []):
        target = _pedestal_variation_target(variation, path)
        if target in written:
            raise ModelExportError(f"{path}: more than one variation maps to {prefix}{target}")
        written.add(target)
        sigma = _absolute_gaussian_sigma(variation, path, "pedestal variation")
        out.put(f"{prefix}{target}", sigma, bundle, path, site=site)
    errors = node.get("calibration_errors", [])
    if len(errors) > 1:
        raise ModelExportError(f"{path}: sim_telarray supports one pedestal calibration error")
    for error in errors:
        if error["scope"] != "channel":
            raise ModelExportError(f"{path}: pedestal calibration error must have scope 'channel'")
        sigma = _absolute_gaussian_sigma(error, path, "pedestal calibration error")
        out.put(f"{prefix}err_pedestal", sigma, bundle, path, site=site)
    compensation = node.get("compensation", {"mode": "disabled"})
    compensate_name = f"{prefix}compensate_pedestal"
    error_name = f"{prefix}err_compensate_pedestal"
    if compensation["mode"] == "disabled":
        out.put(compensate_name, -1, bundle, path, site=site)
        out.put(error_name, -1.0 if channel_name == "low_gain" else 0.0, bundle, path, site=site)
    else:
        out.put(
            compensate_name, quantity_value(compensation["target"], "ct"), bundle, path, site=site
        )
        uncertainty = compensation.get("uncertainty")
        out.put(
            error_name,
            (
                _absolute_gaussian_sigma(uncertainty, path, "compensation uncertainty")
                if uncertainty
                else -1.0
            ),
            bundle,
            path,
            site=site,
        )


def _put_optional_table(out, bundle, name, path, site):
    """Write a table-valued file parameter, or a null file parameter."""
    value = bundle.value(path)
    inline = value.get("value") if isinstance(value, dict) else None
    if isinstance(value, dict) and (
        "table" in value or (isinstance(inline, dict) and "columns" in inline)
    ):
        out.put_file(name, bundle_table_text(bundle, path), bundle, path, site=site)
    else:
        out.put(name, None, bundle, path, site=site)
        out.parameters[name]["file"] = True


def _convert_trigger(bundle, out, site):
    """Trigger algorithm, branches, groups and members."""
    algorithm = bundle.value("telescope.camera.trigger.algorithm")
    if algorithm is not None:
        out.put(
            "default_trigger",
            TRIGGER_TYPE_NAMES[algorithm["selected"]],
            bundle,
            "telescope.camera.trigger.algorithm",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.default_multiplicity"):
        out.put(
            "trigger_pixels",
            bundle.value("telescope.camera.trigger.default_multiplicity")["value"],
            bundle,
            "telescope.camera.trigger.default_multiplicity",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.current_limit"):
        out.put(
            "trigger_current_limit",
            quantity_value(bundle.value("telescope.camera.trigger.current_limit"), "uA"),
            bundle,
            "telescope.camera.trigger.current_limit",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.delay_compensation"):
        path = "telescope.camera.trigger.delay_compensation"
        delay = bundle.value(path)
        out.put(
            "trigger_delay_compensation",
            [
                quantity_value(delay["majority"], "ns"),
                quantity_value(delay["analog_sum"], "ns"),
                quantity_value(delay["digital_sum"], "ns"),
                0.0,
            ],
            bundle,
            path,
            site=site,
        )
    if bundle.has("telescope.camera.trigger.pixel_time_step"):
        out.put(
            "pixeltrg_time_step",
            quantity_value(bundle.value("telescope.camera.trigger.pixel_time_step"), "ns"),
            bundle,
            "telescope.camera.trigger.pixel_time_step",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.sector_output.minimum_signal_sum"):
        out.put(
            "teltrig_min_sigsum",
            quantity_value(
                bundle.value("telescope.camera.trigger.sector_output.minimum_signal_sum"), "mV ns"
            ),
            bundle,
            "telescope.camera.trigger.sector_output.minimum_signal_sum",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.sector_output.minimum_time"):
        out.put(
            "teltrig_min_time",
            quantity_value(
                bundle.value("telescope.camera.trigger.sector_output.minimum_time"), "ns"
            ),
            bundle,
            "telescope.camera.trigger.sector_output.minimum_time",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.stereo.random_mono_fraction"):
        out.put(
            "random_mono_probability",
            bundle.value("telescope.camera.trigger.stereo.random_mono_fraction")["value"],
            bundle,
            "telescope.camera.trigger.stereo.random_mono_fraction",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.stereo.muon_threshold"):
        path = "telescope.camera.trigger.stereo.muon_threshold"
        threshold = bundle.value(path)
        if threshold.get("enabled") is False:
            groups, regions = 0, 0
        else:
            groups = threshold["minimum_triggered_groups"]["value"]
            regions = threshold.get("minimum_triggered_regions", {}).get("value", 0)
        out.put("muon_mono_threshold", [groups, regions], bundle, path, site=site)
    _convert_trigger_groups(bundle, out, site)


def _convert_trigger_groups(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    if bundle.has("telescope.camera.trigger.groups"):
        out.put_file(
            "camera_trigger_groups",
            trigger_groups_table(bundle_table_text(bundle, "telescope.camera.trigger.groups")),
            bundle,
            "telescope.camera.trigger.groups",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.members"):
        out.put_file(
            "camera_trigger_members",
            trigger_members_table(bundle_table_text(bundle, "telescope.camera.trigger.members")),
            bundle,
            "telescope.camera.trigger.members",
            site=site,
        )

    _convert_trigger_analog_sum(bundle, out, site)
    _convert_trigger_digital_sum(bundle, out, site)
    _convert_trigger_majority(bundle, out, site)
    _convert_trigger_pixel_signal(bundle, out, site)


def _convert_trigger_analog_sum(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Analog sum.
    asum = "telescope.camera.trigger.analog_sum"
    for field, name, target in (
        ("clipping", "asum_clipping", "mV"),
        ("offset", "asum_offset", "ns"),
        ("threshold", "asum_threshold", "mV"),
    ):
        if bundle.has(f"{asum}.{field}"):
            out.put(
                name,
                quantity_value(bundle.value(f"{asum}.{field}"), target),
                bundle,
                f"{asum}.{field}",
                site=site,
            )
    if bundle.has(f"{asum}.shaping"):
        _put_optional_table(out, bundle, "asum_shaping", f"{asum}.shaping", site)


def _convert_trigger_digital_sum(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Digital sum.
    dsum = "telescope.camera.trigger.digital_sum"
    dsum_names = {
        "clipping": "dsum_clipping",
        "input_threshold": "dsum_ignore_below",
        "offset": "dsum_offset",
        "pedestal_subtraction": "dsum_pedsub",
        "pre_clipping": "dsum_pre_clipping",
        "presummation_limit": "dsum_presum_max",
        "presummation_shift": "dsum_presum_shift",
        "shaping_normalisation": "dsum_shaping_renormalize",
        "threshold": "dsum_threshold",
    }
    for field, name in dsum_names.items():
        if bundle.has(f"{dsum}.{field}"):
            node = bundle.value(f"{dsum}.{field}")
            if isinstance(node, dict) and "value" in node:
                value = quantity_value(
                    node,
                    SIM_TELARRAY[name][1] if isinstance(SIM_TELARRAY[name][1], str) else None,
                )
            else:
                value = node
            out.put(name, value, bundle, f"{dsum}.{field}", site=site)
    if bundle.has(f"{dsum}.prescale"):
        prescale = bundle.value(f"{dsum}.prescale")
        out.put(
            "dsum_prescale",
            [prescale["multiplier"]["value"], prescale["divisor"]["value"]],
            bundle,
            f"{dsum}.prescale",
            site=site,
        )
    if bundle.has(f"{dsum}.zero_clipping"):
        out.put(
            "dsum_zero_clip",
            ZERO_CLIPPING_CODES[bundle.value(f"{dsum}.zero_clipping")["value"]],
            bundle,
            f"{dsum}.zero_clipping",
            site=site,
        )
    if bundle.has(f"{dsum}.shaping"):
        _put_optional_table(out, bundle, "dsum_shaping", f"{dsum}.shaping", site)


def _convert_trigger_majority(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Majority (discriminator) branch.
    majority = "telescope.camera.trigger.majority"
    for field, name, target in (
        ("fall_time", "discriminator_fall_time", "ns"),
        ("rise_time", "discriminator_rise_time", "ns"),
        ("hysteresis", "discriminator_hysteresis", "mV"),
        ("threshold", "discriminator_threshold", "mV"),
        ("time_over_threshold", "discriminator_time_over_threshold", "ns"),
        ("signal_integral_threshold", "discriminator_sigsum_over_threshold", "mV ns"),
        ("output_amplitude", "discriminator_output_amplitude", "mV"),
        ("threshold_scaling", "discriminator_scale_threshold", None),
        ("multiplicity_offset", "multiplicity_offset", None),
    ):
        if bundle.has(f"{majority}.{field}"):
            out.put(
                name,
                quantity_value(bundle.value(f"{majority}.{field}"), target),
                bundle,
                f"{majority}.{field}",
                site=site,
            )
    if bundle.has(f"{majority}.gate_length"):
        node = bundle.value(f"{majority}.gate_length")
        sign = -1.0 if node.get("strict") else 1.0
        out.put(
            "discriminator_gate_length",
            sign * quantity_value(node, "ns"),
            bundle,
            f"{majority}.gate_length",
            site=site,
        )
    for field, name, target in (
        ("gate_length", "discriminator_var_gate_length", "ns"),
        ("signal_integral_threshold", "discriminator_var_sigsum_over_threshold", "mV ns"),
        ("threshold", "discriminator_var_threshold", "mV"),
        ("time_over_threshold", "discriminator_var_time_over_threshold", "ns"),
    ):
        path = f"{majority}.{field}"
        if bundle.has(path):
            for variation in bundle.value(path).get("variations", []):
                out.put(name, variation["distribution"]["sigma"], bundle, path, site=site)
    output_path = f"{majority}.output_amplitude"
    if bundle.has(output_path):
        for variation in bundle.value(output_path).get("variations", []):
            out.put(
                "discriminator_output_var_percent",
                100.0 * variation["distribution"]["sigma"],
                bundle,
                output_path,
                site=site,
            )


def _convert_trigger_pixel_signal(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    # Pixel-trigger inputs (not used by digital-sum triggers).
    if bundle.has("telescope.camera.trigger.pixel_signal.coupling"):
        out.put(
            "disc_ac_coupled",
            bundle.value("telescope.camera.trigger.pixel_signal.coupling")["value"],
            bundle,
            "telescope.camera.trigger.pixel_signal.coupling",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.pixel_signal.amplitude"):
        out.put(
            "discriminator_amplitude",
            quantity_value(bundle.value("telescope.camera.trigger.pixel_signal.amplitude"), "mV"),
            bundle,
            "telescope.camera.trigger.pixel_signal.amplitude",
            site=site,
        )
    if bundle.has("telescope.camera.trigger.pixel_signal.pulse_shape"):
        out.put_file(
            "discriminator_pulse_shape",
            bundle_table_text(bundle, "telescope.camera.trigger.pixel_signal.pulse_shape"),
            bundle,
            "telescope.camera.trigger.pixel_signal.pulse_shape",
            site=site,
        )


def _convert_photodetector(bundle, out, site):
    """Photodetector efficiency, gain, timing and PMT/SiPM records."""
    _convert_quantum_efficiency(bundle, out, site)
    if bundle.has("telescope.camera.photodetector.single_pe_response"):
        out.put_file(
            "pm_photoelectron_spectrum",
            bundle_table_text(bundle, "telescope.camera.photodetector.single_pe_response"),
            bundle,
            "telescope.camera.photodetector.single_pe_response",
            site=site,
        )
    _convert_photodetector_gain(bundle, out, site)
    _convert_equalisation(bundle, out, site)
    if bundle.has("telescope.camera.photodetector.collection_efficiency"):
        out.put(
            "pm_collection_efficiency",
            bundle.value("telescope.camera.photodetector.collection_efficiency")["value"],
            bundle,
            "telescope.camera.photodetector.collection_efficiency",
            site=site,
        )
    if bundle.has("telescope.camera.photodetector.pmt.gain_voltage_response"):
        out.put(
            "pm_gain_index",
            bundle.value("telescope.camera.photodetector.pmt.gain_voltage_response")["value"],
            bundle,
            "telescope.camera.photodetector.pmt.gain_voltage_response",
            site=site,
        )
    _convert_photodetector_pmt(bundle, out, site)


def _convert_quantum_efficiency(bundle, out, site):
    """Quantum efficiency table and its channel-scope variation."""
    if not bundle.has("telescope.camera.photodetector.detection_efficiency"):
        return
    path = "telescope.camera.photodetector.detection_efficiency"
    node = bundle.value(path)
    out.put_file("quantum_efficiency", bundle_table_text(bundle, path), bundle, path, site=site)
    for variation in node.get("variations", []):
        if variation["scope"] == "channel":
            out.put("qe_variation", variation["distribution"]["sigma"], bundle, path, site=site)


def _convert_photodetector_gain(bundle, out, site):
    """Average gain and its variations."""
    if not bundle.has("telescope.camera.photodetector.gain"):
        return
    path = "telescope.camera.photodetector.gain"
    node = _gain_node(bundle.value(path))
    if "value" in node:
        out.put("pm_average_gain", node["value"], bundle, path, site=site)
    for variation in node.get("variations", []):
        out.put("gain_variation", variation["distribution"]["sigma"], bundle, path, site=site)


def _convert_equalisation(bundle, out, site):
    """Flat-fielding equalisation; adjust_gain is written only when the model record has it."""
    if not bundle.has("telescope.camera.photodetector.equalisation"):
        return
    path = "telescope.camera.photodetector.equalisation"
    equalisation = bundle.value(path)
    if "adjust_gain" in equalisation:
        out.put(
            "adjust_gain",
            quantity_value(equalisation["adjust_gain"], "dimensionless"),
            bundle,
            path,
            site=site,
        )
    out.put("flatfielding", equalisation["flatfielding"], bundle, path, site=site)


def _convert_photodetector_pmt(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    if bundle.has("telescope.camera.photodetector.pmt.transit_time"):
        _convert_pmt_transit_time(bundle, out, site)
    if bundle.has("telescope.camera.photodetector.sipm.cell_count"):
        out.put(
            "pixel_cells",
            bundle.value("telescope.camera.photodetector.sipm.cell_count")["value"],
            bundle,
            "telescope.camera.photodetector.sipm.cell_count",
            site=site,
        )
    if bundle.has("telescope.camera.photodetector.nsb_gain_drop.scale"):
        out.put(
            "nsb_gain_drop_scale",
            quantity_value(
                bundle.value("telescope.camera.photodetector.nsb_gain_drop.scale"), "GHz"
            ),
            bundle,
            "telescope.camera.photodetector.nsb_gain_drop.scale",
            site=site,
        )
    if bundle.has("telescope.camera.photodetector.timing"):
        _convert_timing(bundle, out, site)


def _convert_pmt_transit_time(bundle, out, site):
    """PMT transit time (nominal total, cathode-to-first-dynode, voltages) and voltage variation."""
    path = "telescope.camera.photodetector.pmt.transit_time"
    transit = bundle.value(path)
    nominal = transit["nominal"]
    total = quantity_value(nominal["total"], "ns")
    first = (
        quantity_value(nominal.get("cathode_to_first_dynode"), "ns")
        if "cathode_to_first_dynode" in nominal
        else 0.0
    )
    voltage, total_voltage = _pmt_transit_voltages(nominal)
    out.put("pm_transit_time", [total, first, voltage, total_voltage], bundle, path, site=site)
    if "voltage_variation" in transit:
        out.put(
            "pm_voltage_variation",
            transit["voltage_variation"]["value"],
            bundle,
            path,
            site=site,
        )


def _pmt_transit_voltages(nominal):
    """First-dynode voltage and total voltage of a nominal transit time (0.0 when absent)."""
    if "first_dynode_voltage_fraction" in nominal:
        return nominal["first_dynode_voltage_fraction"]["value"], 0.0
    voltage = (
        quantity_value(nominal.get("first_dynode_voltage"), "V")
        if "first_dynode_voltage" in nominal
        else 0.0
    )
    total_voltage = (
        quantity_value(nominal.get("total_voltage"), "V") if "total_voltage" in nominal else 0.0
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


def _convert_timing(bundle, out, site):
    path = "telescope.camera.photodetector.timing"
    timing = bundle.value(path)
    out.put(
        "transit_time_error",
        quantity_value(timing["measurement_error"], "ns"),
        bundle,
        path,
        site=site,
    )
    out.put(
        "transit_time_calib_error",
        quantity_value(timing["calibration_error"], "ns"),
        bundle,
        path,
        site=site,
    )
    for variation in timing.get("variations", []):
        sigma = variation["distribution"]["sigma"]
        if variation["scope"] == "photon":
            out.put("transit_time_jitter", sigma, bundle, path, site=site)
        else:
            out.put("transit_time_random", sigma, bundle, path, site=site)


def _convert_night_sky(bundle, out, site):
    if bundle.has("telescope.camera.night_sky.pixel_rate"):
        path = "telescope.camera.night_sky.pixel_rate"
        rate = bundle.value(path)
        pixels = bundle.value("telescope.camera.pixels.count")["value"]
        out.put(
            "nsb_pixel_rate", [quantity_value(rate, "GHz")] * int(pixels), bundle, path, site=site
        )
    if bundle.has("telescope.camera.night_sky.off_axis_response"):
        path = "telescope.camera.night_sky.off_axis_response"
        response = bundle.value(path)
        if response["function"] == "none":
            values = [0, 0, 0, 0, 0]
        else:
            values = [
                1,
                response["amplitude"]["value"],
                quantity_value(response["reference_radius"], "cm"),
                response["power"]["value"],
                outer_exponent(response["outer_power"]["value"]),
            ]
        out.put("nsb_offaxis", values, bundle, path, site=site)


def outer_exponent(value):
    """sim_telarray outer exponent: 0 or missing means 1 (sim_config.c), written as 0 for 1."""
    return 0.0 if math.isclose(value, 1.0) else value
