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
    field_value,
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
    # Body and entrance optics.
    if bundle.has("telescope.camera.body"):
        path = "telescope.camera.body"
        body = bundle.value(path)
        out.put("camera_body_diameter", quantity_value(body["diameter"], "cm"), bundle, path)
        out.put("camera_body_shape", shape_code_from_node(body["shape"]), bundle, path)
        out.put("camera_depth", quantity_value(body["depth"], "cm"), bundle, path)
    _convert_camera_window(bundle, out)
    if bundle.has("telescope.camera.entrance.transmission"):
        out.put(
            "camera_transmission",
            bundle.value("telescope.camera.entrance.transmission")["value"],
            bundle,
            "telescope.camera.entrance.transmission",
        )
    if bundle.has("telescope.camera.entrance.degradation"):
        degradation = bundle.value("telescope.camera.entrance.degradation")
        path = "telescope.camera.entrance.degradation"
        out.put("camera_degraded_efficiency", raw_value(degradation["factor"]), bundle, path)
        put_degradation_map(out, bundle, path, "camera_degraded_map")

    _convert_camera_pixels(bundle, out)
    _convert_camera_readout(bundle, out)
    _convert_camera_signal_chain(bundle, out)


def _convert_camera_window(bundle, out):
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
        out.put_file("camera_filter", bundle_table_text(bundle, filter_path), bundle, filter_path)
    angle_path = "telescope.camera.entrance.window.filter.incidence_angle"
    if bundle.has(angle_path):
        out.put_file(
            "camera_filter_photon_incident_angle",
            bundle_table_text(bundle, angle_path),
            bundle,
            angle_path,
        )


def _convert_camera_pixels(bundle, out):
    """sim_telarray entries of one section of the model record."""
    # Pixels.
    if bundle.has("telescope.camera.pixels.layout"):
        out.put_file(
            "camera_pixel_layout",
            bundle_table_text(bundle, "telescope.camera.pixels.layout"),
            bundle,
            "telescope.camera.pixels.layout",
        )
    if bundle.has("telescope.camera.pixels.types"):
        out.put(
            "camera_pixel_types",
            _pixel_types(bundle),
            bundle,
            "telescope.camera.pixels.types",
        )
    if bundle.has("telescope.camera.pixels.count"):
        out.put(
            "camera_pixels",
            bundle.value("telescope.camera.pixels.count")["value"],
            bundle,
            "telescope.camera.pixels.count",
        )
    if bundle.has("telescope.camera.pixels.rotation"):
        out.put(
            "camera_rotate",
            quantity_value(bundle.value("telescope.camera.pixels.rotation"), "deg"),
            bundle,
            "telescope.camera.pixels.rotation",
        )
    lightguide = "telescope.camera.pixels.lightguide_response"
    if bundle.has(f"{lightguide}.incidence_angle"):
        out.put_file(
            "lightguide_efficiency_vs_incidence_angle",
            bundle_table_text(bundle, f"{lightguide}.incidence_angle"),
            bundle,
            f"{lightguide}.incidence_angle",
        )
    if bundle.has(f"{lightguide}.wavelength"):
        out.put_file(
            "lightguide_efficiency_vs_wavelength",
            bundle_table_text(bundle, f"{lightguide}.wavelength"),
            bundle,
            f"{lightguide}.wavelength",
        )


def _convert_camera_readout(bundle, out):
    """sim_telarray entries of one section of the model record."""
    # Digitiser and readout.
    if bundle.has("telescope.camera.digitiser.channels_per_chip"):
        out.put(
            "channels_per_chip",
            bundle.value("telescope.camera.digitiser.channels_per_chip")["value"],
            bundle,
            "telescope.camera.digitiser.channels_per_chip",
        )
    if bundle.has("telescope.camera.digitiser.sampling_rate"):
        out.put(
            "fadc_mhz",
            quantity_value(bundle.value("telescope.camera.digitiser.sampling_rate"), "MHz"),
            bundle,
            "telescope.camera.digitiser.sampling_rate",
        )
    if bundle.has("telescope.camera.readout.window"):
        window = bundle.value("telescope.camera.readout.window")
        path = "telescope.camera.readout.window"
        out.put("fadc_sum_bins", window["bins"]["value"], bundle, path)
        out.put("fadc_sum_offset", window["offset"]["value"], bundle, path)
    if bundle.has("telescope.camera.readout.long_window"):
        window = bundle.value("telescope.camera.readout.long_window")
        path = "telescope.camera.readout.long_window"
        bins = 0 if window.get("enabled") is False else window["bins"]["value"]
        out.put("fadc_long_sum_bins", bins, bundle, path)
        out.put(
            "fadc_long_sum_offset",
            0 if bins == 0 else window["offset"]["value"],
            bundle,
            path,
        )
    if bundle.has("telescope.camera.readout.long_event_threshold"):
        threshold = bundle.value("telescope.camera.readout.long_event_threshold")
        path = "telescope.camera.readout.long_event_threshold"
        count = (
            0
            if threshold.get("enabled") is False
            else threshold["minimum_triggered_groups"]["value"]
        )
        out.put("fadc_long_event_threshold", count, bundle, path)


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

    if bundle.has("telescope.camera.signal_chain.coupling"):
        out.put(
            "fadc_ac_coupled",
            bundle.value("telescope.camera.signal_chain.coupling")["value"],
            bundle,
            "telescope.camera.signal_chain.coupling",
        )
    if bundle.has("telescope.camera.signal_chain.photon_delay"):
        out.put(
            "photon_delay",
            quantity_value(bundle.value("telescope.camera.signal_chain.photon_delay"), "ns"),
            bundle,
            "telescope.camera.signal_chain.photon_delay",
        )
    if bundle.has("telescope.camera.signal_chain.gain_correlation"):
        out.put(
            "hg_lg_variation",
            bundle.value("telescope.camera.signal_chain.gain_correlation")["value"],
            bundle,
            "telescope.camera.signal_chain.gain_correlation",
        )
    if bundle.has("telescope.camera.signal_chain.pulse_shape"):
        out.put_file(
            "fadc_pulse_shape",
            bundle_table_text(bundle, "telescope.camera.signal_chain.pulse_shape"),
            bundle,
            "telescope.camera.signal_chain.pulse_shape",
        )
    if bundle.has("telescope.camera.signal_chain.transit_time_compensation"):
        compensation = bundle.value("telescope.camera.signal_chain.transit_time_compensation")
        path = "telescope.camera.signal_chain.transit_time_compensation"
        out.put(
            "transit_time_compensate_error",
            quantity_value(compensation["error"], "ns"),
            bundle,
            path,
        )
        out.put(
            "transit_time_compensate_step",
            quantity_value(compensation["step"], "ns"),
            bundle,
            path,
        )

    _convert_trigger(bundle, out)
    _convert_photodetector(bundle, out)
    _convert_night_sky(bundle, out)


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


def _put_channel_quantity(bundle, out, path, name, channel_name, target_unit):
    """Write one per-channel quantity when the channel record exists."""
    node = _channel_node(bundle, path, channel_name)
    if node is not None:
        out.put(name, quantity_value(node, target_unit), bundle, path)


def _convert_channel_sensitivity(bundle, out, channel_name, prefix):
    """Gain and its variation for one gain channel."""
    path = "telescope.camera.signal_chain.sensitivity"
    node = _channel_node(bundle, path, channel_name)
    if node is None:
        return
    out.put(f"{prefix}sensitivity", node["value"], bundle, path)
    variations = node.get("variations", [])
    if variations:
        out.put(
            f"{prefix}var_sensitivity",
            _variation_sigma(variations[0], node, f"{prefix}var_sensitivity"),
            bundle,
            path,
        )


def _convert_channel_sum_limit(bundle, out, channel_name, prefix):
    """Sum saturation limit of one gain channel (null means no additional limit)."""
    path = "telescope.camera.readout.sum_saturation"
    node = _channel_node(bundle, path, channel_name)
    if node is None or _inherits_high_gain(bundle, path, channel_name):
        return
    limit = node.get("value")
    out.put(f"{prefix}max_sum", 16777215 if limit is None else limit, bundle, path)


def _convert_channels(bundle, out, gain_channels):
    """Named gain channels to the sim_telarray fadc_* and fadc_lg_* records."""
    for channel_name in _gain_channel_names(gain_channels):
        prefix = "fadc_" if channel_name == "high_gain" else "fadc_lg_"
        _put_channel_quantity(
            bundle,
            out,
            "telescope.camera.signal_chain.amplitude",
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
        _convert_channel_sensitivity(bundle, out, channel_name, prefix)
        if bundle.has("telescope.camera.signal_chain.pedestal"):
            _convert_pedestal(
                bundle, out, channel_name, prefix, "telescope.camera.signal_chain.pedestal"
            )
        _convert_channel_sum_limit(bundle, out, channel_name, prefix)


def _inherits_high_gain(bundle, path, channel_name):
    """Return whether a low-gain channel equals the high-gain channel (sim_telarray inheritance)."""
    if channel_name != "low_gain":
        return False
    channels = bundle.value(path)["channels"]
    return channels.get("low_gain") == channels.get("high_gain")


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


def _put_optional_table(out, bundle, name, path, field):
    """Write the table at a dotted field of a record, or a null field as a file parameter."""
    if field_value(bundle.value(path), field) is None:
        out.put(name, None, bundle, path)
        out.parameters[name]["file"] = True
    else:
        out.put_file(
            name,
            bundle_table_text(bundle, path, field),
            bundle,
            path,
            field=field,
        )


def _convert_trigger(bundle, out):
    """Trigger algorithm, branches, groups and members."""
    algorithm = bundle.value("telescope.camera.trigger.algorithm")
    if algorithm is not None:
        out.put(
            "default_trigger",
            TRIGGER_TYPE_NAMES[algorithm["selected"]],
            bundle,
            "telescope.camera.trigger.algorithm",
        )
    if bundle.has("telescope.camera.trigger.group.default_multiplicity"):
        out.put(
            "trigger_pixels",
            bundle.value("telescope.camera.trigger.group.default_multiplicity")["value"],
            bundle,
            "telescope.camera.trigger.group.default_multiplicity",
        )
    if bundle.has("telescope.camera.trigger.pixel.current_limit"):
        out.put(
            "trigger_current_limit",
            quantity_value(bundle.value("telescope.camera.trigger.pixel.current_limit"), "uA"),
            bundle,
            "telescope.camera.trigger.pixel.current_limit",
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
        )
    if bundle.has("telescope.camera.trigger.pixel.time_step"):
        out.put(
            "pixeltrg_time_step",
            quantity_value(bundle.value("telescope.camera.trigger.pixel.time_step"), "ns"),
            bundle,
            "telescope.camera.trigger.pixel.time_step",
        )
    _convert_trigger_sector_output(bundle, out)
    _convert_trigger_stereo(bundle, out)
    _convert_trigger_groups(bundle, out)


def _convert_trigger_sector_output(bundle, out):
    """Sector output thresholds."""
    path = "telescope.camera.trigger.sector_output"
    if not bundle.has(path):
        return
    node = bundle.value(path)
    out.put(
        "teltrig_min_sigsum",
        quantity_value(node["minimum_signal_sum"], "mV ns"),
        bundle,
        path,
    )
    out.put("teltrig_min_time", quantity_value(node["minimum_time"], "ns"), bundle, path)


def _convert_trigger_stereo(bundle, out):
    """Stereo (mono-trigger) fraction and muon threshold."""
    path = "telescope.camera.trigger.stereo"
    if not bundle.has(path):
        return
    node = bundle.value(path)
    out.put(
        "random_mono_probability",
        node["random_mono_fraction"]["value"],
        bundle,
        path,
    )
    threshold = node["muon_threshold"]
    if threshold.get("enabled") is False:
        groups, regions = 0, 0
    else:
        groups = threshold["minimum_triggered_groups"]["value"]
        regions = threshold.get("minimum_triggered_regions", {}).get("value", 0)
    out.put("muon_mono_threshold", [groups, regions], bundle, path)


def _convert_trigger_groups(bundle, out):
    """sim_telarray entries of one section of the model record."""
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

    _convert_trigger_analog_sum(bundle, out)
    _convert_trigger_digital_sum(bundle, out)
    _convert_trigger_majority(bundle, out)
    _convert_trigger_pixel_signal(bundle, out)


def _convert_trigger_analog_sum(bundle, out):
    """Analog-sum trigger settings."""
    path = "telescope.camera.trigger.analog_sum"
    if not bundle.has(path):
        return
    node = bundle.value(path)
    for field, name, target in (
        ("clipping", "asum_clipping", "mV"),
        ("offset", "asum_offset", "ns"),
        ("threshold", "asum_threshold", "mV"),
    ):
        out.put(name, quantity_value(node[field], target), bundle, path)
    _put_optional_table(out, bundle, "asum_shaping", path, "shaping.table")


def _convert_trigger_digital_sum(bundle, out):
    """Digital-sum trigger settings."""
    path = "telescope.camera.trigger.digital_sum"
    if not bundle.has(path):
        return
    node = bundle.value(path)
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
        out.put(name, quantity_value(node[field], sim_telarray_unit(name)), bundle, path)
    prescale = node["prescale"]
    out.put(
        "dsum_prescale",
        [prescale["multiplier"]["value"], prescale["divisor"]["value"]],
        bundle,
        path,
    )
    out.put(
        "dsum_zero_clip",
        ZERO_CLIPPING_CODES[node["zero_clipping"]["value"]],
        bundle,
        path,
    )
    _put_optional_table(out, bundle, "dsum_shaping", path, "shaping.table")


def _convert_trigger_majority(bundle, out):
    """Majority (discriminator) trigger settings."""
    path = "telescope.camera.trigger.majority"
    if not bundle.has(path):
        return
    node = bundle.value(path)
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
        out.put(name, quantity_value(node[field], target), bundle, path)
    gate_length = node["gate_length"]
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
        ("threshold", "discriminator_var_threshold"),
        ("time_over_threshold", "discriminator_var_time_over_threshold"),
    ):
        for variation in node[field].get("variations", []):
            out.put(name, _variation_sigma(variation, node[field], name), bundle, path)
    for variation in node["output_amplitude"].get("variations", []):
        out.put(
            "discriminator_output_var_percent",
            100.0 * variation["distribution"]["sigma"],
            bundle,
            path,
        )


def _convert_trigger_pixel_signal(bundle, out):
    """Pixel-trigger inputs (not used by digital-sum triggers)."""
    path = "telescope.camera.trigger.pixel.signal"
    if not bundle.has(path):
        return
    node = bundle.value(path)
    out.put("disc_ac_coupled", node["coupling"]["value"], bundle, path)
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
    if bundle.has("telescope.camera.photodetector.single_pe_response"):
        out.put_file(
            "pm_photoelectron_spectrum",
            bundle_table_text(bundle, "telescope.camera.photodetector.single_pe_response"),
            bundle,
            "telescope.camera.photodetector.single_pe_response",
        )
    _convert_photodetector_gain(bundle, out)
    _convert_equalisation(bundle, out)
    if bundle.has("telescope.camera.photodetector.collection_efficiency"):
        out.put(
            "pm_collection_efficiency",
            bundle.value("telescope.camera.photodetector.collection_efficiency")["value"],
            bundle,
            "telescope.camera.photodetector.collection_efficiency",
        )
    if bundle.has("telescope.camera.photodetector.pmt.gain_voltage_response"):
        out.put(
            "pm_gain_index",
            bundle.value("telescope.camera.photodetector.pmt.gain_voltage_response")["value"],
            bundle,
            "telescope.camera.photodetector.pmt.gain_voltage_response",
        )
    _convert_photodetector_pmt(bundle, out)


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


def _convert_equalisation(bundle, out):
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
        )
    out.put("flatfielding", equalisation["flatfielding"], bundle, path)


def _convert_photodetector_pmt(bundle, out):
    """sim_telarray entries of one section of the model record."""
    if bundle.has("telescope.camera.photodetector.pmt.transit_time"):
        _convert_pmt_transit_time(bundle, out)
    if bundle.has("telescope.camera.photodetector.sipm.cell_count"):
        out.put(
            "pixel_cells",
            bundle.value("telescope.camera.photodetector.sipm.cell_count")["value"],
            bundle,
            "telescope.camera.photodetector.sipm.cell_count",
        )
    if bundle.has("telescope.camera.photodetector.nsb_gain_drop.scale"):
        out.put(
            "nsb_gain_drop_scale",
            quantity_value(
                bundle.value("telescope.camera.photodetector.nsb_gain_drop.scale"), "GHz"
            ),
            bundle,
            "telescope.camera.photodetector.nsb_gain_drop.scale",
        )
    if bundle.has("telescope.camera.photodetector.timing"):
        _convert_timing(bundle, out)


def _convert_pmt_transit_time(bundle, out):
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
    out.put("pm_transit_time", [total, first, voltage, total_voltage], bundle, path)
    if "voltage_variation" in transit:
        out.put(
            "pm_voltage_variation",
            transit["voltage_variation"]["value"],
            bundle,
            path,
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


def _convert_timing(bundle, out):
    path = "telescope.camera.photodetector.timing"
    timing = bundle.value(path)
    out.put(
        "transit_time_error",
        quantity_value(timing["measurement_error"], "ns"),
        bundle,
        path,
    )
    out.put(
        "transit_time_calib_error",
        quantity_value(timing["calibration_error"], "ns"),
        bundle,
        path,
    )
    for variation in timing.get("variations", []):
        name = "transit_time_jitter" if variation["scope"] == "photon" else "transit_time_random"
        out.put(name, _variation_sigma(variation, timing["measurement_error"], name), bundle, path)


def _convert_night_sky(bundle, out):
    if bundle.has("telescope.camera.night_sky.pixel_rate"):
        path = "telescope.camera.night_sky.pixel_rate"
        table = Table.read(bundle_table_text(bundle, path).splitlines(), format="ascii.ecsv")
        table.sort("pixel_id")
        rates = [float(rate) for rate in table["pixel_rate"].to("GHz").value]
        out.put("nsb_pixel_rate", rates, bundle, path)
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
        out.put("nsb_offaxis", values, bundle, path)


def outer_exponent(value):
    """sim_telarray outer exponent: 0 or missing means 1 (sim_config.c), written as 0 for 1."""
    return 0.0 if math.isclose(value, 1.0) else value
