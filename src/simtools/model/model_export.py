"""Light-source, site and global conversion; public sim_telarray export interface."""

from __future__ import annotations

from simtools.model.export_common import (
    SIM_TELARRAY,
    SITE_NAMES,
    ModelExportError,
    Output,
    bundle_table_text,
    load_bundle,
    merge_outputs,
    quantity_value,
    site_name_of,
)
from simtools.model.export_telescope import (
    convert_telescope,
)
from simtools.model_repository.bundle import Bundle

# ----------------------------------------------------------------------------
# Light-source conversion (flasher and illuminator instruments)
# ----------------------------------------------------------------------------

_LIGHT_SOURCE_TYPES = ("illuminator", "flat_fielding")
_PULSE_SHAPE_NAMES = {
    "gaussian": "Gauss",
    "gaussian_exponential": "Gauss-Exponential",
    "exponential": "Exponential",
    "top_hat": "TopHat",
}


def _relative_gaussian_sigma(node, path):
    """Return the sigma of the single relative per-pulse Gaussian variation of a photon count."""
    variations = node.get("variations", [])
    if len(variations) != 1:
        raise ModelExportError(
            f"{path} needs exactly one variation to map to a sim_telarray variation"
        )
    variation = variations[0]
    distribution = variation["distribution"]
    if (
        distribution["type"] != "gaussian"
        or not variation["relative"]
        or variation["scope"] != "pulse"
    ):
        raise ModelExportError(f"{path} variation must be a relative per-pulse gaussian")
    return float(distribution["sigma"])


def _convert_photon_counts(bundle, out, site):
    """Photons per pulse (emitted and at pixel) with their relative variations."""
    for path, name, variation_name in (
        (
            "light_source.emission.photons_per_pulse_emitted",
            "flasher_photons",
            "flasher_var_photons",
        ),
        (
            "light_source.emission.photons_per_pulse_at_pixel",
            "flasher_photons_at_pixel",
            "flasher_var_photons_at_pixel",
        ),
    ):
        if not bundle.has(path):
            continue
        node = bundle.value(path)
        out.put(name, node["value"], bundle, path, site=site)
        out.put(variation_name, _relative_gaussian_sigma(node, path), bundle, path, site=site)


def _convert_light_position(bundle, out, site):
    """Light-source position: device frame (flasher) or ground and UTM coordinates (illuminator)."""
    path = "light_source.position"
    position = bundle.value(path)
    if position is None:
        return
    if "frame" in position:
        values = [quantity_value(position[axis], "cm") for axis in ("x", "y", "z")]
        out.put("flasher_position", [*values, position["frame"]], bundle, path, site=site)
        return
    for field, name in (
        ("ground", "array_element_position_ground"),
        ("utm", "array_element_position_utm"),
    ):
        if field in position:
            values = [quantity_value(position[field][axis], "m") for axis in ("x", "y", "z")]
            out.put(name, values, bundle, path, site=site)


def _convert_pulse_shape(bundle, out, site):
    """Pulse shape as sim_telarray ``[shape, width, exponential decay]`` (ns).

    The model ``width`` (top-hat full width or Gaussian rms) and ``exponential_decay`` are
    the second and third sim_telarray fields . Missing fields take the
    sim_telarray default 0 (``flasher_pulse_shape`` schema). The sim_telarray writer reads this list
    (``simtel/light_emission_config_writer.py``) and ``simtel/simtel_config_writer.py`` takes
    the width and decay from it, ignoring the deprecated ``flasher_pulse_width`` and
    ``flasher_pulse_exp_decay``.
    """
    path = "light_source.emission.pulse_shape"
    node = bundle.value(path)
    if node["type"] not in _PULSE_SHAPE_NAMES:
        raise ModelExportError(f"{path} type {node['type']!r} has no sim_telarray pulse shape")
    values = [
        _PULSE_SHAPE_NAMES[node["type"]],
        quantity_value(node["width"], "ns") if "width" in node else 0.0,
        quantity_value(node["exponential_decay"], "ns") if "exponential_decay" in node else 0.0,
    ]
    out.put("flasher_pulse_shape", values, bundle, path, site=site)


def _convert_emission(bundle, out, site):
    """Emission angle, spectrum, trigger and pulse shape of a flasher or illuminator."""
    path = "light_source.emission.angular_distribution"
    angular = bundle.value(path)
    out.put("flasher_angular_distribution", angular["type"], bundle, path, site=site)
    out.put(
        "flasher_angular_distribution_width",
        quantity_value(angular["width"], "deg"),
        bundle,
        path,
        site=site,
    )
    path = "light_source.emission.spectrum"
    spectrum = bundle.value(path)
    if spectrum["type"] != "monochromatic":
        raise ModelExportError(f"{path} type {spectrum['type']!r} has no sim_telarray wavelength")
    out.put(
        "flasher_wavelength", quantity_value(spectrum["wavelength"], "nm"), bundle, path, site=site
    )
    path = "light_source.emission.external_trigger"
    out.put("flasher_external_trigger", bundle.value(path)["value"], bundle, path, site=site)
    _convert_pulse_shape(bundle, out, site)


def _convert_illuminator_height(bundle, out, site):
    """Tower height of an illuminator: z of the emission point in the device frame."""
    path = "light_source.positioner.emission_point"
    point = bundle.value(path)
    if any(quantity_value(point[axis]) != 0 for axis in ("x", "y")):
        raise ModelExportError(f"{path} must lie on the device axis to map to a tower height")
    out.put("illuminator_tower_height", quantity_value(point["z"], "m"), bundle, path, site=site)


def _convert_light_source(bundle: Bundle, out: Output, site: str):
    """Add the sim_telarray flasher_* entries of a light-source (flasher or illuminator) bundle."""
    light_type = bundle.value("light_source.type")["selected"]
    if light_type not in _LIGHT_SOURCE_TYPES:
        raise ModelExportError(f"light_source.type {light_type!r} has no sim_telarray flasher type")
    mode = bundle.value("light_source.emission.mode")["selected"]
    if mode != "flasher":
        raise ModelExportError(
            f"light_source.emission.mode {mode!r} has no sim_telarray flasher mode"
        )
    out.put("flasher_type", light_type, bundle, "light_source.type", site=site)
    _convert_light_position(bundle, out, site)
    _convert_photon_counts(bundle, out, site)
    _convert_emission(bundle, out, site)
    path = "software.sim_telarray.light_pulse_offset"
    out.put(
        "flasher_pulse_offset", quantity_value(bundle.value(path), "ns"), bundle, path, site=site
    )
    path = "software.simtools.photon_bunch_size"
    out.put("flasher_bunch_size", bundle.value(path)["value"], bundle, path, site=site)
    if bundle.has("light_source.positioner.emission_point"):
        if light_type != "illuminator":
            raise ModelExportError("only illuminators have an emission point tower height")
        _convert_illuminator_height(bundle, out, site)


def _convert_instrument(bundle: Bundle, site_bundle: Bundle, out: Output, config_out, site):
    """Add the instrument-scope entries of a telescope, design or light-source bundle.

    Site bundles and bundles without parameters (empty production tables) add no
    instrument-scope entries; site entries are written from the site bundle.
    """
    if bundle.instrument in SITE_NAMES or not bundle.parameters:
        return
    if bundle.has("light_source.type"):
        _convert_light_source(bundle, out, site)
    else:
        convert_telescope(bundle, site_bundle, out, config_out, site)


# ----------------------------------------------------------------------------
# Site and global conversion
# ----------------------------------------------------------------------------


def _convert_location(bundle, out, site):
    """Write the reference point, coordinate system and observation level of a site."""
    if not bundle.has("site.location"):
        return
    location = bundle.value("site.location")
    path = "site.location"
    reference = location.get("reference_point", {})
    for field, name, target in (
        ("altitude", "reference_point_altitude", "m"),
        ("latitude", "reference_point_latitude", "deg"),
        ("longitude", "reference_point_longitude", "deg"),
        ("utm_east", "reference_point_utm_east", "m"),
        ("utm_north", "reference_point_utm_north", "m"),
    ):
        if field in reference:
            out.put(name, quantity_value(reference[field], target), bundle, path, site=site)
    if "array_coordinates" in location:
        out.put(
            "array_coordinates",
            quantity_value(location["array_coordinates"], None),
            bundle,
            path,
            site=site,
        )
    if "coordinate_system" in location:
        epsg = location["coordinate_system"]["value"]
        out.put("epsg_code", int(str(epsg).split(":")[1]), bundle, path, site=site)
    if "observation_level" in location:
        out.put(
            "corsika_observation_level",
            quantity_value(location["observation_level"], "m"),
            bundle,
            path,
            site=site,
        )


def _convert_geomagnetic_field(bundle, out, site):
    """Geomagnetic field of a site."""
    if not bundle.has("site.geomagnetic_field"):
        return
    field = bundle.value("site.geomagnetic_field")
    path = "site.geomagnetic_field"
    out.put("geomag_horizontal", quantity_value(field["horizontal"], "uT"), bundle, path, site=site)
    out.put("geomag_vertical", quantity_value(field["vertical"], "uT"), bundle, path, site=site)
    out.put("geomag_rotation", quantity_value(field["direction"], "deg"), bundle, path, site=site)


def _convert_night_sky_site(bundle, out, site):
    """Night-sky background records of a site."""
    if bundle.has("conditions.night_sky.reference_brightness"):
        out.put(
            "nsb_reference_value",
            quantity_value(
                bundle.value("conditions.night_sky.reference_brightness"), "1 / (ns sr cm2)"
            ),
            bundle,
            "conditions.night_sky.reference_brightness",
            site=site,
        )
    if bundle.has("conditions.night_sky.scaling"):
        out.put(
            "nsb_scaling_factor",
            bundle.value("conditions.night_sky.scaling")["value"],
            bundle,
            "conditions.night_sky.scaling",
            site=site,
        )
    for path, name in (
        ("conditions.night_sky.reference_spectrum", "nsb_reference_spectrum"),
        ("conditions.night_sky.spectrum", "nsb_spectrum"),
    ):
        if bundle.has(path):
            out.put_file(name, bundle_table_text(bundle, path), bundle, path, site=site)


def _convert_arrays(bundle, out, site):
    """Array layout, trigger and visibility records of a site."""
    if bundle.has("array.layout"):
        out.put(
            "array_layouts",
            bundle.value("array.layout")["value"],
            bundle,
            "array.layout",
            site=site,
        )
    if bundle.has("array.trigger.configuration"):
        out.put(
            "array_triggers",
            bundle.value("array.trigger.configuration")["value"],
            bundle,
            "array.trigger.configuration",
            site=site,
        )
    if bundle.has("array.trigger.coincidence_window"):
        out.put(
            "array_window",
            quantity_value(bundle.value("array.trigger.coincidence_window"), "ns"),
            bundle,
            "array.trigger.coincidence_window",
            site=site,
        )
    if bundle.has("array.visibility.illuminator_telescope"):
        out.put_file(
            "illuminator_telescope_visibility",
            bundle_table_text(bundle, "array.visibility.illuminator_telescope"),
            bundle,
            "array.visibility.illuminator_telescope",
            site=site,
        )


def _convert_site(bundle: Bundle, out: Output, site: str):
    """Site records (OBS-North or OBS-South) to sim_telarray site names."""
    _convert_location(bundle, out, site)
    _convert_geomagnetic_field(bundle, out, site)
    for path, name in (
        ("conditions.atmosphere.profile", "atmospheric_profile"),
        ("conditions.atmosphere.transmission", "atmospheric_transmission"),
    ):
        if bundle.has(path):
            out.put_file(name, bundle_table_text(bundle, path), bundle, path, site=site)
    _convert_night_sky_site(bundle, out, site)
    _convert_arrays(bundle, out, site)


def _convert_global(bundle: Bundle, out: Output):
    """Global software and physics records to sim_telarray corsika_* and sim_telarray names."""
    mapping = {
        "software.sim_telarray.input_buffer_limit": ("iobuf_maximum", "byte"),
        "software.sim_telarray.output_buffer_limit": ("iobuf_output_maximum", "byte"),
        "software.sim_telarray.random_generator": ("random_generator", None),
        "software.sim_telarray.save_pe_amplitudes": ("save_pe_with_amplitude", None),
        "software.corsika.cherenkov_photon_bunch_size": (
            "corsika_cherenkov_photon_bunch_size",
            None,
        ),
        "software.corsika.iact_io_buffer": ("corsika_iact_io_buffer", "MB"),
        "software.corsika.iact_max_bunches": ("corsika_iact_max_bunches", None),
        "software.corsika.iact_split_auto": ("corsika_iact_split_auto", None),
        "software.corsika.longitudinal_shower_development": (
            "corsika_longitudinal_shower_development",
            "g/cm2",
        ),
        "physics.corsika.first_interaction_height": ("corsika_first_interaction_height", "m"),
        "physics.corsika.cherenkov_photon_wavelength_range": (
            "corsika_cherenkov_photon_wavelength_range",
            "nm",
        ),
        "physics.corsika.particle_kinetic_energy_cutoff": (
            "corsika_particle_kinetic_energy_cutoff",
            "GeV",
        ),
        "physics.corsika.starting_grammage": ("corsika_starting_grammage", "g/cm2"),
    }
    for path, (name, _target) in mapping.items():
        if not bundle.has(path):
            continue
        node = bundle.value(path)
        if isinstance(node, dict) and "value" in node:
            value = quantity_value(
                node, SIM_TELARRAY[name][1] if isinstance(SIM_TELARRAY[name][1], str) else None
            )
        else:
            value = node
        out.put(name, value, bundle, path)


# ----------------------------------------------------------------------------
# Public interface
# ----------------------------------------------------------------------------


def _convert_scopes(telescope_bundle_dir, site_bundle_dir, global_bundle_dir):
    """Convert the instrument, site and global bundles into one collector per scope."""
    telescope = load_bundle(telescope_bundle_dir)
    site_bundle = load_bundle(site_bundle_dir)
    global_bundle = load_bundle(global_bundle_dir)
    site = site_name_of(site_bundle)
    scopes = {"instrument": Output(), "site": Output(), "global": Output()}
    _convert_instrument(telescope, site_bundle, scopes["instrument"], scopes["global"], site)
    _convert_site(site_bundle, scopes["site"], site)
    _convert_global(global_bundle, scopes["global"])
    return scopes


def to_sim_telarray_scopes(telescope_bundle_dir, site_bundle_dir, global_bundle_dir):
    """Return the sim_telarray entries of an instrument, grouped by owner scope.

    The instrument scope holds the entries of the instrument bundle (telescope, design or
    light source); the site scope holds the entries of the site bundle; the global scope holds
    the entries of the global bundle (CORSIKA and sim_telarray configuration).

    Returns
    -------
    dict
        Scope name (``instrument``, ``site``, ``global``) -> ``(parameters, tables)`` as in
        :func:`to_sim_telarray_parameters`.
    """
    scopes = _convert_scopes(telescope_bundle_dir, site_bundle_dir, global_bundle_dir)
    return {scope: (output.parameters, output.tables) for scope, output in scopes.items()}


def to_sim_telarray_parameters(telescope_bundle_dir, site_bundle_dir, global_bundle_dir):
    """Return sim_telarray parameters and ECSV tables for one telescope.

    Parameters
    ----------
    telescope_bundle_dir : str or Path
        Resolved bundle of the telescope instrument (also a design or light source).
    site_bundle_dir : str or Path
        Resolved bundle of the telescope's site (OBS-North or OBS-South).
    global_bundle_dir : str or Path
        Resolved bundle of the global software and physics records.

    Returns
    -------
    tuple[dict, dict]
        ``parameters``: sim_telarray name -> entry in the format of
        ``SimulationModelReader.get_model_parameters``.
        ``tables``: ECSV file name -> ECSV text for every file parameter.
    """
    scopes = _convert_scopes(telescope_bundle_dir, site_bundle_dir, global_bundle_dir)
    return merge_outputs(list(scopes.values()))


def _site_outputs(site_bundle_dir, global_bundle_dir):
    """Convert the site and global bundles into one collector per scope."""
    site_bundle = load_bundle(site_bundle_dir)
    global_bundle = load_bundle(global_bundle_dir)
    site = site_name_of(site_bundle)
    site_output = Output()
    global_output = Output()
    _convert_site(site_bundle, site_output, site)
    _convert_global(global_bundle, global_output)
    return {"site": site_output, "global": global_output}


def to_sim_telarray_site_scopes(site_bundle_dir, global_bundle_dir):
    """Return the site and global entries of a site, grouped by owner scope.

    Returns
    -------
    dict
        Scope name (``site``, ``global``) -> ``(parameters, tables)`` as in
        :func:`to_sim_telarray_parameters`.
    """
    outputs = _site_outputs(site_bundle_dir, global_bundle_dir)
    return {scope: (output.parameters, output.tables) for scope, output in outputs.items()}


def to_sim_telarray_site_parameters(site_bundle_dir, global_bundle_dir):
    """Return sim_telarray site and global parameters and ECSV tables, without a telescope.

    Parameters
    ----------
    site_bundle_dir : str or Path
        Resolved bundle of the site (OBS-North or OBS-South).
    global_bundle_dir : str or Path
        Resolved bundle of the global software and physics records.

    Returns
    -------
    tuple[dict, dict]
        Same shape as :func:`to_sim_telarray_parameters`, with ``sites`` and
        ``configuration_corsika`` / ``configuration_sim_telarray`` entries.
    """
    outputs = _site_outputs(site_bundle_dir, global_bundle_dir)
    return merge_outputs(list(outputs.values()))
