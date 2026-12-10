"""Telescope, optics and pointing conversion to sim_telarray."""

from __future__ import annotations

from simtools.model.export_camera import (
    convert_camera,
    outer_exponent,
    surface_coefficients,
)
from simtools.model.export_common import (
    PIXEL_ORIENTATION_CODES,
    Output,
    bundle_table_text,
    convert_unit,
    facets_table,
    quantity_value,
    raw_value,
)
from simtools.model_repository.bundle import Bundle

# ----------------------------------------------------------------------------
# Telescope conversion
# ----------------------------------------------------------------------------


def _set(out, name, value, bundle, path, *, site):
    out.put(name, value, bundle, path, site=site)


def convert_telescope(bundle: Bundle, site_bundle: Bundle, out: Output, config_out, site):
    """Add the telescope-scope sim_telarray entries of a telescope bundle.

    sim_telarray configuration entries that the sim_telarray model keeps in the configuration scope
    are written to ``config_out``.
    """
    _convert_position(bundle, out, site)
    _convert_positioner(bundle, out, site)
    convert_camera(bundle, out, site)
    _convert_optics(bundle, out, site)
    _convert_sim_telarray(bundle, out, config_out, site)
    _convert_airmass(site_bundle, out, site)

    if bundle.has("telescope.calibration.devices"):
        path = "telescope.calibration.devices"
        out.put("calibration_devices", bundle.value(path)["value"], bundle, path, site=site)


def _convert_position(bundle, out, site):
    for field, name in (
        ("ground", "array_element_position_ground"),
        ("utm", "array_element_position_utm"),
    ):
        path = "telescope.position"
        position = bundle.value(path)
        if not position or field not in position:
            continue
        node = position[field]
        values = [quantity_value(node[axis], "m") for axis in ("x", "y", "z")]
        out.put(name, values, bundle, path, site=site)


def _convert_positioner(bundle, out, site):
    axes = bundle.value("telescope.positioner.axes_offsets")
    if axes is not None:
        out.put(
            "axes_offsets",
            [
                quantity_value(axes["azimuth_to_elevation"], "cm"),
                quantity_value(axes["elevation_to_optical"], "cm"),
            ],
            bundle,
            "telescope.positioner.axes_offsets",
            site=site,
        )
    if bundle.has("telescope.positioner.elevation_axis_height"):
        out.put(
            "telescope_axis_height",
            quantity_value(bundle.value("telescope.positioner.elevation_axis_height"), "m"),
            bundle,
            "telescope.positioner.elevation_axis_height",
            site=site,
        )
    if bundle.has("telescope.pointing.random_offset"):
        out.put(
            "telescope_random_angle",
            quantity_value(bundle.value("telescope.pointing.random_offset"), "deg"),
            bundle,
            "telescope.pointing.random_offset",
            site=site,
        )
    if bundle.has("telescope.pointing.reporting_error"):
        out.put(
            "telescope_random_error",
            quantity_value(bundle.value("telescope.pointing.reporting_error"), "deg"),
            bundle,
            "telescope.pointing.reporting_error",
            site=site,
        )


def _convert_optics(bundle, out, site):
    """Mirror, focal surface, obscuration and dish records."""
    optics = "telescope.optics"
    if bundle.has(f"{optics}.properties"):
        out.put_file(
            "optics_properties",
            bundle_table_text(bundle, f"{optics}.properties"),
            bundle,
            f"{optics}.properties",
            site=site,
        )
    if bundle.has(f"{optics}.bounding_sphere"):
        out.put(
            "telescope_sphere_radius",
            quantity_value(bundle.value(f"{optics}.bounding_sphere"), "m"),
            bundle,
            f"{optics}.bounding_sphere",
            site=site,
        )
    if bundle.has(f"{optics}.effective_focal_length"):
        path = f"{optics}.effective_focal_length"
        node = bundle.value(path)
        out.put(
            "effective_focal_length",
            [
                quantity_value(node[field], "cm")
                for field in ("mean", "x_z_plane", "y_z_plane", "x_offset", "y_offset")
            ],
            bundle,
            path,
            site=site,
        )
    _convert_focal_surface(bundle, out, site)
    _convert_primary(bundle, out, site)
    _convert_secondary(bundle, out, site)
    _convert_obscuration(bundle, out, site)
    if bundle.has(f"{optics}.primary.incidence_angle"):
        out.put_file(
            "primary_mirror_incidence_angle",
            bundle_table_text(bundle, f"{optics}.primary.incidence_angle"),
            bundle,
            f"{optics}.primary.incidence_angle",
            site=site,
        )
    mirror_type = bundle.value(f"{optics}.type")
    if mirror_type is not None:
        mirror_class = {"single_mirror": 0, "dual_mirror": 2}[mirror_type["selected"]]
        out.put("mirror_class", mirror_class, bundle, f"{optics}.type", site=site)


def _convert_focal_surface(bundle, out, site):
    path = "telescope.optics.focal_surface"
    if not bundle.has(path):
        return
    focal = bundle.value(path)
    if "shape" in focal:
        shape = focal["shape"]
        out.put("focal_surface_parameters", surface_coefficients(shape), bundle, path, site=site)
        out.put(
            "focal_surface_ref_radius",
            quantity_value(shape["reference_radius"], "cm"),
            bundle,
            path,
            site=site,
        )
    if "focal_length" in focal:
        out.put(
            "focal_length", quantity_value(focal["focal_length"], "cm"), bundle, path, site=site
        )
    if "focus_offset" in focal:
        offset = focal["focus_offset"]
        out.put(
            "focus_offset",
            [
                quantity_value(offset["axial_offset"], "cm"),
                quantity_value(offset["reference_zenith_angle"], "deg"),
                quantity_value(offset["cosine_scale"], "cm"),
                quantity_value(offset["sine_scale"], "cm"),
            ],
            bundle,
            path,
            site=site,
        )
    if "pixel_orientation" in focal:
        out.put(
            "pixels_parallel",
            PIXEL_ORIENTATION_CODES[
                focal["pixel_orientation"]["value"]
                if isinstance(focal["pixel_orientation"], dict)
                else focal["pixel_orientation"]
            ],
            bundle,
            path,
            site=site,
        )


def _convert_primary(bundle, out, site):
    optics = "telescope.optics.primary"
    if bundle.has(f"{optics}.reflectivity"):
        out.put_file(
            "mirror_reflectivity",
            bundle_table_text(bundle, f"{optics}.reflectivity"),
            bundle,
            f"{optics}.reflectivity",
            site=site,
        )
    if bundle.has(f"{optics}.segmentation"):
        out.put(
            "primary_mirror_segmentation",
            _segmentation_rows(bundle.value(f"{optics}.segmentation")),
            bundle,
            f"{optics}.segmentation",
            site=site,
        )
    if bundle.has(f"{optics}.degradation"):
        node = bundle.value(f"{optics}.degradation")
        out.put(
            "mirror_degraded_reflection",
            raw_value(node["factor"]),
            bundle,
            f"{optics}.degradation",
            site=site,
        )
        out.put("primary_mirror_degraded_map", None, bundle, f"{optics}.degradation", site=site)
    if bundle.has(f"{optics}.surface_scattering"):
        node = bundle.value(f"{optics}.surface_scattering")
        out.put(
            "mirror_reflection_random_angle",
            [
                quantity_value(node["sigma_1"], "deg"),
                node["fraction_2"]["value"],
                quantity_value(node["sigma_2"], "deg"),
            ],
            bundle,
            f"{optics}.surface_scattering",
            site=site,
        )
    if bundle.has(f"{optics}.aspheric.diameter"):
        out.put(
            "primary_mirror_diameter",
            quantity_value(bundle.value(f"{optics}.aspheric.diameter"), "cm"),
            bundle,
            f"{optics}.aspheric.diameter",
            site=site,
        )
    if bundle.has(f"{optics}.aspheric.hole_diameter"):
        out.put(
            "primary_mirror_hole_diameter",
            quantity_value(bundle.value(f"{optics}.aspheric.hole_diameter"), "cm"),
            bundle,
            f"{optics}.aspheric.hole_diameter",
            site=site,
        )
    if bundle.has(f"{optics}.aspheric.surface"):
        surface = bundle.value(f"{optics}.aspheric.surface")
        out.put(
            "primary_mirror_parameters",
            surface_coefficients(surface),
            bundle,
            f"{optics}.aspheric.surface",
            site=site,
        )
        out.put(
            "primary_mirror_ref_radius",
            quantity_value(surface["reference_radius"], "cm"),
            bundle,
            f"{optics}.aspheric.surface",
            site=site,
        )
    if bundle.has(f"{optics}.aspheric.vertex_offset"):
        out.put(
            "mirror_offset",
            quantity_value(bundle.value(f"{optics}.aspheric.vertex_offset"), "cm"),
            bundle,
            f"{optics}.aspheric.vertex_offset",
            site=site,
        )
    _convert_primary_segmented(bundle, out, site)


def _convert_primary_segmented(bundle, out, site):
    """sim_telarray entries of one section of the model record."""
    optics = "telescope.optics.primary"
    segmented = f"{optics}.segmented"
    if bundle.has(f"{segmented}.facets"):
        out.put_file(
            "mirror_list",
            facets_table(bundle_table_text(bundle, f"{segmented}.facets")),
            bundle,
            f"{segmented}.facets",
            site=site,
        )
    if bundle.has(f"{segmented}.facet_focal_length"):
        out.put(
            "mirror_focal_length",
            quantity_value(bundle.value(f"{segmented}.facet_focal_length"), "cm"),
            bundle,
            f"{segmented}.facet_focal_length",
            site=site,
        )
    if bundle.has(f"{segmented}.alignment_distance"):
        out.put(
            "mirror_align_random_distance",
            quantity_value(bundle.value(f"{segmented}.alignment_distance"), "cm"),
            bundle,
            f"{segmented}.alignment_distance",
            site=site,
        )
    if bundle.has(f"{segmented}.focal_length_variation"):
        node = bundle.value(f"{segmented}.focal_length_variation")
        out.put(
            "random_focal_length",
            [
                quantity_value(node["gaussian_sigma"], "cm"),
                quantity_value(node["top_hat_width"], "cm"),
            ],
            bundle,
            f"{segmented}.focal_length_variation",
            site=site,
        )
    if bundle.has(f"{segmented}.dish"):
        dish = bundle.value(f"{segmented}.dish")
        path = f"{segmented}.dish"
        out.put("parabolic_dish", dish["shape"] == "parabolic", bundle, path, site=site)
        out.put(
            "dish_shape_length", quantity_value(dish["shape_length"], "cm"), bundle, path, site=site
        )
        if "vertex_offset" in dish and not bundle.has(f"{optics}.aspheric.vertex_offset"):
            out.put(
                "mirror_offset",
                quantity_value(dish["vertex_offset"], "cm"),
                bundle,
                path,
                site=site,
            )
    if bundle.has(f"{segmented}.facet_orientation"):
        node = bundle.value(f"{segmented}.facet_orientation")
        path = f"{segmented}.facet_orientation"
        for axis, name in (
            ("horizontal", "mirror_align_random_horizontal"),
            ("vertical", "mirror_align_random_vertical"),
        ):
            out.put(
                name,
                [
                    quantity_value(node[axis]["sigma"], "deg"),
                    quantity_value(node[axis]["reference_zenith_angle"], "deg"),
                    quantity_value(node[axis]["cosine_scale"], "deg"),
                    quantity_value(node[axis]["sine_scale"], "deg"),
                ],
                bundle,
                path,
                site=site,
            )


def _convert_secondary(bundle, out, site):
    optics = "telescope.optics.secondary"
    if bundle.has(f"{optics}.diameter"):
        out.put(
            "secondary_mirror_diameter",
            quantity_value(bundle.value(f"{optics}.diameter"), "cm"),
            bundle,
            f"{optics}.diameter",
            site=site,
        )
    if bundle.has(f"{optics}.hole_diameter"):
        out.put(
            "secondary_mirror_hole_diameter",
            quantity_value(bundle.value(f"{optics}.hole_diameter"), "cm"),
            bundle,
            f"{optics}.hole_diameter",
            site=site,
        )
    if bundle.has(f"{optics}.reflectivity"):
        out.put_file(
            "secondary_mirror_reflectivity",
            bundle_table_text(bundle, f"{optics}.reflectivity"),
            bundle,
            f"{optics}.reflectivity",
            site=site,
        )
    if bundle.has(f"{optics}.incidence_angle"):
        out.put_file(
            "secondary_mirror_incidence_angle",
            bundle_table_text(bundle, f"{optics}.incidence_angle"),
            bundle,
            f"{optics}.incidence_angle",
            site=site,
        )
    if bundle.has(f"{optics}.segmentation"):
        out.put(
            "secondary_mirror_segmentation",
            _segmentation_rows(bundle.value(f"{optics}.segmentation")),
            bundle,
            f"{optics}.segmentation",
            site=site,
        )
    if bundle.has(f"{optics}.baffle"):
        baffle = bundle.value(f"{optics}.baffle")
        if baffle.get("enabled"):
            path = f"{optics}.baffle"
            out.put(
                "secondary_mirror_baffle",
                [
                    quantity_value(baffle["start"], "cm"),
                    quantity_value(baffle["end"], "cm"),
                    quantity_value(baffle["start_radius"], "cm"),
                    quantity_value(baffle["wall_thickness"], "cm"),
                    _baffle_end_radius(baffle),
                ],
                bundle,
                path,
                site=site,
            )
    if bundle.has(f"{optics}.degradation"):
        node = bundle.value(f"{optics}.degradation")
        out.put(
            "secondary_mirror_degraded_reflection",
            raw_value(node["factor"]),
            bundle,
            f"{optics}.degradation",
            site=site,
        )
        out.put("secondary_mirror_degraded_map", None, bundle, f"{optics}.degradation", site=site)
    if bundle.has(f"{optics}.surface"):
        surface = bundle.value(f"{optics}.surface")
        out.put(
            "secondary_mirror_parameters",
            surface_coefficients(surface),
            bundle,
            f"{optics}.surface",
            site=site,
        )
        out.put(
            "secondary_mirror_ref_radius",
            quantity_value(surface["reference_radius"], "cm"),
            bundle,
            f"{optics}.surface",
            site=site,
        )
    if bundle.has(f"{optics}.shadow"):
        shadow = bundle.value(f"{optics}.shadow")
        path = f"{optics}.shadow"
        diameter = quantity_value(shadow["diameter"], "cm")
        secondary = bundle.value(f"{optics}.diameter")
        if secondary is not None and abs(diameter - quantity_value(secondary, "cm")) < 1e-12:
            diameter = -1.0
        out.put("secondary_mirror_shadow_diameter", diameter, bundle, path, site=site)
        out.put(
            "secondary_mirror_shadow_offset",
            quantity_value(shadow["offset"], "cm"),
            bundle,
            path,
            site=site,
        )


def _segmentation_rows(node):
    """sim_telarray segmentation rows: the model rows with metre fields in centimetres."""
    raw_rows = raw_value(node)
    if raw_rows is None:
        return None
    rows = []
    for row in raw_rows:
        sim_telarray = {}
        for key, item in row.items():
            if isinstance(item, dict) and "unit" in item:
                unit = "cm" if item["unit"] == "m" else item["unit"]
                sim_telarray[key] = {
                    "value": convert_unit(item["value"], item["unit"], unit),
                    "unit": unit,
                }
            else:
                sim_telarray[key] = item
        rows.append(sim_telarray)
    return rows


def _baffle_end_radius(baffle):
    """sim_telarray end radius: zero means the end radius equals the start radius (sim_config.c)."""
    start = quantity_value(baffle["start_radius"], "cm")
    end = quantity_value(baffle["end_radius"], "cm")
    return 0.0 if end == start else end


def _convert_obscuration(bundle, out, site):
    path_type = "telescope.optics.obscuration.type"
    selected = bundle.value(path_type, {}).get("selected") if bundle.has(path_type) else None
    if selected == "structure" and bundle.has("telescope.optics.obscuration.structure.geometry"):
        out.put_file(
            "telescope_structure",
            bundle_table_text(bundle, "telescope.optics.obscuration.structure.geometry"),
            bundle,
            "telescope.optics.obscuration.structure.geometry",
            site=site,
        )
    elif selected == "parametrised" and bundle.has(
        "telescope.optics.obscuration.parametrised.transmission"
    ):
        path = "telescope.optics.obscuration.parametrised.transmission"
        node = bundle.value(path)
        if node["function"] == "constant":
            values = [node["on_axis"]["value"], 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            values = [
                node["on_axis"]["value"],
                1.0,
                node["amplitude"]["value"],
                quantity_value(node["angular_scale"], "deg"),
                node["power"]["value"],
                outer_exponent(node["outer_power"]["value"]),
            ]
        out.put("telescope_transmission", values, bundle, path, site=site)


# sim_telarray software controls that the sim_telarray model keeps in the configuration scope.
_CONFIGURATION_SCOPED = {
    "correct_nsb_spectrum_to_telescope_altitude",
    "min_photoelectrons",
    "min_photons",
    "sampled_output",
    "store_photoelectrons",
    "tailcut_scale",
}


def _convert_sim_telarray(bundle, out, config_out, site):
    """Telescope-scope sim_telarray software controls (software.sim_telarray.*)."""
    prefix = "software.sim_telarray."
    mapping = {
        "minimum_photoelectrons": "min_photoelectrons",
        "minimum_photons": "min_photons",
        "only_triggered_telescopes": "only_triggered_telescopes",
        "sampled_output": "sampled_output",
        "simulated_samples": "fadc_bins",
        "store_photoelectrons": "store_photoelectrons",
        "tailcut_scale": "tailcut_scale",
    }
    for model, sim_telarray in mapping.items():
        path = prefix + model
        if bundle.has(path):
            target = config_out if sim_telarray in _CONFIGURATION_SCOPED else out
            target.put(sim_telarray, bundle.value(path)["value"], bundle, path, site=site)
    if bundle.has(prefix + "correct_nsb_for_altitude"):
        config_out.put_file(
            "correct_nsb_spectrum_to_telescope_altitude",
            bundle_table_text(bundle, prefix + "correct_nsb_for_altitude"),
            bundle,
            prefix + "correct_nsb_for_altitude",
            site=site,
        )
    if bundle.has(prefix + "trigger_simulation_window"):
        window = bundle.value(prefix + "trigger_simulation_window")
        out.put(
            "disc_bins",
            window["samples"]["value"],
            bundle,
            prefix + "trigger_simulation_window",
            site=site,
        )
        out.put(
            "disc_start",
            window["start"]["value"],
            bundle,
            prefix + "trigger_simulation_window",
            site=site,
        )


def _convert_airmass(site_bundle, out, site):
    """Telescope-independent airmass scaling: the site value, written for every telescope."""
    path = "conditions.night_sky.airmass_scaling"
    if not site_bundle.has(path):
        return
    node = site_bundle.value(path)
    out.put(
        "nsb_autoscale_airmass",
        [node["airglow_fraction"]["value"], node["extinction_coefficient"]["value"]],
        site_bundle,
        path,
        site=site,
    )
