"""Unit tests of export_telescope (conversion of model bundles to sim_telarray)."""

from pathlib import Path

import pytest

from simtools.model import export_common, export_telescope, model_export
from tests.unit_tests.builders.model_export import (
    record,
    site_parameters,
    telescope_parameters,
    write_bundle,
)


def test_telescope_bundle_maps_to_sim_telarray_entries(bundles):
    telescope, site, global_dir = bundles
    parameters, tables = model_export.to_sim_telarray_parameters(telescope, site, global_dir)

    diameter = parameters["camera_body_diameter"]
    assert diameter["value"] == pytest.approx(348.0)
    assert diameter["unit"] == "cm"
    assert diameter["owner"] == "LSTN-design"
    assert diameter["file"] is False
    assert set(diameter) == {"file", "owner", "parameter_version", "path", "type", "unit", "value"}
    assert diameter["path"] == "telescope.camera.body"
    assert parameters["fadc_mhz"]["value"] == pytest.approx(1024.0)
    assert parameters["camera_pixels"]["value"] == 1855
    assert parameters["default_trigger"]["value"] == "AnalogSum"
    assert parameters["mirror_class"]["value"] == 0
    assert tables == {}


def test_airmass_scaling_is_written_for_every_telescope(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    airmass = parameters["nsb_autoscale_airmass"]
    assert airmass["value"] == [pytest.approx(0.84), pytest.approx(0.29)]
    assert airmass["owner"] == "OBS-North"


def test_sct_telescope_gets_the_site_airmass_scaling(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    directory = Path(tmp_test_directory) / "SCTS-01"
    write_bundle(directory, "SCTS-01", telescope_parameters())
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["nsb_autoscale_airmass"]["value"] == [
        pytest.approx(0.84),
        pytest.approx(0.29),
    ]
    assert parameters["nsb_autoscale_airmass"]["owner"] == "OBS-North"


class _PrimaryStub:
    """Bundle stand-in for a primary mirror with the given selection and a facet table."""

    def __init__(self, selected):
        self._selected = selected

    def has(self, path):
        return path in {
            "telescope.optics.primary.type",
            "telescope.optics.primary.segmented.facets",
        }

    def value(self, path):
        if path == "telescope.optics.primary.type":
            return {"selected": self._selected}
        raise KeyError(path)

    def record(self, path):
        return {"owner": "SSTS-design", "parameter_version": "1.0.0"}

    def table_text(self, path, field):
        raise AssertionError("facets must not be read for an aspheric primary mirror")


def test_aspheric_primary_writes_no_mirror_list_and_reads_no_facets():
    out = export_common.Output()

    export_telescope._convert_primary(_PrimaryStub("aspheric"), out)

    assert out.parameters["mirror_list"]["value"] is None


def test_primary_selection_is_read_from_model():
    assert export_telescope.primary_selection(_PrimaryStub("aspheric")) == "aspheric"


class _SecondaryStub:
    """Bundle stub with the given records present."""

    def __init__(self, values):
        self._values = values

    def has(self, path):
        return path in self._values

    def value(self, path, default=None):
        return self._values.get(path, default)

    def record(self, path):
        return {"owner": "SSTS-design", "parameter_version": "1.0.0"}


def test_dual_mirror_without_secondary_segmentation_writes_none():
    out = export_common.Output()
    bundle = _SecondaryStub({"telescope.optics.type": {"selected": "dual_mirror"}})

    export_telescope._convert_secondary(bundle, out)

    assert out.parameters["secondary_mirror_segmentation"]["value"] is None


def test_single_mirror_without_secondary_segmentation_writes_no_segmentation():
    out = export_common.Output()
    bundle = _SecondaryStub({"telescope.optics.type": {"selected": "single_mirror"}})

    export_telescope._convert_secondary(bundle, out)

    assert "secondary_mirror_segmentation" not in out.parameters


OWNER = "LSTN-design"
_TABLE = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: x, datatype: float64}\nx\n1.0\n"
_FACETS = (
    "# %ECSV 1.0\n# ---\n# datatype:\n"
    + "".join(
        f"# - {{name: {name}, datatype: float64}}\n"
        for name in (
            "mirror_x",
            "mirror_y",
            "mirror_diameter",
            "focal_length",
            "shape_type",
            "mirror_z",
            "mirror_panel_id",
        )
    )
    + "mirror_x mirror_y mirror_diameter focal_length shape_type mirror_z mirror_panel_id\n"
    + "1.0 2.0 120.0 2800.0 1.0 0.0 0.0\n"
)


def _m(value, unit="m"):
    return {"value": value, "unit": unit}


def _surface(offset=0.0, linear=0.5):
    coefficients = {f"p{index}": {"value": 0.0} for index in range(20)}
    coefficients["p0"] = {"value": offset}
    coefficients["p1"] = {"value": linear}
    return {"coefficients": coefficients, "reference_radius": _m(2.0)}


def _export(tmp_test_directory, bundles, parameters, assets=None, name="export"):
    """Export a telescope bundle of the standard records plus the given records."""
    _, site, global_dir = bundles
    records = telescope_parameters()
    records.update({path: record(OWNER, value) for path, value in parameters.items()})
    directory = Path(tmp_test_directory) / name
    write_bundle(directory, "LSTN-01", records, assets=assets)
    return model_export.to_sim_telarray_parameters(directory, site, global_dir)


def _asset(path, name):
    return f"assets/{OWNER}/{path}/{name}"


def _table_record(path, name="table-1.0.0.ecsv", text=_TABLE):
    return {path: {"table": _asset(path, name)}}, {_asset(path, name): text}


def test_position_pointing_and_positioner_records(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.position": {
                "authoritative": "utm",
                "ground": {"x": _m(1.0), "y": _m(2.0), "z": _m(3.0)},
                "utm": {"x": _m(10.0), "y": _m(20.0), "z": _m(30.0)},
            },
            "telescope.positioner.axes_offsets": {
                "azimuth_to_elevation": _m(0.1),
                "elevation_to_optical": _m(0.2),
            },
            "telescope.positioner.elevation_axis_height": _m(9.0),
            "telescope.pointing.random_error": {
                "reported": _m(0.01, "deg"),
                "unreported": _m(0.02, "deg"),
            },
        },
    )

    assert parameters["array_element_position_ground"]["value"] == pytest.approx([1.0, 2.0, 3.0])
    assert parameters["array_element_position_utm"]["value"] == pytest.approx([10.0, 20.0, 30.0])
    assert parameters["axes_offsets"]["value"] == pytest.approx([10.0, 20.0])
    assert parameters["telescope_axis_height"]["value"] == pytest.approx(9.0)
    assert parameters["telescope_random_angle"]["value"] == pytest.approx(0.01)
    assert parameters["telescope_random_error"]["value"] == pytest.approx(0.02)


def test_position_without_ground_or_utm_field_is_skipped(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.position": {
                "authoritative": "utm",
                "utm": {"x": _m(1), "y": _m(2), "z": _m(3)},
            }
        },
    )

    assert "array_element_position_ground" not in parameters
    assert parameters["array_element_position_utm"]["value"] == pytest.approx([1.0, 2.0, 3.0])


def test_common_optics_records_and_focal_surface(tmp_test_directory, bundles):
    properties, assets = _table_record("telescope.optics.properties")
    incidence, incidence_assets = _table_record("telescope.optics.primary.incidence_angle")
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            **properties,
            **incidence,
            "telescope.optics.bounding_sphere": _m(15.0),
            "telescope.optics.effective_focal_length": {
                "mean": _m(28.0),
                "x_z_plane": _m(28.1),
                "y_z_plane": _m(28.2),
                "x_offset": _m(0.1),
                "y_offset": _m(0.2),
            },
            "telescope.optics.focal_surface": {
                "shape": _surface(),
                "focal_length": _m(28.0),
                "focus_offset": {
                    "axial_offset": _m(0.1),
                    "reference_zenith_angle": _m(20.0, "deg"),
                    "cosine_scale": _m(0.2),
                    "sine_scale": _m(0.3),
                },
                "pixel_orientation": {"value": "optical_axis"},
            },
        },
        {**assets, **incidence_assets},
    )

    assert parameters["telescope_sphere_radius"]["value"] == pytest.approx(15.0)
    assert parameters["effective_focal_length"]["value"] == pytest.approx(
        [2800.0, 2810.0, 2820.0, 10.0, 20.0]
    )
    assert parameters["focal_surface_parameters"]["value"][1] == pytest.approx(0.5)
    assert parameters["focal_surface_ref_radius"]["value"] == pytest.approx(200.0)
    assert parameters["focal_length"]["value"] == pytest.approx(2800.0)
    assert parameters["focus_offset"]["value"] == pytest.approx([10.0, 20.0, 20.0, 30.0])
    assert parameters["pixels_parallel"]["value"] == 1
    assert parameters["optics_properties"]["value"] == "table-1.0.0.ecsv"
    assert parameters["primary_mirror_incidence_angle"]["file"] is True
    assert "table-1.0.0.ecsv" in tables


def test_pixel_orientation_given_as_plain_value(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {"telescope.optics.focal_surface": {"pixel_orientation": "module_optical_axis"}},
    )

    assert parameters["pixels_parallel"]["value"] == 3


def test_segmented_primary_records(tmp_test_directory, bundles):
    base = "telescope.optics.primary"
    reflectivity, assets = _table_record(f"{base}.reflectivity", "reflectivity-1.0.0.ecsv")
    facets, facet_assets = _table_record(f"{base}.segmented.facets", "mirror_list.ecsv", _FACETS)
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            **reflectivity,
            **facets,
            f"{base}.type": {"selected": "segmented"},
            f"{base}.segmentation": {
                "value": [
                    {
                        "kind": "hexagon",
                        "count": 1,
                        "x": _m(0.0),
                        "y": _m(0.0),
                        "diameter": _m(1.2),
                        "rotation": _m(0.0, "deg"),
                    }
                ]
            },
            f"{base}.degradation": {"factor": {"value": 0.9}, "map": {"value": None}},
            f"{base}.surface_scattering": {
                "sigma_1": _m(0.01, "deg"),
                "fraction_2": {"value": 0.1},
                "sigma_2": _m(0.02, "deg"),
            },
            f"{base}.segmented.facet_focal_length": _m(28.0),
            f"{base}.segmented.alignment_distance": _m(34.0),
            f"{base}.segmented.focal_length_variation": {
                "gaussian_sigma": _m(0.01),
                "top_hat_width": _m(0.02),
            },
            f"{base}.segmented.dish": {
                "shape": "parabolic",
                "shape_length": _m(28.0),
                "vertex_offset": _m(0.5),
            },
            f"{base}.segmented.facet_orientation": {
                axis: {
                    "sigma": _m(0.1, "deg"),
                    "reference_zenith_angle": _m(20.0, "deg"),
                    "cosine_scale": _m(0.2, "deg"),
                    "sine_scale": _m(0.3, "deg"),
                }
                for axis in ("horizontal", "vertical")
            },
        },
        {**assets, **facet_assets},
    )

    assert parameters["mirror_list"]["value"] == "mirror_list.ecsv"
    assert "mirror_list.ecsv" in tables
    assert parameters["mirror_reflectivity"]["file"] is True
    assert parameters["primary_mirror_segmentation"]["value"][0]["diameter"]["unit"] == "cm"
    assert parameters["primary_mirror_segmentation"]["value"][0]["diameter"]["value"] == (
        pytest.approx(120.0)
    )
    assert parameters["mirror_degraded_reflection"]["value"] == pytest.approx(0.9)
    assert parameters["primary_mirror_degraded_map"]["value"] is None
    assert parameters["mirror_reflection_random_angle"]["value"] == pytest.approx([0.01, 0.1, 0.02])
    assert parameters["mirror_focal_length"]["value"] == pytest.approx(2800.0)
    assert parameters["mirror_align_random_distance"]["value"] == pytest.approx(3400.0)
    assert parameters["random_focal_length"]["value"] == pytest.approx([1.0, 2.0])
    assert parameters["parabolic_dish"]["value"] is True
    assert parameters["dish_shape_length"]["value"] == pytest.approx(2800.0)
    assert parameters["mirror_offset"]["value"] == pytest.approx(50.0)
    assert parameters["mirror_align_random_horizontal"]["value"] == pytest.approx(
        [0.1, 20.0, 0.2, 0.3]
    )
    assert parameters["mirror_align_random_vertical"]["value"][0] == pytest.approx(0.1)
    assert parameters["mirror_class"]["value"] == 0


def test_dish_vertex_offset_yields_to_aspheric_vertex_offset(tmp_test_directory, bundles):
    base = "telescope.optics.primary"
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            f"{base}.aspheric.vertex_offset": _m(0.25),
            f"{base}.segmented.dish": {
                "shape": "spherical",
                "shape_length": _m(28.0),
                "vertex_offset": _m(0.5),
            },
        },
    )

    assert parameters["mirror_offset"]["value"] == pytest.approx(25.0)
    assert parameters["parabolic_dish"]["value"] is False


def test_aspheric_dual_mirror_telescope_records(tmp_test_directory, bundles):
    primary = "telescope.optics.primary"
    secondary = "telescope.optics.secondary"
    reflectivity, assets = _table_record(f"{secondary}.reflectivity", "secondary-1.0.0.ecsv")
    incidence, incidence_assets = _table_record(
        f"{secondary}.incidence_angle", "secondary-angle-1.0.0.ecsv"
    )
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            **reflectivity,
            **incidence,
            "telescope.optics.type": {"selected": "dual_mirror"},
            f"{primary}.type": {"selected": "aspheric"},
            f"{primary}.aspheric.diameter": _m(23.0),
            f"{primary}.aspheric.hole_diameter": _m(0.5),
            f"{primary}.aspheric.surface": _surface(),
            f"{secondary}.diameter": _m(5.0),
            f"{secondary}.hole_diameter": _m(0.3),
            f"{secondary}.surface": _surface(offset=-1.0),
            f"{secondary}.degradation": {"factor": {"value": 0.8}, "map": {"value": None}},
            f"{secondary}.baffle": {
                "enabled": True,
                "start": _m(1.0),
                "end": _m(2.0),
                "start_radius": _m(0.4),
                "wall_thickness": _m(0.01),
                "end_radius": _m(0.4),
            },
            f"{secondary}.shadow": {"diameter": _m(5.0), "offset": _m(0.2)},
        },
        {**assets, **incidence_assets},
    )

    assert parameters["mirror_class"]["value"] == 2
    assert parameters["mirror_list"]["value"] is None
    assert parameters["primary_mirror_diameter"]["value"] == pytest.approx(2300.0)
    assert parameters["primary_mirror_hole_diameter"]["value"] == pytest.approx(50.0)
    assert parameters["primary_mirror_parameters"]["value"][1] == pytest.approx(0.5)
    assert parameters["primary_mirror_ref_radius"]["value"] == pytest.approx(200.0)
    assert parameters["secondary_mirror_diameter"]["value"] == pytest.approx(500.0)
    assert parameters["secondary_mirror_hole_diameter"]["value"] == pytest.approx(30.0)
    assert parameters["secondary_mirror_parameters"]["value"][0] == pytest.approx(-1.0)
    assert parameters["secondary_mirror_ref_radius"]["value"] == pytest.approx(200.0)
    assert parameters["secondary_mirror_degraded_reflection"]["value"] == pytest.approx(0.8)
    assert parameters["secondary_mirror_degraded_map"]["value"] is None
    assert parameters["secondary_mirror_reflectivity"]["file"] is True
    assert parameters["secondary_mirror_incidence_angle"]["file"] is True
    # Equal end and start radius is written as 0 (sim_telarray: end radius = start radius).
    assert parameters["secondary_mirror_baffle"]["value"] == pytest.approx(
        [100.0, 200.0, 40.0, 1.0, 0.0]
    )
    # A shadow with the secondary's diameter is written as -1 (use the secondary diameter).
    assert parameters["secondary_mirror_shadow_diameter"]["value"] == pytest.approx(-1.0)
    assert parameters["secondary_mirror_shadow_offset"]["value"] == pytest.approx(20.0)


def test_baffle_end_radius_and_shadow_diameter_differing_from_secondary(
    tmp_test_directory, bundles
):
    secondary = "telescope.optics.secondary"
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.optics.type": {"selected": "dual_mirror"},
            f"{secondary}.diameter": _m(5.0),
            f"{secondary}.baffle": {
                "enabled": True,
                "start": _m(1.0),
                "end": _m(2.0),
                "start_radius": _m(0.4),
                "wall_thickness": _m(0.01),
                "end_radius": _m(0.5),
            },
            f"{secondary}.shadow": {"diameter": _m(4.0), "offset": _m(0.2)},
        },
    )

    assert parameters["secondary_mirror_baffle"]["value"][4] == pytest.approx(50.0)
    assert parameters["secondary_mirror_shadow_diameter"]["value"] == pytest.approx(400.0)
    assert parameters["secondary_mirror_segmentation"]["value"] is None


def test_disabled_baffle_is_not_written(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {"telescope.optics.secondary.baffle": {"enabled": False}},
    )

    assert "secondary_mirror_baffle" not in parameters


def test_secondary_segmentation_rows(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.optics.type": {"selected": "dual_mirror"},
            "telescope.optics.secondary.segmentation": {
                "value": [
                    {
                        "kind": "circle",
                        "count": 1,
                        "x": _m(0.0),
                        "y": _m(0.0, "cm"),
                        "diameter": _m(1.0),
                        "rotation": _m(0.0, "deg"),
                    }
                ]
            },
        },
    )

    row = parameters["secondary_mirror_segmentation"]["value"][0]
    assert row["diameter"] == {"value": pytest.approx(100.0), "unit": "cm"}
    assert row["y"]["unit"] == "cm"
    assert row["kind"] == "circle"


def test_segmentation_without_rows_is_none():
    assert export_telescope._segmentation_rows({"value": None}) is None


def test_structure_obscuration_writes_structure_table_and_parametrised_transmission(
    tmp_test_directory, bundles
):
    path = "telescope.optics.obscuration.structure.geometry"
    structure, assets = _table_record(path, "structure-1.0.0.ecsv")
    parameters, tables = _export(
        tmp_test_directory,
        bundles,
        {
            **structure,
            "telescope.optics.obscuration.type": {"selected": "structure"},
            "telescope.optics.obscuration.parametrised.transmission": {
                "function": "exponential",
                "on_axis": {"value": 0.95},
                "amplitude": {"value": 0.1},
                "angular_scale": _m(5.0, "deg"),
                "power": {"value": 2.0},
                "outer_power": {"value": 1.0},
            },
        },
        assets,
    )

    assert parameters["telescope_structure"]["value"] == "structure-1.0.0.ecsv"
    assert "structure-1.0.0.ecsv" in tables
    assert parameters["telescope_transmission"]["value"] == pytest.approx(
        [0.95, 1.0, 0.1, 5.0, 2.0, 0.0]
    )


def test_outer_power_other_than_one_is_kept(tmp_test_directory, bundles):
    parameters, _ = _export(
        tmp_test_directory,
        bundles,
        {
            "telescope.optics.obscuration.parametrised.transmission": {
                "function": "other",
                "on_axis": {"value": 0.95},
                "amplitude": {"value": 0.1},
                "angular_scale": _m(5.0, "deg"),
                "power": {"value": 2.0},
                "outer_power": {"value": 3.0},
            },
        },
    )

    assert parameters["telescope_transmission"]["value"][5] == pytest.approx(3.0)


def test_software_controls_go_to_instrument_or_configuration_scope(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    prefix = "software.sim_telarray."
    table, assets = _table_record(prefix + "correct_nsb_for_altitude", "nsb-1.0.0.ecsv")
    records = telescope_parameters()
    for path, value in {
        prefix + "minimum_photoelectrons": {"value": 25},
        prefix + "minimum_photons": {"value": 300},
        prefix + "only_triggered_telescopes": {"value": True},
        prefix + "sampled_output": {"value": False},
        prefix + "simulated_samples": {"value": 96},
        prefix + "store_photoelectrons": {"value": 1},
        prefix + "tailcut_scale": {"value": 2.6},
        prefix + "trigger_simulation_window": {"samples": {"value": 62}, "start": {"value": 4}},
        **table,
    }.items():
        records[path] = record(OWNER, value)
    directory = Path(tmp_test_directory) / "software"
    write_bundle(directory, "LSTN-01", records, assets=assets)

    scopes = model_export.to_sim_telarray_scopes(directory, site, global_dir)
    instrument, _ = scopes["instrument"]
    configuration = {}
    for scope_parameters, _ in scopes.values():
        configuration.update(scope_parameters)

    assert instrument["only_triggered_telescopes"]["value"] is True
    assert instrument["fadc_bins"]["value"] == 96
    assert instrument["disc_bins"]["value"] == 62
    assert instrument["disc_start"]["value"] == 4
    assert configuration["min_photoelectrons"]["value"] == 25
    assert configuration["min_photons"]["value"] == 300
    assert configuration["tailcut_scale"]["value"] == pytest.approx(2.6)
    assert configuration["correct_nsb_spectrum_to_telescope_altitude"]["file"] is True
    assert "tailcut_scale" not in instrument


def test_site_without_airmass_scaling_writes_no_airmass(tmp_test_directory, bundles):
    telescope, _, global_dir = bundles
    site = Path(tmp_test_directory) / "OBS-no-airmass"
    records = {
        path: value
        for path, value in site_parameters().items()
        if path != "conditions.night_sky.airmass_scaling"
    }
    write_bundle(site, "OBS-North", records)

    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)

    assert "nsb_autoscale_airmass" not in parameters
