"""Unit tests for the conversion of model bundles to sim_telarray parameters."""

from pathlib import Path

import pytest
from astropy.table import Table

from simtools.model import export_common, model_export
from tests.unit_tests.builders.model_export import (
    record,
    write_bundle,
)


def test_site_and_global_records_use_sim_telarray_names(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["epsg_code"]["value"] == 32628
    assert parameters["corsika_observation_level"]["value"] == pytest.approx(2156.0)
    assert parameters["reference_point_altitude"]["value"] == pytest.approx(2177.0)
    assert parameters["iobuf_maximum"]["value"] == 1000000000
    assert parameters["corsika_first_interaction_height"]["value"] == pytest.approx(0.0)
    assert parameters["corsika_first_interaction_height"]["unit"] == "cm"
    assert parameters["epsg_code"]["path"] == "array.location"
    assert parameters["iobuf_maximum"]["path"] == "software.sim_telarray.input_buffer_limit"


def test_file_parameter_is_written_as_ecsv_table(tmp_test_directory):
    root = Path(tmp_test_directory) / "file_bundle"
    ecsv = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: x, datatype: float64}\nx\n1.0\n2.0\n"
    filter_path = "assets/LSTN-design/telescope.camera.entrance.window.filter.transmission"
    write_bundle(
        root / "LSTN-01",
        "LSTN-01",
        {
            "telescope.camera.entrance.window.type": record("LSTN-design", {"selected": "filter"}),
            "telescope.camera.entrance.window.filter.transmission": record(
                "LSTN-design",
                {"table": f"{filter_path}/camera_filter-1.0.0.ecsv"},
            ),
        },
        assets={f"{filter_path}/camera_filter-1.0.0.ecsv": ecsv},
    )
    write_bundle(root / "OBS-North", "OBS-North", {})
    write_bundle(root / "global", "global", {})
    parameters, tables = model_export.to_sim_telarray_parameters(
        root / "LSTN-01", root / "OBS-North", root / "global"
    )
    assert parameters["camera_filter"]["file"] is True
    assert parameters["camera_filter"]["value"] == "camera_filter-1.0.0.ecsv"
    assert parameters["camera_filter"]["type"] == "file"
    assert Table.read(tables["camera_filter-1.0.0.ecsv"].splitlines(), format="ascii.ecsv")[
        "x"
    ].tolist() == [
        1.0,
        2.0,
    ]


def _light_source_parameters(**overrides):
    """Illuminator bundle parameters; ``overrides`` replace whole records by path."""
    owner = "ILLN-design"
    parameters = {
        "light_source.type": record(owner, {"selected": "illuminator"}),
        "light_source.emission.mode": record(owner, {"selected": "flasher"}),
        "light_source.emission.angular_distribution": record(
            owner, {"type": "isotropic", "width": {"unit": "deg", "value": 0.0}}
        ),
        "light_source.emission.external_trigger": record(owner, {"value": False}),
        "light_source.emission.spectrum": record(
            owner, {"type": "monochromatic", "wavelength": {"unit": "nm", "value": 300}}
        ),
        "light_source.emission.photons_per_pulse": record(
            owner,
            {
                "emitted": 10000000000,
                "variations": [
                    {
                        "distribution": {"sigma": 0.05, "type": "gaussian"},
                        "relative": True,
                        "scope": "pulse",
                    }
                ],
            },
        ),
        "light_source.emission.pulse_shape": record(
            owner,
            {"type": "gaussian", "width": {"unit": "ns", "value": 0.0}},
        ),
        "light_source.position": record(
            owner,
            {
                "authoritative": "utm",
                "ground": {
                    "frame": "ground",
                    "x": {"unit": "m", "value": -587.18},
                    "y": {"unit": "m", "value": 2.75},
                    "z": {"unit": "m", "value": 137.0},
                },
                "utm": {
                    "frame": "utm",
                    "reference_point": "ground_level",
                    "x": {"unit": "m", "value": 217592.2},
                    "y": {"unit": "m", "value": 3184479.9},
                    "z": {"unit": "m", "value": 2295.0},
                },
            },
        ),
        "light_source.positioner.emission_point": record(
            owner,
            {
                "frame": "device",
                "x": {"unit": "m", "value": 0},
                "y": {"unit": "m", "value": 0},
                "z": {"unit": "m", "value": 2.0},
            },
        ),
        "software.sim_telarray.light_pulse_offset": record(owner, {"unit": "ns", "value": 0.0}),
        "software.simtools.photon_bunch_size": record(owner, {"value": 1}),
    }
    parameters.update(overrides)
    return parameters


@pytest.fixture
def illuminator_bundle(tmp_test_directory):
    directory = Path(tmp_test_directory) / "ILLN-01"
    write_bundle(directory, "ILLN-01", _light_source_parameters())
    return directory


def test_illuminator_bundle_maps_to_sim_telarray_flasher_entries(illuminator_bundle, bundles):
    _, site, global_dir = bundles
    parameters, tables = model_export.to_sim_telarray_parameters(
        illuminator_bundle, site, global_dir
    )

    assert parameters["flasher_type"]["value"] == "illuminator"
    assert parameters["flasher_wavelength"]["value"] == pytest.approx(300.0)
    assert parameters["flasher_photons"]["value"] == 10000000000
    assert parameters["flasher_var_photons"]["value"] == pytest.approx(0.05)
    assert parameters["flasher_pulse_shape"]["value"] == ["Gauss", 0.0, 0.0]
    assert parameters["flasher_pulse_shape"]["unit"] == [None, "ns", "ns"]
    assert parameters["flasher_external_trigger"]["value"] is False
    assert parameters["array_element_position_utm"]["value"] == [
        pytest.approx(217592.2),
        pytest.approx(3184479.9),
        pytest.approx(2295.0),
    ]
    assert parameters["illuminator_tower_height"]["value"] == pytest.approx(2.0)
    assert "nsb_autoscale_airmass" not in parameters
    assert tables == {}


def test_flat_fielding_flasher_position_is_written_in_cm(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    overrides = {
        "light_source.type": record("LSFN-design", {"selected": "flat_fielding"}),
        "light_source.emission.pulse_shape": record(
            "LSFN-design",
            {
                "type": "gaussian_exponential",
                "width": {"unit": "ns", "value": 1.59},
                "exponential_decay": {"unit": "ns", "value": 0.4},
            },
        ),
        "light_source.position": record(
            "LSFN-design",
            {
                "frame": "primary_mirror_frame",
                "x": {"unit": "m", "value": 0.0},
                "y": {"unit": "m", "value": 0.2},
                "z": {"unit": "m", "value": 3.1084},
            },
        ),
    }
    parameters_in = _light_source_parameters(**overrides)
    del parameters_in["light_source.positioner.emission_point"]
    directory = Path(tmp_test_directory) / "LSFN-design"
    write_bundle(directory, "LSFN-design", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)

    assert parameters["flasher_type"]["value"] == "flat_fielding"
    assert parameters["flasher_position"]["value"][:2] == [
        pytest.approx(0.0),
        pytest.approx(20.0),
    ]
    assert parameters["flasher_position"]["value"][2] == pytest.approx(310.84)
    assert parameters["flasher_position"]["value"][3] == "primary_mirror_frame"
    assert parameters["flasher_pulse_shape"]["value"] == ["Gauss-Exponential", 1.59, 0.4]
    assert "illuminator_tower_height" not in parameters


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"light_source.type": record("ILLN-design", {"selected": "laser"})},
            "has no sim_telarray flasher type",
        ),
        (
            {"light_source.emission.mode": record("ILLN-design", {"selected": "continuous"})},
            "has no sim_telarray flasher mode",
        ),
        (
            {
                "light_source.emission.spectrum": record(
                    "ILLN-design", {"type": "continuum", "wavelength": {"unit": "nm", "value": 1}}
                )
            },
            "has no sim_telarray wavelength",
        ),
        (
            {
                "light_source.emission.pulse_shape": record(
                    "ILLN-design", {"type": "unknown_shape", "width": {"unit": "ns", "value": 0}}
                )
            },
            "has no sim_telarray pulse shape",
        ),
        (
            {
                "light_source.emission.photons_per_pulse": record(
                    "ILLN-design", {"emitted": 1, "variations": []}
                )
            },
            "exactly one variation",
        ),
        (
            {
                "light_source.emission.photons_per_pulse": record(
                    "ILLN-design",
                    {
                        "emitted": 1,
                        "variations": [
                            {
                                "distribution": {"sigma": 0.1, "type": "gaussian"},
                                "relative": False,
                                "scope": "pulse",
                            }
                        ],
                    },
                )
            },
            "relative per-pulse gaussian",
        ),
        (
            {
                "light_source.positioner.emission_point": record(
                    "ILLN-design",
                    {
                        "frame": "device",
                        "x": {"unit": "m", "value": 0.5},
                        "y": {"unit": "m", "value": 0},
                        "z": {"unit": "m", "value": 2.0},
                    },
                )
            },
            "must lie on the device axis",
        ),
    ],
)
def test_light_source_records_without_a_sim_telarray_name_are_rejected(
    tmp_test_directory, bundles, overrides, message
):
    _, site, global_dir = bundles
    directory = Path(tmp_test_directory) / "light"
    write_bundle(directory, "ILLN-01", _light_source_parameters(**overrides))
    with pytest.raises(export_common.ModelExportError, match=message):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_emission_point_of_a_flat_fielding_source_is_rejected(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    overrides = {"light_source.type": record("LSFN-design", {"selected": "flat_fielding"})}
    directory = Path(tmp_test_directory) / "flat"
    write_bundle(directory, "LSFN-design", _light_source_parameters(**overrides))
    with pytest.raises(
        export_common.ModelExportError, match="only illuminators have an emission point"
    ):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_site_parameters_without_telescope(bundles):
    _, site, global_dir = bundles
    parameters, tables = model_export.to_sim_telarray_site_parameters(site, global_dir)

    assert parameters["iobuf_maximum"]["value"] == 1000000000
    assert parameters["corsika_first_interaction_height"]["value"] == pytest.approx(0.0)
    assert "nsb_autoscale_airmass" not in parameters
    assert tables == {}


def test_telescope_scope_keeps_airmass_and_configuration_scope_separate(bundles):
    telescope, site, global_dir = bundles
    scopes = model_export.to_sim_telarray_scopes(telescope, site, global_dir)
    assert "nsb_autoscale_airmass" in scopes["instrument"][0]
    assert "min_photons" not in scopes["instrument"][0]
    assert "iobuf_maximum" in scopes["global"][0]


def test_scopes_with_the_same_sim_telarray_name_cannot_be_merged(bundles):
    telescope, _, _ = bundles
    bundle = export_common.load_bundle(telescope)
    first = export_common.Output()
    second = export_common.Output()
    first.put("camera_pixels", 1855, bundle, "telescope.camera.pixels.count")
    second.put("camera_pixels", 1855, bundle, "telescope.camera.pixels.count")
    with pytest.raises(export_common.ModelExportError, match="produced in two scopes"):
        export_common.merge_outputs([first, second])


def _spectrum_ecsv(wavelengths):
    rows = "\n".join(f"{wavelength} 1.0" for wavelength in wavelengths)
    return (
        "# %ECSV 1.0\n# ---\n# datatype:\n"
        "# - {name: wavelength, unit: nm, datatype: float64}\n"
        "# - {name: relative_intensity, datatype: float64}\n"
        f"wavelength relative_intensity\n{rows}\n"
    )


def _table_spectrum_bundle(directory, wavelengths):
    reference = "assets/ILLN-design/light_source.emission.spectrum/spectrum-1.0.0.ecsv"
    write_bundle(
        directory,
        "ILLN-01",
        _light_source_parameters(
            **{
                "light_source.emission.spectrum": record("ILLN-design", {"table": reference}),
            }
        ),
        assets={reference: _spectrum_ecsv(wavelengths)},
    )
    return directory


def test_table_spectrum_with_one_wavelength_maps_to_the_flasher_wavelength(
    tmp_test_directory, bundles
):
    _, site, global_dir = bundles
    directory = _table_spectrum_bundle(Path(tmp_test_directory) / "ILLN-table", [355.0])
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["flasher_wavelength"]["value"] == pytest.approx(355.0)


def test_table_spectrum_with_several_wavelengths_is_rejected(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    directory = _table_spectrum_bundle(Path(tmp_test_directory) / "ILLN-table", [300.0, 400.0])
    with pytest.raises(export_common.ModelExportError, match="table of 2 wavelengths"):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


@pytest.mark.parametrize("both", [False, True])
def test_photons_at_pixel_map_to_the_at_pixel_entries(tmp_test_directory, bundles, both):
    _, site, global_dir = bundles
    parameters_in = _light_source_parameters(
        **{
            "light_source.emission.photons_per_pulse": record(
                "ILLN-design",
                {
                    "at_pixel": 245,
                    **({"emitted": 7} if both else {}),
                    "variations": [
                        {
                            "distribution": {"sigma": 0.0, "type": "gaussian"},
                            "relative": True,
                            "scope": "pulse",
                        }
                    ],
                },
            )
        }
    )
    directory = Path(tmp_test_directory) / "ILLN-at-pixel"
    write_bundle(directory, "ILLN-01", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["flasher_photons_at_pixel"]["value"] == 245
    assert parameters["flasher_var_photons_at_pixel"]["value"] == pytest.approx(0.0)
    if both:
        assert parameters["flasher_photons"]["value"] == 7
    else:
        assert "flasher_photons" not in parameters


def test_gaussian_spectrum_maps_to_its_peak_wavelength(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    spectrum = {
        "type": "gaussian",
        "wavelength": {"unit": "nm", "value": 365.0},
        "fwhm": {"unit": "nm", "value": 10.0},
    }
    parameters_in = _light_source_parameters(
        **{"light_source.emission.spectrum": record("ILLN-design", spectrum)}
    )
    directory = Path(tmp_test_directory) / "ILLN-gaussian"
    write_bundle(directory, "ILLN-01", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["flasher_wavelength"]["value"] == pytest.approx(365.0)
