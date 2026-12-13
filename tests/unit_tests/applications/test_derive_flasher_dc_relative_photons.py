"""Tests for the derive-flasher-dc-relative-photons application."""

from pathlib import Path

import numpy as np
import pytest

from simtools.applications import derive_flasher_dc_relative_photons as app
from simtools.camera.flasher_dc_photons import PhotonCounts
from simtools.configuration.commandline_parser import CommandLineParser


def _photon_counts(values):
    """Photon counts with unit weights: weighted sums and squared-weight sums equal the counts."""
    values = np.asarray(values, dtype=np.float64)
    return PhotonCounts(values, values.copy())


def test_parser_defaults():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)
    args = parser.parse_args([])

    assert args.number_of_events == 1000
    assert args.flasher_photons is None
    assert args.instrument_seed == 1
    assert args.max_workers == 1
    assert args.simulation_seed == 1
    assert args.output_file is None
    assert args.parameter_version == "1.0.0"
    assert args.plot is False


def test_parser_scientific_photons():
    parser = CommandLineParser()
    parser.add_argument_definitions(app._ARGUMENTS)
    args = parser.parse_args(["--flasher_photons", "1e6"])

    assert args.flasher_photons == 1_000_000


def _camera(mocker):
    """Camera model stand-in: three pixels, the last one disabled."""
    return mocker.Mock(
        pixels={
            "x": [0.0, 10.0, 20.0],
            "y": [0.0, 0.0, 0.0],
            "pixel_shape": 2,
            "pixel_diameter": 2.0,
            "orientation": 0.0,
            "pix_on": [True, True, False],
        }
    )


def _patch_models(mocker, camera):
    telescope = mocker.Mock(camera=camera)
    calibration = mocker.Mock()
    calibration.name = "MSFx-FlashCam-DC"
    calibration.value.return_value = {
        "pixel_rate": {"value": 0.1, "unit": "GHz"},
        "relative_photons_at_pixel": {"table": "assets/old.ecsv"},
    }
    site = mocker.Mock()
    init = mocker.patch.object(
        app, "initialize_simulation_models", return_value=(telescope, site, calibration)
    )
    return telescope, calibration, init


def telescope_site(init):
    """Return the site model returned by the patched model initialisation."""
    return init.return_value[1]


def test_main_writes_relative_photons(mocker, tmp_test_directory, run_context):
    args = {
        "telescope": "MSTx-FlashCam",
        "site": "North",
        "model_version": "8.0.0",
        "number_of_events": 3,
        "flasher_photons": None,
        "instrument_seed": 5,
        "simulation_seed": 6,
        "max_workers": 2,
        "parameter_version": "1.0.0",
        "output_file": "map.json",
        "plot": False,
        "application_label": "test",
    }
    context = run_context.replace(args=args)
    mocker.patch.object(type(app.APPLICATION), "start", return_value=context)
    camera = _camera(mocker)
    telescope, calibration, init = _patch_models(mocker, camera)
    count = mocker.patch.object(
        app, "count_flasher_photons", return_value=_photon_counts([2, 6, 4])
    )
    write = mocker.patch.object(app.ModelDataWriter, "write_model_record")
    write_table = mocker.patch.object(app.ModelDataWriter, "write_product_data")

    app.main()

    init.assert_called_once()
    assert init.call_args.kwargs["telescope_name"] == "MSTx-FlashCam"
    assert init.call_args.kwargs["calibration_device_type"] == "flat_fielding_dc"
    assert count.call_args.args[:3] == (telescope, calibration, telescope_site(init))
    config = count.call_args.args[3]
    assert config["number_of_events"] == 3
    assert config["instrument_seed"] == 5
    assert count.call_args.kwargs == {"seed": 6, "max_workers": 2}
    output_path = context.paths.get_output_directory() / app.PARAMETER_NAME
    kwargs = write.call_args.kwargs
    assert kwargs["parameter"] == "light_source.emission.dc_illumination"
    assert kwargs["instrument"] == "MSFx-FlashCam-DC"
    assert kwargs["output_file"] == Path("map.json")
    assert kwargs["output_path"] == output_path
    assert kwargs["metadata_input_dict"] is context.args
    assert kwargs["value"] == {
        "pixel_rate": {"value": 0.1, "unit": "GHz"},
        "relative_photons_at_pixel": {"table": "flasher_dc_relative_photons_at_pixel-1.0.0.ecsv"},
    }
    table_kwargs = write_table.call_args.kwargs
    assert table_kwargs["output_file"] == (
        output_path / "flasher_dc_relative_photons_at_pixel-1.0.0.ecsv"
    )
    table = table_kwargs["product_data"]
    assert list(table["pixel_id"]) == [0, 1, 2]
    # Existing pixels with photons: mean of [2, 6] is 4; the disabled pixel is zero.
    assert list(table["relative_photons"]) == pytest.approx([0.5, 1.5, 0.0])
    # Model files are exported to a temporary directory outside the output and removed after the run.
    model_directory = Path(init.call_args.kwargs["model_directory"])
    assert context.paths.get_output_directory() not in model_directory.parents
    assert not model_directory.exists()


def test_main_plots_relative_photons(mocker, tmp_test_directory, run_context):
    args = {
        "telescope": "MSTx-FlashCam",
        "site": "North",
        "model_version": "8.0.0",
        "number_of_events": 1,
        "flasher_photons": 1e6,
        "instrument_seed": 1,
        "simulation_seed": 1,
        "max_workers": 1,
        "parameter_version": "1.0.0",
        "output_file": "map.json",
        "plot": True,
        "application_label": "test",
    }
    context = run_context.replace(args=args)
    mocker.patch.object(type(app.APPLICATION), "start", return_value=context)
    camera = _camera(mocker)
    _patch_models(mocker, camera)
    mocker.patch.object(app, "count_flasher_photons", return_value=_photon_counts([1, 3, 0]))
    mocker.patch.object(app.ModelDataWriter, "write_model_record")
    mocker.patch.object(app.ModelDataWriter, "write_product_data")
    plot_map = mocker.patch.object(app, "plot_pixel_map")
    plot_radial = mocker.patch.object(app, "plot_radial_map")

    app.main()

    plot_map.assert_called_once()
    plot_radial.assert_called_once()
    assert plot_map.call_args.args[1] is camera
    assert plot_map.call_args.args[2].name == "map"


def test_main_rejects_missing_calibration_device(mocker, run_context):
    args = {
        "telescope": "MSTx-FlashCam",
        "site": "North",
        "model_version": "8.0.0",
        "light_source": None,
        "number_of_events": 1,
        "flasher_photons": None,
        "instrument_seed": 1,
        "simulation_seed": 1,
        "max_workers": 1,
        "parameter_version": "1.0.0",
        "output_file": "map.json",
        "plot": False,
        "application_label": "test",
    }
    context = run_context.replace(args=args)
    mocker.patch.object(type(app.APPLICATION), "start", return_value=context)
    telescope = mocker.Mock(camera=_camera(mocker))
    mocker.patch.object(
        app, "initialize_simulation_models", return_value=(telescope, mocker.Mock(), None)
    )

    with pytest.raises(ValueError, match="No calibration device found for telescope MSTx-FlashCam"):
        app.main()


def test_record_file_name_defaults_to_record_and_version():
    assert app._record_file_name({"output_file": None, "parameter_version": "2.0.0"}) == (
        "light_source.emission.dc_illumination-2.0.0.json"
    )
    assert app._record_file_name({"output_file": "x.json", "parameter_version": "2.0.0"}) == (
        "x.json"
    )
