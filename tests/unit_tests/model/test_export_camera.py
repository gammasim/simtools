"""Unit tests of export_camera (conversion of model bundles to sim_telarray)."""

from pathlib import Path

import pytest

from simtools.model import export_common, model_export
from tests.unit_tests.builders.model_export import (
    record,
    telescope_parameters,
    write_bundle,
)


def test_per_pixel_rate_and_transmission_follow_sim_telarray_lists(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["nsb_pixel_rate"]["value"] == [pytest.approx(0.2)] * 1855
    assert parameters["nsb_pixel_rate"]["unit"] == "GHz"
    assert parameters["telescope_transmission"]["value"] == [
        pytest.approx(0.969),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]


def test_sum_saturation_null_and_inherited_low_gain(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["fadc_max_sum"]["value"] == 16777215
    assert "fadc_lg_max_sum" not in parameters
    assert parameters["fadc_lg_max_signal"]["value"] == 4249


def test_window_filter_branch_writes_filter_tables(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    filter_ecsv = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: x, datatype: float64}\nx\n1.0\n"
    angle_ecsv = "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: y, datatype: float64}\ny\n0.5\n"
    base = "assets/LSTN-design/telescope.camera.entrance.window.filter"
    parameters_in = telescope_parameters()
    parameters_in.update(
        {
            "telescope.camera.entrance.window.filter.transmission": record(
                "LSTN-design", {"table": f"{base}.transmission/camera_filter-1.0.0.ecsv"}
            ),
            "telescope.camera.entrance.window.filter.incidence_angle": record(
                "LSTN-design", {"table": f"{base}.incidence_angle/angle-1.0.0.ecsv"}
            ),
        }
    )
    directory = Path(tmp_test_directory) / "window-filter"
    write_bundle(
        directory,
        "LSTN-01",
        parameters_in,
        assets={
            f"{base}.transmission/camera_filter-1.0.0.ecsv": filter_ecsv,
            f"{base}.incidence_angle/angle-1.0.0.ecsv": angle_ecsv,
        },
    )
    parameters, tables = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["camera_filter"]["value"] == "camera_filter-1.0.0.ecsv"
    assert parameters["camera_filter_photon_incident_angle"]["value"] == "angle-1.0.0.ecsv"
    assert set(tables) >= {"camera_filter-1.0.0.ecsv", "angle-1.0.0.ecsv"}


def test_traced_window_is_rejected(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.entrance.window.type"] = record(
        "LSTN-design", {"selected": "traced"}
    )
    parameters_in["telescope.camera.entrance.window.traced.geometry"] = record(
        "LSTN-design", {"shape": "flat", "thickness": {"unit": "m", "value": 0.01}}
    )
    directory = Path(tmp_test_directory) / "traced"
    write_bundle(directory, "LSTN-01", parameters_in)
    with pytest.raises(export_common.ModelExportError, match="cannot trace a camera window"):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_window_without_type_is_rejected(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    del parameters_in["telescope.camera.entrance.window.type"]
    parameters_in["telescope.camera.entrance.window.filter.transmission"] = record(
        "LSTN-design", {"table": "assets/x.ecsv"}
    )
    directory = Path(tmp_test_directory) / "no-type"
    write_bundle(directory, "LSTN-01", parameters_in)
    with pytest.raises(export_common.ModelExportError, match="is missing"):
        model_export.to_sim_telarray_parameters(directory, site, global_dir)


def test_equalisation_without_adjust_gain_writes_flatfielding_only(bundles):
    telescope, site, global_dir = bundles
    parameters, _ = model_export.to_sim_telarray_parameters(telescope, site, global_dir)
    assert parameters["flatfielding"]["value"] is True
    assert "adjust_gain" not in parameters


def test_equalisation_with_adjust_gain_writes_both_fields(tmp_test_directory, bundles):
    _, site, global_dir = bundles
    parameters_in = telescope_parameters()
    parameters_in["telescope.camera.photodetector.equalisation"] = record(
        "MSTN-design",
        {"adjust_gain": {"unit": "dimensionless", "value": 1.2}, "flatfielding": False},
    )
    directory = Path(tmp_test_directory) / "equalisation"
    write_bundle(directory, "MSTN-01", parameters_in)
    parameters, _ = model_export.to_sim_telarray_parameters(directory, site, global_dir)
    assert parameters["adjust_gain"]["value"] == pytest.approx(1.2)
    assert parameters["flatfielding"]["value"] is False


def _gaussian(sigma, scope, **extra):
    return {
        "scope": scope,
        "relative": False,
        "distribution": {"type": "gaussian", "sigma": sigma, "unit": "count"},
        **extra,
    }


def _pedestal_parameters(variations, calibration_errors=None):
    parameters_in = telescope_parameters()
    channel = {"nominal": {"unit": "count", "value": 400.0}, "variations": variations}
    if calibration_errors is not None:
        channel["calibration_errors"] = calibration_errors
    parameters_in["telescope.camera.signal_chain.pedestal"] = record(
        "LSTN-design", {"per": "sample", "channels": {"high_gain": channel}}
    )
    return parameters_in


def _convert_pedestal(tmp_test_directory, bundles, name, parameters_in):
    _, site, global_dir = bundles
    directory = Path(tmp_test_directory) / name
    write_bundle(directory, "LSTN-01", parameters_in)
    return model_export.to_sim_telarray_parameters(directory, site, global_dir)[0]


def test_pedestal_variations_map_to_their_sim_telarray_names(tmp_test_directory, bundles):
    parameters = _convert_pedestal(
        tmp_test_directory,
        bundles,
        "pedestal",
        _pedestal_parameters(
            [
                _gaussian(0.4, "channel"),
                _gaussian(0.2, "adc", lifetime="setup"),
                _gaussian(0.04, "event", shared_across="telescope_channels"),
            ],
            [_gaussian(0.5, "channel")],
        ),
    )
    assert parameters["fadc_pedestal"]["value"] == pytest.approx(400.0)
    assert parameters["fadc_var_pedestal"]["value"] == pytest.approx(0.4)
    assert parameters["fadc_dev_pedestal"]["value"] == pytest.approx(0.2)
    assert parameters["fadc_sysvar_pedestal"]["value"] == pytest.approx(0.04)
    assert parameters["fadc_err_pedestal"]["value"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("variations", "calibration_errors", "message"),
    [
        (
            [{**_gaussian(0.4, "channel"), "relative": True}],
            None,
            "only an absolute gaussian pedestal variation",
        ),
        (
            [
                {
                    **_gaussian(0.4, "channel"),
                    "distribution": {"type": "uniform", "width": 1.0, "unit": "count"},
                }
            ],
            None,
            "only an absolute gaussian pedestal variation",
        ),
        (
            [_gaussian(0.4, "channel"), _gaussian(0.1, "channel")],
            None,
            "more than one variation maps to fadc_var_pedestal",
        ),
        ([_gaussian(0.04, "event")], None, "has no sim_telarray equivalent"),
        ([_gaussian(0.04, "run")], None, "has no sim_telarray equivalent"),
        ([_gaussian(0.2, "channel", lifetime="setup")], None, "has no sim_telarray equivalent"),
        (
            [],
            [_gaussian(0.5, "channel"), _gaussian(0.1, "channel")],
            "one pedestal calibration error",
        ),
        ([], [_gaussian(0.5, "event")], "calibration error must have scope 'channel'"),
    ],
)
def test_unrepresentable_pedestal_is_rejected(
    tmp_test_directory, bundles, variations, calibration_errors, message
):
    with pytest.raises(export_common.ModelExportError, match=message):
        _convert_pedestal(
            tmp_test_directory,
            bundles,
            "pedestal-rejected",
            _pedestal_parameters(variations, calibration_errors),
        )
