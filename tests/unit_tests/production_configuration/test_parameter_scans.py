from pathlib import Path
from unittest.mock import Mock

import astropy.units as u
import pytest
import yaml
from astropy.table import Table
from jsonschema.exceptions import ValidationError

from simtools.data_model import product_checksum
from simtools.io.output_paths import OutputPaths
from simtools.production_configuration import jobs_io, parameter_scans

_ANALOG_SUM_THRESHOLD = "telescope.camera.trigger.analog_sum.threshold"
_DIGITAL_SUM_THRESHOLD = "telescope.camera.trigger.digital_sum.threshold"
_MAJORITY_THRESHOLD = "telescope.camera.trigger.majority.threshold"
_MIN_PHOTONS = "software.sim_telarray.minimum_photons"
_NSB_SCALING = "conditions.night_sky.scaling"
_OVERWRITE_BASE = {"changes": {}}
_VALID_PARAMETER = {
    "name": "mp",
    "path": f"changes.LSTN-01.{_MIN_PHOTONS}",
    "values": [{"value": 0}],
}


def _base_args(tmp_test_directory, model_version="8.0.0"):
    return {
        "site": "North",
        "model_version": model_version,
        "array_layout_name": "LSTN-01",
        "threshold_parameter": _ANALOG_SUM_THRESHOLD,
        "simulation_software": ["corsika", "sim_telarray"],
        "azimuth_angle": 0.0 * u.deg,
        "zenith_angle": 20.0 * u.deg,
        "showers_per_run": 10000,
        "core_scatter": (20, 1900 * u.m),
        "view_cone": (0 * u.deg, 5 * u.deg),
        "number_of_runs": 10,
        "corsika_le_interaction": "urqmd",
        "corsika_he_interaction": "epos",
        "nsb_energy_range": (20 * u.MeV, 25 * u.MeV),
        "proton_energy_range": (2 * u.GeV, 2000 * u.GeV),
        "nsb_scaling_factor": 2,
        "trigger_thresholds": [220, 10, 10],
        "output_path": str(Path(tmp_test_directory) / "bias_curves"),
    }


def _base_job_rows():
    return [
        {
            "run_number": 1,
            "primary": "gamma",
            "azimuth_angle": 45 * u.deg,
            "zenith_angle": 20 * u.deg,
            "energy_min": 30 * u.GeV,
            "energy_max": 10 * u.TeV,
            "cores_per_shower": 10,
            "core_scatter_max": 200 * u.m,
            "view_cone_min": 0 * u.deg,
            "view_cone_max": 5 * u.deg,
            "showers_per_run": 1000,
            "nsb_rate": 0.24,
            "model_version": "8.0.0",
            "array_layout_name": "LSTN-01",
            "corsika_le_interaction": "urqmd",
            "corsika_he_interaction": "epos",
        }
    ]


def _write_expansion(tmp_test_directory, scan_config, base_metadata=None):
    """Write a base grid and a scan config, expand them, and return the scan grid file."""
    tmp_test_directory = Path(tmp_test_directory)
    scan_config_path = tmp_test_directory / "scan_config.yml"
    scan_config_path.write_text(yaml.safe_dump(scan_config), encoding="utf-8")
    base_grid = tmp_test_directory / "base_grid.ecsv"
    jobs_io.serialize_job_grid(
        _base_job_rows(), base_grid, metadata=base_metadata or {"site": "North"}
    )
    scan_grid = tmp_test_directory / "scan_grid.ecsv"
    parameter_scans.expand_job_grid_with_scan(base_grid, scan_config_path, scan_grid)
    return scan_grid


def _run_expansion(tmp_test_directory, scan_config):
    """Expand a base grid with a scan config and return (rows, metadata)."""
    scan_grid = _write_expansion(tmp_test_directory, scan_config)
    rows, metadata = jobs_io.read_job_grid(scan_grid)
    return rows, metadata


def _scan_config(parameter_scan):
    return {"label": "scan", "parameter_scan": parameter_scan}


@pytest.mark.parametrize(
    ("value", "expected"),
    [("20 MeV/25 MeV", "20MeV-25MeV"), (220.0, "220"), (2.5, "2.5")],
)
def test_format_value_for_name(value, expected):
    assert parameter_scans._format_value_for_name(value) == expected


def test_set_nested_parameter_creates_missing_path_and_sets_record_value():
    data = {}
    parameter_scans._set_nested_parameter(
        data, ["changes", "LSTN-01", _ANALOG_SUM_THRESHOLD], {"value": 220, "unit": "mV"}
    )
    assert data == {"changes": {"LSTN-01": {_ANALOG_SUM_THRESHOLD: {"value": 220, "unit": "mV"}}}}


def test_set_nested_parameter_replaces_existing_record_value():
    data = {"changes": {"LSTN-01": {_MIN_PHOTONS: {"value": 0}}}}
    parameter_scans._set_nested_parameter(data, ["changes", "LSTN-01", _MIN_PHOTONS], {"value": 50})
    assert data["changes"]["LSTN-01"][_MIN_PHOTONS] == {"value": 50}


def test_set_nested_parameter_rejects_non_dict_intermediate():
    with pytest.raises(TypeError, match="is not a dict"):
        parameter_scans._set_nested_parameter(
            {"changes": "not-a-dict"}, ["changes", "LSTN-01", _MIN_PHOTONS], {"value": 0}
        )


@pytest.mark.parametrize(
    "path",
    ["LSTN-01.software.sim_telarray.minimum_photons", "changes.LSTN-01"],
)
def test_split_change_path_rejects_paths_outside_changes(path):
    with pytest.raises(ValueError, match=r"must be 'changes\.<element>\.<path>'"):
        parameter_scans._split_change_path(path)


def test_split_change_path_keeps_dotted_record_path():
    assert parameter_scans._split_change_path(f"changes.LSTN-01.{_ANALOG_SUM_THRESHOLD}") == [
        "changes",
        "LSTN-01",
        _ANALOG_SUM_THRESHOLD,
    ]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("array.location.reference_point.latitude", {"value": 1, "unit": "rad"}),
        (_MIN_PHOTONS, {"value": 0}),
        (_NSB_SCALING, {"value": 1.5}),
        (_ANALOG_SUM_THRESHOLD, {"value": 220, "unit": "mV"}),
        (_DIGITAL_SUM_THRESHOLD, {"value": 22, "unit": "count"}),
        (_MAJORITY_THRESHOLD, {"value": 10.5, "unit": "mV"}),
    ],
)
def test_validate_record_value_accepts_record_and_field_values(path, value):
    parameter_scans._validate_record_value(path, value)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("array.location.reference_point.latitude", {"value": 2, "unit": "rad"}),
        (_MIN_PHOTONS, {"value": -1}),
        (_MIN_PHOTONS, 5),
        (_ANALOG_SUM_THRESHOLD, 220),
        (_ANALOG_SUM_THRESHOLD, {"value": 220, "unit": "count"}),
        (_DIGITAL_SUM_THRESHOLD, {"value": 2.5, "unit": "count"}),
        (_MAJORITY_THRESHOLD, {"value": 10}),
    ],
)
def test_validate_record_value_rejects_invalid_values(path, value):
    with pytest.raises(ValueError, match=f"{path}: invalid value"):
        parameter_scans._validate_record_value(path, value)


@pytest.mark.parametrize(
    ("path", "match"),
    [
        ("telescope.camera.trigger.analog_sum.unknown", "'unknown' is not a field of parameter"),
        ("software.sim_telarray.unknown_parameter", "Unknown model parameter path"),
    ],
)
def test_validate_record_value_rejects_unknown_paths(path, match):
    with pytest.raises(ValueError, match=match):
        parameter_scans._validate_record_value(path, {"value": 1})


def test_expand_job_grid_with_scan_uses_sanitized_default_label(tmp_test_directory):
    scan_config = _scan_config(
        {
            "overwrite": {**_OVERWRITE_BASE, "changes": {}},
            "parameters": [
                {
                    "name": "min photons",
                    "path": f"changes.LSTN-01.{_MIN_PHOTONS}",
                    "values": [{"value": 0}, {"value": 50}],
                }
            ],
        }
    )
    rows, metadata = _run_expansion(tmp_test_directory, scan_config)

    assert rows[0]["model_parameter_set"] == "minphotons_0"
    assert rows[0]["scan_label"] == "minphotons_0"
    assert metadata["model_parameter_sets"] == {
        "minphotons_0": {"LSTN-01": {_MIN_PHOTONS: {"value": 0}}},
        "minphotons_50": {"LSTN-01": {_MIN_PHOTONS: {"value": 50}}},
    }


def test_expand_job_grid_with_scan_uses_explicit_label_and_job_grid_updates(tmp_test_directory):
    base_changes = {"OBS-North": {_NSB_SCALING: {"value": 2}}}
    scan_config = _scan_config(
        {
            "overwrite": {"changes": base_changes},
            "job_grid_updates": {"array_layout_name": "LSTN-01"},
            "parameters": [
                {
                    "name": _ANALOG_SUM_THRESHOLD,
                    "path": f"changes.LSTN-01.{_ANALOG_SUM_THRESHOLD}",
                    "values": [{"value": 220.0, "unit": "mV"}],
                    "label": "asum",
                    "label_separator": "",
                }
            ],
        }
    )
    rows, metadata = _run_expansion(tmp_test_directory, scan_config)

    assert rows[0]["model_parameter_set"] == "asum220"
    assert rows[0]["scan_label"] == "asum220"
    assert rows[0]["array_layout_name"] == "LSTN-01"
    assert metadata["model_parameter_sets"] == {
        "asum220": {
            **base_changes,
            "LSTN-01": {_ANALOG_SUM_THRESHOLD: {"value": 220, "unit": "mV"}},
        }
    }


def test_expand_job_grid_with_scan_builds_cartesian_product(tmp_test_directory):
    scan_config = _scan_config(
        {
            "overwrite": _OVERWRITE_BASE,
            "parameters": [
                {
                    "name": "mp",
                    "path": f"changes.LSTN-01.{_MIN_PHOTONS}",
                    "values": [{"value": 0}, {"value": 50}],
                    "label": "mp",
                },
                {
                    "name": "scale",
                    "path": f"changes.OBS-North.{_NSB_SCALING}",
                    "values": [{"value": 1}, {"value": 2}],
                    "label": "scale",
                },
            ],
        }
    )
    rows, metadata = _run_expansion(tmp_test_directory, scan_config)

    assert sorted(metadata["model_parameter_sets"]) == [
        "mp_0_scale_1",
        "mp_0_scale_2",
        "mp_50_scale_1",
        "mp_50_scale_2",
    ]
    assert metadata["model_parameter_sets"]["mp_50_scale_2"] == {
        "LSTN-01": {_MIN_PHOTONS: {"value": 50}},
        "OBS-North": {_NSB_SCALING: {"value": 2}},
    }
    assert len(rows) == 4


@pytest.mark.parametrize(
    ("overwrite", "parameters", "error"),
    [
        (
            {"changes": {"LSTN-01": {"telescope.camera.unknown": {"value": 1}}}},
            [_VALID_PARAMETER],
            "Unknown model parameter path",
        ),
        (
            {"changes": {"LSTN-01": {"telescope.camera.trigger.analog_sum.unknown": {"value": 1}}}},
            [_VALID_PARAMETER],
            "'unknown' is not a field of parameter",
        ),
        (
            {"changes": {"LSTN-01": {_MIN_PHOTONS: {"value": -1}}}},
            [_VALID_PARAMETER],
            f"{_MIN_PHOTONS}: invalid value",
        ),
        (
            _OVERWRITE_BASE,
            [
                {
                    "name": "mp",
                    "path": f"changes.LSTN-01.{_MIN_PHOTONS}",
                    "values": [{"value": -5}],
                }
            ],
            f"{_MIN_PHOTONS}: invalid value",
        ),
        (
            _OVERWRITE_BASE,
            [
                {
                    "name": "asum",
                    "path": f"changes.LSTN-01.{_ANALOG_SUM_THRESHOLD}",
                    "values": [220],
                }
            ],
            f"{_ANALOG_SUM_THRESHOLD}: invalid value",
        ),
        (
            _OVERWRITE_BASE,
            [
                {
                    "name": "mp",
                    "path": f"LSTN-01.{_MIN_PHOTONS}",
                    "values": [{"value": 0}],
                }
            ],
            "must be 'changes.<element>.<path>'",
        ),
    ],
)
def test_expand_job_grid_with_scan_rejects_invalid_changes(
    tmp_test_directory, overwrite, parameters, error
):
    scan_config = _scan_config({"overwrite": overwrite, "parameters": parameters})
    with pytest.raises(ValueError, match=error):
        _run_expansion(tmp_test_directory, scan_config)


@pytest.mark.parametrize(
    "parameter_scan",
    [
        {"overwrite": {"changes": {}}, "parameters": [], "version": "2.0.0"},
        {"overwrite": {"model_version": "8.0.0", "changes": {}}, "parameters": []},
        {
            "overwrite": _OVERWRITE_BASE,
            "parameters": [
                {
                    "name": "mp",
                    "path": f"changes.LSTN-01.{_MIN_PHOTONS}",
                    "values": [{"value": 0}],
                    "version": "2.0.0",
                }
            ],
        },
    ],
)
def test_expand_job_grid_with_scan_rejects_removed_keys(tmp_test_directory, parameter_scan):
    scan_config_path = Path(tmp_test_directory) / "scan_config.yml"
    scan_config_path.write_text(yaml.safe_dump(_scan_config(parameter_scan)), encoding="utf-8")
    with pytest.raises(ValidationError):
        parameter_scans.expand_job_grid_with_scan(
            Path(tmp_test_directory) / "base_grid.ecsv",
            scan_config_path,
            Path(tmp_test_directory) / "scan_grid.ecsv",
        )


def test_expand_job_grid_with_scan_validates_configuration(tmp_test_directory):
    scan_config_path = Path(tmp_test_directory) / "scan_config.yml"
    scan_config_path.write_text(
        yaml.safe_dump({"parameter_scan": {"overwrite": {}, "parameters": []}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        parameter_scans.expand_job_grid_with_scan(
            Path(tmp_test_directory) / "base_grid.ecsv",
            scan_config_path,
            Path(tmp_test_directory) / "scan_grid.ecsv",
        )


@pytest.mark.parametrize(
    ("meta", "expected_keys"),
    [
        (
            {
                "model_parameter_sets": {"set1": {"param": 1}},
                "site": "South",
                "simulation_software": ["sim_telarray"],
                "job_grid_summary": {"total": 10},
                "job_grid_format_version": "1.0",
                "unwanted_key": "should_be_removed",
            },
            {
                "model_parameter_sets",
                "site",
                "simulation_software",
                "job_grid_summary",
                "job_grid_format_version",
            },
        ),
        (
            {"ctao": {"product": {}}, "coordinate_system": None, "some_other_key": 1},
            {"ctao", "coordinate_system"},
        ),
        ({"some_other_key": "value", "random_key": 456}, set()),
    ],
)
def test_clean_scan_grid_metadata_keeps_only_essential_keys(
    tmp_test_directory, meta, expected_keys
):
    output_file = Path(tmp_test_directory) / "scan_grid.ecsv"
    table = Table([[1, 2], [3, 4]], names=["col1", "col2"])
    table.meta = meta
    table.write(output_file, format="ascii.ecsv", overwrite=True)

    parameter_scans._clean_scan_grid_metadata(str(output_file))

    assert set(Table.read(output_file, format="ascii.ecsv").meta) == expected_keys


def test_bias_curve_grid_uses_curve_specific_job_sizes(tmp_test_directory, run_context):
    args = _base_args(tmp_test_directory) | {
        "nsb_showers_per_run": 2000,
        "nsb_number_of_runs": 38,
        "proton_showers_per_run": 7500,
        "proton_number_of_runs": 10,
    }
    paths = OutputPaths(output_path=Path(args["output_path"]).resolve())
    for curve, definition in (
        ("nsb", ("gamma", "nsb_energy_range")),
        ("proton", ("proton", "proton_energy_range")),
    ):
        parameter_scans._generate_scan_grid(curve, definition, args, "LSTN-01", paths, run_context)
    nsb = jobs_io.read_job_grid(paths.get_output_directory(sub_dir="nsb") / "base_grid.ecsv")[0]
    proton = jobs_io.read_job_grid(paths.get_output_directory(sub_dir="proton") / "base_grid.ecsv")[
        0
    ]
    assert (len(nsb), nsb[0]["showers_per_run"]) == (38, 2000)
    assert (len(proton), proton[0]["showers_per_run"]) == (10, 7500)


def test_generate_scan_grid_writes_scan_config_and_expands_grid(tmp_test_directory, run_context):
    args = _base_args(tmp_test_directory)
    output_root = Path(args["output_path"]).expanduser().resolve()
    paths = OutputPaths(output_path=output_root)
    curve_directory = output_root / "nsb"

    parameter_scans._generate_scan_grid(
        "nsb",
        ("gamma", "nsb_energy_range"),
        args,
        "LSTN-01",
        paths,
        run_context,
    )

    scan_config_file = curve_directory / "scan_config.yaml"
    base_grid_file = curve_directory / "base_grid.ecsv"
    scan_grid_file = curve_directory / "scan_grid.ecsv"
    scan_config = yaml.safe_load(scan_config_file.read_text(encoding="utf-8"))
    assert scan_config["label"] == "nsb"
    assert scan_config["parameter_scan"]["parameters"][0]["label"] == "asum"
    assert scan_config["parameter_scan"]["parameters"][0]["label_separator"] == ""
    assert not (curve_directory / "workflow.yaml").exists()

    base_rows, _ = jobs_io.read_job_grid(base_grid_file)
    assert {row["primary"] for row in base_rows} == {"gamma"}
    assert {row["energy_min"].to_value(u.MeV) for row in base_rows} == {20.0}
    scan_rows, _ = jobs_io.read_job_grid(scan_grid_file)
    assert len(scan_rows) == len(base_rows) * 10
    assert scan_config["parameter_scan"]["overwrite"] == {
        "changes": {
            "LSTN-01": {
                _MIN_PHOTONS: {"value": 0},
                "software.sim_telarray.minimum_photoelectrons": {"value": 0},
            },
            "OBS-North": {_NSB_SCALING: {"value": 2}},
        }
    }


@pytest.mark.parametrize(
    ("algorithm", "expected_param"),
    [
        ("analog_sum", _ANALOG_SUM_THRESHOLD),
        ("digital_sum", _DIGITAL_SUM_THRESHOLD),
        ("majority", _MAJORITY_THRESHOLD),
    ],
)
def test_threshold_parameter_is_chosen_from_telescope_model(
    algorithm, expected_param, tmp_test_directory, run_context, mocker
):
    telescope_model = mocker.patch(
        "simtools.production_configuration.parameter_scans.TelescopeModel"
    ).return_value
    telescope_model.value.return_value = {"selected": algorithm}
    args = _base_args(tmp_test_directory)

    assert parameter_scans._threshold_param_name(args, "LSTN-01", run_context) == expected_param
    telescope_model.value.assert_called_once_with("telescope.camera.trigger.algorithm")


def test_threshold_values_require_explicit_scan():
    with pytest.raises(ValueError, match="trigger_thresholds"):
        parameter_scans._threshold_values()


def test_threshold_values_expand_configured_thresholds():
    assert parameter_scans._threshold_values([225, 3, 10]) == [225, 235, 245]


@pytest.mark.parametrize(
    ("trigger_thresholds", "error"),
    [
        ([225, 2], "must contain minimum threshold"),
        ([225, 0, 10], "positive integer"),
        ([225, 2.5, 10], "positive integer"),
        ([225, 2, 0], "step size must be positive"),
    ],
)
def test_invalid_configured_thresholds_are_rejected(trigger_thresholds, error):
    with pytest.raises(ValueError, match=error):
        parameter_scans._threshold_values(trigger_thresholds)


@pytest.mark.parametrize(
    ("threshold_parameter", "unit", "label"),
    [
        (_ANALOG_SUM_THRESHOLD, "mV", "asum"),
        (_DIGITAL_SUM_THRESHOLD, "count", "dsum"),
        (_MAJORITY_THRESHOLD, "mV", "discriminator"),
    ],
)
def test_scan_config_threshold_values_use_descriptor_shape(
    tmp_test_directory, threshold_parameter, unit, label
):
    args = {**_base_args(tmp_test_directory), "threshold_parameter": threshold_parameter}
    parameter_scan = parameter_scans._scan_config("nsb", "LSTN-01", args)["parameter_scan"]

    assert parameter_scan["parameters"][0]["values"][0] == {"value": 220, "unit": unit}
    assert parameter_scan["parameters"][0]["label"] == label


@pytest.mark.parametrize(
    ("curve_name", "min_photons", "min_photoelectrons"), [("nsb", 0, 0), ("proton", 50, 10)]
)
def test_scan_config_contains_curve_overwrite_and_trigger_scan(
    tmp_test_directory, curve_name, min_photons, min_photoelectrons
):
    args = _base_args(tmp_test_directory)
    scan_config = parameter_scans._scan_config(curve_name, "LSTN-01", args)

    assert scan_config["label"] == curve_name
    overwrite = scan_config["parameter_scan"]["overwrite"]
    assert set(overwrite) == {"changes"}
    assert overwrite["changes"]["OBS-North"] == {_NSB_SCALING: {"value": 2}}
    assert overwrite["changes"]["LSTN-01"] == {
        _MIN_PHOTONS: {"value": min_photons},
        "software.sim_telarray.minimum_photoelectrons": {"value": min_photoelectrons},
    }
    values = [{"value": value, "unit": "mV"} for value in range(220, 320, 10)]
    assert scan_config["parameter_scan"]["parameters"] == [
        {
            "name": _ANALOG_SUM_THRESHOLD,
            "path": f"changes.LSTN-01.{_ANALOG_SUM_THRESHOLD}",
            "values": values,
            "label": "asum",
            "label_separator": "",
        }
    ]
    assert "job_grid_updates" not in scan_config["parameter_scan"]


def test_threshold_scan_expands_to_descriptor_shaped_parameter_sets(tmp_test_directory):
    args = _base_args(tmp_test_directory)
    scan_config = parameter_scans._scan_config("nsb", "LSTN-01", args)
    scan_grid = _write_expansion(tmp_test_directory, scan_config)

    _, metadata = jobs_io.read_job_grid(scan_grid)
    record = metadata["model_parameter_sets"]["asum220"]["LSTN-01"][_ANALOG_SUM_THRESHOLD]
    assert record == {"value": 220, "unit": "mV"}


def test_validate_required_args_rejects_missing_required_argument(tmp_test_directory):
    args = _base_args(tmp_test_directory)
    args["site"] = ""
    with pytest.raises(ValueError, match="Missing required argument: --site"):
        parameter_scans.generate_scan_grids(args, Mock())


def test_expand_job_grid_with_scan_keeps_base_grid_metadata(tmp_test_directory):
    base_metadata = {
        "site": "North",
        "coordinate_system": "ha_dec",
        "ctao": {"product": {"data": {"model": {"url": "https://example.org/schema.yml"}}}},
    }
    scan_config_path = Path(tmp_test_directory) / "scan_config.yml"
    scan_config_path.write_text(
        yaml.safe_dump(
            _scan_config(
                {
                    "overwrite": _OVERWRITE_BASE,
                    "parameters": [
                        {
                            "name": _DIGITAL_SUM_THRESHOLD,
                            "path": f"changes.LSTN-01.{_DIGITAL_SUM_THRESHOLD}",
                            "values": [
                                {"value": 22, "unit": "count"},
                                {"value": 23, "unit": "count"},
                            ],
                            "label": "dsum",
                            "label_separator": "",
                        }
                    ],
                }
            )
        ),
        encoding="utf-8",
    )
    base_grid = Path(tmp_test_directory) / "base_grid.ecsv"
    jobs_io.serialize_job_grid(_base_job_rows(), base_grid, metadata=base_metadata)
    scan_grid = Path(tmp_test_directory) / "scan_grid.ecsv"

    parameter_scans.expand_job_grid_with_scan(base_grid, scan_config_path, scan_grid)
    scan_meta = Table.read(scan_grid, format="ascii.ecsv").meta

    base_cta = Table.read(base_grid, format="ascii.ecsv").meta["ctao"]
    scan_cta = dict(scan_meta["ctao"])
    assert scan_cta["product"].pop("sha256") != base_cta["product"].pop("sha256")
    assert scan_cta == base_cta
    assert product_checksum.verify_sha256(scan_grid)
    assert scan_meta["coordinate_system"] == "ha_dec"
    assert set(scan_meta["model_parameter_sets"]) == {"dsum22", "dsum23"}


def test_generate_scan_grids_rejects_missing_thresholds(tmp_test_directory):
    args = _base_args(tmp_test_directory)
    args["trigger_thresholds"] = None
    with pytest.raises(ValueError, match="--trigger_thresholds"):
        parameter_scans.generate_scan_grids(args, Mock())


def test_trigger_threshold_rejects_unknown_parameter_path():
    with pytest.raises(ValueError, match="Unknown trigger threshold parameter"):
        parameter_scans._trigger_threshold("telescope.camera.trigger.unknown.threshold")
