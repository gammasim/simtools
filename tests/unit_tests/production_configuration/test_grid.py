from unittest.mock import Mock, patch

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.tests.helper import assert_quantity_allclose
from astropy.utils import iers

from simtools.production_configuration.grid import (
    MAX_SHOWERS_PER_RUN_ARGUMENT,
    NUMBER_OF_RUNS_ARGUMENT,
    SHOWERS_PER_GRID_POINT_ARGUMENT,
    ProductionGridEngine,
    _build_rows_for_point,
    _build_run_allocation,
    _generate_observation_grids_per_layout,
    _generate_observation_points_from_axes,
    _parse_axis_spec,
    _resolve_shower_params,
    _RunAllocationConfig,
    build_axes_dict_from_cli_args,
    build_job_grid_metadata,
    build_observing_location,
    build_production_grid_engine,
    build_simulation_jobs,
    ceil_with_tolerance,
    directed_circular_span_degrees,
    generate_job_grid,
    grid_point_id,
    normalize_energy_ranges,
    renumber_job_rows,
)
from simtools.production_configuration.jobs_io import build_job_grid_summary
from simtools.science_tests.seeds import derive_job_seeds

ZENITH_ANGLE_KEY = "zenith_angle"
COSINE_ZENITH_SCALING = "cosine_zenith"

DEFAULT_OBSERVING_LOCATION = EarthLocation(
    lat=28.76 * u.deg,
    lon=-17.89 * u.deg,
    height=2200 * u.m,
)
pytestmark = pytest.mark.filterwarnings("ignore::astropy.utils.iers.IERSWarning")


@pytest.fixture(autouse=True, scope="module")
def disable_iers_auto_download():
    """Disable IERS auto-download during tests to avoid network dependency."""
    previous_auto_download = iers.conf.auto_download
    iers.conf.auto_download = False
    try:
        yield
    finally:
        iers.conf.auto_download = previous_auto_download


def _make_engine(axes=None, **kwargs):
    """Build a production-grid engine with default wrapped axes input."""
    return ProductionGridEngine(axes={"axes": axes or {}}, **kwargs)


def _adaptive_hadec_axes(local_zenith_range=None, local_azimuth_range=None):
    """Return baseline HA/Dec adaptive-density axes with optional local constraints."""
    axes = {
        "ha": {
            "range": [0, 360],
            "binning": 36,
            "units": "deg",
            "direction_grid_density": 0.25,
        },
        "dec": {"range": [-40, 80], "binning": 10, "units": "deg"},
        "offset": {"range": [0, 10], "binning": 2, "units": "deg"},
    }
    if local_zenith_range is not None:
        axes["ha"]["local_zenith_range"] = local_zenith_range
    if local_azimuth_range is not None:
        axes["ha"]["local_azimuth_range"] = local_azimuth_range
    return axes


def _single_bin_horizontal_axes(azimuth_range=None):
    """Return single-bin horizontal axes used for interpolation-limit tests."""
    az_range = [0, 0] if azimuth_range is None else azimuth_range
    return {
        "zenith_angle": {"range": [20, 20], "binning": 1, "units": "deg"},
        "azimuth": {"range": az_range, "binning": 1 if az_range == [0, 0] else 3, "units": "deg"},
    }


def _base_simulation_jobs_args():
    return {
        "site": "North",
        "primary": ["gamma"],
        "azimuth_angle": [180 * u.deg],
        ZENITH_ANGLE_KEY: [20 * u.deg],
        "model_version": ["6.3.0"],
        "corsika_le_interaction": "urqmd",
        "corsika_he_interaction": "epos",
        "energy_range": [(30 * u.GeV, 100 * u.GeV)],
        "core_scatter": [10, 200 * u.m],
        "view_cone": [0 * u.deg, 5 * u.deg],
        "showers_per_run": 5,
        NUMBER_OF_RUNS_ARGUMENT: 1,
        "run_number": 11,
        "array_layout_name": "alpha",
    }


def _observation_grid_return(point):
    return ({"6.3.0": [point]}, {"6.3.0": "alpha"})


def _two_model_versions_grid_axes():
    return {
        "model_version": ["6.3.0", "7.0.0"],
        "azimuth_angle": [0 * u.deg],
        ZENITH_ANGLE_KEY: [20 * u.deg],
    }


def _horizontal_shared_axis_args(layout_by_version):
    return {
        "site": "North",
        "axis": [
            ["azimuth", "310", "deg", "20", "deg", "3"],
            ["zenith", "20", "deg", "40", "deg", "2"],
            ["offset", "0", "deg", "10", "deg", "2"],
        ],
        "array_layout_name": {"by_version": layout_by_version},
    }


def test_build_axes_dict_from_cli_args_derives_horizontal_binning_from_density():
    axes = build_axes_dict_from_cli_args(
        {
            "direction_grid_density": 1.0,
            "axis": [
                ["azimuth", "310", "deg", "20", "deg", "3", "linear"],
                ["zenith", "30", "deg", "40", "deg", "2"],
                ["offset", "0", "deg", "10", "deg", "2"],
            ],
        }
    )

    assert axes["azimuth"]["binning"] == 41
    assert axes[ZENITH_ANGLE_KEY]["binning"] == 10


def test_build_axes_dict_from_cli_args_accepts_density_with_unit():
    axes = build_axes_dict_from_cli_args(
        {
            "direction_grid_density": "1.0 1/deg^2",
            "axis": [
                ["azimuth", "310", "deg", "20", "deg", "3", "linear"],
                ["zenith", "30", "deg", "40", "deg", "2"],
                ["offset", "0", "deg", "10", "deg", "2"],
            ],
        }
    )

    assert axes["azimuth"]["direction_grid_density"] == pytest.approx(1.0)


def test_build_axes_dict_from_cli_args_derives_hadec_binning_from_density():
    axes = build_axes_dict_from_cli_args(
        {
            "direction_grid_density": 1.0,
            "axis": [
                ["ha", "0", "deg", "360", "deg", "36", "linear"],
                ["dec", "-90", "deg", "90", "deg", "18", "linear"],
                ["offset", "0", "deg", "10", "deg", "2", "linear"],
            ],
        }
    )

    assert axes["ha"]["binning"] == 230
    assert axes["dec"]["binning"] == 180
    assert axes["ha"]["direction_grid_density"] == pytest.approx(1.0)


def test_build_axes_dict_from_cli_args_keeps_horizontal_constraints_in_hadec_mode():
    axes = build_axes_dict_from_cli_args(
        {
            "direction_grid_density": 0.25,
            "local_zenith_range": ["0", "deg", "70", "deg"],
            "local_azimuth_range": ["300", "deg", "60", "deg"],
            "axis": [
                ["ha", "0", "deg", "360", "deg", "36", "linear"],
                ["dec", "-40", "deg", "80", "deg", "10", "linear"],
                ["offset", "0", "deg", "10", "deg", "2", "linear"],
            ],
        }
    )

    assert "ha" in axes
    assert "dec" in axes
    assert ZENITH_ANGLE_KEY not in axes
    assert "azimuth" not in axes
    assert axes["ha"]["local_zenith_range"] == pytest.approx([0.0, 70.0])
    assert axes["ha"]["local_azimuth_range"] == pytest.approx([300.0, 60.0])


def test_build_axes_dict_from_cli_args_rejects_non_positive_density():
    with pytest.raises(ValueError, match="direction_grid_density must be strictly positive"):
        build_axes_dict_from_cli_args(
            {
                "direction_grid_density": 0,
                "axis": [
                    ["azimuth", "310", "deg", "20", "deg", "3"],
                    ["zenith", "30", "deg", "40", "deg", "2"],
                    ["offset", "0", "deg", "10", "deg", "2"],
                ],
            }
        )


def test_build_axes_dict_from_cli_args_accepts_config_wrapped_axis_strings():
    axes = build_axes_dict_from_cli_args(
        {
            "axis": [
                ["azimuth 310 deg 20 deg 3 linear"],
                ["zenith 30 deg 40 deg 2"],
                ["offset 0 deg 10 deg 2"],
            ]
        }
    )

    assert axes["azimuth"]["range"] == [310.0, 20.0]
    assert axes[ZENITH_ANGLE_KEY]["binning"] == 2


def test_build_axes_dict_from_cli_args_rejects_multiple_direction_coordinate_systems():
    with pytest.raises(ValueError, match="Cannot define both azimuth/zenith and ha/dec axes"):
        build_axes_dict_from_cli_args(
            {
                "axis": [
                    ["azimuth", "310", "deg", "20", "deg", "3"],
                    ["zenith", "30", "deg", "40", "deg", "2"],
                    ["ha", "0", "deg", "360", "deg", "36"],
                    ["dec", "-90", "deg", "90", "deg", "18"],
                    ["offset", "0", "deg", "10", "deg", "2"],
                ]
            }
        )


def test_build_axes_dict_from_cli_args_rejects_invalid_density_unit():
    with pytest.raises(ValueError, match="direction_grid_density must be a float or quantity"):
        build_axes_dict_from_cli_args(
            {
                "direction_grid_density": "1.0 1/s",
                "axis": [
                    ["ha", "0", "deg", "360", "deg", "36"],
                    ["dec", "-90", "deg", "90", "deg", "18"],
                    ["offset", "0", "deg", "10", "deg", "2"],
                ],
            }
        )


def test_build_axes_dict_from_cli_args_rejects_invalid_density_type():
    with pytest.raises(TypeError, match="direction_grid_density must be a number"):
        build_axes_dict_from_cli_args(
            {
                "direction_grid_density": {"value": 1.0},
                "axis": [
                    ["ha", "0", "deg", "360", "deg", "36"],
                    ["dec", "-90", "deg", "90", "deg", "18"],
                    ["offset", "0", "deg", "10", "deg", "2"],
                ],
            }
        )


def test_build_job_grid_metadata_includes_job_context():
    metadata = build_job_grid_metadata(
        {
            "site": "North",
            "simulation_software": ["corsika", "sim_telarray"],
            "direction_grid_density": 0.25,
            "axis": [
                ["ha", "0", "deg", "1", "deg", "2"],
                ["dec", "0", "deg", "1", "deg", "2"],
            ],
            "corsika_limits": "limits.ecsv",
        }
    )

    assert metadata["site"] == "North"
    assert metadata["simulation_software"] == ["corsika", "sim_telarray"]
    assert metadata["coordinate_system"] == "ha_dec"
    assert metadata["direction_grid_density"] == pytest.approx(0.25)
    assert metadata["direction_grid_density_unit"] == "1/deg^2"
    assert "time_of_observation_utc" not in metadata
    assert metadata["corsika_limits"] == "limits.ecsv"


def test_build_job_grid_metadata_raises_for_hadec_without_site():
    with pytest.raises(ValueError, match="site is required"):
        build_job_grid_metadata(
            {
                "site": None,
                "simulation_software": ["corsika", "sim_telarray"],
                "axis": [
                    ["ha", "0", "deg", "1", "deg", "2"],
                    ["dec", "0", "deg", "1", "deg", "2"],
                ],
                "corsika_limits": "limits.ecsv",
            }
        )


@patch("simtools.production_configuration.grid.serialize_job_grid")
@patch("simtools.production_configuration.grid.build_simulation_jobs", return_value=[])
def test_generate_job_grid_adds_default_metadata_to_ecsv_header(
    mock_build_simulation_jobs, mock_serialize_job_grid
):
    default_metadata = {"cta": {"activity": {"name": "production_generate_grid"}}}
    args = {
        "site": "North",
        "simulation_software": ["corsika", "sim_telarray"],
        "axis": [
            ["azimuth", "0", "deg", "1", "deg", "2"],
            ["zenith", "0", "deg", "1", "deg", "2"],
        ],
    }

    generate_job_grid(args, "job_grid.ecsv", metadata=default_metadata)

    mock_build_simulation_jobs.assert_called_once_with(args, context=None)
    assert mock_serialize_job_grid.call_args.kwargs["metadata"] == {
        **default_metadata,
        "site": "North",
        "simulation_software": ["corsika", "sim_telarray"],
        "coordinate_system": "horizontal",
        "direction_grid_density": None,
        "direction_grid_density_unit": None,
        "corsika_limits": None,
    }


@patch("simtools.production_configuration.grid.SiteModel")
def test_build_observing_location_uses_site_model(mock_site_model):
    model = mock_site_model.return_value
    model.get_parameter_value_with_unit.side_effect = [1 * u.deg, 2 * u.deg, 3 * u.m]

    location = build_observing_location("North", ["7.0.0"])

    assert_quantity_allclose(location.lat, 1 * u.deg)
    assert_quantity_allclose(location.lon, 2 * u.deg)
    assert_quantity_allclose(location.height, 3 * u.m, atol=1e-6 * u.m)
    mock_site_model.assert_called_once_with(model_version="7.0.0", site="North", context=None)


@patch("simtools.production_configuration.grid.SiteModel")
@patch("simtools.production_configuration.grid.build_observing_location")
@patch("simtools.production_configuration.grid.ProductionGridEngine")
def test_build_production_grid_engine_resolves_layout_name(
    mock_production_grid_engine,
    mock_build_observing_location,
    mock_site_model,
):
    location = EarthLocation(lat=1 * u.deg, lon=2 * u.deg, height=3 * u.m)
    mock_build_observing_location.return_value = location
    mock_site_model.return_value.get_nsb_integrated_flux.return_value = 0.42
    args_dict = {
        "site": "North",
        "array_layout_name": {"by_version": {"<7.0.0": "alpha", ">=7.0.0": "beta"}},
        "model_version": ["7.0.0"],
        "corsika_limits": "limits.ecsv",
        "axis": [
            ["azimuth", "310", "deg", "20", "deg", "3", "linear"],
            ["zenith", "30", "deg", "40", "deg", "2", "linear"],
            ["offset", "0", "deg", "10", "deg", "2", "linear"],
        ],
    }

    build_production_grid_engine(args_dict)

    mock_production_grid_engine.assert_called_once_with(
        axes={
            "offset": {"range": [0.0, 10.0], "binning": 2, "scaling": "linear", "units": "deg"},
            "position_angle": {"range": [0.0, 0.0], "binning": 1, "units": "deg"},
            "azimuth": {
                "range": [310.0, 20.0],
                "binning": 3,
                "scaling": "linear",
                "units": "deg",
            },
            ZENITH_ANGLE_KEY: {
                "range": [30.0, 40.0],
                "binning": 2,
                "scaling": "linear",
                "units": "deg",
            },
        },
        coordinate_system="horizontal",
        observing_location=location,
        lookup_table="limits.ecsv",
        array_layout_name="beta",
        lookup_nsb_rate=0.42,
        allow_extrapolation=False,
    )
    mock_build_observing_location.assert_called_once_with(
        site="North", model_version="7.0.0", context=None
    )
    mock_site_model.assert_called_once_with(model_version="7.0.0", site="North", context=None)


def test_build_production_grid_engine_raises_without_site_for_nsb_rate():
    with pytest.raises(ValueError, match="site and model_version are required"):
        build_production_grid_engine(
            {
                "model_version": ["7.0.0"],
                "corsika_limits": None,
                "axis": [
                    ["azimuth", "310", "deg", "20", "deg", "3", "linear"],
                    ["zenith", "30", "deg", "40", "deg", "2", "linear"],
                    ["offset", "0", "deg", "10", "deg", "2", "linear"],
                ],
            }
        )


@pytest.mark.parametrize(
    ("energy_range", "expected"),
    [
        ((30 * u.GeV, 100 * u.GeV), [(30 * u.GeV, 100 * u.GeV)]),
        (
            [[30 * u.GeV, 100 * u.GeV], [100 * u.GeV, 1 * u.TeV]],
            [(30 * u.GeV, 100 * u.GeV), (100 * u.GeV, 1 * u.TeV)],
        ),
    ],
)
def test_normalize_energy_ranges_accepts_supported_shapes(energy_range, expected):
    actual = normalize_energy_ranges(energy_range)
    assert len(actual) == len(expected)
    for actual_pair, expected_pair in zip(actual, expected, strict=True):
        assert_quantity_allclose(actual_pair, expected_pair)


@pytest.mark.parametrize(
    ("power_law", "expected_index", "expected_energy"),
    [
        (["1.0", "100", "GeV"], 1.0, 100 * u.GeV),
        ("1.0 100 GeV", 1.0, 100 * u.GeV),
        (["-1.0 100 TeV"], -1.0, 100 * u.TeV),
    ],
)
def test_resolve_shower_params_converts_showers_per_run_power_law(
    power_law, expected_index, expected_energy
):
    (
        showers_per_run,
        power_law_parsed,
        showers_per_run_scaling,
        showers_per_grid_point,
        showers_per_grid_point_scaling,
    ) = _resolve_shower_params({"showers_per_run": 5, "showers_per_run_power_law": power_law})

    assert showers_per_run == 5
    assert power_law_parsed[0] == pytest.approx(expected_index)
    assert power_law_parsed[1] == expected_energy
    assert showers_per_run_scaling == "fixed"
    assert showers_per_grid_point is None
    assert showers_per_grid_point_scaling == "fixed"


def test_build_rows_for_point_skips_energy_ranges_below_threshold():
    rows = _build_rows_for_point(
        point_base={"primary": "gamma", ZENITH_ANGLE_KEY: 20 * u.deg},
        energy_ranges=[(30 * u.GeV, 40 * u.GeV), (50 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=45 * u.GeV,
        showers_per_run=5,
        showers_per_run_power_law=None,
        number_of_runs=2,
        run_number=10,
        run_allocation=_RunAllocationConfig(),
    )

    assert [row["run_number"] for row in rows] == [10, 11]
    assert all(row["energy_min"] == 50 * u.GeV for row in rows)
    assert all(row["showers_per_run"] == 5 for row in rows)


def test_build_rows_for_point_rounds_showers_per_grid_point_up_with_warning(caplog):
    caplog.set_level("WARNING")

    rows = _build_rows_for_point(
        point_base={"primary": "gamma", ZENITH_ANGLE_KEY: 20 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=None,
        showers_per_run=1000,
        showers_per_run_power_law=None,
        number_of_runs=2,
        run_number=1,
        run_allocation=_RunAllocationConfig(showers_per_grid_point=2500),
    )

    assert [row["showers_per_run"] for row in rows] == [1000, 1000, 1000]
    assert [row["run_number"] for row in rows] == [1, 2, 3]
    assert "adjusting to 3000 to keep equal showers per run" in caplog.text


def test_build_rows_for_point_preserves_zenith_scaling_with_showers_cap():
    rows = _build_rows_for_point(
        point_base={ZENITH_ANGLE_KEY: 60 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=None,
        showers_per_run=1000,
        showers_per_run_power_law=(1.0, 100 * u.GeV),
        showers_per_run_scaling=COSINE_ZENITH_SCALING,
        number_of_runs=1,
        run_number=1,
        run_allocation=_RunAllocationConfig(
            showers_per_grid_point=2500,
            max_showers_per_run=1000,
        ),
    )

    assert [row["showers_per_run"] for row in rows] == [250] * 10


def test_build_rows_for_point_caps_showers_per_grid_point_rounding_warnings(caplog):
    caplog.set_level("WARNING")

    _build_rows_for_point(
        point_base={"primary": "gamma", ZENITH_ANGLE_KEY: 20 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)] * 4,
        lower_energy_threshold=None,
        showers_per_run=1000,
        showers_per_run_power_law=None,
        number_of_runs=1,
        run_number=1,
        run_allocation=_RunAllocationConfig(
            showers_per_grid_point=2500,
            rounding_warning_state={
                "emitted_warnings": 0,
                "max_warnings": 2,
                "suppression_warning_emitted": False,
            },
        ),
    )

    detailed_warning_messages = [
        record.message
        for record in caplog.records
        if "adjusting to 3000 to keep equal showers per run" in record.message
    ]
    suppression_warning_messages = [
        record.message
        for record in caplog.records
        if "further showers_per_grid_point rounding warnings will be suppressed" in record.message
    ]

    assert len(detailed_warning_messages) == 2
    assert len(suppression_warning_messages) == 1


def test_build_rows_for_point_scales_showers_per_grid_point_with_zenith_scaled():
    rows = _build_rows_for_point(
        point_base={ZENITH_ANGLE_KEY: 60 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=None,
        showers_per_run=200,
        showers_per_run_power_law=None,
        number_of_runs=1,
        run_number=1,
        run_allocation=_RunAllocationConfig(
            showers_per_grid_point=2500,
            showers_per_grid_point_scaling="zenith_scaled",
        ),
    )

    assert [row["showers_per_run"] for row in rows] == [200, 200]
    assert [row["run_number"] for row in rows] == [1, 2]


@pytest.mark.parametrize(
    ("mode", "key", "parameters"),
    [
        ("double_gaussian", "showers_per_grid_point_gaussians", [100, 0, 10, 0, 0, 1]),
        ("sigmoid", "showers_per_grid_point_sigmoid", [50, 100, 0, 1]),
    ],
)
def test_fitted_showers_per_grid_point_allocates_equal_runs_with_cap(mode, key, parameters):
    allocation = _build_run_allocation({key: parameters, "max_showers_per_run": 40}, None, mode)
    rows = _build_rows_for_point(
        point_base={ZENITH_ANGLE_KEY: 0 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=None,
        showers_per_run=40,
        showers_per_run_power_law=None,
        number_of_runs=1,
        run_number=1,
        run_allocation=allocation,
    )
    assert [row["showers_per_run"] for row in rows] == [34, 34, 34]
    assert [row["run_index"] for row in rows] == [0, 1, 2]
    assert len({row["grid_point_id"] for row in rows}) == 1


@pytest.mark.parametrize(
    ("cap", "scaling", "expected_runs", "expected_per_run"),
    [(None, "fixed", 3, 40), (40, "cosine_zenith", 6, 17)],
)
def test_fitted_showers_per_grid_point_uses_run_size_scaling(
    cap, scaling, expected_runs, expected_per_run
):
    allocation = _build_run_allocation(
        {"showers_per_grid_point_sigmoid": [51, 100, 60, 1], "max_showers_per_run": cap},
        None,
        "sigmoid",
    )
    rows = _build_rows_for_point(
        point_base={ZENITH_ANGLE_KEY: 60 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=None,
        showers_per_run=40,
        showers_per_run_power_law=None,
        number_of_runs=1,
        run_number=1,
        run_allocation=allocation,
        showers_per_run_scaling=scaling,
    )
    assert len(rows) == expected_runs
    assert {row["showers_per_run"] for row in rows} == {expected_per_run}


@pytest.mark.parametrize("conflict", ["showers_per_grid_point", "number_of_runs"])
def test_fitted_showers_per_grid_point_rejects_conflicting_allocation(conflict):
    options = {"showers_per_grid_point_sigmoid": [50, 100, 0, 1]}
    showers_per_grid_point = 100 if conflict == "showers_per_grid_point" else None
    if conflict == "number_of_runs":
        options["number_of_runs"] = 2
    with pytest.raises(ValueError, match=conflict):
        _build_run_allocation(options, showers_per_grid_point, "sigmoid")


def test_generate_observation_points_from_axes_adds_lookup_limits():
    corsika_limits = Mock()
    corsika_limits.interpolate_point.return_value = (
        {
            "lower_energy_limit": 0.05,
            "upper_radius_limit": 150.0,
            "viewcone_radius": 3.0,
        },
        True,
    )
    corsika_limits.lookup_field_units = {
        "lower_energy_limit": u.TeV,
        "upper_radius_limit": u.m,
        "viewcone_radius": u.deg,
    }

    points = _generate_observation_points_from_axes(
        [180 * u.deg],
        [20 * u.deg],
        corsika_limits,
        nsb_rate=0.37,
    )

    assert len(points) == 1
    corsika_limits.interpolate_point.assert_called_once_with(
        20 * u.deg,
        180 * u.deg,
        nsb=0.37,
    )
    assert points[0]["nsb_rate"] == pytest.approx(0.37)
    assert points[0]["extrapolated_limits"] is True
    assert_quantity_allclose(points[0]["lower_energy_limit"], 0.05 * u.TeV)
    assert_quantity_allclose(points[0]["upper_radius_limit"], 150 * u.m)
    assert_quantity_allclose(points[0]["viewcone_radius"], 3 * u.deg)


@patch("simtools.production_configuration.grid.SiteModel")
@patch("simtools.production_configuration.grid.build_production_grid_engine")
def test_generate_observation_grids_per_layout_uses_shared_axes_and_skips_duplicate_layouts(
    mock_build_production_grid_engine,
    mock_site_model,
):
    mock_build_production_grid_engine.return_value.generate_simulation_grid.return_value = [
        {"azimuth": 0 * u.deg}
    ]
    mock_site_model.return_value.get_nsb_integrated_flux.return_value = 0.31

    observation_grids, resolved_layout_names = _generate_observation_grids_per_layout(
        _horizontal_shared_axis_args({"<7.0.0": "alpha", ">=7.0.0": "alpha"}),
        _two_model_versions_grid_axes(),
    )

    assert observation_grids == {
        "6.3.0": [{"azimuth": 0 * u.deg}],
        "7.0.0": [{"azimuth": 0 * u.deg}],
    }
    assert resolved_layout_names == {"6.3.0": "alpha", "7.0.0": "alpha"}
    mock_build_production_grid_engine.assert_called_once()
    assert mock_site_model.call_count == 2


@patch("simtools.production_configuration.grid._generate_observation_grids_per_layout")
def test_build_simulation_jobs_expands_runs_from_observation_grid(
    mock_generate_observation_grids_per_layout,
    run_context,
):
    mock_generate_observation_grids_per_layout.return_value = _observation_grid_return(
        {
            "azimuth": 180 * u.deg,
            ZENITH_ANGLE_KEY: 20 * u.deg,
            "ha": 123 * u.deg,
            "dec": -45 * u.deg,
            "lower_energy_limit": 40 * u.GeV,
            "upper_radius_limit": 100 * u.m,
            "viewcone_radius": 2 * u.deg,
        }
    )
    args_dict = _base_simulation_jobs_args()
    args_dict[NUMBER_OF_RUNS_ARGUMENT] = 2
    rows = build_simulation_jobs(args_dict, context=run_context)

    assert [row["run_number"] for row in rows] == [11, 12]
    assert rows[0]["array_layout_name"] == "alpha"
    assert rows[0]["core_scatter_max"] == 100 * u.m
    assert rows[0]["view_cone_min"] == 0 * u.deg
    assert rows[0]["view_cone_max"] == 2 * u.deg
    assert rows[0]["showers_per_run"] == 5
    assert rows[0]["ha"] == 123 * u.deg
    assert rows[0]["dec"] == -45 * u.deg


@patch("simtools.production_configuration.grid._generate_observation_grids_per_layout")
def test_build_simulation_jobs_from_horizontal_grid_does_not_add_hadec(
    mock_generate_observation_grids_per_layout,
    run_context,
):
    mock_generate_observation_grids_per_layout.return_value = _observation_grid_return(
        {
            "azimuth": 180 * u.deg,
            ZENITH_ANGLE_KEY: 20 * u.deg,
            "lower_energy_limit": 40 * u.GeV,
            "upper_radius_limit": 100 * u.m,
            "viewcone_radius": 2 * u.deg,
        }
    )
    rows = build_simulation_jobs(_base_simulation_jobs_args(), context=run_context)

    assert "ha" not in rows[0]
    assert "dec" not in rows[0]
    assert "corsika_hadronic_transition_energy" not in rows[0]


@patch("simtools.production_configuration.grid._generate_observation_grids_per_layout")
def test_build_simulation_jobs_propagates_explicit_hadronic_transition_energy(
    mock_generate_observation_grids_per_layout,
    run_context,
):
    mock_generate_observation_grids_per_layout.return_value = _observation_grid_return(
        {
            "azimuth": 180 * u.deg,
            ZENITH_ANGLE_KEY: 20 * u.deg,
            "lower_energy_limit": 40 * u.GeV,
            "upper_radius_limit": 100 * u.m,
            "viewcone_radius": 2 * u.deg,
        }
    )
    args_dict = _base_simulation_jobs_args()
    args_dict["corsika_hadronic_transition_energy"] = 120 * u.GeV

    rows = build_simulation_jobs(args_dict, context=run_context)

    assert rows[0]["corsika_hadronic_transition_energy"] == 120 * u.GeV


@patch("simtools.production_configuration.grid._generate_observation_grids_per_layout")
def test_build_simulation_jobs_raises_for_showers_per_grid_point_and_number_of_runs(
    mock_generate_observation_grids_per_layout,
):
    mock_generate_observation_grids_per_layout.return_value = ({"alpha": []}, {"6.3.0": "alpha"})
    args_dict = _base_simulation_jobs_args()
    args_dict[NUMBER_OF_RUNS_ARGUMENT] = 2
    args_dict[SHOWERS_PER_GRID_POINT_ARGUMENT] = 100

    with pytest.raises(ValueError, match="showers_per_grid_point and number_of_runs"):
        build_simulation_jobs(args_dict)


def test_grid_rejects_total_showers_input(tmp_test_directory):
    args = _base_simulation_jobs_args()
    args.update(
        simulation_software=["corsika", "sim_telarray"],
        number_of_runs=None,
        total_showers=2500,
        showers_per_run=1000,
    )
    message = "total_showers.*Use 'showers_per_grid_point'"
    with pytest.raises(ValueError, match=message):
        build_simulation_jobs(args)
    with pytest.raises(ValueError, match=message):
        generate_job_grid(args, tmp_test_directory / "job_grid.ecsv")


@pytest.mark.parametrize("maximum", [0, -1])
def test_build_simulation_jobs_rejects_non_positive_maximum(maximum):
    args_dict = _base_simulation_jobs_args()
    args_dict[SHOWERS_PER_GRID_POINT_ARGUMENT] = 2500
    args_dict[NUMBER_OF_RUNS_ARGUMENT] = None
    args_dict[MAX_SHOWERS_PER_RUN_ARGUMENT] = maximum

    with pytest.raises(
        ValueError,
        match=f"{MAX_SHOWERS_PER_RUN_ARGUMENT} must be a positive integer",
    ):
        build_simulation_jobs(args_dict)


@pytest.mark.parametrize(
    ("axis_spec", "match"),
    [
        ("zenith 2", "at least an axis name"),
        ("badaxis 0 deg 90 deg 3", "Unknown axis"),
        ("zenith 3 linear", "missing its range"),  # name + binning + scaling only
        ("zenith 0 deg 90 deg foo", "binning must be an integer"),
    ],
)
def test_parse_axis_spec_raises_for_invalid_definitions(axis_spec, match):
    with pytest.raises(ValueError, match=match):
        _parse_axis_spec(axis_spec)


def test_build_axes_dict_from_cli_args_raises_without_direction_axes():
    with pytest.raises(ValueError, match="azimuth/zenith or both ha/dec"):
        build_axes_dict_from_cli_args(
            {
                "axis": [
                    ["offset", "0", "deg", "10", "deg", "2"],
                ]
            }
        )


def test_build_axes_dict_from_cli_args_raises_for_missing_required_axes():
    with pytest.raises(ValueError, match="Missing required shared axis"):
        build_axes_dict_from_cli_args(
            {
                "axis": [
                    ["azimuth", "310", "deg", "20", "deg", "3"],
                    ["zenith", "30", "deg", "40", "deg", "2"],
                ]
            }
        )


def test_build_rows_for_point_skips_when_effective_showers_per_grid_point_is_zero():
    rows = _build_rows_for_point(
        point_base={"primary": "gamma", ZENITH_ANGLE_KEY: 20 * u.deg},
        energy_ranges=[(30 * u.GeV, 100 * u.GeV)],
        lower_energy_threshold=None,
        showers_per_run=1000,
        showers_per_run_power_law=None,
        number_of_runs=1,
        run_number=1,
        run_allocation=_RunAllocationConfig(showers_per_grid_point=0),
    )

    assert rows == []


def test_renumber_job_rows_applies_run_number_offset():
    job_rows = [{"run_number": 10}, {"run_number": 10}, {"run_number": 11}]

    assert [row["run_number"] for row in renumber_job_rows(job_rows, run_number_offset=42)] == [
        43,
        44,
        45,
    ]


def test_build_job_grid_summary_includes_used_configured_and_lookup_values():
    rows = [
        {
            "energy_min": 40 * u.GeV,
            "energy_max": 100 * u.GeV,
            "configured_energy_min": 30 * u.GeV,
            "configured_energy_max": 100 * u.GeV,
            "energy_min_lookup_limit": 40 * u.GeV,
            "core_scatter_max": 150 * u.m,
            "configured_core_scatter_max": 200 * u.m,
            "lookup_core_scatter_max": 150 * u.m,
            "view_cone_min": 0 * u.deg,
            "view_cone_max": 2 * u.deg,
            "configured_view_cone_min": 0 * u.deg,
            "configured_view_cone_max": 5 * u.deg,
            "lookup_view_cone_max": 2 * u.deg,
            "showers_per_run": 500,
            "configured_showers_per_run": 1000,
        },
        {
            "energy_min": 50 * u.GeV,
            "energy_max": 100 * u.GeV,
            "configured_energy_min": 30 * u.GeV,
            "configured_energy_max": 100 * u.GeV,
            "energy_min_lookup_limit": 50 * u.GeV,
            "core_scatter_max": 200 * u.m,
            "configured_core_scatter_max": 200 * u.m,
            "lookup_core_scatter_max": 250 * u.m,
            "view_cone_min": 1 * u.deg,
            "view_cone_max": 5 * u.deg,
            "configured_view_cone_min": 1 * u.deg,
            "configured_view_cone_max": 5 * u.deg,
            "lookup_view_cone_max": 10 * u.deg,
            "showers_per_run": 1000,
            "configured_showers_per_run": 1000,
        },
    ]

    summary = build_job_grid_summary(rows)

    assert summary["simulation_rows"] == 2
    assert summary["energy_min_used"] == "[40, 50] GeV"
    assert summary["core_scatter_max_used"] == "[150, 200] m"
    assert summary["core_scatter_max_configured"] == "200 m"
    assert summary["view_cone_max_lookup_limit"] == "[2, 10] deg"
    assert summary["showers_per_run_min"] == 500
    assert summary["showers_per_run_max"] == 1000
    assert summary["showers_per_run_used"] == "[500, 1000]"
    assert summary["showers_per_run_configured_max"] == 1000
    assert summary["showers_per_run_configured"] == "1000"
    assert summary["total_showers"] == 1500


def test_generate_simulation_grid_keeps_horizontal_coordinates_for_hadec_axes():
    engine = _make_engine(
        axes={
            "ha": {"range": [0, 0], "binning": 1, "scaling": "linear", "units": "deg"},
            "dec": {"range": [0, 0], "binning": 1, "scaling": "linear", "units": "deg"},
        },
        coordinate_system="ha_dec",
        observing_location=DEFAULT_OBSERVING_LOCATION,
        lookup_table=None,
    )

    simulation_grid = engine.generate_simulation_grid()

    assert "zenith_angle" in simulation_grid[0]
    assert "azimuth" in simulation_grid[0]
    assert "ha" in simulation_grid[0]
    assert "dec" in simulation_grid[0]


def test_generate_simulation_grid_keeps_horizontal_grid_horizontal():
    engine = _make_engine(
        axes={
            "azimuth": {"range": [180, 180], "binning": 1, "scaling": "linear", "units": "deg"},
            "zenith_angle": {
                "range": [20, 20],
                "binning": 1,
                "scaling": "linear",
                "units": "deg",
            },
        },
        coordinate_system="horizontal",
        observing_location=DEFAULT_OBSERVING_LOCATION,
        lookup_table=None,
    )

    simulation_grid = engine.generate_simulation_grid()

    assert "zenith_angle" in simulation_grid[0]
    assert "azimuth" in simulation_grid[0]
    assert "ha" not in simulation_grid[0]
    assert "dec" not in simulation_grid[0]


def test_generate_target_values_supports_log_and_inverse_cos_scaling():
    engine = ProductionGridEngine(
        axes={
            "axes": {
                "energy": {"range": [1, 100], "binning": 3, "scaling": "log", "units": "TeV"},
                "zenith_angle": {
                    "range": [0, 60],
                    "binning": 3,
                    "scaling": "1/cos",
                    "units": "deg",
                },
            }
        }
    )

    assert_quantity_allclose(engine.target_values["energy"], [1, 10, 100] * u.TeV)
    assert_quantity_allclose(
        engine.target_values["zenith_angle"],
        [0, np.degrees(np.arccos(2 / 3)), 60] * u.deg,
        atol=1e-10 * u.deg,
    )


def test_add_lookup_limits_to_point_uses_engine_lookup_nsb_rate():
    engine = _make_engine(lookup_table=None, lookup_nsb_rate=1.7)
    engine.lookup_table = "limits.ecsv"
    engine._limits_lookup = Mock(lookup_field_units=None)
    engine._limits_lookup.interpolate_point.return_value = (
        {
            "lower_energy_limit": 0.02 * u.TeV,
            "upper_radius_limit": 120.0 * u.m,
            "viewcone_radius": 3.5 * u.deg,
        },
        False,
    )
    point = {}

    engine._add_lookup_limits_to_point(point, zenith=20.0, azimuth=180.0)

    engine._limits_lookup.interpolate_point.assert_called_once_with(20.0, 180.0, 1.7)
    assert point["nsb_rate"] == pytest.approx(1.7)
    assert point["extrapolated_limits"] is False
    assert_quantity_allclose(point["lower_energy_limit"], 0.02 * u.TeV)
    assert_quantity_allclose(point["upper_radius_limit"], 120 * u.m)
    assert_quantity_allclose(point["viewcone_radius"], 3.5 * u.deg)


def test_add_lookup_limits_to_point_raises_without_nsb_rate():
    engine = _make_engine(lookup_table=None, lookup_nsb_rate=None)
    engine.lookup_table = "limits.ecsv"
    engine._limits_lookup = Mock()

    with pytest.raises(ValueError, match="nsb_rate is required"):
        engine._add_lookup_limits_to_point({}, zenith=20.0, azimuth=180.0)


def test_extra_axis_points_returns_mesh_for_remaining_axes():
    engine = ProductionGridEngine(
        axes={
            "axes": {
                "zenith_angle": {"range": [20, 20], "binning": 1, "units": "deg"},
                "nsb_level": {"range": [1, 2], "binning": 2, "units": "1"},
                "offset": {"range": [0, 1], "binning": 2, "units": "deg"},
            }
        }
    )

    points = engine._extra_axis_points(("zenith_angle",))

    assert len(points) == 4
    assert all(set(point) == {"nsb_level", "offset"} for point in points)
    assert points[0]["nsb_level"].unit == u.dimensionless_unscaled
    assert points[0]["offset"].unit == u.deg


def test_create_circular_binning_uses_directed_span_from_start_to_end():
    engine = _make_engine()

    binning = engine.create_circular_binning((10, 350), 3)

    assert np.allclose(binning, [10, 180, 350])


def test_generate_horizontal_grid_uses_adaptive_azimuth_bins_per_zenith_row():
    engine = ProductionGridEngine(
        axes={
            "axes": {
                "zenith_angle": {"range": [0, 60], "binning": 61, "units": "deg"},
                "azimuth": {
                    "range": [0, 240],
                    "binning": 10,
                    "units": "deg",
                    "direction_grid_density": 0.05,
                },
                "nsb_level": {"range": [1, 1], "binning": 1, "units": "1"},
            }
        },
        coordinate_system="horizontal",
    )

    grid = engine._generate_horizontal_grid()

    assert len(grid) > 0

    azimuth_counts_by_zenith = {}
    for point in grid:
        zenith_value = round(point["zenith_angle"].to_value(u.deg), 6)
        azimuth_counts_by_zenith.setdefault(zenith_value, set()).add(
            round(point["azimuth"].to_value(u.deg), 6)
        )

    assert len(azimuth_counts_by_zenith[0.0]) == 1
    assert len(azimuth_counts_by_zenith[30.0]) > len(azimuth_counts_by_zenith[0.0])
    assert len(azimuth_counts_by_zenith[60.0]) > len(azimuth_counts_by_zenith[30.0])


def test_generate_hadec_grid_uses_adaptive_ha_bins_per_dec_strip():
    engine = ProductionGridEngine(
        axes={
            "ha": {"range": [0, 360], "binning": 36, "units": "deg", "direction_grid_density": 1.0},
            "dec": {"range": [-60, 60], "binning": 13, "units": "deg"},
            "offset": {"range": [0, 0], "binning": 1, "units": "deg"},
        },
        coordinate_system="ha_dec",
    )

    assert engine._is_adaptive_hadec_density_enabled()
    grid = engine._generate_adaptive_hadec_grid(include_horizontal_coordinates=False)

    assert len(grid) > 0

    ha_counts_by_dec = {}
    for point in grid:
        dec_val = round(point["dec"].to_value(u.deg), 6)
        ha_counts_by_dec.setdefault(dec_val, 0)
        ha_counts_by_dec[dec_val] += 1

    # Near equator (dec=0) should have more HA points than near the pole (dec=60 deg)
    assert ha_counts_by_dec[0.0] > ha_counts_by_dec[60.0]


def test_generate_hadec_grid_adaptive_density_keeps_only_visible_nodes():
    engine = ProductionGridEngine(
        axes=_adaptive_hadec_axes(),
        coordinate_system="ha_dec",
        observing_location=DEFAULT_OBSERVING_LOCATION,
    )

    grid = engine._generate_adaptive_hadec_grid(include_horizontal_coordinates=True)

    assert len(grid) > 0
    assert all(point["zenith_angle"].to_value(u.deg) <= 90.0 for point in grid)


def test_generate_hadec_grid_adaptive_density_applies_zenith_constraint():
    engine = ProductionGridEngine(
        axes=_adaptive_hadec_axes(local_zenith_range=[0, 70]),
        coordinate_system="ha_dec",
        observing_location=DEFAULT_OBSERVING_LOCATION,
    )

    grid = engine._generate_adaptive_hadec_grid(include_horizontal_coordinates=True)

    assert len(grid) > 0
    assert all(point["zenith_angle"].to_value(u.deg) <= 70.0 for point in grid)


def test_generate_hadec_grid_adaptive_density_applies_azimuth_constraint():
    engine = ProductionGridEngine(
        axes=_adaptive_hadec_axes(
            local_zenith_range=[0, 70],
            local_azimuth_range=[300, 60],
        ),
        coordinate_system="ha_dec",
        observing_location=DEFAULT_OBSERVING_LOCATION,
    )

    grid = engine._generate_adaptive_hadec_grid(include_horizontal_coordinates=True)

    assert len(grid) > 0
    assert all(
        (point["azimuth"].to_value(u.deg) >= 300.0) or (point["azimuth"].to_value(u.deg) <= 60.0)
        for point in grid
    )


def test_create_circular_binning_treats_full_circle_range_as_full_span():
    engine = _make_engine()

    binning = engine.create_circular_binning((0, 360), 4)

    assert np.allclose(binning, [0, 90, 180, 270])


def test_convert_altaz_to_hadec_returns_local_coordinates():
    engine = _make_engine(
        observing_location=DEFAULT_OBSERVING_LOCATION,
    )

    hadec = engine.convert_altaz_to_hadec(45 * u.deg, 180 * u.deg)

    assert_quantity_allclose(hadec.ha.to(u.deg), 0 * u.deg, atol=1e-10 * u.deg)
    assert_quantity_allclose(hadec.dec.to(u.deg), -16.24 * u.deg, atol=1e-10 * u.deg)


def test_convert_coordinates_drops_horizontal_coordinates_when_requested():
    engine = _make_engine(coordinate_system="ha_dec")
    engine.convert_altaz_to_hadec = Mock(return_value=Mock(ha=10 * u.deg, dec=-20 * u.deg))
    points = [{"zenith_angle": 20 * u.deg, "azimuth": 180 * u.deg}]

    converted = engine.convert_coordinates(points, keep_horizontal_coordinates=False)

    assert "zenith_angle" not in converted[0]
    assert "azimuth" not in converted[0]
    assert_quantity_allclose(converted[0]["ha"], 10 * u.deg)
    assert_quantity_allclose(converted[0]["dec"], -20 * u.deg)


def test_convert_coordinates_keeps_points_without_horizontal_values():
    engine = _make_engine(coordinate_system="ha_dec")
    points = [{"ha": 10 * u.deg, "dec": -20 * u.deg}]

    converted = engine.convert_coordinates(points, keep_horizontal_coordinates=False)

    assert converted == points


@patch("simtools.production_configuration.grid.CorsikaLimitsLookup")
def test_init_with_lookup_prepares_point_interpolation(mock_corsika_limits_lookup):
    ProductionGridEngine(
        axes={"axes": {"ha": {"range": [0, 0], "binning": 1, "units": "deg"}}},
        coordinate_system="ha_dec",
        lookup_table="limits.ecsv",
        array_layout_name="alpha",
    )

    mock_corsika_limits_lookup.assert_called_once_with(
        lookup_table="limits.ecsv",
        array_layout_name="alpha",
        allow_extrapolation=False,
    )
    mock_corsika_limits_lookup.return_value.prepare_point_interpolators.assert_called_once_with()


def test_directed_circular_span_degrees_returns_directed_span_for_non_wrapping_range():
    assert directed_circular_span_degrees((10, 110)) == pytest.approx(100.0)


def test_directed_circular_span_degrees_treats_full_circle_as_360_degrees():
    assert directed_circular_span_degrees((0, 360)) == pytest.approx(360.0)
    assert directed_circular_span_degrees((15, 375)) == pytest.approx(360.0)


def test_ceil_with_tolerance_rounds_near_integer_without_overshooting():
    assert ceil_with_tolerance(10.00000000001) == 10


def test_ceil_with_tolerance_uses_ceiling_for_non_integer_values():
    assert ceil_with_tolerance(10.2) == 11


def _identity_point(**overrides):
    point = {
        "site": "North",
        "array_layout_name": "alpha",
        "primary": "gamma",
        "azimuth_angle": 0 * u.deg,
        "zenith_angle": 20 * u.deg,
        "corsika_le_interaction": "urqmd",
        "corsika_he_interaction": "epos",
        "cores_per_shower": 10,
        "configured_core_scatter_max": 200 * u.m,
        "configured_view_cone_min": 0 * u.deg,
        "configured_view_cone_max": 5 * u.deg,
        "model_version": "7.0.0",
        "showers_per_run": 1000,
        "nsb_rate": 0.24,
        "upper_radius_limit": 300 * u.m,
    }
    point.update(overrides)
    return point


_ENERGY_RANGE = (30 * u.GeV, 10 * u.TeV)


def test_grid_point_id_is_independent_of_quantity_units():
    reference = _identity_point(corsika_hadronic_transition_energy=80 * u.GeV)
    equivalent = _identity_point(
        azimuth_angle=-0.0 * u.rad,
        zenith_angle=np.deg2rad(20) * u.rad,
        configured_core_scatter_max=0.2 * u.km,
        configured_view_cone_max=300 * u.arcmin,
        corsika_hadronic_transition_energy=0.08 * u.TeV,
    )

    assert grid_point_id(reference, _ENERGY_RANGE) == grid_point_id(
        equivalent, (0.03 * u.TeV, 10000 * u.GeV)
    )


def test_grid_point_id_is_repeatable_and_ignores_run_number():
    first = _build_rows_for_point(
        point_base=_identity_point(),
        energy_ranges=[_ENERGY_RANGE],
        lower_energy_threshold=None,
        showers_per_run=5,
        showers_per_run_power_law=None,
        number_of_runs=2,
        run_number=10,
        run_allocation=_RunAllocationConfig(),
        site="North",
    )
    second = _build_rows_for_point(
        point_base=_identity_point(),
        energy_ranges=[_ENERGY_RANGE],
        lower_energy_threshold=None,
        showers_per_run=5,
        showers_per_run_power_law=None,
        number_of_runs=2,
        run_number=500,
        run_allocation=_RunAllocationConfig(),
        site="North",
    )

    assert [row["run_number"] for row in first] == [10, 11]
    assert [row["run_number"] for row in second] == [500, 501]
    assert [row["grid_point_id"] for row in first] == [row["grid_point_id"] for row in second]
    assert [row["run_index"] for row in first] == [0, 1]
    assert [row["run_index"] for row in second] == [0, 1]


@pytest.mark.parametrize(
    ("changes", "energy_range", "same"),
    [
        ({}, _ENERGY_RANGE, True),
        ({"model_version": "8.0.0"}, _ENERGY_RANGE, True),
        ({"showers_per_run": 50}, _ENERGY_RANGE, True),
        ({"nsb_rate": 0.5}, _ENERGY_RANGE, True),
        ({"upper_radius_limit": 100 * u.m}, _ENERGY_RANGE, True),
        ({"site": "South"}, _ENERGY_RANGE, False),
        ({"array_layout_name": "beta"}, _ENERGY_RANGE, False),
        ({"primary": "proton"}, _ENERGY_RANGE, False),
        ({"zenith_angle": 40 * u.deg}, _ENERGY_RANGE, False),
        ({"azimuth_angle": 180 * u.deg}, _ENERGY_RANGE, False),
        ({"corsika_he_interaction": "sibyll"}, _ENERGY_RANGE, False),
        ({"cores_per_shower": 20}, _ENERGY_RANGE, False),
        ({}, (100 * u.GeV, 10 * u.TeV), False),
    ],
)
def test_grid_point_id_depends_on_simulation_defining_fields_only(changes, energy_range, same):
    reference = grid_point_id(_identity_point(), _ENERGY_RANGE)
    changed = grid_point_id(_identity_point(**changes), energy_range)

    assert (changed == reference) is same


def test_build_rows_for_point_assigns_run_index_per_energy_range():
    rows = _build_rows_for_point(
        point_base=_identity_point(),
        energy_ranges=[_ENERGY_RANGE, (100 * u.GeV, 10 * u.TeV)],
        lower_energy_threshold=None,
        showers_per_run=5,
        showers_per_run_power_law=None,
        number_of_runs=2,
        run_number=1,
        run_allocation=_RunAllocationConfig(),
        site="North",
    )

    first_range = [row for row in rows if row["configured_energy_min"] == 30 * u.GeV]
    second_range = [row for row in rows if row["configured_energy_min"] == 100 * u.GeV]
    assert [row["run_index"] for row in first_range] == [0, 1]
    assert [row["run_index"] for row in second_range] == [0, 1]
    assert first_range[0]["grid_point_id"] != second_range[0]["grid_point_id"]
    assert [row["run_number"] for row in rows] == [1, 2, 1, 2]


def test_seed_pairing_depends_on_both_interaction_models():
    reference = derive_job_seeds(42, grid_point_id(_identity_point(), _ENERGY_RANGE), 3)
    for changes in ({"corsika_he_interaction": "qgs3"}, {"corsika_le_interaction": "fluka"}):
        point = grid_point_id(_identity_point(**changes), _ENERGY_RANGE)
        assert derive_job_seeds(42, point, 3) != reference
    paired = grid_point_id(_identity_point(model_version="8.0.0"), _ENERGY_RANGE)
    assert derive_job_seeds(42, paired, 3) == reference


def _offset_axes(offset_range, position_angle_range=None):
    axes = {
        "zenith_angle": {"range": [20, 20], "binning": 1, "units": "deg"},
        "azimuth": {"range": [0, 0], "binning": 1, "units": "deg"},
        "offset": {"range": offset_range, "binning": 2, "units": "deg"},
    }
    if position_angle_range is not None:
        axes["position_angle"] = {"range": position_angle_range, "binning": 2, "units": "deg"}
    return axes


def test_build_axes_dict_from_cli_args_defaults_position_angle_to_zero():
    axes = build_axes_dict_from_cli_args(_horizontal_shared_axis_args({"all": "alpha"}))

    assert axes["position_angle"] == {"range": [0.0, 0.0], "binning": 1, "units": "deg"}


def test_build_axes_dict_from_cli_args_accepts_position_angle_axis():
    args = _horizontal_shared_axis_args({"all": "alpha"})
    args["axis"].append(["position_angle", "0", "deg", "270", "deg", "4"])

    axes = build_axes_dict_from_cli_args(args)

    assert axes["position_angle"]["range"] == [0.0, 270.0]
    assert axes["position_angle"]["binning"] == 4


def test_extra_axis_points_combine_offset_and_position_angle_without_duplicates():
    engine = _make_engine(_offset_axes([0, 2], [0, 90]))

    points = engine._extra_axis_points(("zenith_angle", "azimuth"))

    assert [(p["offset"].value, p["position_angle"].value) for p in points] == [
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 90.0),
    ]


@pytest.fixture
def site_run_context(run_context):
    """Run context whose shared mock model reader also provides site coordinates."""
    model_source = run_context.model_reader
    get_parameters = model_source.get_model_parameters.side_effect

    def _with_site_coordinates(*args, **kwargs):
        parameters = dict(get_parameters(*args, **kwargs))
        for name, value in (
            ("reference_point_latitude", 28.76),
            ("reference_point_longitude", -17.89),
        ):
            parameters.setdefault(
                name,
                {
                    "value": value,
                    "parameter_version": "1.0.0",
                    "type": "float64",
                    "unit": "deg",
                    "file": False,
                    "model_parameter_schema_version": "1.0.0",
                },
            )
        return parameters

    model_source.get_model_parameters.side_effect = _with_site_coordinates
    return run_context


def _off_axis_grid_args(view_cone_max=0):
    """Return job-grid arguments with real shared axes, including offset and position angle."""
    args_dict = _base_simulation_jobs_args()
    args_dict["view_cone"] = [0 * u.deg, view_cone_max * u.deg]
    args_dict["axis"] = [
        ["azimuth", "180", "deg", "180", "deg", "1"],
        ["zenith", "20", "deg", "20", "deg", "1"],
        ["offset", "0", "deg", "2", "deg", "2"],
        ["position_angle", "90", "deg", "180", "deg", "2"],
    ]
    return args_dict


def test_build_simulation_jobs_writes_source_offset_to_rows(site_run_context):
    rows = build_simulation_jobs(_off_axis_grid_args(), context=site_run_context)

    offsets = [
        (row["source_offset"].to_value(u.deg), row["source_position_angle"].to_value(u.deg))
        for row in rows
    ]
    assert offsets == [(0.0, 0.0), (2.0, 90.0), (2.0, 180.0)]
    for row in rows:
        assert row["zenith_angle"] == 20 * u.deg
        assert row["azimuth_angle"] == 180 * u.deg
    assert len({row["grid_point_id"] for row in rows}) == 3

    on_axis_args = _off_axis_grid_args()
    on_axis_args["axis"] = [*on_axis_args["axis"][:2], ["offset", "0", "deg", "0", "deg", "1"]]
    on_axis = build_simulation_jobs(on_axis_args, context=site_run_context)
    assert len(on_axis) == 1
    assert on_axis[0]["grid_point_id"] == rows[0]["grid_point_id"]
    assert on_axis[0]["source_position_angle"] == 0 * u.deg


def test_build_simulation_jobs_rejects_source_offset_for_diffuse_runs(site_run_context):
    with pytest.raises(ValueError, match="point-source"):
        build_simulation_jobs(_off_axis_grid_args(view_cone_max=5), context=site_run_context)


def test_build_simulation_jobs_rejects_negative_source_offset(site_run_context):
    args_dict = _off_axis_grid_args()
    args_dict["axis"][2] = ["offset", "-1", "deg", "1", "deg", "2"]

    with pytest.raises(ValueError, match="must not be negative"):
        build_simulation_jobs(args_dict, context=site_run_context)


def test_grid_point_id_of_zero_offset_matches_on_axis_point():
    on_axis = _identity_point()
    zero_offset = _identity_point(source_offset=0 * u.deg, source_position_angle=0 * u.deg)
    off_axis = _identity_point(source_offset=1 * u.deg, source_position_angle=0 * u.deg)

    assert grid_point_id(on_axis, _ENERGY_RANGE) == grid_point_id(zero_offset, _ENERGY_RANGE)
    assert grid_point_id(on_axis, _ENERGY_RANGE) != grid_point_id(off_axis, _ENERGY_RANGE)


def _explicit_hadec_engine(ha_binning, dec_range, dec_binning):
    """Return an HA/Dec engine with explicit axes at the default observing location."""
    return _make_engine(
        axes={
            "ha": {"range": [0, 360], "binning": ha_binning, "units": "deg"},
            "dec": {"range": dec_range, "binning": dec_binning, "units": "deg"},
            "offset": {"range": [0, 0], "binning": 1, "units": "deg"},
        },
        coordinate_system="ha_dec",
        observing_location=DEFAULT_OBSERVING_LOCATION,
        lookup_table=None,
    )


def test_generate_target_values_full_circle_ha_excludes_duplicate_endpoint():
    engine = _explicit_hadec_engine(ha_binning=36, dec_range=[0, 0], dec_binning=1)

    ha_values = engine.target_values["ha"].to_value(u.deg)

    assert len(np.unique(np.round(ha_values, 9))) == 36
    assert not np.any(np.isclose(ha_values, 360.0))
    assert np.isclose(ha_values[1] - ha_values[0], 10.0)


def test_generate_grid_from_hadec_axes_drops_points_below_horizon():
    engine = _explicit_hadec_engine(ha_binning=4, dec_range=[-90, 90], dec_binning=5)

    simulation_grid = engine.generate_simulation_grid()

    assert len(simulation_grid) > 0
    assert all(point["zenith_angle"].to_value(u.deg) <= 90.0 for point in simulation_grid)


def test_generate_grid_from_hadec_axes_keeps_one_point_at_celestial_pole():
    engine = _explicit_hadec_engine(ha_binning=6, dec_range=[90, 90], dec_binning=1)

    simulation_grid = engine.generate_simulation_grid()

    assert len(simulation_grid) == 1
