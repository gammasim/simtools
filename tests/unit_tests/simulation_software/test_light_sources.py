#!/usr/bin/python3

import math

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.model.model_parameter import InvalidModelParameterError
from simtools.simulation_software import light_sources
from simtools.simulation_software.light_sources import (
    AngularDistribution,
    FlasherRequest,
    IlluminatorRequest,
    PulseShape,
)
from simtools.simulation_software.obdeect import sources


class _Model:
    """Model with the parameter access of the simtools models (values of the tests)."""

    def __init__(self, **parameters):
        self.parameters = parameters

    def get_parameter_value(self, name):
        value = self.parameters.get(name)
        return value.value if hasattr(value, "unit") else value

    def get_parameter_value_with_unit(self, name):
        return self.parameters.get(name)

    def get_parameter_table(self, name):
        if name not in self.parameters:
            raise InvalidModelParameterError(f"Parameter {name} does not have a value")
        return self.parameters[name]


class _ModelWithoutOptionalParameters(_Model):
    """Model that raises for parameters it does not define (as the simtools models do)."""

    def get_parameter_value(self, name):
        if name not in self.parameters:
            raise InvalidModelParameterError(f"Parameter {name} does not have a value")
        return super().get_parameter_value(name)


@pytest.fixture
def flasher_model():
    return _Model(
        flasher_position=[2.0 * u.cm, 0.0 * u.cm, 0.0 * u.cm, None],
        flasher_wavelength=355.0 * u.nm,
        flasher_photons=1_000_000,
        flasher_bunch_size=1,
        flasher_type="flat_fielding",
        flasher_angular_distribution="FilledCone",
        flasher_angular_distribution_width=2.5 * u.deg,
        flasher_pulse_shape=["Gauss-Exponential", 0.4, 1.59],
    )


@pytest.fixture
def telescope_model():
    return _Model(
        focal_length=16.0 * u.m,
        focus_offset=[0.0 * u.cm, 0.0 * u.deg, 0.0 * u.one, 0.0 * u.one],
        mirror_offset=50.0 * u.cm,
        camera_body_diameter=240.0 * u.cm,
        camera_body_shape=0,
        array_element_position_ground=[10.0 * u.m, 0.0 * u.m, 5.0 * u.m],
        axes_offsets=[0.0 * u.cm, 0.0 * u.cm],
        telescope_sphere_radius=12.0 * u.m,
    )


@pytest.fixture
def site_model():
    return _Model(corsika_observation_level=2158.0 * u.m)


@pytest.fixture
def illuminator_model():
    return _Model(
        flasher_wavelength=[300.0 * u.nm, 355.0 * u.nm],
        flasher_photons=10_000_000_000,
        flasher_bunch_size=1,
        flasher_type="illuminator",
        flasher_angular_distribution="Lambertian",
        flasher_angular_distribution_width=20.0 * u.deg,
        flasher_pulse_shape=["Gauss", 2.0, 0.0],
        array_element_position_ground=[110.0 * u.m, 0.0 * u.m, 0.0 * u.m],
        illuminator_tower_height=5.0 * u.m,
    )


def test_flasher_request(flasher_model, telescope_model, site_model):
    request = light_sources.flasher_request(
        flasher_model,
        telescope_model,
        site_model,
        {
            "number_of_events": 3,
            "run_number": 7,
            "telescope": "LSTN-01",
            "site": "North",
            "model_version": "6.0.2",
            "instrument_seed": 5,
        },
        11,
    )
    assert request.position_m == pytest.approx((0.02, 0.0, -0.5))  # mirror_offset shift
    assert request.camera_radius_m == pytest.approx(1.2)
    assert request.events == (3,)
    assert request.photons == (1_000_000,)
    assert request.wavelength_nm == pytest.approx(355.0)
    assert request.angular == AngularDistribution("FilledCone", 2.5)
    assert request.pulse == PulseShape("Gauss-Exponential", 0.4, 1.59)
    assert request.observation_level_m == pytest.approx(2158.0)
    assert (request.run_number, request.seed, request.instrument_seed) == (7, 11, 5)
    assert (request.telescope, request.site, request.model_version) == ("LSTN-01", "North", "6.0.2")
    assert request.photons_per_pulse == (1_000_000,) * 3


def test_telescope_position_axes_offsets_as_array(telescope_model):
    # the axes offsets of a model are one array (as the light-emission run reads them)
    position = np.array([300.0, 200.0, 50.0])
    telescope_model.parameters["array_element_position_ground"] = [0.0 * u.m, 0.0 * u.m, 0.0 * u.m]
    telescope_model.parameters["axes_offsets"] = [0.0 * u.cm, 0.0 * u.cm]
    origin = light_sources.telescope_position_m(telescope_model, position, {})
    assert np.allclose(origin, 0.0)
    telescope_model.parameters["axes_offsets"] = u.Quantity([30.0, 20.0], u.cm)
    shifted_array = light_sources.telescope_position_m(telescope_model, position, {})
    telescope_model.parameters["axes_offsets"] = [30.0 * u.cm, 20.0 * u.cm]
    shifted_list = light_sources.telescope_position_m(telescope_model, position, {})
    assert np.allclose(shifted_array, shifted_list)
    assert not np.allclose(shifted_array, 0.0)


def test_flasher_request_emission_altitude(flasher_model, telescope_model, site_model):
    # observation level + focal length + focus offset - flasher z (as the light-emission run)
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.emission_altitude_m == pytest.approx(2158.0 + 16.0)
    flasher_model.parameters["flasher_position"] = [2.0 * u.cm, 0.0 * u.cm, 100.0 * u.cm, None]
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.emission_altitude_m == pytest.approx(2158.0 + 15.0)


def _dual_mirror_telescope(focal_length, focal_surface, focus_offset=None):
    """Telescope model of a dual-mirror telescope (mirror_class 2)."""
    return _Model(
        mirror_class=2,
        focal_length=focal_length,
        focal_surface_parameters=focal_surface,
        focus_offset=focus_offset,
    )


def _single_mirror_telescope(focal_length, focus_offset=None):
    """Telescope model of a single-mirror telescope (mirror_class 1)."""
    return _Model(mirror_class=1, focal_length=focal_length, focus_offset=focus_offset)


def _flasher_at_z(z_cm):
    """Flasher model at the given vertical position [cm] in the primary-mirror frame."""
    return _Model(flasher_position=[0.0 * u.cm, 0.0 * u.cm, z_cm * u.cm, None])


@pytest.mark.parametrize(
    ("focal_length", "focal_surface", "focus_offset", "flasher_z_cm", "expected_altitude_m"),
    [
        # SST (dual mirror): focal-surface vertex 258.88 cm; the focal length is not used.
        (
            2.15 * u.m,
            [258.88, -0.00471698] * u.cm,
            None,
            310.84,
            2147.5196,
        ),
        # SST flasher below the focal-surface vertex: the separation is the same magnitude.
        (2.15 * u.m, [258.88, -0.00471698] * u.cm, None, 200.0, 2147.5888),
        # Dual mirror with a focus offset: the offset moves the focal-plane height.
        (
            2.15 * u.m,
            [258.88, -0.00471698] * u.cm,
            [2.0 * u.cm, 0.0 * u.deg, 0.0 * u.one, 0.0 * u.one],
            310.84,
            2147.4996,
        ),
    ],
)
def test_flasher_emission_altitude_dual_mirror(
    focal_length, focal_surface, focus_offset, flasher_z_cm, expected_altitude_m
):
    telescope = _dual_mirror_telescope(focal_length, focal_surface, focus_offset)
    altitude_m = light_sources._flasher_emission_altitude_m(
        _flasher_at_z(flasher_z_cm), telescope, 2147.0
    )
    assert altitude_m == pytest.approx(expected_altitude_m, abs=1e-6)


def test_flasher_emission_altitude_lst_like_single_mirror():
    # LST-like: LSFS-design flasher at the primary-mirror frame origin (z = 0, as in the model),
    # focal length 28 m. The telescope-frame z of this flasher is -mirror_offset (-0.9325 m) and
    # does not enter the emission altitude.
    telescope = _single_mirror_telescope(28.0 * u.m)
    altitude_m = light_sources._flasher_emission_altitude_m(_flasher_at_z(0.0), telescope, 2147.0)
    assert altitude_m == pytest.approx(2147.0 + 28.0, abs=1e-9)


def test_flasher_emission_altitude_mst_like_single_mirror():
    # MST-like: focal length 16 m with a 10 cm vertical focus offset, flasher at z = 0.5 m.
    telescope = _single_mirror_telescope(
        16.0 * u.m, [0.1 * u.m, 0.0 * u.deg, 0.0 * u.one, 0.0 * u.one]
    )
    altitude_m = light_sources._flasher_emission_altitude_m(_flasher_at_z(50.0), telescope, 2147.0)
    assert altitude_m == pytest.approx(2147.0 + 16.0 + 0.1 - 0.5, abs=1e-9)


@pytest.mark.parametrize(
    ("telescope", "flasher_z_cm"),
    [
        # Single mirror: flasher above the focal plane (focal length 2.15 m, flasher 3.1084 m).
        (_single_mirror_telescope(2.15 * u.m), 310.84),
        # Dual mirror: flasher exactly at the focal-surface vertex (zero distance).
        (_dual_mirror_telescope(2.15 * u.m, [258.88, -0.00471698] * u.cm), 258.88),
    ],
)
def test_flasher_emission_altitude_not_above_observation_level_raises(telescope, flasher_z_cm):
    with pytest.raises(ValueError, match="is not above the observation level"):
        light_sources._flasher_emission_altitude_m(_flasher_at_z(flasher_z_cm), telescope, 2147.0)


def test_flasher_request_photon_override_and_levels(flasher_model, telescope_model, site_model):
    config = {"flasher_photons": "1000,2000", "number_of_events": [4, 5], "wavelength": 355 * u.nm}
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, config)
    assert request.photons == (1000, 2000)
    assert request.events == (4, 5)


def test_flasher_request_camera_shapes(flasher_model, telescope_model, site_model):
    telescope_model.parameters["camera_body_shape"] = 2
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.camera_radius_m == pytest.approx(2.4 / math.sqrt(2.0))
    telescope_model.parameters["camera_body_shape"] = 9
    with pytest.raises(ValueError, match="Unknown shape value"):
        light_sources.flasher_request(flasher_model, telescope_model, site_model, {})


@pytest.mark.parametrize(
    ("events", "photons", "expected"),
    [
        (1, 5, ((1,), (5,))),
        (2, [5, 6, 7], ((2, 2, 2), (5, 6, 7))),
        ([1, 2], "5,6", ((1, 2), (5, 6))),
    ],
)
def test_event_photon_sequences(events, photons, expected):
    assert light_sources.event_photon_sequences(events, photons) == expected


def test_event_photon_sequences_errors():
    with pytest.raises(ValueError, match="Invalid number_of_events list length"):
        light_sources.event_photon_sequences([1, 2, 3], [5, 6])
    with pytest.raises(ValueError, match="No photon yield"):
        light_sources.event_photon_sequences(1, None)


def test_select_wavelength(illuminator_model):
    assert light_sources.select_wavelength(illuminator_model, 355.3 * u.nm) == pytest.approx(355.0)
    with pytest.raises(ValueError, match="not supported by the light source"):
        light_sources.select_wavelength(illuminator_model, 400.0 * u.nm)
    with pytest.raises(ValueError, match="several wavelengths"):
        light_sources.select_wavelength(illuminator_model)


def test_requested_wavelength():
    assert light_sources.requested_wavelength(None) is None
    assert light_sources.requested_wavelength(355.0).to_value(u.nm) == pytest.approx(355.0)
    assert light_sources.requested_wavelength([355.0]).to_value(u.nm) == pytest.approx(355.0)
    assert light_sources.requested_wavelength(0.355 * u.um).to_value(u.nm) == pytest.approx(355.0)
    with pytest.raises(ValueError, match=r"Expected exactly one wavelength; got \[300.0, 400.0\]"):
        light_sources.requested_wavelength([300.0, 400.0])


def test_illuminator_request_from_model(illuminator_model, telescope_model, site_model):
    config = {"wavelength": 355.0 * u.nm, "number_of_events": 2}
    request = light_sources.illuminator_request(
        illuminator_model, telescope_model, site_model, config, seed=5
    )
    assert request.position_m == pytest.approx((110.0, 0.0, 5.0))  # Including the tower.
    assert request.telescope_position_m == pytest.approx((10.0, 0.0, 5.0))
    assert request.pointing == pytest.approx((-1.0, 0.0, 0.0))
    assert request.telescope_pointing_deg == pytest.approx((90.0, 0.0))
    assert request.telescope_radius_m == pytest.approx(12.0)
    assert (request.events, request.photons) == (2, (10_000_000_000,))
    assert request.wavelength_nm == pytest.approx(355.0)
    assert (request.run_number, request.seed) == (1, 5)


def test_illuminator_request_configured_geometry(illuminator_model, telescope_model, site_model):
    config = {
        "wavelength": 300.0 * u.nm,
        "light_source_position": [0.0, 0.0, 100.0],
        "light_source_pointing": [0.0, 0.0, -1.0],
    }
    request = light_sources.illuminator_request(
        illuminator_model, telescope_model, site_model, config
    )
    # Downward beam: artificial telescope at the origin, vertical pointing.
    assert request.position_m == pytest.approx((0.0, 0.0, 100.0))
    assert request.pointing == pytest.approx((0.0, 0.0, -1.0))
    assert request.telescope_position_m == pytest.approx((0.0, 0.0, 0.0))
    assert request.telescope_pointing_deg == (0.0, 0.0)


def test_illuminator_request_configured_position_with_model_telescope(
    illuminator_model, telescope_model, site_model
):
    config = {
        "wavelength": 300.0 * u.nm,
        "light_source_position": [110.0 * u.m, 0.0 * u.m, 5.0 * u.m],
        "light_source_pointing": [-1.0, 0.0, 0.0],
    }
    request = light_sources.illuminator_request(
        illuminator_model, telescope_model, site_model, config
    )
    assert request.telescope_position_m == pytest.approx((10.0, 0.0, 5.0))
    assert request.pointing == pytest.approx((-1.0, 0.0, 0.0))
    assert request.telescope_pointing_deg == (0.0, 0.0)


def test_telescope_position_axes_offsets(telescope_model):
    telescope_model.parameters["array_element_position_ground"] = [0.0 * u.m] * 3
    telescope_model.parameters["axes_offsets"] = [50.0 * u.cm, 25.0 * u.cm]
    position = light_sources.telescope_position_m(telescope_model, [0.0, 100.0, 0.0], {})
    # Illuminator to the north: azimuth offset along the azimuth, altitude offset upwards.
    assert position == pytest.approx((0.0, 0.5, 0.25))
    telescope_model.parameters["axes_offsets"] = [50.0 * u.cm]
    position = light_sources.telescope_position_m(telescope_model, [0.0, 100.0, 0.0], {})
    assert position == pytest.approx((0.0, 0.5, 0.0))


def test_pointing_towards_telescope_zero_distance():
    with pytest.raises(ValueError, match="at the telescope position"):
        light_sources.pointing_towards_telescope([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])


def test_illuminator_request_events_per_level(illuminator_model, telescope_model, site_model):
    config = {
        "wavelength": 355.0 * u.nm,
        "flasher_photons": [1000, 2000],
        "number_of_events": [1, 2],
    }
    with pytest.raises(ValueError, match="one number of events"):
        light_sources.illuminator_request(illuminator_model, telescope_model, site_model, config)


@pytest.mark.parametrize(
    ("pointing", "expected"),
    [
        ([0.0, 0.0, -1.0], False),
        ([0.0, 0.0, 1.0], True),
        ([0.0, 0.0], True),
        (None, True),
        ("down", True),
        ([0.0, float("nan"), -1.0], True),
    ],
)
def test_uses_telescope_position(pointing, expected):
    assert light_sources.uses_telescope_position(pointing) is expected


def _flasher_request(**options):
    return FlasherRequest(
        **{
            "position_m": (0.02, 0.0, -0.5),
            "camera_radius_m": 1.2,
            "events": (2, 1),
            "photons": (1000, 2000),
            "wavelength_nm": 355.0,
            "angular": AngularDistribution("FilledCone", 2.5),
            "pulse": PulseShape("Gauss", 1.5, 0.0),
            "observation_level_m": 2158.0,
            "telescope": "LSTN-01",
            "site": "North",
            "model_version": "6.0.2",
            "run_number": 4,
            "seed": 9,
            "instrument_seed": 3,
        }
        | options
    )


def test_flasher_request_json_round_trip(tmp_path):
    request = _flasher_request()
    path = light_sources.request_to_json(request, tmp_path / "sub" / "request.json")
    assert light_sources.flasher_request_from_json(path) == request
    assert request.photons_per_pulse == (1000, 1000, 2000)


def test_flasher_source_builds_the_obdeect_command(tmp_path):
    request = _flasher_request()
    tokens = light_sources.source_command(
        "flasher", request, tmp_path, file_token="_x", executable="py"
    )
    assert tokens == sources.flasher_command(request, tmp_path, None, "_x", "py")


def _illuminator_request(**options):
    return IlluminatorRequest(
        **{
            "position_m": (110.0, 0.0, 5.0),
            "pointing": (-1.0, 0.0, 0.0),
            "telescope_position_m": (10.0, 0.0, 5.0),
            "telescope_radius_m": 12.0,
            "telescope_pointing_deg": (90.0, 0.0),
            "events": 2,
            "photons": (1_000_000,),
            "bunch_size": 1.0,
            "wavelength_nm": 355.0,
            "angular": AngularDistribution("Lambertian", 20.0),
            "pulse": PulseShape("Gauss-Exponential", 0.4, 1.59),
            "observation_level_m": 2158.0,
            "run_number": 3,
            "seed": 8,
        }
        | options
    )


def test_illuminator_source_builds_the_obdeect_command(tmp_path):
    request = _illuminator_request()
    tokens = light_sources.source_command(
        "illuminator", request, tmp_path, output=tmp_path / "i.pst", executable="obdeect"
    )
    assert tokens == sources.illuminator_command(
        request, tmp_path, tmp_path / "i.pst", executable="obdeect"
    )


def test_source_dispatch(flasher_model, illuminator_model, telescope_model, site_model):
    assert light_sources.source_name_for_model("flat_fielding") == "flasher"
    assert light_sources.source_name_for_model("illuminator") == "illuminator"
    assert isinstance(
        light_sources.build_request("flasher", flasher_model, telescope_model, site_model, {}),
        FlasherRequest,
    )
    with pytest.raises(ValueError, match="Unknown light source type 'laser'"):
        light_sources.build_request("laser", None, None, None, {})
    with pytest.raises(ValueError, match="No light source handles"):
        light_sources.source_name_for_model("laser_beam")


def test_source_command_is_lazy(tmp_path):
    code = (
        "import sys\n"
        "import simtools.simulation_software.light_sources as m\n"
        "assert not any(name.startswith('simtools.simulation_software.obdeect') for name in sys.modules)\n"
    )
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _tabulated_flasher_model(flasher_model, table):
    """Flasher model with a tabulated angular distribution."""
    return _Model(
        **(
            flasher_model.parameters
            | {
                "flasher_angular_distribution": "Tabulated",
                "flasher_angular_distribution_table": table,
            }
        )
    )


def _ecsv_table(directory, columns):
    path = directory / "flasher_angular_distribution_table.ecsv"
    Table(columns).write(path, format="ascii.ecsv", overwrite=True)
    return Table.read(path)


def test_angular_distribution_tabulated_one_dimensional(flasher_model, tmp_test_directory):
    table = _ecsv_table(
        tmp_test_directory,
        {"angle": [0.0, 5.0, 10.0], "relative_intensity": [1.0, 2.0, 1.0]},
    )
    model = _tabulated_flasher_model(flasher_model, table)
    distribution = light_sources.angular_distribution(model)
    assert distribution.shape == "Tabulated"
    # Width is read but not used by a tabulated profile.
    assert distribution.width_deg == pytest.approx(2.5)
    assert distribution.table == {
        "angle_deg": [0.0, 5.0, 10.0],
        "relative_intensity": [0.5, 1.0, 0.5],
    }


def test_angular_distribution_tabulated_two_dimensional(flasher_model, tmp_test_directory):
    table = _ecsv_table(
        tmp_test_directory,
        {
            "theta_x": [0.0, 1.0, 0.0, 1.0],
            "theta_y": [0.0, 0.0, 1.0, 1.0],
            "relative_intensity": [1.0, 2.0, 2.0, 4.0],
        },
    )
    distribution = light_sources.angular_distribution(
        _tabulated_flasher_model(flasher_model, table)
    )
    assert distribution.table["theta_x_deg"] == [0.0, 1.0]
    assert distribution.table["theta_y_deg"] == [0.0, 1.0]
    assert np.allclose(distribution.table["value"], [[0.25, 0.5], [0.5, 1.0]])


def test_angular_distribution_shapes_have_no_table(flasher_model):
    distribution = light_sources.angular_distribution(flasher_model)
    assert distribution == AngularDistribution("FilledCone", 2.5)


def test_angular_distribution_tabulated_errors(flasher_model, tmp_test_directory):
    missing = _tabulated_flasher_model(flasher_model, None)
    missing.parameters.pop("flasher_angular_distribution_table")
    with pytest.raises(InvalidModelParameterError, match="flasher_angular_distribution_table"):
        light_sources.angular_distribution(missing)
    invalid = _ecsv_table(
        tmp_test_directory,
        {"theta_x": [0.0, 1.0, 0.0], "theta_y": [0.0, 0.0, 1.0], "relative_intensity": [1.0] * 3},
    )
    with pytest.raises(ValueError, match="complete regular grid"):
        light_sources.angular_distribution(_tabulated_flasher_model(flasher_model, invalid))


def test_flasher_request_tabulated(flasher_model, telescope_model, site_model, tmp_test_directory):
    table = _ecsv_table(tmp_test_directory, {"angle": [0.0, 1.0], "relative_intensity": [1.0, 1.0]})
    request = light_sources.flasher_request(
        _tabulated_flasher_model(flasher_model, table), telescope_model, site_model, {}, 2
    )
    assert request.angular.shape == "Tabulated"
    assert request.angular.table == {"angle_deg": [0.0, 1.0], "relative_intensity": [1.0, 1.0]}


def test_flasher_request_pointing_and_variance_defaults(flasher_model, telescope_model, site_model):
    # Parameters not defined by the model: optical axis and no photon fluctuation.
    model = _ModelWithoutOptionalParameters(**flasher_model.parameters)
    request = light_sources.flasher_request(model, telescope_model, site_model, {}, 2)
    assert request.pointing_offset_deg == (0.0, 0.0)
    assert request.photon_variance == pytest.approx(0.0)
    # Parameters defined with no value (as the model accessors return None).
    model = _Model(
        **(
            flasher_model.parameters
            | {"flasher_pointing_offset": None, "flasher_var_photons": None}
        )
    )
    request = light_sources.flasher_request(model, telescope_model, site_model, {}, 2)
    assert request.pointing_offset_deg == (0.0, 0.0)
    assert request.photon_variance == pytest.approx(0.0)


def test_flasher_request_pointing_and_variance_from_model(
    flasher_model, telescope_model, site_model
):
    model = _Model(
        **(
            flasher_model.parameters
            | {"flasher_pointing_offset": [1.5, -0.5], "flasher_var_photons": 0.05}
        )
    )
    request = light_sources.flasher_request(model, telescope_model, site_model, {}, 2)
    assert request.pointing_offset_deg == pytest.approx((1.5, -0.5))
    assert request.photon_variance == pytest.approx(0.05)


def test_flasher_request_pointing_offset_needs_two_values(
    flasher_model, telescope_model, site_model
):
    model = _Model(**(flasher_model.parameters | {"flasher_pointing_offset": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError, match="flasher_pointing_offset needs two values"):
        light_sources.flasher_request(model, telescope_model, site_model, {}, 2)


def test_flasher_request_json_round_trip_with_table_and_offsets(tmp_path):
    table = {"angle_deg": [0.0, 1.0], "relative_intensity": [1.0, 0.5]}
    request = _flasher_request(
        angular=AngularDistribution("Tabulated", 0.0, table),
        pointing_offset_deg=(1.0, -2.0),
        photon_variance=0.1,
    )
    path = light_sources.request_to_json(request, tmp_path / "request.json")
    restored = light_sources.flasher_request_from_json(path)
    assert restored == request
    assert restored.pointing_offset_deg == (1.0, -2.0)


def test_flasher_request_wavelength_width(flasher_model, telescope_model, site_model):
    flasher_model.parameters["flasher_wavelength_fwhm"] = 10 * u.nm
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.wavelength_fwhm_nm == 10
