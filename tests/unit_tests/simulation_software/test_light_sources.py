#!/usr/bin/python3

import math

import astropy.units as u
import numpy as np
import pytest

from simtools.simulation_software import light_sources
from simtools.simulation_software.light_sources import (
    AngularDistribution,
    FlasherRequest,
    IlluminatorRequest,
    PulseShape,
)
from simtools.simulation_software.obdeect import sources

POLYNOMIAL_COEFFICIENTS = 20


def _node(value, unit):
    """Return a ``{value, unit}`` node as stored in the model records."""
    return {"value": value, "unit": unit}


class _Model:
    """Model with the path access of the simtools models (records of the tests)."""

    def __init__(self, records):
        self.records = records

    def value(self, path):
        return self.records[path]

    def has(self, path):
        return path in self.records

    def quantity(self, path, field=None):
        node = self.records[path]
        for key in field.split(".") if field else ():
            node = node[key]
        return u.Quantity(node["value"], node["unit"])


def _focus_offset(axial_cm=0.0):
    return {
        "axial_offset": _node(axial_cm, "cm"),
        "cosine_scale": _node(0.0, "m"),
        "reference_zenith_angle": _node(0.0, "deg"),
        "sine_scale": _node(0.0, "m"),
    }


def _surface(vertex_m):
    """Polynomial focal surface with the given vertex height (reference radius 1 m)."""
    coefficients = {f"p{index}": {"value": 0.0} for index in range(POLYNOMIAL_COEFFICIENTS)}
    coefficients["p0"] = {"value": vertex_m}
    return {"reference_radius": _node(1.0, "m"), "coefficients": coefficients}


def _telescope_records(
    *,
    dual=False,
    focal_length_m=16.0,
    focus_offset_cm=0.0,
    vertex_m=2.5888,
    mirror_offset_cm=50.0,
    camera_diameter_cm=240.0,
    camera_shape="circle",
    ground_m=(10.0, 0.0, 5.0),
    axes_offsets_cm=(0.0, 0.0),
    sphere_m=12.0,
):
    """Records of a telescope model (dual-mirror or single-mirror, segmented dish)."""
    focal_surface = {"focus_offset": _focus_offset(focus_offset_cm)}
    if dual:
        focal_surface["shape"] = _surface(vertex_m)
    else:
        focal_surface["focal_length"] = _node(focal_length_m, "m")
    return {
        "telescope.optics.type": {"selected": "dual_mirror" if dual else "single_mirror"},
        "telescope.optics.focal_surface": focal_surface,
        "telescope.optics.primary.type": {"selected": "segmented"},
        "telescope.optics.primary.segmented.dish": {"vertex_offset": _node(mirror_offset_cm, "cm")},
        "telescope.camera.body": {
            "diameter": _node(camera_diameter_cm, "cm"),
            "shape": {"type": camera_shape},
        },
        "telescope.position": {
            "ground": {
                "x": _node(ground_m[0], "m"),
                "y": _node(ground_m[1], "m"),
                "z": _node(ground_m[2], "m"),
            }
        },
        "telescope.positioner.axes_offsets": {
            "azimuth_to_elevation": _node(axes_offsets_cm[0], "cm"),
            "elevation_to_optical": _node(axes_offsets_cm[1], "cm"),
        },
        "telescope.optics.bounding_sphere": _node(sphere_m, "m"),
    }


def _flasher_records(position_cm=(2.0, 0.0, 0.0), photons=1_000_000, bunch=1):
    """Records of a flat-fielding flasher in the primary-mirror frame."""
    x_cm, y_cm, z_cm = position_cm
    return {
        "light_source.position": {
            "frame": "primary_mirror_frame",
            "x": _node(x_cm, "cm"),
            "y": _node(y_cm, "cm"),
            "z": _node(z_cm, "cm"),
        },
        "light_source.emission.spectrum": {
            "type": "monochromatic",
            "wavelength": _node(355.0, "nm"),
        },
        "light_source.emission.photons_per_pulse": {"emitted": photons},
        "light_source.emission.angular_distribution": {
            "type": "FilledCone",
            "width": _node(2.5, "deg"),
        },
        "light_source.emission.pulse_shape": {
            "type": "gaussian_exponential",
            "width": _node(0.4, "ns"),
            "exponential_decay": _node(1.59, "ns"),
        },
        "light_source.type": {"selected": "flat_fielding"},
        "software.simtools.photon_bunch_size": {"value": bunch},
    }


def _site_records(observation_level_m=2158.0):
    return {"array.location": {"observation_level": _node(observation_level_m, "m")}}


@pytest.fixture
def flasher_model():
    return _Model(_flasher_records())


@pytest.fixture
def telescope_model():
    return _Model(_telescope_records())


@pytest.fixture
def site_model():
    return _Model(_site_records())


@pytest.fixture
def illuminator_model():
    records = _flasher_records()
    records.update(
        {
            "light_source.position": {
                "authoritative": "utm",
                "ground": {
                    "frame": "ground",
                    "site": "North",
                    "x": _node(110.0, "m"),
                    "y": _node(0.0, "m"),
                    "z": _node(0.0, "m"),
                },
            },
            "light_source.positioner.emission_point": {
                "frame": "device",
                "x": _node(0.0, "m"),
                "y": _node(0.0, "m"),
                "z": _node(5.0, "m"),
            },
            "light_source.type": {"selected": "illuminator"},
            "light_source.emission.photons_per_pulse": {"emitted": 10_000_000_000},
            "light_source.emission.angular_distribution": {
                "type": "Lambertian",
                "width": _node(20.0, "deg"),
            },
        }
    )
    return _Model(records)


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
    assert request.pulse == PulseShape("gaussian_exponential", 0.4, 1.59)
    assert request.observation_level_m == pytest.approx(2158.0)
    assert (request.run_number, request.seed, request.instrument_seed) == (7, 11, 5)
    assert (request.telescope, request.site, request.model_version) == ("LSTN-01", "North", "6.0.2")
    assert request.photons_per_pulse == (1_000_000,) * 3


def test_telescope_position_axes_offsets_as_array():
    # the axes offsets of a model are one array (as the light-emission run reads them)
    position = np.array([300.0, 200.0, 50.0])
    origin_model = _Model(_telescope_records(ground_m=(0.0, 0.0, 0.0), axes_offsets_cm=(0, 0)))
    origin = light_sources.telescope_position_m(origin_model, position, {})
    assert np.allclose(origin, 0.0)
    shifted_model = _Model(_telescope_records(ground_m=(0.0, 0.0, 0.0), axes_offsets_cm=(30, 20)))
    shifted = light_sources.telescope_position_m(shifted_model, position, {})
    assert not np.allclose(shifted, 0.0)


def test_flasher_request_emission_altitude(flasher_model, telescope_model, site_model):
    # observation level + focal length + focus offset - flasher z (as the light-emission run)
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.emission_altitude_m == pytest.approx(2158.0 + 16.0)
    flasher_model.records.update(_flasher_records(position_cm=(2.0, 0.0, 100.0)))
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.emission_altitude_m == pytest.approx(2158.0 + 15.0)


def _dual_mirror_telescope(vertex_m, focus_offset_cm=0.0):
    """Telescope model of a dual-mirror telescope with the focal-surface vertex [m]."""
    return _Model(_telescope_records(dual=True, vertex_m=vertex_m, focus_offset_cm=focus_offset_cm))


def _single_mirror_telescope(focal_length_m, focus_offset_cm=0.0):
    """Telescope model of a single-mirror telescope."""
    return _Model(
        _telescope_records(focal_length_m=focal_length_m, focus_offset_cm=focus_offset_cm)
    )


def _flasher_at_z(z_cm):
    """Flasher model at the given vertical position [cm] in the primary-mirror frame."""
    return _Model(_flasher_records(position_cm=(0.0, 0.0, z_cm)))


@pytest.mark.parametrize(
    ("focus_offset_cm", "flasher_z_cm", "expected_altitude_m"),
    [
        # Dual mirror: focal-surface vertex 258.88 cm; the flasher above it.
        (0.0, 310.84, 2147.5196),
        # Flasher below the focal-surface vertex: the separation is the same magnitude.
        (0.0, 200.0, 2147.5888),
        # Dual mirror with a focus offset: the offset moves the focal-plane height.
        (2.0, 310.84, 2147.4996),
    ],
)
def test_flasher_emission_altitude_dual_mirror(focus_offset_cm, flasher_z_cm, expected_altitude_m):
    telescope = _dual_mirror_telescope(2.5888, focus_offset_cm)
    altitude_m = light_sources._flasher_emission_altitude_m(
        _flasher_at_z(flasher_z_cm), telescope, 2147.0
    )
    assert altitude_m == pytest.approx(expected_altitude_m, abs=1e-6)


def test_flasher_emission_altitude_lst_like_single_mirror():
    # LST-like: flasher at the primary-mirror frame origin (z = 0), focal length 28 m.
    telescope = _single_mirror_telescope(28.0)
    altitude_m = light_sources._flasher_emission_altitude_m(_flasher_at_z(0.0), telescope, 2147.0)
    assert altitude_m == pytest.approx(2147.0 + 28.0, abs=1e-9)


def test_flasher_emission_altitude_mst_like_single_mirror():
    # MST-like: focal length 16 m with a 10 cm vertical focus offset, flasher at z = 0.5 m.
    telescope = _single_mirror_telescope(16.0, focus_offset_cm=10.0)
    altitude_m = light_sources._flasher_emission_altitude_m(_flasher_at_z(50.0), telescope, 2147.0)
    assert altitude_m == pytest.approx(2147.0 + 16.0 + 0.1 - 0.5, abs=1e-9)


@pytest.mark.parametrize(
    ("telescope", "flasher_z_cm"),
    [
        # Single mirror: flasher above the focal plane (focal length 2.15 m, flasher 3.1084 m).
        (_single_mirror_telescope(2.15), 310.84),
        # Dual mirror: flasher exactly at the focal-surface vertex (zero distance).
        (_dual_mirror_telescope(2.5888), 258.88),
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


@pytest.mark.parametrize(
    ("camera_shape", "expected_radius_m"),
    [
        ("circle", 1.2),
        ("hexagon", 2.4 / math.sqrt(3.0)),
        ("square", 2.4 / math.sqrt(2.0)),
    ],
)
def test_flasher_request_camera_shapes(flasher_model, site_model, camera_shape, expected_radius_m):
    telescope = _Model(_telescope_records(camera_shape=camera_shape))
    request = light_sources.flasher_request(flasher_model, telescope, site_model, {})
    assert request.camera_radius_m == pytest.approx(expected_radius_m)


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
    assert light_sources.select_wavelength(illuminator_model) == pytest.approx(355.0)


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
        "wavelength": 355.0 * u.nm,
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
        "wavelength": 355.0 * u.nm,
        "light_source_position": [110.0 * u.m, 0.0 * u.m, 5.0 * u.m],
        "light_source_pointing": [-1.0, 0.0, 0.0],
    }
    request = light_sources.illuminator_request(
        illuminator_model, telescope_model, site_model, config
    )
    assert request.telescope_position_m == pytest.approx((10.0, 0.0, 5.0))
    assert request.pointing == pytest.approx((-1.0, 0.0, 0.0))
    assert request.telescope_pointing_deg == (0.0, 0.0)


def test_telescope_position_axes_offsets():
    telescope = _Model(_telescope_records(ground_m=(0.0, 0.0, 0.0), axes_offsets_cm=(50.0, 25.0)))
    position = light_sources.telescope_position_m(telescope, [0.0, 100.0, 0.0], {})
    # Illuminator to the north: azimuth offset along the azimuth, altitude offset upwards.
    assert position == pytest.approx((0.0, 0.5, 0.25))
    telescope = _Model(_telescope_records(ground_m=(0.0, 0.0, 0.0), axes_offsets_cm=(50.0, 0.0)))
    position = light_sources.telescope_position_m(telescope, [0.0, 100.0, 0.0], {})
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


def test_flasher_request_wavelength_width(flasher_model, telescope_model, site_model):
    flasher_model.records["light_source.emission.spectrum"] = {
        "type": "gaussian",
        "wavelength": _node(365.0, "nm"),
        "fwhm": _node(10.0, "nm"),
    }
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.wavelength_fwhm_nm == pytest.approx(10.0)


def test_flasher_request_monochromatic_has_no_width(flasher_model, telescope_model, site_model):
    request = light_sources.flasher_request(flasher_model, telescope_model, site_model, {})
    assert request.wavelength_fwhm_nm == pytest.approx(0.0, abs=1e-12)
