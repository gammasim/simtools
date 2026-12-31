"""Tests for the flasher properties calculated from the models."""

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.table import Table

from simtools.science_tests import calibration_devices as calibration

_PROFILE = (np.array([0.0, 10.0, 10.001]), np.array([1.0, 1.0, 0.0]))


class _Model:
    def __init__(self, name, **parameters):
        self.name = name
        self.model_version = "8.0.0"
        self.parameters = parameters
        self.camera = SimpleNamespace(
            pixels={"x": np.array([0.0, 50.0, -50.0]), "y": np.array([0.0, 0.0, 30.0])}
        )

    def get_parameter_value(self, name):
        value = self.parameters[name]
        return value.value if isinstance(value, u.Quantity) else value

    def get_parameter_value_with_unit(self, name):
        return self.parameters.get(name)


def _telescope():
    return _Model(
        "LSTN-01",
        focal_length=28.0 * u.m,
        focus_offset=[0.0 * u.cm, 0.0 * u.deg, 0.0 * u.one, 0.0 * u.one],
        mirror_offset=0.0 * u.cm,
        camera_body_diameter=240.0 * u.cm,
        camera_body_shape=0,
        mirror_class=1,
    )


def _flasher(shape="FilledCone", pulse=("Gauss-Exponential", 1.59, 0.4)):
    return _Model(
        "LSFN-design" if shape == "FilledCone" else "MSFx-NectarCam",
        flasher_position=[0.0 * u.cm, 0.0 * u.cm, 0.0 * u.cm, None],
        flasher_wavelength=355.0 * u.nm,
        flasher_photons=1,
        flasher_angular_distribution=shape,
        flasher_angular_distribution_width=11.0 * u.deg,
        flasher_pulse_shape=list(pulse),
    )


def _site():
    return _Model("OBS-North", corsika_observation_level=2158.0 * u.m)


class _Tracer:
    """Stand-in for the obdeect optical model: one of four photons is blocked."""

    focal_surface_z_m = 28.0

    def __init__(self, _telescope_model, weights=(1.0, 1.0, 1.0, 1.0)):
        self.weights = np.array(weights)

    def optical_model(self, _zenith, _seed):
        return self

    def emitter_photons(self, _number, **_kwargs):
        return {"weight": self.weights}

    def trace(self, photons, **_kwargs):
        status = np.zeros(len(photons["weight"]), dtype=int)
        status[0] = calibration.STATUS_NAMES.index("blocked")
        return {"status": status, "weight": photons["weight"]}


def test_illumination_follows_distance_incidence_and_cone():
    x = np.array([0.0, 1.0, 10.0])
    values = calibration.illumination(x, np.zeros(3), (0.0, 0.0), 10.0, _PROFILE)
    cos_theta = 10.0 / np.sqrt(101.0)
    assert values[0] == pytest.approx(0.01)
    assert values[1] == pytest.approx(cos_theta / 101.0)
    assert np.isclose(values[2], 0.0)


def test_radial_profile_is_relative_to_centre():
    radius, values = calibration.radial_profile(0.1, (0.0, 0.0), 10.0, _PROFILE)
    assert radius[-1] >= 0.1
    assert values[0] == pytest.approx(1.0)
    assert values[-1] < 1.0


def test_radial_profile_dark_centre():
    with pytest.raises(ValueError, match="camera centre"):
        calibration.radial_profile(0.1, (100.0, 0.0), 10.0, _PROFILE)


def test_uniformity():
    assert calibration.uniformity([2.0, 2.0]) == pytest.approx(0.0)
    assert calibration.uniformity([1.0, 3.0]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="No pixel"):
        calibration.uniformity([0.0, 0.0])


def test_pulse_properties_of_gaussian():
    times, rates, widths = calibration.pulse_properties("Gauss", 2.0, 0.0)
    assert rates.max() == pytest.approx(1.0)
    assert len(times) == len(rates)
    assert widths["pulse_fwhm"] == pytest.approx(2.0 * 2.3548, abs=0.01)
    assert widths["pulse_rise"] == pytest.approx(widths["pulse_fall"], abs=0.01)


def test_pulse_properties_of_tophat_and_instantaneous_pulse():
    _, _, widths = calibration.pulse_properties("TopHat", 2.5, 0.0)
    assert widths["pulse_fwhm"] == pytest.approx(2.5, abs=0.01)
    assert widths["pulse_rise"] == pytest.approx(0.0, abs=0.01)
    assert calibration.pulse_properties("Gauss", 0.0, 0.0) is None


def test_requirements_of_devices():
    assert "pulse_fwhm" in calibration.requirements_of("LSFS-design")
    assert "beam_sigma" in calibration.requirements_of("MSFx-NectarCam")
    assert calibration.requirements_of("MSFx-FlashCam") == {}


def test_blocked_fraction(monkeypatch):
    monkeypatch.setattr(calibration, "ObdeectRayTracer", _Tracer)
    request = SimpleNamespace(
        position_m=(0.0, 0.0, 0.0), angular_profile=_PROFILE, camera_radius_m=1.0
    )
    assert calibration.blocked_fraction(None, request, 4) == pytest.approx(0.25)
    monkeypatch.setattr(calibration, "ObdeectRayTracer", lambda model: _Tracer(model, (0.0,)))
    with pytest.raises(ValueError, match="aimed at the camera"):
        calibration.blocked_fraction(None, request, 4)


@pytest.mark.parametrize(
    ("shape", "pulse", "has_beam", "has_pulse"),
    [
        ("FilledCone", ("Gauss-Exponential", 1.59, 0.4), False, True),
        ("Gauss", ("Gauss", 0.0, 0.0), True, False),
    ],
)
def test_validate_calibration_device_writes_products(
    monkeypatch, tmp_test_directory, shape, pulse, has_beam, has_pulse
):
    monkeypatch.setattr(calibration, "ObdeectRayTracer", _Tracer)
    monkeypatch.setattr(
        calibration,
        "initialize_simulation_models",
        lambda **_: (_telescope(), _site(), _flasher(shape, pulse)),
    )
    output = Path(tmp_test_directory) / f"out_{shape}"
    calibration.validate_calibration_device(
        {
            "model_version": "8.0.0",
            "site": "North",
            "telescope": "LSTN-01",
            "number_of_photons": 4,
        },
        output,
    )
    summary = yaml.safe_load((output / calibration.SUMMARY_FILE).read_text(encoding="utf-8"))
    results = summary["results"]
    assert summary["telescope"] == "LSTN-01"
    assert results["blocked_fraction"]["value"] == pytest.approx(0.25)
    assert results["uniformity_rms_over_mean"]["value"] > 0
    assert ("beam_sigma" in results) is has_beam
    assert ("pulse_fwhm" in results) is has_pulse
    assert (output / calibration.PULSE_FILE).is_file() is has_pulse
    table = Table.read(output / calibration.ILLUMINATION_FILE)
    assert table["radius"].unit == u.m


def test_validate_calibration_device_without_device(monkeypatch, tmp_test_directory):
    monkeypatch.setattr(calibration, "initialize_simulation_models", lambda **_: (None, None, None))
    args = {"model_version": "8.0.0", "site": "South", "telescope": "SSTS-01"}
    with pytest.raises(ValueError, match="no flat_fielding device"):
        calibration.validate_calibration_device(args, tmp_test_directory)
