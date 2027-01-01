"""Tests for the flasher properties calculated from the models."""

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.table import Table

from simtools.ray_tracing.backends import obdeect as obdeect_backend
from simtools.science_tests import calibration_devices as calibration
from tests.unit_tests.builders.obdeect_camera import camera_pixel_types, layout_table

_PROFILE = (np.array([0.0, 10.0, 10.001]), np.array([1.0, 1.0, 0.0]))
_FLASHER = "LSFN-design"


def _record(value, unit=None):
    return {
        "value": value,
        "unit": unit,
        "type": "float64",
        "file": False,
        "parameter_version": "1.0.0",
        "model_parameter_schema_version": "1.0.0",
    }


_TELESCOPE_PARAMETERS = {
    "camera_body_diameter": _record(240.0, "cm"),
    "camera_body_shape": _record(0),
    "camera_pixel_types": _record(camera_pixel_types()),
    "camera_rotate": _record(0.0, "deg"),
    "effective_focal_length": _record([2800.0, 0.0, 0.0, 0.0, 0.0], "cm"),
    "camera_pixel_layout": _record("camera_pixel_layout.ecsv") | {"file": True},
    "camera_trigger_groups": _record("camera_trigger_groups.ecsv") | {"file": True},
    "camera_trigger_members": _record("camera_trigger_members.ecsv") | {"file": True},
    "calibration_devices": _record({"flat_fielding": _FLASHER}),
}
_FLASHER_PARAMETERS = {
    "flasher_position": _record([0.0, 0.0, 0.0], ["cm", "cm", "cm"]),
    "flasher_wavelength": _record(355.0, "nm"),
    "flasher_photons": _record(1000),
    "flasher_bunch_size": _record(1),
    "flasher_type": _record("flat_fielding"),
    "flasher_angular_distribution": _record("FilledCone"),
    "flasher_angular_distribution_width": _record(11.0, "deg"),
    "flasher_pulse_shape": _record(["Gauss-Exponential", 1.59, 0.4], [None, "ns", "ns"]),
}
_BEAM_FLASHER = {
    "flasher_angular_distribution": _record("Gauss"),
    "flasher_pulse_shape": _record(["Gauss", 0.0, 0.0], [None, "ns", "ns"]),
}
_PULSE_FLASHER = {"flasher_pulse_shape": _record(["Gauss", 1.5, 0.0], [None, "ns", "ns"])}


class _OpticalModel:
    """Stand-in for the compiled obdeect optical model: one of four photons is blocked."""

    focal_surface_z_m = 28.0

    def __init__(self, weights=(1.0, 1.0, 1.0, 1.0)):
        self.weights = np.array(weights)

    def emitter_photons(self, _number, **_kwargs):
        return {"weight": self.weights}

    def trace(self, photons, **_kwargs):
        status = np.zeros(len(photons["weight"]), dtype=int)
        status[0] = calibration.STATUS_NAMES.index("blocked")
        return {"status": status, "weight": photons["weight"]}


@pytest.fixture
def compiled_model(monkeypatch):
    """Replace the obdeect compilation of the optical model; return the model used."""
    model = _OpticalModel()
    monkeypatch.setattr(
        obdeect_backend, "optical_model_from_records", lambda *_args, **_kwargs: model
    )
    return model


@pytest.fixture
def configure(run_context, mock_model_reader):
    """Return a function that sets the flasher parameters of the shared model reader."""
    original = mock_model_reader.get_model_parameters.side_effect
    layout = layout_table()
    mock_model_reader.get_parameter_table_records.return_value = [
        {name: row[name] for name in layout.colnames} for row in layout
    ]

    def _configure(flasher=None):
        def get_model_parameters(site, array_element_name, collection, model_version, **kwargs):
            parameters = original(site, array_element_name, collection, model_version, **kwargs)
            if collection == "calibration_devices":
                return parameters | _FLASHER_PARAMETERS | (flasher or {})
            return parameters | _TELESCOPE_PARAMETERS

        mock_model_reader.get_model_parameters.side_effect = get_model_parameters
        return run_context

    return _configure


def _arguments(model_version, telescope="LSTN-01"):
    return {
        "model_version": model_version,
        "site": "North",
        "telescope": telescope,
        "number_of_photons": 4,
    }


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


def test_blocked_fraction(telescope_model_lst, compiled_model):
    request = SimpleNamespace(
        position_m=(0.0, 0.0, 0.0), angular_profile=_PROFILE, camera_radius_m=1.0
    )
    assert calibration.blocked_fraction(telescope_model_lst, request, 4) == pytest.approx(0.25)
    compiled_model.weights = np.zeros(4)
    with pytest.raises(ValueError, match="aimed at the camera"):
        calibration.blocked_fraction(telescope_model_lst, request, 4)


@pytest.mark.parametrize(
    ("flasher", "has_beam", "has_pulse"),
    [
        (_PULSE_FLASHER, False, True),
        (_BEAM_FLASHER, True, False),
    ],
)
def test_validate_calibration_device_writes_products(
    configure, compiled_model, tmp_test_directory, flasher, has_beam, has_pulse, model_version
):
    output = Path(tmp_test_directory) / f"out_{has_beam}"
    calibration.validate_calibration_device(
        _arguments(model_version), output, context=configure(flasher)
    )
    summary = yaml.safe_load((output / calibration.SUMMARY_FILE).read_text(encoding="utf-8"))
    results = summary["results"]
    assert summary["telescope"] == "LSTN-01"
    assert summary["device"] == _FLASHER
    assert results["blocked_fraction"]["value"] == pytest.approx(0.25)
    assert results["uniformity_rms_over_mean"]["value"] >= 0
    assert ("beam_sigma" in results) is has_beam
    assert ("pulse_fwhm" in results) is has_pulse
    assert (output / calibration.PULSE_FILE).is_file() is has_pulse
    table = Table.read(output / calibration.ILLUMINATION_FILE)
    assert table["radius"].unit == u.m


def test_validate_calibration_device_removes_obsolete_pulse(
    configure, compiled_model, tmp_test_directory, model_version
):
    output = Path(tmp_test_directory) / "out_rerun"
    calibration.validate_calibration_device(
        _arguments(model_version), output, context=configure(_PULSE_FLASHER)
    )
    assert (output / calibration.PULSE_FILE).is_file()
    calibration.validate_calibration_device(
        _arguments(model_version), output, context=configure(_BEAM_FLASHER)
    )
    assert not (output / calibration.PULSE_FILE).exists()
    summary = yaml.safe_load((output / calibration.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert "pulse_fwhm" not in summary["results"]


def test_validate_calibration_device_without_device(run_context, tmp_test_directory, model_version):
    with pytest.raises(ValueError, match="no flat_fielding device"):
        calibration.validate_calibration_device(
            _arguments(model_version, "SSTS-01"), tmp_test_directory, context=run_context
        )


def test_calculate_excludes_disabled_pixels(monkeypatch):
    request = SimpleNamespace(
        camera_z_m=10.0,
        position_m=(0.0, 0.0, 0.0),
        angular=SimpleNamespace(shape="isotropic", width_deg=0.0),
        pulse=SimpleNamespace(shape="instantaneous", width_ns=0.0, decay_ns=0.0),
        wavelength_nm=400.0,
    )
    light = SimpleNamespace(angular_profile=_PROFILE)
    monkeypatch.setattr(calibration, "flasher_request", lambda *args: request)
    monkeypatch.setattr(calibration, "light_source_request", lambda _: light)
    monkeypatch.setattr(calibration, "blocked_fraction", lambda *args: 0.0)

    # the disabled slot is far outside the flasher cone and would give zero illumination
    pixels = Table({"x": [0.0, 100.0, 5000.0], "y": [0.0, 0.0, 0.0], "pix_on": [1, 1, 0]})
    telescope = SimpleNamespace(
        name="LSTN-01", model_version="6.0.0", camera=SimpleNamespace(pixels=pixels)
    )
    device = SimpleNamespace(name=_FLASHER)
    summary, _, _ = calibration.calculate(telescope, device, None, 1)
    assert summary["results"]["illumination_min_over_max"]["value"] > 0.9
