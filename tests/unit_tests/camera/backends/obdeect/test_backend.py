import json
from pathlib import Path

import pytest

from simtools.camera.backends.interface import CameraModelRequest
from simtools.camera.backends.obdeect import backend as obdeect_backend
from simtools.camera.backends.obdeect.backend import ObdeectCameraBackend
from tests.unit_tests.builders.obdeect_camera import synthetic_camera_model

SETTINGS = {"analog_step_ns": 0.5, "trace_start_ns": 0.0}


def _request(settings=None):
    return CameraModelRequest(
        parameters={},
        read_table=None,
        telescope_name="LSTN-01",
        model_version="8.0.0",
        settings=dict(SETTINGS) if settings is None else settings,
    )


def _site_bundle(directory, scaling=1.0):
    """Write a site bundle holding the night-sky scaling only."""
    directory.mkdir(parents=True, exist_ok=True)
    document = {"parameters": {"conditions.night_sky.scaling": {"value": {"value": scaling}}}}
    (directory / "model.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


@pytest.fixture
def bundles(tmp_test_directory, mocker):
    """Stub the bundle writer and obdeect; record the arguments of the camera build."""
    site = _site_bundle(Path(tmp_test_directory) / "site")
    telescope = Path(tmp_test_directory) / "telescope"
    mocker.patch.object(
        obdeect_backend,
        "write_telescope_bundles",
        return_value=(telescope, site),
    )
    build = mocker.patch.object(
        obdeect_backend,
        "camera_model_from_bundle",
        side_effect=lambda *args, **kwargs: synthetic_camera_model(),
    )
    return {"site": site, "telescope": telescope, "build": build}


def test_write_creates_camera_model_from_bundles(tmp_test_directory, bundles):
    output = Path(tmp_test_directory) / "camera-model.json"

    written = ObdeectCameraBackend().write(_request(), output)

    assert written == output
    model = json.loads(output.read_text(encoding="utf-8"))
    assert model["schema"] == "obdeect.camera.model"
    bundles["build"].assert_called_once()
    args, kwargs = bundles["build"].call_args
    assert args == (bundles["telescope"],)
    assert kwargs["site_bundle_dir"] == bundles["site"]
    assert kwargs["analog_step_ns"] == pytest.approx(0.5)
    assert kwargs["trace_start_ns"] == pytest.approx(0.0)
    assert kwargs["nsb_scale"] == pytest.approx(1.0)
    assert kwargs["ignore_unsupported"] == ()


def test_bundles_are_written_for_the_telescope_and_model_version(mocker, bundles):
    write = mocker.patch.object(
        obdeect_backend,
        "write_telescope_bundles",
        return_value=(bundles["telescope"], bundles["site"]),
    )
    ObdeectCameraBackend().export(_request())
    assert write.call_args.args[:2] == ("8.0.0", "LSTN-01")


def test_export_returns_model_without_writing(bundles):
    model = ObdeectCameraBackend().export(_request())
    assert model["schema"] == "obdeect.camera.model"
    assert model["name"] == "test-hex7"


def test_nsb_factor_replaces_site_rate_factor(bundles):
    _site_bundle(bundles["site"], scaling=2.0)
    ObdeectCameraBackend().export(_request(settings={**SETTINGS, "nsb_factor": 3.0}))
    assert bundles["build"].call_args.kwargs["nsb_scale"] == pytest.approx(1.5)


def test_nsb_factor_none_keeps_site_value(bundles):
    ObdeectCameraBackend().export(_request(settings={**SETTINGS, "nsb_factor": None}))
    assert bundles["build"].call_args.kwargs["nsb_scale"] == pytest.approx(1.0)


def test_zero_site_scaling_rejects_nsb_factor(bundles):
    _site_bundle(bundles["site"], scaling=0.0)
    with pytest.raises(ValueError, match="site night-sky scaling is zero"):
        ObdeectCameraBackend().export(_request(settings={**SETTINGS, "nsb_factor": 2.0}))


def test_nsb_autoscale_off_keeps_extinction_only(bundles, mocker):
    model = synthetic_camera_model()
    model["electronics"]["nsb_autoscale_airmass"] = [0.84, 0.29]
    bundles["build"].side_effect = lambda *args, **kwargs: model
    exported = ObdeectCameraBackend().export(
        _request(settings={**SETTINGS, "nsb_autoscale": False})
    )
    assert exported["electronics"]["nsb_autoscale_airmass"] == [0.0, 0.29]


def test_write_requires_simulation_settings(tmp_test_directory):
    with pytest.raises(ValueError, match="Obdeect camera-model settings are missing"):
        ObdeectCameraBackend().write(
            _request(settings={"analog_step_ns": 0.1}), Path(tmp_test_directory) / "model.json"
        )
