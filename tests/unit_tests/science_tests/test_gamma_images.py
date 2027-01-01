import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simtools.io import science_products
from simtools.io.ascii_handler import collect_data_from_file, write_data_to_file
from simtools.production_configuration.production_file_selection import SIMULATE_PROD_JOB_METADATA
from simtools.science_tests import gamma_images as gi
from simtools.sim_events import simtel_io_metadata
from tests.unit_tests.builders.production import write_job_manifest

MODULE = "simtools.science_tests.gamma_images"


class FakeHistoryMeta:
    """Metadata block of a sim_telarray file (telescope id -1: global)."""

    def __init__(self, metadata, telescope_id):
        self.header = SimpleNamespace(id=telescope_id)
        self._metadata = metadata

    def parse(self):
        return self._metadata


class FakeStream:
    """A camera-event file with a 5x5 camera and two telescopes."""

    def __init__(self, events):
        axis = np.arange(5) - 2.0
        x, y = np.meshgrid(axis * 0.01, axis * 0.01)
        settings = {"focal_length": 1.0, "pixel_x": x.ravel(), "pixel_y": y.ravel()}
        self.header = {
            "tel_id": np.array([3, 7]),
            "run": np.int32(4),
            "direction": np.array([np.pi, np.radians(50.0)], dtype=np.float32),
        }
        self.telescope_descriptions = {i: {"camera_settings": settings} for i in (3, 7)}
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.events)


def _event(event_id, triggered, lists, read_out=()):
    return {
        "event_id": event_id,
        "mc_shower": {"energy": 0.5, "h_first_int": 20000.0 + event_id},
        "mc_event": {"xcore": 10.0, "ycore": -20.0},
        "trigger_information": {"triggered_telescopes": np.array(triggered)},
        "telescope_events": {telescope: {} for telescope in (*triggered, *read_out)},
        "photoelectrons": lists,
    }


def _pe_list():
    pixels = np.repeat([11, 12, 13], 10)
    return {"pixel_id": np.append(pixels, 99), "time": np.append(pixels * 1.0, 0.0)}


@pytest.fixture
def camera_file(mocker):
    events = [
        _event(100, [3, 7], {0: _pe_list(), 1: _pe_list()}),
        _event(200, [3], {}, read_out=[7]),
        {**_event(300, [3], {}), "photoelectrons": None},
    ]
    mocker.patch(f"{MODULE}.SimTelFile", return_value=FakeStream(events))
    simtel_io_metadata.read_sim_telarray_metadata.cache_clear()
    mocker.patch.object(simtel_io_metadata, "HistoryMeta", FakeHistoryMeta)
    eventio_file = mocker.patch.object(simtel_io_metadata, "EventIOFile")
    eventio_file.return_value.__enter__.return_value = [
        FakeHistoryMeta({b"Array_Config_Name": b"CTAO-North-Alpha"}, -1),
        *(
            FakeHistoryMeta(
                {b"Optics_Config_Variant": name, b"Camera_Config_Variant": name}, tel_id
            )
            for tel_id, name in ((3, b"LSTN-01"), (7, b"MSTN-01"))
        ),
        object(),
    ]


def test_analyse_file(camera_file):
    result = gi.analyse_file(("run.simtel.zst", 20.0, 180.0, 4), set(), 8.0, 4.0)

    lst = result["LSTN-01"]
    assert lst["event_id"].tolist() == [100, 200, 300]
    assert lst["multiplicity"].tolist() == [2, 1, 1]
    assert lst["size"][0] == 30
    assert lst["n_pixels"].tolist() == [3, 0, 0]
    assert np.isnan(lst["size"][1])
    assert lst["h_first_int"].tolist() == [20100.0, 20200.0, 20300.0]
    assert lst["xcore"].tolist() == [10.0] * 3
    assert lst["ycore"].tolist() == [-20.0] * 3
    # MSTN-01 is read out in event 200, but did not trigger
    assert result["MSTN-01"]["event_id"].tolist() == [100]
    assert result["MSTN-01"]["zenith"].tolist() == [20.0]


def test_analyse_file_telescope_selection(camera_file):
    result = gi.analyse_file(("run.simtel.zst", 20.0, 180.0, 4), {"MSTN-01"}, 8.0, 4.0)

    assert list(result) == ["MSTN-01"]


def _args(tmp_test_directory, **kwargs):
    return {
        "production_path": "production",
        "select": None,
        "job_grid_file": None,
        "require_complete_runs": False,
        "telescopes": ["LSTN-01", "SSTS-01"],
        "picture_threshold": 8.0,
        "boundary_threshold": 4.0,
        "max_workers": 1,
        "output_path": str(tmp_test_directory),
    } | kwargs


def _production(tmp_test_directory, runs=((4, 180.0),), file_type="sim_telarray"):
    """Write job manifests (run number, azimuth angle in deg) of a production."""
    production = Path(tmp_test_directory) / "production"
    production.mkdir(exist_ok=True)
    for index, (run, azimuth) in enumerate(runs):
        manifest = write_job_manifest(production, f"job-{index:06d}", run)
        data = collect_data_from_file(manifest)
        data["configuration"]["azimuth_angle"]["value"] = azimuth
        data["files"][file_type] = data["files"].pop("sim_telarray")
        write_data_to_file(data, manifest)
    return str(production)


def test_write_and_read_image_parameters(mocker, camera_file, tmp_test_directory, caplog):
    mocker.patch(f"{MODULE}.ProcessPoolExecutor", ThreadPoolExecutor)
    output = Path(tmp_test_directory) / "images"
    args = _args(
        tmp_test_directory,
        production_path=_production(tmp_test_directory, file_type="eventio"),
        output_path=str(output),
    )

    with caplog.at_level(logging.WARNING):
        written = gi.write_image_parameters(args)

    assert written == [output / "LSTN-01" / science_products.IMAGE_PARAMETERS_FILE]
    assert "SSTS-01" in caplog.text
    table = science_products.read_image_parameters(written[0].parent)
    assert len(table) == 3
    assert table["run"].tolist() == [4, 4, 4]
    assert table["azimuth"].tolist() == [180, 180, 180]
    assert table["multiplicity"].tolist() == [2, 1, 1]
    assert table["h_first_int"].tolist() == [20100.0, 20200.0, 20300.0]
    assert table.meta["picture_threshold_pe"] == pytest.approx(8.0)
    assert len(science_products.read_image_parameters(written[0])) == 3


def test_write_image_parameters_from_files(mocker, camera_file, tmp_test_directory):
    mocker.patch(f"{MODULE}.ProcessPoolExecutor", ThreadPoolExecutor)
    args = _args(tmp_test_directory, production_path=None, input_files=["a.simtel.zst"])

    written = gi.write_image_parameters(args)

    table = science_products.read_image_parameters(written[0])
    assert table["run"].tolist() == [4, 4, 4]
    assert table["zenith"].tolist() == [40.0] * 3
    assert table["azimuth"].tolist() == [180.0] * 3


def test_write_image_parameters_keeps_configurations(mocker, camera_file, tmp_test_directory):
    mocker.patch(f"{MODULE}.ProcessPoolExecutor", ThreadPoolExecutor)
    production = _production(tmp_test_directory, runs=((4, 180.0), (4, 0.0)))

    written = gi.write_image_parameters(
        _args(tmp_test_directory, production_path=production, output_path=str(tmp_test_directory))
    )

    table = science_products.read_image_parameters(written[0])
    assert sorted(set(table["azimuth"].tolist())) == [0.0, 180.0]
    assert table["run"].tolist() == [4] * 6


def test_write_image_parameters_errors(mocker, camera_file, tmp_test_directory):
    mocker.patch(f"{MODULE}.ProcessPoolExecutor", ThreadPoolExecutor)
    production = _production(tmp_test_directory)
    args = _args(tmp_test_directory, production_path=production)
    with pytest.raises(ValueError, match="No triggered telescope images"):
        gi.write_image_parameters(args | {"telescopes": ["SSTS-01"]})
    with pytest.raises(ValueError, match="No image survives"):
        gi.write_image_parameters(args | {"picture_threshold": 1000.0})
    with pytest.raises(ValueError, match="No matching production jobs"):
        gi.write_image_parameters(args | {"select": ["configuration.primary=proton"]})
    (Path(production) / "job-000000" / SIMULATE_PROD_JOB_METADATA).unlink()
    with pytest.raises(ValueError, match="No matching production jobs"):
        gi.write_image_parameters(args)
