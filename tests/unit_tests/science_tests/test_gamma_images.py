import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from simtools.io import science_products
from simtools.production_configuration.production_file_selection import ProductionFileGroup
from simtools.science_tests import gamma_images as gi

MODULE = "simtools.science_tests.gamma_images"


class FakeStream:
    """A camera-event file with a 5x5 camera and two telescopes."""

    def __init__(self, events):
        axis = np.arange(5) - 2.0
        x, y = np.meshgrid(axis * 0.01, axis * 0.01)
        settings = {"focal_length": 1.0, "pixel_x": x.ravel(), "pixel_y": y.ravel()}
        self.header = {"tel_id": np.array([3, 7])}
        self.telescope_descriptions = {i: {"camera_settings": settings} for i in (3, 7)}
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.events)


def _event(event_id, triggered, lists):
    return {
        "event_id": event_id,
        "mc_shower": {"energy": 0.5},
        "telescope_events": {telescope: {} for telescope in triggered},
        "photoelectrons": lists,
    }


def _pe_list():
    pixels = np.repeat([11, 12, 13], 10)
    return {"pixel_id": np.append(pixels, 99), "time": np.append(pixels * 1.0, 0.0)}


@pytest.fixture
def camera_file(mocker):
    events = [
        _event(100, [3, 7], {0: _pe_list(), 1: _pe_list()}),
        _event(200, [3], {}),
        {**_event(300, [3], {}), "photoelectrons": None},
    ]
    mocker.patch(f"{MODULE}.SimTelFile", return_value=FakeStream(events))
    mocker.patch(
        f"{MODULE}.get_sim_telarray_telescope_id_to_telescope_name_mapping",
        return_value={3: "LSTN-01", 7: "MSTN-01"},
    )


def test_analyse_file(camera_file):
    result = gi.analyse_file(("run.simtel.zst", 20.0, 180.0, 4), set(), 8.0, 4.0)

    lst = result["LSTN-01"]
    assert lst["event_id"].tolist() == [100, 200, 300]
    assert lst["multiplicity"].tolist() == [2, 1, 1]
    assert lst["size"][0] == 30
    assert lst["n_pixels"].tolist() == [3, 0, 0]
    assert np.isnan(lst["size"][1])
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


def _mock_selection(mocker, file_type="eventio"):
    manifest = mocker.Mock(data={"files": {file_type: ["a.simtel.zst"]}})
    mocker.patch(f"{MODULE}.discover_manifests", return_value=[manifest])
    group = ProductionFileGroup(
        configuration={"zenith_angle": {"value": 20.0, "unit": "deg"}, "azimuth_angle": 180},
        files_by_run_number={4: [Path("a.simtel.zst")]},
    )
    select = mocker.patch(f"{MODULE}.select_file_groups", return_value={"groups": [group]})
    mocker.patch(f"{MODULE}.ProcessPoolExecutor", ThreadPoolExecutor)
    return select


def test_write_and_read_image_parameters(mocker, camera_file, tmp_test_directory, caplog):
    select = _mock_selection(mocker)

    with caplog.at_level(logging.WARNING):
        written = gi.write_image_parameters(_args(tmp_test_directory))

    assert select.call_args.kwargs["file_type"] == "eventio"
    assert written == [
        Path(tmp_test_directory) / "LSTN-01" / science_products.IMAGE_PARAMETERS_FILE
    ]
    assert "SSTS-01" in caplog.text
    table = science_products.read_image_parameters(written[0].parent)
    assert len(table) == 3
    assert table["run"].tolist() == [4, 4, 4]
    assert table["azimuth"].tolist() == [180, 180, 180]
    assert table.meta["picture_threshold_pe"] == pytest.approx(8.0)
    assert len(science_products.read_image_parameters(written[0])) == 3


def test_write_image_parameters_errors(mocker, camera_file, tmp_test_directory):
    _mock_selection(mocker, file_type="sim_telarray")
    with pytest.raises(ValueError, match="No triggered telescope images"):
        gi.write_image_parameters(_args(tmp_test_directory, telescopes=["SSTS-01"]))
    with pytest.raises(ValueError, match="No image survives"):
        gi.write_image_parameters(_args(tmp_test_directory, picture_threshold=1000.0))
    mocker.patch(f"{MODULE}.discover_manifests", return_value=[])
    with pytest.raises(ValueError, match="No matching production jobs"):
        gi.write_image_parameters(_args(tmp_test_directory))
