"""Tests of the illuminator image summary."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import QTable

from simtools.science_tests import illuminator

_X = np.array([-0.05, 0.0, 0.05, 0.0])
_Y = np.array([0.0, 0.0, 0.0, 0.05])


def _images():
    return np.array([[10.0, 30.0, 10.0, 0.0], [12.0, 28.0, 12.0, 0.0]])


class _Stream:
    """Minimal eventio stream of one telescope."""

    def __init__(self, events):
        self.events = events
        self.telescope_descriptions = {1: {"camera_settings": {"pixel_x": _X, "pixel_y": _Y}}}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.events)


def _events(images):
    return [{"photoelectrons": {0: {"photoelectrons": image}}} for image in images]


def test_image_moments_and_pitch():
    total, x, y, length, width = illuminator.image_moments(_X, _Y, _images())[0]
    assert total == pytest.approx(50.0)
    assert x == pytest.approx(0.0)
    assert y == pytest.approx(0.0)
    assert length == pytest.approx(np.sqrt(0.4 * 0.05**2))
    assert width == pytest.approx(0.0)
    assert illuminator.pixel_pitch(_X, _Y) == pytest.approx(0.05)


def test_image_tables():
    summary, pixels = illuminator.image_tables(_X, _Y, _images(), {"telescope": "LSTN-01"})
    rows = {row["quantity"]: row for row in summary}
    assert list(rows) == list(illuminator.QUANTITIES)
    assert rows["pe_total"]["mean"] == pytest.approx(51.0)
    assert rows["pe_total"]["error"] == pytest.approx(1.0)
    assert summary.meta["events"] == 2
    assert summary.meta["pixel_pitch_cm"] == pytest.approx(5.0)
    assert pixels["pe"][1] == pytest.approx(29.0)
    assert pixels["share"].sum() == pytest.approx(1.0)
    assert pixels["x"][0].to_value("cm") == pytest.approx(-5.0)


def test_read_images(mocker):
    events = [*_events(_images()), {"photoelectrons": {}}, *_events([np.zeros(4)])]
    mocker.patch.object(illuminator, "SimTelFile", return_value=_Stream(events))
    x, _, images = illuminator.read_images("file.simtel.zst")
    assert images.shape == (2, 4)
    np.testing.assert_allclose(x, _X)


def test_read_images_needs_two_events(mocker):
    mocker.patch.object(illuminator, "SimTelFile", return_value=_Stream(_events(_images()[:1])))
    with pytest.raises(ValueError, match="Fewer than two events"):
        illuminator.read_images("file.simtel.zst")


def test_find_output(tmp_test_directory):
    output_path = Path(tmp_test_directory) / "find_output"
    with pytest.raises(ValueError, match="found 0"):
        illuminator.find_output(output_path, "ILLN-02", "LSTN-01")
    directory = output_path / "sim_telarray"
    directory.mkdir(parents=True)
    output = directory / "illuminator_North_ILLN-02_8.0.0_label_LSTN-01_300nm.simtel.zst"
    output.touch()
    assert illuminator.find_output(output_path, "ILLN-02", "LSTN-01") == output
    (directory / "illuminator_North_ILLN-02_8.0.0_label_LSTN-01_355nm.simtel.zst").touch()
    with pytest.raises(ValueError, match="found 2"):
        illuminator.find_output(output_path, "ILLN-02", "LSTN-01")


def test_write_image_summary(mocker, tmp_test_directory):
    find = mocker.patch.object(illuminator, "find_output", return_value="file")
    mocker.patch.object(illuminator, "read_images", return_value=(_X, _Y, _images()))
    sidecar = mocker.patch.object(illuminator, "write_sidecar_metadata")
    context = SimpleNamespace(
        args={"light_source": "ILLN-02", "telescope": "LSTN-01", "simulation_software": None},
        paths=SimpleNamespace(get_output_directory=lambda: Path(tmp_test_directory)),
    )
    illuminator.write_image_summary(context)
    find.assert_called_once_with(Path(tmp_test_directory), "ILLN-02", "LSTN-01")
    summary = QTable.read(Path(tmp_test_directory) / illuminator.SUMMARY_FILE, format="ascii.ecsv")
    assert summary.meta["light_source"] == "ILLN-02"
    assert (Path(tmp_test_directory) / illuminator.PIXEL_FILE).is_file()
    assert sidecar.call_count == 2
