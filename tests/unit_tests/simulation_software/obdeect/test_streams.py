"""Tests for the commands of the obdeect stream adapters."""

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import pytest

from simtools.simulation_software.obdeect import simtel as obdeect_streams
from simtools.simulation_software.obdeect import streams
from simtools.simulation_software.programs import program_command


def test_from_corsika_command():
    assert streams.from_corsika_command("run.iact") == [
        *program_command("obdeect", "obdeect-stream-from-corsika"),
        "run.iact",
    ]


def test_to_simtel_command_with_atmprof():
    command = streams.to_simtel_command("map.txt", "in.pst", atmprof="atmprof.dat")

    assert command == [
        *program_command("obdeect", "obdeect-stream-to-simtel"),
        *("--camera-map", "map.txt"),
        *("--atmprof", "atmprof.dat"),
        "in.pst",
    ]


def test_to_simtel_command_with_bypass_optics():
    command = streams.to_simtel_command("map.txt", "in.pst", bypass_optics=3)

    assert command == [
        *program_command("obdeect", "obdeect-stream-to-simtel"),
        *("--camera-map", "map.txt"),
        *("--bypass-optics", "3"),
        "in.pst",
    ]
    assert "--bypass-optics" not in streams.to_simtel_command("map.txt", "in.pst")


def test_to_simtel_command_with_factors():
    command = streams.to_simtel_command(
        "map.txt", "in.pst", allow_pending=("a", "b"), scaled_factors=("c",)
    )

    assert command == [
        *program_command("obdeect", "obdeect-stream-to-simtel"),
        *("--camera-map", "map.txt"),
        *("--allow-pending", "a", "--allow-pending", "b"),
        *("--scaled-factor", "c"),
        "in.pst",
    ]


class _Telescope:
    """Telescope model with a camera transmission (the parameter the trace reads)."""

    def __init__(self, camera_transmission):
        self._camera_transmission = camera_transmission

    def get_parameter_value(self, name):
        assert name == "camera_transmission"
        return self._camera_transmission


def test_unity_factors_only_for_traced_camera_transmission():
    traced = {"LSTN-01": _Telescope(0.9), "MSTN-01": _Telescope(0.9)}
    assert streams.unity_factors(traced, traced=True) == ("camera_transmission",)
    assert streams.unity_factors(traced, traced=False) == ()
    assert streams.unity_factors({"LSTN-01": _Telescope(1.0)}, traced=True) == ()


def test_unity_factors_need_one_camera_transmission_per_run():
    mixed = {"LSTN-01": _Telescope(0.9), "MSTN-01": _Telescope(1.0)}
    with pytest.raises(ValueError, match="one camera_transmission per sim_telarray run"):
        streams.unity_factors(mixed, traced=True)


def test_to_simtel_command_with_unity_factor(monkeypatch):
    # The obdeect program is looked up on the installed package; the command shape is tested here.
    monkeypatch.setattr(
        obdeect_streams, "program_command", lambda software, name: ["obdeect", name]
    )
    command = streams.to_simtel_command(
        "map.txt", "in.pst", bypass_optics=1, unity_factor_names=["camera_transmission"]
    )
    assert command == [
        "obdeect",
        "obdeect-stream-to-simtel",
        "--camera-map",
        "map.txt",
        "--bypass-optics",
        "1",
        "--unity-factor",
        "camera_transmission",
        "in.pst",
    ]
    assert "--unity-factor" not in streams.to_simtel_command("map.txt", "in.pst")


def test_write_camera_map(tmp_test_directory, monkeypatch):
    models = {
        name: SimpleNamespace(
            get_parameter_value=lambda _name, value=mirror_class: value,
            get_parameter_value_with_unit=lambda _name, value=rotation: value * u.deg,
        )
        for name, mirror_class, rotation in (("LSTN-01", 1, 0.0), ("MSTN-01", 2, 30.0))
    }
    monkeypatch.setattr(
        obdeect_streams, "corsika_telescope_ids", lambda _models: {"LSTN-01": 0, "MSTN-01": 1}
    )
    path = Path(tmp_test_directory) / "map.txt"

    assert streams.write_camera_map(models, path) == path
    assert path.read_text(encoding="utf-8").splitlines() == ["1 1 0.0", "2 2 30.0"]


def test_camera_map_ids_are_stream_ids_from_one(tmp_test_directory):
    """Stream ids start at 1 (IACT id 0 is stream 1); stream-to-simtel rejects 0."""
    models = {
        "LSTN-01": SimpleNamespace(
            get_parameter_value=lambda _n: 1, get_parameter_value_with_unit=lambda _n: 0 * u.deg
        )
    }
    path = Path(tmp_test_directory) / "map_ids.txt"

    streams.write_camera_map(models, path)

    assert path.read_text(encoding="utf-8").split()[0] == "1"


def test_camera_map_mirror_class_single_is_one(tmp_test_directory):
    """The model mirror class 0 (single mirror) is written as 1; dual mirror 2 stays 2."""
    models = {
        "LSTN-01": SimpleNamespace(
            get_parameter_value=lambda _n: 0,
            get_parameter_value_with_unit=lambda _n: 0 * u.deg,
        )
    }
    path = Path(tmp_test_directory) / "map_class.txt"

    streams.write_camera_map(models, path)

    assert path.read_text(encoding="utf-8").split()[1] == "1"
