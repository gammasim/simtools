import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simtools.simtel import transmission as simtel
from simtools.simulation_software.atmosphere import CURVATURE_CORSIKA, AtmosphereRequest
from simtools.simulation_software.obdeect import transmission

OBSERVATION_LEVEL = 2000.0
TRANSMISSION = """# H2= 2.000, H1= 3.000 5.000 10.000 20.000
300 0.2 0.5 0.9 1.2
301 0.4 1.0 1.8 2.0
302 99999 99999 99999 99999
303 0.1 0.2 0.3 0.4
"""


@pytest.fixture
def request_data(tmp_test_directory):
    table = tmp_test_directory / "transmission.dat"
    table.write_text(TRANSMISSION, encoding="utf-8")
    profile = tmp_test_directory / "profile.dat"
    rows = [f"{h} {math.exp(-h / 8) * 1.2e-3} {1000 * math.exp(-h / 8)} " for h in range(100)]
    rows = [row + f"{2.8e-4 * math.exp(-h / 8)} 270 800 0.0" for h, row in enumerate(rows)]
    profile.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return AtmosphereRequest(
        site="North",
        observation_level_m=OBSERVATION_LEVEL,
        profile_file=profile,
        transmission_file=table,
        seed=1,
        mode="weighted",
        telescope_pathlen_m={1: 30.0},
    )


def test_atmospheric_transmission(request_data, tmp_test_directory):
    wavelength = np.array([300, 301, 302, 300])
    emission = np.array([8000.0, 4000.0, 8000.0, 15000.0])
    sine = np.array([0.0, 0.5, 0.0, 0.8], dtype=np.float32)

    result = transmission.atmospheric_transmission(
        request_data, wavelength, emission, sine, 2050.0, Path(tmp_test_directory)
    )

    table = simtel.read_transmission_table(request_data.transmission_file)
    cosine = np.sqrt(1.0 - sine.astype(float) ** 2)
    expected = simtel.atmospheric_transmission(table, wavelength, emission, cosine, 2050.0, 30.0)
    np.testing.assert_allclose(result, expected, atol=1e-6)
    # obdeect removes photons without transmission
    assert result[2] == 0


def test_atmospheric_transmission_curved(request_data, tmp_test_directory):
    request = AtmosphereRequest(**{**vars(request_data), "curvature": CURVATURE_CORSIKA})
    sine = np.array([0.9], dtype=np.float32)

    result = transmission.atmospheric_transmission(
        request, np.array([300]), np.array([10000.0]), sine, 2050.0, Path(tmp_test_directory)
    )

    table = simtel.read_transmission_table(request.transmission_file)
    cosine = math.sqrt(1.0 - float(sine[0]) ** 2)
    expected = simtel.curved_atmospheric_transmission(table, 300, 10000.0, cosine, 2050.0, 30.0)
    np.testing.assert_allclose(result, expected, atol=1e-5)


def test_atmospheric_transmission_failure(request_data, tmp_test_directory):
    request = AtmosphereRequest(**{**vars(request_data), "observation_level_m": 4000.0})
    with pytest.raises(RuntimeError, match="propagation failed"):
        transmission.atmospheric_transmission(
            request,
            np.array([300]),
            np.array([8000.0]),
            np.array([0.0]),
            4050.0,
            Path(tmp_test_directory),
        )


@pytest.mark.parametrize("times", [[0.5], [0.0, 0.0], [3.0]])
def test_read_weights_unidentified_photons(tmp_test_directory, times):
    stream = pytest.importorskip("obdeect.stream")
    path = tmp_test_directory / "bad.pst"
    columns = {name: np.zeros(len(times), np.float32) for name in ("x", "y", "cx", "cy", "zem")}
    columns["t"] = np.array(times, np.float32)
    columns["w"] = np.ones(len(times), np.float32)
    with stream.Writer(str(path), "test") as writer:
        writer.write("run", {"run_number": 1})
        writer.write("event", {"event_number": 1})
        writer.write("telescope", {"telescope_id": 1, "frame": stream.FRAMES["ground"]})
        writer.write_photons(1, "ground", 0, columns)
        writer.write("telescope_end", {"telescope_id": 1, "photons": float(len(times))})
        writer.write("event_end", {})
        writer.write("run_end", {})

    with pytest.raises(RuntimeError, match="Cannot identify"):
        transmission._read_weights(path, 2)


def _telescope_model(directory, telescope_transmission):
    """Single spherical mirror with the records obdeect needs."""
    (directory / "mirrors.dat").write_text("0.0 0.0 120.0 0.0 0 0.0\n", encoding="utf-8")

    def record(value, unit=None, file=False):
        return {"value": value, "unit": unit, "file": file, "parameter_version": "1.0.0"}

    records = {
        "mirror_class": record(0),
        "focal_length": record(1607.0, "cm"),
        "mirror_offset": record(0.0, "cm"),
        "dish_shape_length": record(3214.0, "cm"),
        "parabolic_dish": record(False),
        "mirror_focal_length": record(0.0, "cm"),
        "mirror_list": record("mirrors.dat", file=True),
        "focus_offset": record([0.0, 0.0, 0.0, 0.0], ["cm", "deg", "null", "null"]),
        "camera_body_diameter": record(0.0, "cm"),
        "camera_body_shape": record(2),
        "camera_depth": record(0.0, "cm"),
        "telescope_transmission": record(telescope_transmission),
        "mirror_reflection_random_angle": record([0.0, 0.0, 0.0], ["deg", None, "deg"]),
    }
    for name, item in records.items():
        item["parameter"] = name
    return SimpleNamespace(
        name="MSTN-01",
        model_version="6.0.0",
        parameters=records,
        config_file_directory=directory,
        model_files_exported=True,
    )


def test_telescope_transmission(tmp_test_directory):
    parameters = [0.898, 1.0, 0.016, 4.136, 1.705, 0.0]
    model = _telescope_model(tmp_test_directory, parameters)
    angles = [0.0, 2.0]

    result = transmission.telescope_transmission(model, angles)

    np.testing.assert_allclose(result, simtel.telescope_transmission(parameters, angles), atol=1e-6)


def test_telescope_transmission_without_photons(tmp_test_directory):
    model = _telescope_model(tmp_test_directory, [0.9, 0, 0, 0, 0, 0])

    assert np.isnan(transmission.telescope_transmission(model, [180.0])).all()
