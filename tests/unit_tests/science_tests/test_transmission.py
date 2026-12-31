import math
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import transmission
from simtools.simtel import transmission as simtel


class FakeModel:
    """Model with the parameters and files used by the transmission validation."""

    def __init__(self, directory, parameters, name):
        self.name = name
        self.site = "North"
        self.model_version = "6.0.0"
        self.config_file_directory = directory
        self.model_files_exported = True
        self.parameters = parameters

    def get_parameter_value(self, name):
        return self.parameters[name]["value"]

    def get_parameter_value_with_unit(self, name):
        return u.Quantity(self.parameters[name]["value"], self.parameters[name]["unit"])


@pytest.fixture
def models(tmp_test_directory):
    directory = Path(tmp_test_directory) / "models"
    directory.mkdir(exist_ok=True)
    (directory / "table.dat").write_text(
        "# H2= 2.000, H1= 3.000 5.000 10.000 25.000\n"
        + "".join(f"{wl} 0.2 0.5 0.9 1.1\n" for wl in range(250, 1001)),
        encoding="utf-8",
    )
    profile = "".join(
        f"{h} {1.2e-3 * math.exp(-h / 8)} {1000 * math.exp(-h / 8)} "
        f"{2.8e-4 * math.exp(-h / 8)} 270 800 0.0\n"
        for h in range(100)
    )
    (directory / "profile.dat").write_text(profile, encoding="utf-8")

    def record(value, unit=None):
        return {"value": value, "unit": unit}

    site = FakeModel(
        directory,
        {
            "atmospheric_profile": record("profile.dat"),
            "atmospheric_transmission": record("table.dat"),
            "corsika_observation_level": record(2000.0, "m"),
        },
        "OBS-North",
    )
    telescope = FakeModel(
        directory,
        {
            "array_element_position_utm": record([1.0, 2.0, 2050.0], "m"),
            "telescope_transmission": record([0.9, 1, 0.016, 4.136, 1.705, 0]),
            "camera_body_diameter": record(290.0, "cm"),
            "focal_length": record(16.0, "m"),
            "mirror_class": record(0),
        },
        "MSTN-01",
    )
    return telescope, site


@pytest.mark.parametrize("backend", transmission.BACKENDS)
def test_validate_transmission(mocker, models, tmp_test_directory, backend):
    telescope, site = models
    output = Path(tmp_test_directory) / backend
    output.mkdir(exist_ok=True)
    mocker.patch.object(
        transmission, "initialize_simulation_models", return_value=(telescope, site, None)
    )
    traced = mocker.patch.object(
        transmission.obdeect,
        "telescope_transmission",
        return_value=np.ones(transmission.OFF_AXIS_ANGLES_DEG.size),
    )
    context = SimpleNamespace(
        args={
            "model_version": "6.0.0",
            "site": "North",
            "telescope": "MSTN-01",
            "transmission_backend": backend,
        },
        paths=SimpleNamespace(get_output_directory=lambda: output),
    )

    transmission.validate_transmission(context)

    atmosphere = Table.read(output / transmission.ATMOSPHERE_FILE)
    telescope_table = Table.read(output / transmission.TELESCOPE_FILE)
    assert atmosphere.meta["curved_model"] == transmission.CURVED_MODELS[backend]
    assert atmosphere.meta["telescope_altitude_m"] == pytest.approx(2050.0)
    assert atmosphere.meta["path_length_m"] == pytest.approx(16.0)
    np.testing.assert_allclose(atmosphere["transmission"], atmosphere["reference"], atol=1e-5)
    flat = atmosphere[atmosphere["curvature"] == transmission.FLAT]
    curved = atmosphere[atmosphere["curvature"] == transmission.CURVED]
    assert len(flat) == len(curved) == 66 * 7 * 7
    if backend == transmission.OBDEECT:
        assert np.max(curved["reference"] - flat["reference"]) > 1e-4
        traced.assert_called_once()
    else:
        np.testing.assert_array_equal(curved["transmission"], flat["transmission"])
        np.testing.assert_allclose(
            telescope_table["transmission"],
            simtel.telescope_transmission(
                telescope.get_parameter_value("telescope_transmission"),
                transmission.OFF_AXIS_ANGLES_DEG,
            ),
        )
        traced.assert_not_called()
