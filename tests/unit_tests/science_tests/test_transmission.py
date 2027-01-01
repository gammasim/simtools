import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import transmission
from simtools.simtel import transmission as simtel

TABLE = "# H2= 2.158, H1= 3.000 5.000 10.000 25.000\n" + "".join(
    f"{wl} 0.2 0.5 0.9 1.1\n" for wl in range(250, 1001)
)
PROFILE = "".join(
    f"{h} {1.2e-3 * math.exp(-h / 8)} {1000 * math.exp(-h / 8)} "
    f"{2.8e-4 * math.exp(-h / 8)} 270 800 0.0\n"
    for h in range(100)
)
MIRRORS = "0.0 0.0 120.0 0.0 0 0.0\n"
TELESCOPE = "MSTN-01"
TELESCOPE_TRANSMISSION = [0.9, 1, 0.016, 4.136, 1.705, 0]


def _record(value, unit=None, file=False):
    return {
        "value": value,
        "unit": unit,
        "type": "float64",
        "file": file,
        "parameter_version": "1.0.0",
        "model_parameter_schema_version": "1.0.0",
    }


@pytest.fixture
def configure(run_context, mock_model_reader, model_version):
    """Return a function that sets the telescope and site parameters of the shared reader."""
    original = mock_model_reader.get_model_parameters.side_effect
    directory = run_context.paths.get_model_configuration_directory(model_version)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "atmospheric_transmission_north_dummy.dat").write_text(TABLE, encoding="utf-8")
    (directory / "atmospheric_profile_north_dummy.dat").write_text(PROFILE, encoding="utf-8")
    (directory / "mirrors.dat").write_text(MIRRORS, encoding="utf-8")
    (directory / "mirror_reflectivity_dummy.dat").write_text(
        "250.0 0.9\n1000.0 0.9\n", encoding="utf-8"
    )

    def _configure(telescope_transmission):
        def get_model_parameters(site, array_element_name, collection, model_version, **kwargs):
            parameters = original(site, array_element_name, collection, model_version, **kwargs)
            if collection == "telescopes":
                return parameters | {
                    "array_element_position_utm": _record([1.0, 2.0, 2050.0], "m"),
                    "telescope_transmission": _record(telescope_transmission),
                    "camera_body_diameter": _record(0.0, "cm"),
                    "camera_body_shape": _record(2),
                    "camera_depth": _record(0.0, "cm"),
                    "camera_transmission": _record(1.0),
                    "focal_length": _record(1600.0, "cm"),
                    "mirror_class": _record(0),
                    "mirror_offset": _record(0.0, "cm"),
                    "dish_shape_length": _record(3200.0, "cm"),
                    "parabolic_dish": _record(False),
                    "mirror_focal_length": _record(0.0, "cm"),
                    "mirror_list": _record("mirrors.dat", file=True),
                    "focus_offset": _record([0.0, 0.0, 0.0, 0.0], ["cm", "deg", "null", "null"]),
                    "mirror_reflection_random_angle": _record(
                        [0.0, 0.0, 0.0], ["deg", None, "deg"]
                    ),
                }
            return parameters

        mock_model_reader.get_model_parameters.side_effect = get_model_parameters
        return run_context.replace(
            args=MappingProxyType(
                {
                    "model_version": model_version,
                    "site": "North",
                    "telescope": TELESCOPE,
                    "transmission_backend": None,
                }
            )
        )

    return _configure


def _context(context, backend):
    return context.replace(args=MappingProxyType({**context.args, "transmission_backend": backend}))


@pytest.mark.parametrize("backend", transmission.BACKENDS)
@pytest.mark.parametrize("parameter", [TELESCOPE_TRANSMISSION, 0.9])
def test_validate_transmission(configure, backend, parameter):
    context = configure(parameter)
    context = _context(context, backend)
    output = Path(context.paths.get_output_directory())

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
        # ray tracing of the model agrees with the sim_telarray expression
        np.testing.assert_allclose(
            telescope_table["transmission"], telescope_table["reference"], atol=1e-2
        )
    else:
        np.testing.assert_array_equal(curved["transmission"], flat["transmission"])
    np.testing.assert_allclose(
        telescope_table["reference"],
        simtel.telescope_transmission(parameter, transmission.OFF_AXIS_ANGLES_DEG),
    )
