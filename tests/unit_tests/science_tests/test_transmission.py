from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import transmission
from simtools.simtel import transmission as simtel

TABLE = "# H2= 2.158, H1= 3.000 5.000 10.000 25.000\n" + "".join(
    f"{wl} {wl / 4000} 0.5 0.9 1.1\n" for wl in range(250, 1001)
)
TELESCOPE = "MSTN-01"
TELESCOPE_TRANSMISSION = [0.9, 1, 0.016, 4.136, 1.705, 0]


@pytest.fixture
def configure(
    run_context, mock_model_reader, model_version, transmission_profile, transmission_parameters
):
    """Return a function that sets the telescope and site parameters of the shared reader."""
    original = mock_model_reader.get_model_parameters.side_effect
    directory = run_context.paths.get_model_configuration_directory(model_version)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "atmospheric_transmission_north_dummy.dat").write_text(TABLE, encoding="utf-8")
    (directory / "atmospheric_profile_north_dummy.dat").write_text(
        transmission_profile, encoding="utf-8"
    )
    (directory / "mirror_reflectivity_dummy.dat").write_text(
        "250.0 0.9\n1000.0 0.9\n", encoding="utf-8"
    )

    def _configure(telescope_transmission, backend):
        records = transmission_parameters(directory, telescope_transmission)

        def get_model_parameters(site, array_element_name, collection, model_version, **kwargs):
            parameters = original(site, array_element_name, collection, model_version, **kwargs)
            return parameters | records if collection == "telescopes" else parameters

        mock_model_reader.get_model_parameters.side_effect = get_model_parameters
        return run_context.replace(
            args=MappingProxyType(
                {
                    "model_version": model_version,
                    "site": "North",
                    "telescope": TELESCOPE,
                    "transmission_backend": backend,
                }
            )
        )

    return _configure


@pytest.mark.parametrize("backend", transmission.BACKENDS)
@pytest.mark.parametrize("parameter", [TELESCOPE_TRANSMISSION, 0.9])
def test_validate_transmission(configure, backend, parameter):
    context = configure(parameter, backend)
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
    np.testing.assert_array_equal(curved["wavelength"][::49], transmission.WAVELENGTHS_NM)
    np.testing.assert_array_equal(
        curved["emission_altitude"][:49:7], transmission.EMISSION_ALTITUDES_M
    )
    np.testing.assert_array_equal(curved["zenith_angle"][:7], transmission.ZENITH_ANGLES_DEG)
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
