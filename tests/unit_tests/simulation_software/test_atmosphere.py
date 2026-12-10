"""Tests for the atmosphere of the simulation chain (request and model inputs)."""

import math
from pathlib import Path

import astropy.units as u
import pytest

from simtools.simulation_software.atmosphere import (
    TRANSMISSION_FILE_NAME,
    ZERO_TRANSMISSION_FILE_NAME,
    AtmosphereRequest,
    in_telescope_pathlength_m,
    write_obdeect_transmission,
    write_zero_transmission,
)


class _TelescopeStandIn:
    """Telescope model stand-in with the records used for the in-telescope path."""

    def __init__(self, dual_mirror, focal_length_m=28.0):
        self._dual_mirror = dual_mirror
        self._focal_length_m = focal_length_m

    def value(self, path):
        assert path == "telescope.optics.type"
        return {"selected": "dual_mirror" if self._dual_mirror else "single_mirror"}

    def quantity(self, path, field=None):
        assert (path, field) == ("telescope.optics.focal_surface", "focal_length")
        return self._focal_length_m * u.m


def _request(**kwargs):
    values = {
        "site": "North",
        "observation_level_m": 2158.0,
        "profile_file": Path("atmprof.dat"),
        "transmission_file": Path("transmission.dat"),
        "seed": 1,
    }
    values.update(kwargs)
    return AtmosphereRequest(**values)


def test_request_defaults():
    request = _request()

    assert request.mode == "thinned"
    assert request.geometry == "plane_parallel"
    assert request.wavelength_range_nm is None
    assert request.telescope_pathlen_m == {}


def test_request_is_hashable_without_pathlengths():
    assert hash(_request()) == hash(_request())


def test_request_rejects_unsupported_geometry():
    with pytest.raises(ValueError, match=r"Unsupported atmosphere geometry 'curved'"):
        _request(geometry="curved")


def test_in_telescope_pathlength_single_mirror_is_focal_length():
    telescope = _TelescopeStandIn(dual_mirror=False, focal_length_m=28.0)

    assert in_telescope_pathlength_m(telescope) == pytest.approx(28.0)


def test_in_telescope_pathlength_dual_mirror_is_zero():
    telescope = _TelescopeStandIn(dual_mirror=True, focal_length_m=5.6)

    assert math.isclose(in_telescope_pathlength_m(telescope), 0.0, abs_tol=1e-12)


def test_write_zero_transmission_zeroes_values_and_keeps_wavelengths(tmp_path):
    source = tmp_path / "transmission.dat"
    source.write_text(
        "# optical depth table\n200 0.5 0.25 0.125\n1000 0.1 0.2 0.3\n", encoding="utf-8"
    )

    output = write_zero_transmission(source, tmp_path / "out")

    assert output == tmp_path / "out" / ZERO_TRANSMISSION_FILE_NAME
    assert output.read_text(encoding="utf-8").splitlines() == [
        "# optical depth table",
        "200 0 0 0",
        "1000 0 0 0",
    ]


def test_write_obdeect_transmission_site_keeps_values(tmp_path):
    source = tmp_path / "transmission.dat"
    source.write_text("200 0.5 0.25\n1000 0.1 0.2\n", encoding="utf-8")

    output = write_obdeect_transmission(source, tmp_path / "out")

    assert output.name == TRANSMISSION_FILE_NAME
    assert output.read_text(encoding="utf-8").splitlines() == ["200 0.5 0.25"]
