"""Tests for the record-only site checks."""

import json

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from simtools.science_tests import site_checks

_EPSG_NORTH = 32628


@pytest.fixture
def profile():
    table = Table({"altitude": [0.0, 2.15, 2.635, 100.0], "pressure": [1013.0, 785.0, 743.0, 0.1]})
    table["altitude"].unit = u.km
    table["pressure"].unit = u.mbar
    return table


@pytest.fixture
def reference_point():
    document = site_checks.LAYOUT_REFERENCE_POINTS["North"]
    return {
        "center_easting": document["easting"] * u.m,
        "center_northing": (document["northing"] + 3.0) * u.m,
        "center_altitude": 2177.0 * u.m,
        "epsg_code": _EPSG_NORTH,
    }


def _by_quantity(rows, fragment):
    return next(row for row in rows if fragment in row["quantity"])


def test_geopotential_heights_agree():
    heights = np.array([0.0, 5000.0, 100000.0])
    closed = site_checks.geopotential_height(heights, 28.8)
    integrated = site_checks.integrated_geopotential_height(heights, 28.8)
    assert closed == pytest.approx(integrated, abs=1e-3)
    assert closed[-1] < heights[-1]


def test_geopotential_checks(profile):
    rows = site_checks.geopotential_checks(profile, 28.8)
    assert rows[0]["within"] is True
    assert rows[1]["value"] > 1000.0
    assert rows[1]["within"] is None


def test_reference_point_checks(reference_point):
    rows = site_checks.reference_point_checks(
        "North", reference_point, 28.762, -17.892, element_positions={}
    )
    assert np.isclose(rows[0]["value"], 3.0, atol=1e-6)
    assert rows[0]["within"] is True
    assert rows[1]["within"] is True
    assert len(rows) == 3


def test_reference_point_element_positions(reference_point):
    easting = reference_point["center_easting"].value
    northing = reference_point["center_northing"].value
    positions = {
        "LSTN-01": ([0.0, 0.0, 45.0], [easting, northing, 2185.0]),
        "LSTN-02": ([0.0, 0.0, 45.0], [easting + 30.0, northing, 2185.0]),
    }
    rows = site_checks.reference_point_checks("North", reference_point, 28.762, -17.892, positions)
    element = rows[-1]
    assert "2 telescopes (max, LSTN-02)" in element["quantity"]
    assert np.isclose(element["value"], 30.0, atol=1e-3)


def test_patat_at_south_site_reduces_rayleigh_at_higher_pressure(profile):
    values = site_checks.patat_at_south_site(profile)
    assert np.all(values > np.asarray(site_checks.PATAT_EXTINCTION))


def test_extinction_checks(profile):
    expected = site_checks.patat_at_south_site(profile)
    wavelength = np.repeat(site_checks.PATAT_WAVELENGTH, 2)
    depth = np.ravel([[0.0, value / site_checks.MAG_PER_NEPER] for value in expected], order="C")
    table = Table({"wavelength": wavelength, "altitude": [2.2, 100.0] * 5, "extinction": depth})
    table["wavelength"].unit = u.nm
    table["altitude"].unit = u.km

    rows, spectrum = site_checks.extinction_checks(table, profile)

    assert np.isclose(rows[0]["value"], 0.0, atol=1e-9)
    assert rows[0]["within"] is True
    assert np.isclose(rows[1]["value"], 5.0)
    assert [row["wavelength"] for row in spectrum] == list(site_checks.PATAT_WAVELENGTH)


def test_dark_sky_checks():
    table = Table({"wavelength": [200.0, 700.0], "differential_photon_rate": [5.0, 5.0]})
    table["wavelength"].unit = u.nm
    table["differential_photon_rate"].unit = 1e9 / (u.nm * u.s * u.sr * u.m**2)

    rows = site_checks.dark_sky_checks(table)

    assert np.isclose(rows[0]["value"], 1.5e12)
    assert np.isclose(rows[1]["value"], 1.5e12 / site_checks.LONS_PHOTON_RATE)
    assert rows[1]["within"] is True


def test_dark_sky_checks_partial_coverage():
    table = Table({"wavelength": [400.0, 500.0], "differential_photon_rate": [5.0, 5.0]})
    table["wavelength"].unit = u.nm
    table["differential_photon_rate"].unit = 1e9 / (u.nm * u.s * u.sr * u.m**2)

    rows = site_checks.dark_sky_checks(table)

    assert len(rows) == 1
    assert "unavailable" in rows[0]["quantity"]
    assert rows[0]["check"] == "nsb"


def test_write_site_checks(tmp_test_directory):
    path = site_checks.write_site_checks("North", "8.0.0", [], [], tmp_test_directory)
    assert path.name == site_checks.SUMMARY_FILE
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "site": "North",
        "model_version": "8.0.0",
        "checks": [],
        "extinction": [],
    }


def test_descending_profile(profile):
    np.testing.assert_allclose(
        site_checks.patat_at_south_site(profile[::-1]), site_checks.patat_at_south_site(profile)
    )


@pytest.mark.parametrize("indices", [[0, 1], [2, 3]])
def test_missing_pressure_height(profile, indices):
    rows, spectrum = site_checks.extinction_checks(Table(), profile[indices])
    assert not spectrum
    assert "unavailable" in rows[0]["quantity"]
    assert rows[0]["within"] is None


@pytest.mark.parametrize("start", [350, 610])
def test_limited_extinction_coverage(profile, start):
    table = Table(
        {
            "wavelength": [300, start, start + 160, 700] * u.nm,
            "altitude": [2, 100, 100, 2] * u.km,
            "extinction": [0, 0, 0, 0],
        }
    )
    rows, spectrum = site_checks.extinction_checks(table, profile)
    assert "332.5" in rows[-1]["quantity"]
    assert "597.5" in rows[-1]["quantity"]
    if start == 610:
        assert not spectrum
        assert len(rows) == 1
        assert np.isclose(rows[0]["value"], 5)
    else:
        assert [row["wavelength"] for row in spectrum] == list(site_checks.PATAT_WAVELENGTH[1:4])
        assert np.isclose(rows[0]["value"], site_checks.patat_at_south_site(profile)[1])
        assert "(of 3)" in rows[1]["quantity"]
        assert np.isclose(rows[-1]["value"], 2)
