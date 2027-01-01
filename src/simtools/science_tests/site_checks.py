"""Record-only checks of the site models of an observatory.

Each check is a row with a value and, if a limit exists, the expected value, the tolerance and
whether the value is within it. The checks record values; they do not fail a test.

- geopotential: geometric against geopotential height of the atmospheric profile.
- reference_point: UTM reference point against the layout document, and array element
  positions converted from ground coordinates against their UTM positions.
- extinction: vertical extinction against Patat et al. 2011 (South site).
- nsb: dark-sky photon rate of the NSB reference spectrum against the La Palma LONS value.
"""

import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np
import pyproj

from simtools.atmosphere.synthetic_atmospheres import MAG_PER_NEPER
from simtools.layout.geo_coordinates import GeoCoordinates
from simtools.layout.telescope_position import TelescopePosition

SUMMARY_FILE = "site_checks.json"

# CTAO layout document CTA-SPE-PSC-000000-0001 (UTM reference points).
LAYOUT_REFERENCE_POINTS = {
    "North": {"northing": 3185066.3, "easting": 217611.3, "epsg": 32628},
    "South": {"northing": 7269466.0, "easting": 366822.0, "epsg": 32719},
}
REFERENCE_POINT_TOLERANCE = 10.0 * u.m
GEOPOTENTIAL_TOLERANCE = 5.0 * u.m
EARTH_MEAN_RADIUS = 6371008.8  # IUGG mean radius in m
STANDARD_GRAVITY = 9.80665  # m/s2
_TOP_OF_PROFILE = 100.0e3  # m

# Patat et al. 2011, vertical extinction at Paranal (2635 m).
PATAT_WAVELENGTH = (332.5, 352.5, 402.5, 502.5, 597.5)  # nm
PATAT_EXTINCTION = (0.686, 0.526, 0.330, 0.156, 0.122)  # mag/airmass
PATAT_UNCERTAINTY = 0.01
PATAT_ALTITUDE = 2.635  # km
SOUTH_ALTITUDE = 2.150  # km
RAYLEIGH_PRESSURE = 1013.25  # hPa

# La Palma LONS photon rate, 300-600 nm (Mirzoyan & Lorenz 1994).
LONS_PHOTON_RATE = 1.75e12  # 1/(m2 s sr)
LONS_UNCERTAINTY = 0.4e12
DARK_BAND = (300.0, 600.0)  # nm
_PHOTON_RATE_UNIT = 1 / (u.nm * u.m**2 * u.s * u.sr)


def _row(check, quantity, value, unit="", expected=None, tolerance=None):
    """Return one check row."""
    within = None
    if tolerance is not None:
        within = bool(abs(value - expected) <= tolerance)
    return {
        "check": check,
        "quantity": quantity,
        "value": float(value),
        "unit": unit,
        "expected": expected,
        "tolerance": tolerance,
        "within": within,
    }


def somigliana_gravity(latitude):
    """Return the normal gravity on the ellipsoid at a latitude in deg, in m/s2."""
    s2 = math.sin(math.radians(latitude)) ** 2
    s22 = math.sin(math.radians(2.0 * latitude)) ** 2
    return 9.780327 * (1.0 + 0.0053024 * s2 - 0.0000058 * s22)


def geopotential_height(height, latitude):
    """Return the geopotential height in m of geometric heights in m (closed form)."""
    height = np.asarray(height, dtype=float)
    scale = somigliana_gravity(latitude) / STANDARD_GRAVITY
    return scale * EARTH_MEAN_RADIUS * height / (EARTH_MEAN_RADIUS + height)


def integrated_geopotential_height(height, latitude, steps=20000):
    """Return the geopotential height in m by numerical integration of gravity."""
    gravity = somigliana_gravity(latitude)
    result = []
    for top in np.atleast_1d(np.asarray(height, dtype=float)):
        z = np.linspace(0.0, top, steps + 1)
        g = gravity * (EARTH_MEAN_RADIUS / (EARTH_MEAN_RADIUS + z)) ** 2
        result.append(np.trapezoid(g, z) / STANDARD_GRAVITY)
    return np.asarray(result)


def _geopot_fit_height(height, latitude):
    """Return the closed-form fit of sim_telarray's geopot.cc, which fails above ~10 km."""
    c2t = math.cos(2.0 * math.radians(latitude))
    return (1.0 - 0.002644 * c2t) * height + (1.0 - 0.0089 * c2t) * height**2 / 6.245e6


def geopotential_checks(profile, latitude):
    """
    Return the height-convention checks of an atmospheric profile.

    Parameters
    ----------
    profile : astropy.table.Table
        Atmospheric profile with geometric ``altitude`` a.s.l.
    latitude : float
        Site latitude in deg.

    Returns
    -------
    list of dict
        Check rows.
    """
    grid = np.linspace(0.0, _TOP_OF_PROFILE, 201)
    closed = geopotential_height(grid, latitude)
    integrated = integrated_geopotential_height(grid, latitude)
    levels = u.Quantity(profile["altitude"], u.km).to_value(u.m)
    return [
        _row(
            "geopotential",
            "closed form minus integral, 0-100 km (max)",
            np.max(np.abs(closed - integrated)),
            "m",
            0.0,
            GEOPOTENTIAL_TOLERANCE.to_value(u.m),
        ),
        _row(
            "geopotential",
            "geometric minus geopotential height, profile levels (max)",
            np.max(np.abs(levels - geopotential_height(levels, latitude))),
            "m",
        ),
        _row(
            "geopotential",
            "closed form minus geopot.cc fit, 0-100 km (max)",
            np.max(np.abs(closed - _geopot_fit_height(grid, latitude))),
            "m",
        ),
    ]


def _reference_position(utm_east, utm_north, altitude, epsg):
    """Return the array centre with all coordinate systems, as for an array layout."""
    coordinates = GeoCoordinates()
    centre = TelescopePosition("array_center")
    centre.set_coordinates("ground", 0.0 * u.m, 0.0 * u.m)
    centre.set_coordinates("utm", utm_east, utm_north)
    centre.convert_all(
        crs_local=None, crs_wgs84=coordinates.crs_wgs84(), crs_utm=coordinates.crs_utm(epsg)
    )
    centre.set_altitude(altitude)
    crs = {
        "crs_local": coordinates.crs_local(centre),
        "crs_wgs84": coordinates.crs_wgs84(),
        "crs_utm": coordinates.crs_utm(epsg),
    }
    centre.convert_all(**crs)
    return centre, crs


def _element_utm_difference(ground, utm, crs):
    """Return the horizontal distance between converted ground and stored UTM positions in m."""
    position = TelescopePosition("element")
    position.set_coordinates("ground", ground[0] * u.m, ground[1] * u.m)
    position.set_altitude(utm[2] * u.m)
    position.convert_all(**crs)
    east, north, _ = position.get_coordinates("utm")
    return math.hypot(east.to_value(u.m) - utm[0], north.to_value(u.m) - utm[1])


def reference_point_checks(site, reference_point, latitude, longitude, element_positions):
    """
    Return the checks of the UTM reference point and of element positions.

    Parameters
    ----------
    site : str
        ``North`` or ``South``.
    reference_point : dict
        As returned by ``SiteModel.get_reference_point``.
    latitude, longitude : float
        Reference point of the model in deg.
    element_positions : dict
        Element name mapped to ``(ground, utm)`` position sequences in m.

    Returns
    -------
    list of dict
        Check rows.
    """
    document = LAYOUT_REFERENCE_POINTS[site]
    easting = reference_point["center_easting"]
    northing = reference_point["center_northing"]
    epsg = int(reference_point["epsg_code"])
    centre, crs = _reference_position(easting, northing, reference_point["center_altitude"], epsg)
    geographic = pyproj.Transformer.from_crs(crs["crs_wgs84"], crs["crs_utm"])
    lat_east, lat_north = geographic.transform(latitude, longitude) * u.m
    model_east, model_north, _ = centre.get_coordinates("utm")
    rows = [
        _row(
            "reference_point",
            "model minus layout document (distance)",
            math.hypot(
                model_east.to_value(u.m) - document["easting"],
                model_north.to_value(u.m) - document["northing"],
            ),
            "m",
            0.0,
            REFERENCE_POINT_TOLERANCE.to_value(u.m),
        ),
        _row(
            "reference_point",
            "EPSG code of the model",
            epsg,
            "",
            float(document["epsg"]),
            0.0,
        ),
        _row(
            "reference_point",
            "UTM from latitude and longitude minus model (distance)",
            math.hypot(
                (lat_east - model_east).to_value(u.m), (lat_north - model_north).to_value(u.m)
            ),
            "m",
        ),
    ]
    if element_positions:
        differences = {
            name: _element_utm_difference(ground, utm, crs)
            for name, (ground, utm) in element_positions.items()
        }
        worst = max(differences, key=differences.get)
        rows.append(
            _row(
                "reference_point",
                f"element UTM from ground position minus model, {len(differences)} telescopes "
                f"(max, {worst})",
                differences[worst],
                "m",
            )
        )
    return rows


def _rayleigh_optical_depth(wavelength):
    """Return the vertical Rayleigh optical depth at 1013.25 hPa (wavelength in nm)."""
    lam = np.asarray(wavelength, dtype=float) / 1000.0
    return 0.008569 * lam**-4 * (1.0 + 0.0113 * lam**-2 + 0.00013 * lam**-4)


def patat_at_south_site(profile):
    """Return the Patat extinction (mag) moved from 2635 m to 2150 m by the Rayleigh term."""
    if "pressure" not in profile.colnames or len(profile) == 0:
        return np.full(len(PATAT_WAVELENGTH), np.nan)
    altitude = u.Quantity(profile["altitude"], u.km).to_value(u.km)
    pressure = u.Quantity(profile["pressure"], u.mbar).to_value(u.mbar)
    order = np.argsort(altitude)
    high, low = np.interp(
        [PATAT_ALTITUDE, SOUTH_ALTITUDE],
        altitude[order],
        pressure[order],
        left=np.nan,
        right=np.nan,
    )
    rayleigh = _rayleigh_optical_depth(PATAT_WAVELENGTH) / RAYLEIGH_PRESSURE * (low - high)
    return np.asarray(PATAT_EXTINCTION) + rayleigh * MAG_PER_NEPER


def extinction_checks(transmission, profile):
    """
    Return the comparison of a South transmission table with Patat et al. 2011.

    Parameters
    ----------
    transmission : astropy.table.Table
        Transmission table; its highest altitude is the top of the atmosphere.
    profile : astropy.table.Table
        Atmospheric profile with ``altitude`` and ``pressure``.

    Returns
    -------
    tuple
        Check rows, and one row per wavelength with model and Patat extinction.
    """
    patat = patat_at_south_site(profile)
    if not np.all(np.isfinite(patat)):
        reason = "Patat comparisons unavailable (need pressure at 2150 m and 2635 m)"
        return [_row("extinction", reason, len(patat))], []
    altitude = u.Quantity(transmission["altitude"], u.km).to_value(u.km)
    top = np.isclose(altitude, altitude.max(), rtol=0, atol=1e-9)
    wavelength = u.Quantity(transmission["wavelength"], u.nm).to_value(u.nm)[top]
    depth = np.asarray(transmission["extinction"], dtype=float)[top]
    order = np.argsort(wavelength)
    model = MAG_PER_NEPER * np.interp(
        PATAT_WAVELENGTH, wavelength[order], depth[order], left=np.nan, right=np.nan
    )
    difference = model - patat
    spectrum = [
        {"wavelength": nm, "model": float(m), "patat": float(p), "difference": float(d)}
        for nm, m, p, d in zip(PATAT_WAVELENGTH, model, patat, difference)
        if np.isfinite(d)
    ]
    missing = [str(nm) for nm, d in zip(PATAT_WAVELENGTH, difference) if not np.isfinite(d)]
    unavailable = []
    if missing:
        reason = f"Patat comparisons unavailable at {', '.join(missing)} nm"
        unavailable.append(_row("extinction", reason, len(missing)))
    if not spectrum:
        return unavailable, []
    difference = difference[np.isfinite(difference)]
    rows = [
        _row(
            "extinction",
            "vertical extinction minus Patat et al. 2011 (max)",
            np.max(np.abs(difference)),
            "mag",
            0.0,
            PATAT_UNCERTAINTY,
        ),
        _row(
            "extinction",
            f"wavelengths within {PATAT_UNCERTAINTY} mag of Patat (of {len(spectrum)})",
            np.sum(np.abs(difference) <= PATAT_UNCERTAINTY),
        ),
    ]
    return rows + unavailable, spectrum


def dark_sky_checks(spectrum):
    """
    Return the dark-sky photon rate of an NSB reference spectrum.

    Parameters
    ----------
    spectrum : astropy.table.Table
        Spectrum with ``wavelength`` and ``differential_photon_rate``.

    Returns
    -------
    list of dict
        Check rows.
    """
    wavelength = u.Quantity(spectrum["wavelength"], u.nm).to_value(u.nm)
    rate = u.Quantity(spectrum["differential_photon_rate"]).to_value(_PHOTON_RATE_UNIT)
    order = np.argsort(wavelength)
    if wavelength.min() > DARK_BAND[0] or wavelength.max() < DARK_BAND[1]:
        reason = (
            f"dark-sky photon rate unavailable (spectrum covers {wavelength.min():g}-"
            f"{wavelength.max():g} nm, need {DARK_BAND[0]:g}-{DARK_BAND[1]:g} nm)"
        )
        return [_row("nsb", reason, 0)]
    grid = np.linspace(*DARK_BAND, 3001)
    photon_rate = np.trapezoid(np.interp(grid, wavelength[order], rate[order]), grid)
    return [
        _row("nsb", "dark-sky photon rate, 300-600 nm", photon_rate, "1/(m2 s sr)"),
        _row(
            "nsb",
            "dark-sky photon rate over LONS (La Palma)",
            photon_rate / LONS_PHOTON_RATE,
            "",
            1.0,
            round(LONS_UNCERTAINTY / LONS_PHOTON_RATE, 3),
        ),
    ]


def write_site_checks(site, model_version, checks, spectrum, output_path):
    """Write the checks of one site to ``site_checks.json``."""
    path = Path(output_path) / SUMMARY_FILE
    path.write_text(
        json.dumps(
            {
                "site": site,
                "model_version": model_version,
                "checks": checks,
                "extinction": spectrum,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path
