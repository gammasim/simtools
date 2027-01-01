"""Atmospheric and telescope transmission as sim_telarray evaluates them.

The atmospheric transmission follows ``atmospheric_transmission2`` of sim_telarray: the vertical
optical depth of the transmission table is linear in log10(altitude) between the table levels,
zero at the observation level (H2) and constant above the highest level. The depth between the
emission point and the telescope is multiplied by the airmass 1/cos(zenith); the depth inside
the telescope is not. The telescope transmission is that of the model parameter
``telescope_transmission``.

The curved (spherical Earth) slant depth is the expectation for photons of a CORSIKA CURVED
simulation. sim_telarray does not apply it.

Altitudes are in m above sea level, wavelengths in integer nm.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Earth radius of the CORSIKA CURVED option [m].
EARTH_RADIUS_M = 6371315.0
#: Optical depth above which sim_telarray returns no transmission.
_MAX_OPTICAL_DEPTH = 100.0
_SIMPSON_INTERVALS = 256


@dataclass(frozen=True)
class TransmissionTable:
    """Vertical optical depth against wavelength and altitude.

    Parameters
    ----------
    wavelength : numpy.ndarray
        Wavelengths of the rows [nm], consecutive integers.
    altitude : numpy.ndarray
        Altitude levels [m], starting with the observation level (depth zero).
    depth : numpy.ndarray
        Optical depth, shape (wavelengths, altitudes).
    """

    wavelength: np.ndarray
    altitude: np.ndarray
    depth: np.ndarray

    def optical_depth(self, wavelength, altitude):
        """Vertical optical depth from the observation level (broadcast over the arguments).

        Wavelengths outside the table take the first or last row.
        """
        wavelength, altitude = np.broadcast_arrays(
            np.asarray(wavelength, dtype=float), np.asarray(altitude, dtype=float)
        )
        rows = np.clip(wavelength.astype(int), self.wavelength[0], self.wavelength[-1])
        rows = rows - self.wavelength[0]
        nodes = np.log10(self.altitude)
        x = np.log10(np.clip(altitude, self.altitude[0], self.altitude[-1]))
        index = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, nodes.size - 2)
        fraction = (x - nodes[index]) / (nodes[index + 1] - nodes[index])
        lower = self.depth[rows, index]
        return lower + fraction * (self.depth[rows, index + 1] - lower)


def read_transmission_table(path):
    """Read a transmission table in the sim_telarray format (``# H2= ..., H1= ...`` header).

    Rows without a value for every level are skipped, as sim_telarray does.

    Parameters
    ----------
    path : str or pathlib.Path
        Transmission table.

    Returns
    -------
    TransmissionTable
        Optical depths with the observation level as first altitude.

    Raises
    ------
    ValueError
        Missing header, no rows or non-consecutive wavelengths.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = next((line for line in lines if line.startswith("# H2=") and " H1=" in line), None)
    if header is None:
        raise ValueError(f"No '# H2= ..., H1= ...' header in {path}.")
    bottom, levels = header[len("# H2=") :].split(" H1=", 1)
    altitude = [float(bottom.strip().rstrip(","))]
    altitude += [float(value) for value in levels.split("#")[0].split()]
    rows = []
    for line in lines:
        fields = line.split("#")[0].split()
        if len(fields) >= len(altitude) and fields[0].isdigit() and int(fields[0]) > 0:
            rows.append([float(value) for value in fields[: len(altitude)]])
    if not rows:
        raise ValueError(f"No transmission rows in {path}.")
    data = np.asarray(rows)
    wavelength = data[:, 0].astype(int)
    if np.any(np.diff(wavelength) != 1):
        raise ValueError(f"Wavelengths in {path} are not at 1 nm intervals.")
    depth = data.copy()
    depth[:, 0] = 0.0
    return TransmissionTable(wavelength, 1000.0 * np.asarray(altitude), depth)


def _transmission(depth):
    return np.where(depth > _MAX_OPTICAL_DEPTH, 0.0, np.exp(-depth))


def _focus_depth(table, wavelength, telescope_altitude, path_length):
    """Optical depth inside the telescope."""
    return table.optical_depth(wavelength, telescope_altitude + path_length) - table.optical_depth(
        wavelength, telescope_altitude
    )


def atmospheric_transmission(
    table, wavelength, emission_altitude, cos_zenith, telescope_altitude, path_length
):
    """Transmission from the emission point to the focal surface, as sim_telarray applies it.

    Parameters
    ----------
    table : TransmissionTable
        Transmission table of the site.
    wavelength, emission_altitude, cos_zenith : array-like
        Photon wavelength [nm], emission altitude [m] and absolute cosine of the zenith angle
        (broadcast).
    telescope_altitude : float
        Telescope altitude [m].
    path_length : float
        Path inside the telescope [m].

    Returns
    -------
    numpy.ndarray
        Transmission; zero for emission below the observation level.
    """
    emission = table.optical_depth(wavelength, emission_altitude)
    telescope = table.optical_depth(wavelength, telescope_altitude)
    depth = np.abs(emission - telescope) / np.asarray(cos_zenith, dtype=float)
    depth = depth + _focus_depth(table, wavelength, telescope_altitude, path_length)
    return np.where(np.asarray(emission_altitude) < table.altitude[0], 0.0, _transmission(depth))


def _curved_slant_depth(table, wavelength, emission_altitude, cos_zenith, telescope_altitude):
    """Integrate d(depth)/cos(local zenith) from the telescope to the emission altitude.

    Between two table levels d(depth) = slope * dh / (h ln 10).
    """
    impact = (EARTH_RADIUS_M + telescope_altitude) ** 2 * (1.0 - cos_zenith**2)
    weights = np.ones(_SIMPSON_INTERVALS + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    total = np.zeros(np.shape(wavelength))
    for lower, upper in zip(table.altitude[:-1], table.altitude[1:], strict=True):
        low = max(lower, telescope_altitude)
        high = min(upper, emission_altitude)
        if high <= low:
            continue
        height = np.linspace(low, high, _SIMPSON_INTERVALS + 1)
        integrand = 1.0 / (height * np.sqrt(1.0 - impact / (EARTH_RADIUS_M + height) ** 2))
        geometry = (high - low) / _SIMPSON_INTERVALS / 3.0 * np.dot(weights, integrand)
        step = table.optical_depth(wavelength, upper) - table.optical_depth(wavelength, lower)
        total = total + step / np.log(upper / lower) * geometry
    return total


def curved_atmospheric_transmission(
    table, wavelength, emission_altitude, cos_zenith, telescope_altitude, path_length
):
    """Transmission along the slant path through a spherical atmosphere.

    Parameters
    ----------
    table : TransmissionTable
        Transmission table of the site.
    wavelength : array-like
        Photon wavelengths [nm].
    emission_altitude : float
        Emission altitude [m], above the telescope.
    cos_zenith : float
        Cosine of the zenith angle at the telescope, in (0, 1].
    telescope_altitude : float
        Telescope altitude [m].
    path_length : float
        Path inside the telescope [m].

    Returns
    -------
    numpy.ndarray
        Transmission for each wavelength.

    Raises
    ------
    ValueError
        Emission below the telescope or a horizontal or upward direction.
    """
    if emission_altitude < telescope_altitude or not 0.0 < cos_zenith <= 1.0:
        raise ValueError("Curved transmission needs emission above the telescope and cos > 0.")
    wavelength = np.asarray(wavelength, dtype=float)
    depth = _curved_slant_depth(
        table, wavelength, emission_altitude, cos_zenith, telescope_altitude
    )
    return _transmission(depth + _focus_depth(table, wavelength, telescope_altitude, path_length))


def telescope_transmission(parameters, off_axis_angle, camera_half_angle=0.0):
    """Telescope transmission against off-axis angle, as sim_telarray applies it.

    Parameters
    ----------
    parameters : float or list
        Model parameter ``telescope_transmission`` (t0, method, t2, t3, t4, t5). The result is
        constant t0 unless the method is 1 and t2 is not zero. A zero angular scale t3 means
        the camera half angle, a zero t4 means 2 and a zero t5 means 1.
    off_axis_angle : array-like
        Off-axis angle of the photons [deg].
    camera_half_angle : float
        Camera body radius divided by the focal length [rad], used if t3 is zero.

    Returns
    -------
    numpy.ndarray
        Transmission.

    Raises
    ------
    ValueError
        Angular term without an angular scale.
    """
    values = [float(value) for value in np.atleast_1d(parameters)]
    t0, method, amplitude, scale, power, outer = (values + [0.0] * 6)[:6]
    angle = np.radians(np.asarray(off_axis_angle, dtype=float))
    if int(method + 0.001) != 1 or not amplitude:
        return np.full(angle.shape, t0)
    scale = np.radians(scale) if scale else camera_half_angle
    if scale <= 0.0:
        raise ValueError("The angular telescope transmission needs a positive angular scale.")
    term = 1.0 + amplitude * (np.sin(angle) / scale) ** (power or 2.0)
    return t0 / term ** (outer or 1.0)
