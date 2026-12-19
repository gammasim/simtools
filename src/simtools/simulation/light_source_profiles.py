"""Angular and temporal emission profiles of calibration light sources.

The profiles follow the calibration-model parameters ``flasher_angular_distribution``
(with ``flasher_angular_distribution_width``) and ``flasher_pulse_shape``. They are
tables, linear between nodes, for ray-tracing backends that make the light themselves.
"""

import math

import numpy as np

from simtools.simtel.pulse_shapes import generate_pulse_from_rise_fall_times

SAMPLES = 201  # Nodes of a tabulated smooth profile.
N_SIGMA = 5.0  # Range of a Gaussian profile in standard deviations.
TABULATED_ANGLE_MAX_DEG = 180.0  # Largest angle of a one-dimensional tabulated profile.
TABULATED_OFFSET_MAX_DEG = 80.0  # Largest offset of a two-dimensional table (open interval).
MAX_POINTING_OFFSET_DEG = 90.0  # Offsets of the flasher beam centre are within (-90, 90) deg.
#: Random stream of the photon numbers of a flasher. Its seed sequence is (simulation seed,
#: PHOTON_COUNT_STREAM), apart from the per-pulse photon seeds (simulation seed, pulse number).
PHOTON_COUNT_STREAM = 2_147_483_647


def angular_profile(shape, width_deg, samples=SAMPLES, n_sigma=N_SIGMA):
    """
    Relative intensity per solid angle versus angle to the source axis.

    Parameters
    ----------
    shape: str
        ``Isotropic``, ``Gauss`` (standard deviation ``width_deg``), ``FilledCone``
        (half opening angle ``width_deg``) or ``Lambertian`` (cosine, up to
        ``width_deg``).
    width_deg: float
        Width of the distribution [deg].
    samples: int
        Number of nodes of the Gauss and Lambertian tables.
    n_sigma: float
        Range of the Gauss table in standard deviations.

    Returns
    -------
    tuple of numpy.ndarray
        Angles [deg] and relative intensities.
    """
    name = str(shape).lower()
    if name == "isotropic":
        return np.array([0.0, 180.0]), np.array([1.0, 1.0])
    if width_deg <= 0.0:
        raise ValueError(f"Angular distribution '{shape}' needs a positive width")
    if name == "filledcone":
        return np.array([0.0, width_deg, width_deg * (1.0 + 1e-9)]), np.array([1.0, 1.0, 0.0])
    if name == "gauss":
        angles = np.linspace(0.0, min(n_sigma * width_deg, 180.0), samples)
        return angles, np.exp(-0.5 * (angles / width_deg) ** 2)
    if name == "lambertian":
        angles = np.linspace(0.0, min(width_deg, 90.0), samples)
        return angles, np.cos(np.radians(angles))
    raise ValueError(f"Angular distribution '{shape}' has no tabulated profile")


def pulse_profile(shape, width_ns, decay_ns, samples=SAMPLES, n_sigma=N_SIGMA):
    """
    Relative emission rate versus time.

    Parameters
    ----------
    shape: str
        ``TopHat`` (full width ``width_ns``), ``Gauss`` (standard deviation
        ``width_ns``), ``Exponential`` (decay time ``decay_ns``) or
        ``Gauss-Exponential`` (10-90% rise time ``width_ns``, 90-10% fall time
        ``decay_ns``, a Gaussian convolved with an exponential).
    width_ns, decay_ns: float
        Width and decay time [ns].
    samples: int
        Number of nodes of the smooth profiles.
    n_sigma: float
        Range of the profiles: ``n_sigma`` standard deviations (Gauss), ``4 n_sigma``
        decay times (Exponential, down to exp(-20)), ``n_sigma`` times rise plus four
        fall times on either side of the peak (Gauss-Exponential).

    Returns
    -------
    tuple of numpy.ndarray or None
        Times [ns] and rates, or None for an instantaneous pulse.
    """
    name = str(shape).lower()
    if name == "exponential":
        if decay_ns <= 0.0:
            return None
        times = np.linspace(0.0, 4.0 * n_sigma * decay_ns, samples)
        return times, np.exp(-times / decay_ns)
    if name == "gauss-exponential":
        if width_ns <= 0.0 or decay_ns <= 0.0:
            raise ValueError("A Gauss-Exponential pulse needs positive rise and fall times")
        span = n_sigma * (width_ns + 4.0 * decay_ns)
        times, rates = generate_pulse_from_rise_fall_times(
            width_ns,
            decay_ns,
            dt_ns=2.0 * span / (samples - 1),
            t_start_ns=-span,
            t_stop_ns=span,
            center_on_peak=True,
        )
        return times, np.clip(rates, 0.0, None)  # The numerical convolution dips below zero.
    if width_ns <= 0.0:
        return None
    if name == "tophat":
        return np.array([-0.5 * width_ns, 0.5 * width_ns]), np.array([1.0, 1.0])
    if name == "gauss":
        times = np.linspace(-n_sigma * width_ns, n_sigma * width_ns, samples)
        return times, np.exp(-0.5 * (times / width_ns) ** 2)
    raise ValueError(f"Pulse shape '{shape}' has no tabulated profile")


def normalised_angular_table(table):
    """
    Check a tabulated angular distribution and normalise it to a peak relative intensity of one.

    The table has the column ``relative_intensity`` (intensity per solid angle, one row per node)
    and either the column ``angle`` (one-dimensional profile, angles from the source axis) or the
    columns ``theta_x`` and ``theta_y`` (two-dimensional regular grid of offsets from the axis).

    Parameters
    ----------
    table : astropy.table.Table or dict
        Table columns (``angle``, ``theta_x``, ``theta_y``, ``relative_intensity``) in deg
        for the angles.

    Returns
    -------
    dict
        One-dimensional: ``angle_deg`` and ``relative_intensity``. Two-dimensional:
        ``theta_x_deg`` and ``theta_y_deg`` (strictly increasing axes) and ``value``, where
        ``value[j][i]`` is the intensity at ``(theta_x_deg[i], theta_y_deg[j])``. All lists.

    Raises
    ------
    ValueError
        If the columns do not form a valid one- or two-dimensional table.
    """
    names = set(table.keys())
    if "relative_intensity" not in names:
        raise ValueError("Tabulated angular distribution needs the column relative_intensity.")
    if "angle" in names:
        if names & {"theta_x", "theta_y"}:
            raise ValueError(
                "Tabulated angular distribution uses either the column angle or the columns "
                "theta_x and theta_y, not both."
            )
        return _one_dimensional_table(table)
    if {"theta_x", "theta_y"} <= names:
        return _two_dimensional_table(table)
    raise ValueError(
        "Tabulated angular distribution needs the column angle (one-dimensional) or the columns "
        "theta_x and theta_y (two-dimensional)."
    )


def _finite_column(column, name):
    """Return a column as a one-dimensional float array of finite numbers."""
    values = np.asarray(column, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(
            f"Column {name} of the tabulated angular distribution must be a list of finite numbers."
        )
    return values


def _relative_intensity(column):
    """Return the relative intensities, non-negative and normalised to a peak of one."""
    values = _finite_column(column, "relative_intensity")
    if np.any(values < 0.0):
        raise ValueError("relative_intensity of the tabulated angular distribution is negative.")
    peak = values.max() if values.size else 0.0
    if peak <= 0.0:
        raise ValueError("relative_intensity of the tabulated angular distribution is all zero.")
    return values / peak


def _one_dimensional_table(table):
    """Check a one-dimensional table (column angle) and return it as lists."""
    angles = _finite_column(table["angle"], "angle")
    if angles.size < 2:
        raise ValueError("The one-dimensional angular table needs at least two nodes.")
    if np.any(np.diff(angles) <= 0.0):
        raise ValueError("angle of the tabulated angular distribution must be strictly increasing.")
    if angles[0] < 0.0 or angles[-1] > TABULATED_ANGLE_MAX_DEG:
        raise ValueError(
            "angle of the tabulated angular distribution must lie within "
            f"[0, {TABULATED_ANGLE_MAX_DEG:g}] deg."
        )
    intensities = _relative_intensity(table["relative_intensity"])
    if intensities.shape != angles.shape:
        raise ValueError("angle and relative_intensity must have one row per node.")
    return {"angle_deg": angles.tolist(), "relative_intensity": intensities.tolist()}


def _offset_axis(values, name):
    """Return the sorted distinct offsets of one axis of a two-dimensional table."""
    axis = np.unique(values)
    if axis.size < 2:
        raise ValueError(f"The two-dimensional angular table needs at least two {name} nodes.")
    if np.any(np.abs(axis) >= TABULATED_OFFSET_MAX_DEG):
        raise ValueError(
            f"{name} of the tabulated angular distribution must lie within "
            f"(-{TABULATED_OFFSET_MAX_DEG:g}, {TABULATED_OFFSET_MAX_DEG:g}) deg."
        )
    return axis


def _two_dimensional_table(table):
    """Check a two-dimensional regular grid (columns theta_x, theta_y) and return it as lists."""
    theta_x = _finite_column(table["theta_x"], "theta_x")
    theta_y = _finite_column(table["theta_y"], "theta_y")
    intensities = _relative_intensity(table["relative_intensity"])
    if theta_x.shape != theta_y.shape or theta_y.shape != intensities.shape:
        raise ValueError("theta_x, theta_y and relative_intensity must have one row per node.")
    axis_x = _offset_axis(theta_x, "theta_x")
    axis_y = _offset_axis(theta_y, "theta_y")
    if theta_x.size != axis_x.size * axis_y.size:
        raise ValueError(
            "theta_x and theta_y must form a complete regular grid: "
            f"{axis_x.size} x {axis_y.size} nodes, found {theta_x.size} rows."
        )
    column = np.searchsorted(axis_x, theta_x)
    row = np.searchsorted(axis_y, theta_y)
    counts = np.zeros((axis_y.size, axis_x.size), dtype=int)
    np.add.at(counts, (row, column), 1)
    if np.any(counts != 1):
        raise ValueError(
            "Each (theta_x, theta_y) node of the tabulated angular distribution must appear "
            "exactly once."
        )
    grid = np.zeros(counts.shape)
    grid[row, column] = intensities
    return {
        "theta_x_deg": axis_x.tolist(),
        "theta_y_deg": axis_y.tolist(),
        "value": grid.tolist(),
    }


def tabulated_profile(table):
    """
    Return the one-dimensional tabulated profile of a normalised table.

    Parameters
    ----------
    table : dict
        One-dimensional table as returned by :func:`normalised_angular_table`.

    Returns
    -------
    tuple of numpy.ndarray
        Angles [deg] and relative intensities.
    """
    return (
        np.asarray(table["angle_deg"], dtype=float),
        np.asarray(table["relative_intensity"], dtype=float),
    )


def beam_axis(pointing_offset_deg):
    """
    Return the unit vector of the flasher beam axis for its angular offsets.

    The beam centre is offset by the angles (x, y) [deg] from the telescope optical axis, in the
    telescope frame (+z along the optical axis). The axis is ``normalise((tan x, tan y, 1))``:
    a positive x offset tilts the beam towards +x, a positive y offset towards +y.

    Parameters
    ----------
    pointing_offset_deg : tuple of float
        Offsets (x, y) of the beam centre [deg].

    Returns
    -------
    tuple of float
        Unit vector of the beam axis.

    Raises
    ------
    ValueError
        If an offset is not within (-90, 90) deg.
    """
    x_deg, y_deg = (float(value) for value in pointing_offset_deg)
    if max(abs(x_deg), abs(y_deg)) >= MAX_POINTING_OFFSET_DEG:
        raise ValueError(
            f"Flasher pointing offsets must lie within (-{MAX_POINTING_OFFSET_DEG:g}, "
            f"{MAX_POINTING_OFFSET_DEG:g}) deg; got {x_deg}, {y_deg} deg."
        )
    vector = np.array([math.tan(math.radians(x_deg)), math.tan(math.radians(y_deg)), 1.0])
    vector /= np.linalg.norm(vector)
    return tuple(float(component) for component in vector)


def varied_photons_per_pulse(photons_per_pulse, relative_sigma, seed):
    """
    Return the photons of each flasher pulse with the photon-number fluctuation of the flasher.

    As the sim_telarray LASER_VAR_PHOTONS option: the photons of a pulse are
    ``N = N0 * g``, with ``g`` Gaussian with mean one and standard deviation ``relative_sigma``,
    redrawn until ``N > 0``. One factor is drawn per pulse, in pulse order, from the random stream
    of (simulation seed, ``PHOTON_COUNT_STREAM``); the same seed gives the same numbers. Without
    fluctuation (``relative_sigma`` zero) the nominal photons are returned unchanged.

    Parameters
    ----------
    photons_per_pulse : tuple of int
        Nominal photons N0 of each pulse.
    relative_sigma : float
        Relative standard deviation of the number of photons (model parameter
        ``flasher_var_photons``).
    seed : int
        Simulation seed.

    Returns
    -------
    tuple of float
        Photons of each pulse.

    Raises
    ------
    ValueError
        If ``relative_sigma`` is negative.
    """
    if relative_sigma < 0.0:
        raise ValueError(f"The photon variance must not be negative; got {relative_sigma}.")
    if relative_sigma <= 0.0:
        return tuple(photons_per_pulse)
    rng = np.random.default_rng(np.random.SeedSequence((int(seed), PHOTON_COUNT_STREAM)))
    return tuple(
        float(photons) * _positive_gaussian_factor(rng, relative_sigma)
        for photons in photons_per_pulse
    )


def _positive_gaussian_factor(rng, relative_sigma):
    """Return a Gaussian factor with mean one, redrawn until positive."""
    while True:
        factor = rng.normal(1.0, relative_sigma)
        if factor > 0.0:
            return float(factor)
