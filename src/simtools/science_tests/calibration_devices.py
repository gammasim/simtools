"""Properties of the flat-fielding flasher of a telescope, calculated from its model.

The illumination of the camera follows from the angular distribution and position of the
flasher, the pulse shape from the pulse-shape parameter, both as the light-emission programs
interpret them. The fraction of the light blocked by the telescope is found by tracing
photons from the flasher to the camera with the obdeect optical model. Values are recorded;
requirements and measurements are listed beside them without a pass or fail verdict.

Assumptions: flat camera plane, flasher axis parallel to the optical axis, camera-pixel
coordinates equal to the telescope-frame coordinates (only the orientation of the pattern of
an off-axis flasher depends on it), no pixel efficiency, gain or incidence-angle response.
"""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table
from obdeect.ray_tracing import STATUS_NAMES  # pylint: disable=no-name-in-module

from simtools.io import ascii_handler
from simtools.model.light_source_profiles import pulse_profile
from simtools.model.model_utils import initialize_simulation_models
from simtools.ray_tracing.backends.obdeect import ObdeectRayTracer, light_source_request
from simtools.simulation_software.light_sources import flasher_request

SUMMARY_FILE = "calibration_device.yml"
ILLUMINATION_FILE = "flasher_illumination.ecsv"
PULSE_FILE = "flasher_pulse_shape.ecsv"
_DEVICE_TYPE = "flat_fielding"
_RADIUS_STEP_M = 0.02
_AZIMUTHS = 72
_PULSE_GRID_NS = np.round(np.arange(-150, 251) * 0.1, 1)
_FINE_STEP_NS = 0.001
_SEED = 1

# Requirements and measurements by the start of the device name.
REQUIREMENTS = {
    "LSF": {
        "uniformity_rms_over_mean": "<= 2 % (LST-CAL-01); measured < 1 % within 3.4 deg",
        "pulse_fwhm": "measured 2.8 +- 0.03 ns at the diffuser exit (CAL-FL-11)",
    },
    "MSFx-NectarCam": {
        "uniformity_rms_over_mean": "measured 2-4 % (NC-REQ-07)",
        "beam_sigma": "measured 0.1928 +- 0.0003 rad (ICRC2025 759)",
    },
}


def requirements_of(device_name):
    """Return the requirements and measurements of a device; empty if there are none."""
    for prefix, requirements in REQUIREMENTS.items():
        if device_name.startswith(prefix):
            return dict(requirements)
    return {}


def illumination(x_m, y_m, flasher_xy_m, distance_m, angular_profile):
    """
    Relative irradiance of the camera plane.

    Parameters
    ----------
    x_m, y_m : numpy.ndarray
        Positions on the camera plane [m].
    flasher_xy_m : tuple of float
        Lateral flasher position [m].
    distance_m : float
        Distance between flasher and camera plane [m].
    angular_profile : tuple of numpy.ndarray
        Angles [deg] and relative intensities per solid angle.

    Returns
    -------
    numpy.ndarray
        Intensity times cos(incidence) over the squared path length.
    """
    path_squared = (x_m - flasher_xy_m[0]) ** 2 + (y_m - flasher_xy_m[1]) ** 2 + distance_m**2
    cos_theta = distance_m / np.sqrt(path_squared)
    angles, values = angular_profile
    intensity = np.interp(np.degrees(np.arccos(cos_theta)), angles, values, right=0.0)
    return intensity * cos_theta / path_squared


def radial_profile(radius_max_m, flasher_xy_m, distance_m, angular_profile):
    """Return the azimuthal mean irradiance against the radius, relative to the centre."""
    radius = np.round(np.arange(0.0, radius_max_m + _RADIUS_STEP_M, _RADIUS_STEP_M), 3)
    phi = np.linspace(0.0, 2.0 * np.pi, _AZIMUTHS, endpoint=False)
    values = illumination(
        np.outer(radius, np.cos(phi)),
        np.outer(radius, np.sin(phi)),
        flasher_xy_m,
        distance_m,
        angular_profile,
    ).mean(axis=1)
    if values[0] <= 0.0:
        raise ValueError("The flasher does not illuminate the camera centre")
    return radius, values / values[0]


def uniformity(values):
    """Return the RMS over mean of the pixel values."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if mean <= 0.0:
        raise ValueError("No pixel is illuminated")
    return float(values.std() / mean)


def _width(times, rates, level):
    """Return the first and last time at which the rate reaches a fraction of its peak."""
    above = times[rates >= level * rates.max()]
    return above[0], above[-1]


def pulse_properties(shape, width_ns, decay_ns):
    """
    Return the pulse on a fixed time grid with its widths.

    Parameters
    ----------
    shape : str
        Pulse shape as the model parameter.
    width_ns, decay_ns : float
        Width and decay time [ns].

    Returns
    -------
    tuple
        Times [ns], rates normalised to their peak, and FWHM, 10-90 % rise and 90-10 %
        fall time [ns]; None for an instantaneous pulse.
    """
    profile = pulse_profile(shape, width_ns, decay_ns)
    if profile is None:
        return None
    nodes, values = profile
    fine = np.arange(nodes[0] - 1.0, nodes[-1] + 1.0, _FINE_STEP_NS)
    rates = np.interp(fine, nodes, values, left=0.0, right=0.0)
    half = _width(fine, rates, 0.5)
    low, high = _width(fine, rates, 0.1), _width(fine, rates, 0.9)
    widths = {
        "pulse_fwhm": half[1] - half[0],
        "pulse_rise": high[0] - low[0],
        "pulse_fall": low[1] - high[1],
    }
    grid_rates = np.interp(_PULSE_GRID_NS, nodes, values, left=0.0, right=0.0) / values.max()
    return _PULSE_GRID_NS, grid_rates, {key: float(value) for key, value in widths.items()}


def blocked_fraction(telescope_model, light_request, number_of_photons, seed=_SEED):
    """
    Fraction of the light aimed at the camera that the telescope blocks.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model.
    light_request : LightSourceRequest
        Flasher as ray-tracing light source.
    number_of_photons : int
        Photons emitted by the flasher.
    seed : int
        Simulation seed.

    Returns
    -------
    float
        Weight of the blocked photons over the weight of all photons aimed at the camera.
    """
    model = ObdeectRayTracer(telescope_model).optical_model(0.0, seed)
    plane_z = model.focal_surface_z_m
    photons = model.emitter_photons(
        number_of_photons,
        seed=seed,
        position_m=light_request.position_m,
        intensity=light_request.angular_profile,
        axis=(0.0, 0.0, 1.0 if light_request.position_m[2] < plane_z else -1.0),
        disk=((0.0, 0.0, plane_z), (0.0, 0.0, 1.0), light_request.camera_radius_m),
    )
    traced = model.trace(photons, seed=seed, direct=True, apply_responses=False)
    total = np.sum(photons["weight"])
    if total <= 0.0:
        raise ValueError("No flasher light is aimed at the camera")
    blocked = traced["status"] == STATUS_NAMES.index("blocked")
    return float(np.sum(traced["weight"][blocked]) / total)


def _quantity(value, unit=""):
    return {"value": float(value), "unit": unit}


def calculate(telescope_model, calibration_model, site_model, number_of_photons):
    """
    Calculate the flasher properties of one telescope.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model.
    calibration_model : CalibrationModel
        Flasher model.
    site_model : SiteModel
        Site model.
    number_of_photons : int
        Photons emitted in the ray-tracing of the blocked fraction.

    Returns
    -------
    tuple
        Summary dictionary, illumination table and pulse table (None for an instantaneous
        pulse).
    """
    request = flasher_request(
        calibration_model, telescope_model, site_model, {"number_of_events": 1}
    )
    light = light_source_request(request)
    distance_m = abs(request.camera_z_m - request.position_m[2])
    flasher_xy = request.position_m[:2]
    pixels = telescope_model.camera.pixels
    active = np.asarray(pixels["pix_on"], dtype=bool)
    x_m, y_m = (np.asarray(pixels[axis], dtype=float)[active] / 100.0 for axis in ("x", "y"))
    values = illumination(x_m, y_m, flasher_xy, distance_m, light.angular_profile)
    radius, relative = radial_profile(
        np.hypot(x_m, y_m).max(), flasher_xy, distance_m, light.angular_profile
    )
    results = {
        "uniformity_rms_over_mean": _quantity(uniformity(values)),
        "illumination_min_over_max": _quantity(values.min() / values.max()),
        "blocked_fraction": _quantity(blocked_fraction(telescope_model, light, number_of_photons)),
    }
    if request.angular.shape.lower() == "gauss":
        results["beam_sigma"] = _quantity(np.radians(request.angular.width_deg), "rad")
    pulse_table = None
    pulse = pulse_properties(request.pulse.shape, request.pulse.width_ns, request.pulse.decay_ns)
    if pulse is not None:
        times, rates, widths = pulse
        results.update({key: _quantity(value, "ns") for key, value in widths.items()})
        pulse_table = Table({"time": times * u.ns, "relative_rate": rates})
    summary = {
        "telescope": telescope_model.name,
        "device": calibration_model.name,
        "model_version": telescope_model.model_version,
        "distance": _quantity(distance_m, "m"),
        "angular_distribution": request.angular.shape,
        "angular_width": _quantity(request.angular.width_deg, "deg"),
        "pulse_shape": request.pulse.shape,
        "wavelength": _quantity(request.wavelength_nm, "nm"),
        "results": results,
        "requirements": requirements_of(calibration_model.name),
    }
    illumination_table = Table({"radius": radius * u.m, "relative_illumination": relative})
    return summary, illumination_table, pulse_table


def validate_calibration_device(args, output_directory, label=None, context=None):
    """
    Write the flasher properties of a telescope.

    Parameters
    ----------
    args : dict
        Application arguments (``site``, ``telescope``, ``model_version``,
        ``number_of_photons``).
    output_directory : str or pathlib.Path
        Output directory.
    label : str, optional
        Label of the models.
    context : RunContext, optional
        Application context.

    Raises
    ------
    ValueError
        If the telescope has no flat-fielding device.
    """
    telescope_model, site_model, calibration_model = initialize_simulation_models(
        label=label,
        model_version=args["model_version"],
        site=args["site"],
        telescope_name=args["telescope"],
        calibration_device_type=_DEVICE_TYPE,
        context=context,
    )
    if calibration_model is None:
        raise ValueError(f"Telescope {args['telescope']} has no {_DEVICE_TYPE} device")
    summary, illumination_table, pulse_table = calculate(
        telescope_model, calibration_model, site_model, args["number_of_photons"]
    )
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    ascii_handler.write_data_to_file(summary, output_directory / SUMMARY_FILE)
    illumination_table.write(
        output_directory / ILLUMINATION_FILE, format="ascii.ecsv", overwrite=True
    )
    if pulse_table is None:
        (output_directory / PULSE_FILE).unlink(missing_ok=True)
    else:
        pulse_table.write(output_directory / PULSE_FILE, format="ascii.ecsv", overwrite=True)
