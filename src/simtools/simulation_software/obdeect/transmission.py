"""Atmospheric and telescope transmission computed by obdeect.

The atmospheric transmission is that of the atmosphere stage of the obdeect chain: a photon
stream is written, propagated with the chain's propagation command and read back. The telescope
transmission is measured with the obdeect ray tracing.
"""

import subprocess
from importlib import import_module

import numpy as np

from simtools.ray_tracing.backends.interface import create_shower_tracer
from simtools.simulation_software.atmosphere import CURVATURE_CORSIKA
from simtools.simulation_software.obdeect.atmosphere import propagation_command

_TELESCOPE_ID = 1
_SEED = 1
_TRACED_PHOTONS = 2000
_WAVELENGTH_NM = 400.0
_PARAMETER = "telescope_transmission"


def _write_stream(path, request, columns, telescope_altitude):
    """Write the photons as one event each; the event number is the input row plus one."""
    stream = import_module("obdeect.stream")
    run = {
        "run_number": 1,
        "observation_level_m": request.observation_level_m,
        "telescope_x_m": [0.0],
        "telescope_y_m": [0.0],
        "telescope_z_m": [telescope_altitude - request.observation_level_m],
        "telescope_r_m": [1.0],
        "wavelength_min_nm": float(np.min(columns["wavelength"])),
        "wavelength_max_nm": float(np.max(columns["wavelength"])) + 1.0,
        "curvature_applied": int(request.curvature == CURVATURE_CORSIKA),
        "refraction_applied": 1,
    }
    telescope = {"telescope_id": _TELESCOPE_ID, "frame": stream.FRAMES["ground"]}
    with stream.Writer(str(path), "simtools-validate-transmission") as writer:
        writer.write("run", run)
        for row in range(len(columns["wavelength"])):
            writer.write("event", {"event_number": row + 1})
            writer.write("telescope", telescope)
            writer.write_photons(
                _TELESCOPE_ID,
                "ground",
                0,
                {name: value[row : row + 1] for name, value in columns.items()},
            )
            writer.write("telescope_end", {"telescope_id": _TELESCOPE_ID, "photons": 1.0})
            writer.write("event_end", {})
        writer.write("run_end", {})


def _read_weights(path, count):
    """Return the weight of each of the ``count`` input photons of a propagated stream.

    Photons are identified by the number of their event, which propagation preserves (the
    photon time is shifted by the light-travel delay). Photons without any transmission are
    removed by obdeect and get weight zero.
    """
    reader = import_module("obdeect.stream").Reader(str(path))
    result = np.zeros(count)
    row = None
    for record in reader:
        if record["type"] == "event":
            row = int(record["metadata"]["event_number"]) - 1
        elif record["type"] == "photons":
            if row is None or not 0 <= row < count:
                raise RuntimeError(f"Cannot identify the photons of {path}.")
            result[row] += float(np.sum(record["columns"]["w"], dtype=np.float64))
    return result


def atmospheric_transmission(
    request, wavelength, emission_altitude, sin_zenith, telescope_altitude, directory
):
    """Propagate one photon per case through the obdeect atmosphere stage.

    Parameters
    ----------
    request : AtmosphereRequest
        Atmosphere inputs with ``mode`` ``weighted``; its curvature selects flat or CURVED.
    wavelength, emission_altitude, sin_zenith : array-like
        Wavelength [nm], emission altitude [m] and sine of the zenith angle of each photon.
    telescope_altitude : float
        Telescope altitude [m].
    directory : pathlib.Path
        Directory of the photon stream files.

    Returns
    -------
    numpy.ndarray
        Transmission of each photon.

    Raises
    ------
    RuntimeError
        The propagation failed or its photons cannot be identified.
    """
    zeros = np.zeros(len(wavelength), dtype=np.float32)
    columns = {
        "x": zeros,
        "y": zeros,
        "cx": np.asarray(sin_zenith, dtype=np.float32),
        "cy": zeros,
        "t": zeros,
        "zem": np.asarray(emission_altitude, dtype=np.float32),
        "w": np.ones(len(wavelength), dtype=np.float32),
        "wavelength": np.asarray(wavelength, dtype=np.float32),
    }
    input_file = directory / f"photons-{request.curvature}.pst"
    output_file = directory / f"photons-{request.curvature}-propagated.pst"
    _write_stream(input_file, request, columns, telescope_altitude)
    command = propagation_command(request, input_file=input_file, output_file=output_file)
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"obdeect propagation failed: {completed.stderr.strip()}")
    weights = _read_weights(output_file, len(wavelength))
    input_file.unlink()
    output_file.unlink()
    return weights


def _traced_weight(tracer, angle, changes):
    """Return the summed weight of parallel photons of a star at an off-axis angle [deg]."""
    model = tracer.optical_model(0.0, _SEED, changes)
    theta = np.radians(angle)
    photons = model.star_photons(
        _TRACED_PHOTONS,
        seed=_SEED,
        towards_source=(np.sin(theta), 0.0, np.cos(theta)),
        wavelength_nm=_WAVELENGTH_NM,
    )
    return float(np.sum(model.trace(photons, seed=_SEED)["weight"]))


def telescope_transmission(telescope_model, off_axis_angle):
    """Telescope transmission of the obdeect ray tracing against off-axis angle.

    The same photons are traced with the model and with a unit ``telescope_transmission``; the
    ratio of the summed weights is the transmission that obdeect applies.

    Parameters
    ----------
    telescope_model : TelescopeModel
        Telescope model.
    off_axis_angle : array-like
        Off-axis angles [deg].

    Returns
    -------
    numpy.ndarray
        Transmission; NaN at angles where no photon reaches the focal surface.
    """
    tracer = create_shower_tracer(telescope_model, name="obdeect")
    unity = {_PARAMETER: [1.0, 0, 0.0, 0.0, 0.0, 0.0]}
    result = []
    for angle in np.asarray(off_axis_angle, dtype=float):
        reference = _traced_weight(tracer, angle, unity)
        result.append(_traced_weight(tracer, angle, None) / reference if reference > 0 else np.nan)
    return np.asarray(result)
