"""Build obdeect flasher and illuminator commands from light-source requests."""

import json
from pathlib import Path

import numpy as np

from simtools.simulation.light_source_profiles import (
    angular_profile,
    pulse_profile,
    spectrum_profile,
)
from simtools.simulation_software.obdeect.streams import SOFTWARE
from simtools.simulation_software.programs import program_command


def _number(value):
    """Return a number as command text."""
    return format(float(value), ".10g")


def _numbers(values, scale=1.0):
    """Return comma-separated numbers as command text."""
    return ",".join(_number(float(value) * scale) for value in values)


def _table_argument(path, columns, header):
    """Write a two-column table (comment header, one row per node) as a table argument."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack(columns), header=header, fmt="%.10g")
    return f"table:{path}"


def _output_arguments(output):
    """Return the output option (none: the program writes to stdout)."""
    return [] if output is None else ["-o", str(output)]


def _program(executable):
    """Return the obdeect program command (default: the program of the program catalog)."""
    return [executable] if executable else program_command(SOFTWARE, SOFTWARE)


def _angular_argument(request, work_directory, file_token):
    """Return the angular profile option of a request (isotropic or a profile table)."""
    if request.angular.shape.lower() == "isotropic":
        return "isotropic"
    angular = angular_profile(request.angular.shape, request.angular.width_deg)
    return _table_argument(
        Path(work_directory) / f"light_source_angular_distribution{file_token}.dat",
        angular,
        "angle [deg], relative intensity",
    )


def _pulse_argument(request, work_directory, file_token):
    """Return the pulse option of a request (instantaneous or a profile table)."""
    pulse = pulse_profile(request.pulse.shape, request.pulse.width_ns, request.pulse.decay_ns)
    if pulse is None:
        return "fixed:time_ns=0"
    return _table_argument(
        Path(work_directory) / f"light_source_pulse_shape{file_token}.dat",
        pulse,
        "time [ns], relative rate",
    )


def _spectrum_argument(request, work_directory, file_token):
    """Return the spectrum option of a flasher request (one wavelength or a Gaussian line)."""
    spectrum = spectrum_profile(request.wavelength_nm, request.wavelength_fwhm_nm)
    if spectrum is None:
        return f"fixed:wavelength_nm={_number(request.wavelength_nm)}"
    return _table_argument(
        Path(work_directory) / f"light_source_spectrum{file_token}.dat",
        spectrum,
        "wavelength [nm], relative intensity",
    )


def _profile_arguments(request, work_directory, file_token):
    """Return the common light-source profile and observation level arguments."""
    return [
        "--pulse",
        _pulse_argument(request, work_directory, file_token),
        "--angular",
        _angular_argument(request, work_directory, file_token),
        "--observation-level",
        _number(request.observation_level_m),
    ]


def flasher_command(
    request,
    work_directory,
    output=None,
    file_token="",
    executable=None,
):
    """
    Return the command arguments that make the photons of a flasher request.

    The command is ``obdeect sources run flasher`` for a flasher in front of the camera (type
    ``dish``) in the telescope frame: the photons start at the flasher, aimed at the camera disk,
    and the obdeect optics stage traces them to the camera. Profile tables are written to
    ``work_directory``.

    Parameters
    ----------
    request : FlasherRequest
        Flasher request.
    work_directory : str or Path
        Directory for the profile tables.
    output : str or Path, optional
        Output file; without it the program writes the photon stream to stdout.
    file_token : str
        Suffix of the table file names.
    executable : str, optional
        obdeect program (default: the obdeect program of the program catalog).

    Returns
    -------
    list of str
        Command arguments.
    """
    emission_altitude = (
        []
        if request.emission_altitude_m is None
        else [f"--emission-altitude={_number(request.emission_altitude_m)}"]
    )
    return [
        *_program(executable),
        "sources",
        "run",
        "flasher",
        "--type",
        "dish",
        "--frame",
        "telescope",
        "--run-number",
        str(request.run_number),
        "--events",
        *map(str, request.events),
        "--photons",
        *map(str, request.photons),
        f"--position={_numbers(request.position_m)}",
        f"--camera-z={_number(request.camera_z_m)}",
        f"--camera-radius={_number(request.camera_radius_m)}",
        "--spectrum",
        _spectrum_argument(request, work_directory, file_token),
        *_profile_arguments(request, work_directory, file_token),
        *emission_altitude,
        "--seed",
        str(request.seed),
        *_output_arguments(output),
    ]


def _horizontal_target_overrides(request):
    """Aim at the telescope when a source lies in its horizontal plane."""
    offset = np.asarray(request.position_m, dtype=float) - request.telescope_position_m
    distance = float(np.linalg.norm(offset))
    if offset[2] != 0 or distance <= request.telescope_radius_m:
        return []
    if request.angular.shape.lower() == "isotropic":
        return []
    target = {
        "kind": "disc",
        "centre_m": [float(value) for value in request.telescope_position_m],
        "normal": (offset / distance).tolist(),
        "radius_m": float(request.telescope_radius_m),
    }
    value = json.dumps(target, separators=(",", ":"))
    return [
        argument
        for index in range(len(request.photons))
        for argument in ("--set", f"events[{index}].emissions[0].target={value}")
    ]


def illuminator_command(
    request,
    work_directory,
    output=None,
    file_token="",
    executable=None,
):
    """
    Return the command arguments that make the photons of an illuminator request.

    Profile tables are written to ``work_directory``.

    Parameters
    ----------
    request : IlluminatorRequest
        Illuminator request.
    work_directory : str or Path
        Directory for the profile tables.
    output : str or Path, optional
        Output file; without it the program writes the photon stream to stdout.
    file_token : str
        Suffix of the table file names.
    executable : str, optional
        obdeect program (default: the obdeect program of the program catalog).

    Returns
    -------
    list of str
        Command arguments.
    """
    telescope = (*request.telescope_position_m, request.telescope_radius_m)
    return [
        *_program(executable),
        "sources",
        "run",
        "point-source",
        "--run-number",
        str(request.run_number),
        "--events",
        str(request.events),
        f"--position={_numbers(request.position_m)}",
        f"--direction={_numbers(request.pointing)}",
        "--photons",
        *(str(n) for n in request.photons),
        "--bunch-size",
        _number(request.bunch_size),
        "--spectrum",
        f"fixed:wavelength_nm={_number(request.wavelength_nm)}",
        *_profile_arguments(request, work_directory, file_token),
        f"--telescope={_numbers(telescope)}",
        "--seed",
        str(request.seed),
        *_horizontal_target_overrides(request),
        *_output_arguments(output),
    ]
