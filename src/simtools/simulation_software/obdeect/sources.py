"""Build obdeect flasher and illuminator commands from light-source requests."""

import json
import sys
from pathlib import Path

import numpy as np

from simtools.simulation.light_source_profiles import angular_profile, pulse_profile
from simtools.simulation_software.light_sources import request_to_json
from simtools.simulation_software.obdeect.streams import SOFTWARE
from simtools.simulation_software.programs import program_command

FLASHER_MODULE = "simtools.simulation_software.flasher_stream"


def _number(value):
    """Return a number as command text."""
    return format(float(value), ".10g")


def _numbers(values, scale=1.0):
    """Return comma-separated numbers as command text."""
    return ",".join(_number(float(value) * scale) for value in values)


def _write_table(path, columns, header):
    """Write a two-column table (comment header, one row per node) and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack(columns), header=header, fmt="%.10g")
    return path


def _output_tokens(output):
    """Return the output option (none: the program writes to stdout)."""
    return [] if output is None else ["-o", str(output)]


def flasher_command(
    request,
    work_directory,
    output=None,
    file_token="",
    executable=None,
    simulation_models_path=None,
):
    """
    Return the command tokens that make the photons of a flasher request.

    The command runs ``simtools.simulation_software.flasher_stream``, which traces the light of
    the flasher to the camera plane (obscurers of the telescope tested, mirrors bypassed).

    Parameters
    ----------
    request : FlasherRequest
        Flasher request; it is written to ``work_directory``.
    work_directory : str or Path
        Directory of the request file and the exported model files.
    output : str or Path, optional
        Output file; without it the program writes the photon stream to stdout.
    file_token : str
        Suffix of the request file name.
    executable : str, optional
        Python interpreter (default: the running one).
    simulation_models_path : str or Path, optional
        Simulation models root of the run. The subprocess reads the telescope model from it
        (without it the subprocess has no model source).

    Returns
    -------
    list of str
        Command tokens.
    """
    request_file = request_to_json(
        request, Path(work_directory) / f"light_source_request{file_token}.json"
    )
    models = (
        []
        if simulation_models_path is None
        else ["--simulation-models-path", str(simulation_models_path)]
    )
    return [
        executable or sys.executable,
        "-m",
        FLASHER_MODULE,
        "--request",
        str(request_file),
        "--output-path",
        str(work_directory),
        *models,
        *(["--output", str(output)] if output is not None else []),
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
        token
        for index in range(len(request.photons))
        for token in ("--set", f"events[{index}].emissions[0].target={value}")
    ]


def illuminator_command(
    request,
    work_directory,
    output=None,
    file_token="",
    executable=None,
    simulation_models_path=None,
):
    """
    Return the command tokens that make the photons of an illuminator request.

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
    simulation_models_path : str or Path, optional
        Not used: the illuminator needs no model files (same signature as the flasher).

    Returns
    -------
    list of str
        Command tokens.
    """
    del simulation_models_path
    program = [executable] if executable else program_command(SOFTWARE, SOFTWARE)
    if request.angular.shape.lower() == "isotropic":
        angular_token = "isotropic"
    else:
        angular = angular_profile(request.angular.shape, request.angular.width_deg)
        angular_file = Path(work_directory) / f"light_source_angular_distribution{file_token}.dat"
        _write_table(angular_file, angular, "angle [deg], relative intensity")
        angular_token = f"table:{angular_file}"
    pulse = pulse_profile(request.pulse.shape, request.pulse.width_ns, request.pulse.decay_ns)
    pulse_token = "fixed:time_ns=0"
    if pulse is not None:
        pulse_file = Path(work_directory) / f"light_source_pulse_shape{file_token}.dat"
        _write_table(pulse_file, pulse, "time [ns], relative rate")
        pulse_token = f"table:{pulse_file}"
    telescope = (*request.telescope_position_m, request.telescope_radius_m)
    return [
        *program,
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
        "--pulse",
        pulse_token,
        "--angular",
        angular_token,
        "--observation-level",
        _number(request.observation_level_m),
        f"--telescope={_numbers(telescope)}",
        "--seed",
        str(request.seed),
        *_horizontal_target_overrides(request),
        *_output_tokens(output),
    ]
