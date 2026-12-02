"""Convert CORSIKA IACT photons to streams and camera streams to sim_telarray input."""

import astropy.units as u

from simtools.corsika.corsika_config import corsika_telescope_ids
from simtools.model import mirrors
from simtools.simulation_software.programs import program_command

SOFTWARE = "obdeect"
#: Photon-stream id of a telescope = its CORSIKA IACT id + this offset (streams start at 1).
STREAM_TELESCOPE_ID_OFFSET = 1
FROM_CORSIKA_PROGRAM = "obdeect-stream-from-corsika"
TO_SIMTEL_PROGRAM = "obdeect-stream-to-simtel"
#: Efficiency factor that the ray tracing applies to traced photons, and sim_telarray must not
#: apply again: its setting is 1 in the sim_telarray configuration (``-C camera_transmission=1``).
CAMERA_TRANSMISSION = "camera_transmission"


def unity_factors(telescope_models, traced):
    """
    Return the factors that sim_telarray must not apply because the photons carry them.

    The obdeect ray tracing applies the constant camera transmission of each telescope when it
    traces the photons (efficiency status ``applied``). sim_telarray then runs with
    ``camera_transmission = 1``, which is one setting for all telescopes of the run: the
    telescopes must therefore share one value that differs from 1.

    Parameters
    ----------
    telescope_models : dict
        Telescope models by telescope name.
    traced : bool
        True if the photons are traced through the optics of the telescopes (obdeect_optics).

    Returns
    -------
    tuple of str
        ``("camera_transmission",)`` if the trace applies a camera transmission, else ``()``.

    Raises
    ------
    ValueError
        If the telescopes of a traced run do not share one camera transmission.
    """
    if not traced:
        return ()
    values = {
        float(telescope.get_parameter_value(CAMERA_TRANSMISSION))
        for telescope in telescope_models.values()
    }
    if len(values) > 1:
        raise ValueError(
            "The ray tracing applies one camera_transmission per sim_telarray run; the telescopes "
            f"have {sorted(values)}."
        )
    return (CAMERA_TRANSMISSION,) if values and values != {1.0} else ()


def from_corsika_command(input_file):
    """
    Return the command tokens converting a CORSIKA output file to a photon stream.

    Parameters
    ----------
    input_file : str or Path
        CORSIKA output file, or ``STDIN`` when reading a stream.

    Returns
    -------
    list of str
        Command tokens; the stream is written to stdout.
    """
    return [*program_command(SOFTWARE, FROM_CORSIKA_PROGRAM), str(input_file)]


def to_simtel_command(
    camera_map,
    input_file,
    allow_pending=(),
    scaled_factors=(),
    atmprof=None,
    bypass_optics=None,
    unity_factor_names=(),
):
    """
    Return the command tokens converting a camera-frame photon stream to sim_telarray input.

    Parameters
    ----------
    camera_map : str or Path
        Camera map file (see :func:`write_camera_map`).
    input_file : str or Path
        Photon stream file, or ``STDIN`` when reading a stream.
    allow_pending : iterable of str
        Efficiency factors pending upstream that sim_telarray does not apply.
    scaled_factors : iterable of str
        Efficiency factors whose sim_telarray table holds f/f_env.
    atmprof : str or Path, optional
        Atmospheric profile (atmprof text) written as ATMPROF before the events. Needed when the
        stream has no ATMPROF block of its own (e.g. light-source streams).
    bypass_optics : int, optional
        sim_telarray Bypass_Optics mode of the receiving run (1, 2 or 3), passed as
        ``--bypass-optics``. Required for camera-frame photons; None for ground-frame streams.
    unity_factor_names : iterable of str
        Factors applied upstream whose sim_telarray setting is 1 (see :func:`unity_factors`),
        passed as ``--unity-factor``.

    Returns
    -------
    list of str
        Command tokens; the converted stream is written to stdout.
    """
    command = [*program_command(SOFTWARE, TO_SIMTEL_PROGRAM), "--camera-map", str(camera_map)]
    if atmprof is not None:
        command.extend(["--atmprof", str(atmprof)])
    if bypass_optics is not None:
        command.extend(["--bypass-optics", str(bypass_optics)])
    for factor in allow_pending:
        command.extend(["--allow-pending", factor])
    for factor in scaled_factors:
        command.extend(["--scaled-factor", factor])
    for factor in unity_factor_names:
        command.extend(["--unity-factor", factor])
    command.append(str(input_file))
    return command


def write_camera_map(telescope_models, path):
    """
    Write the camera map of the telescopes of an array and return its file.

    Each line is ``telescope_id mirror_class camera_rotation_deg`` (mirror class 1 single, 2
    dual). The telescope id is the photon-stream id of the telescope: the CORSIKA IACT id plus
    ``STREAM_TELESCOPE_ID_OFFSET`` (obdeect streams number telescopes from 1; stream-to-simtel
    rejects ids below 1).

    Parameters
    ----------
    telescope_models : dict
        Telescope models keyed by array element name, in the order of the array.
    path : Path
        Camera map file.

    Returns
    -------
    Path
        The file written.
    """
    ids = corsika_telescope_ids(telescope_models)
    lines = []
    for name, telescope in telescope_models.items():
        # stream-to-simtel takes 1 (single mirror) or 2 (dual mirror)
        mirror_class = 2 if mirrors.is_dual_mirror(telescope) else 1
        rotation_deg = telescope.get_parameter_value_with_unit("camera_rotate").to_value(u.deg)
        lines.append(f"{ids[name] + STREAM_TELESCOPE_ID_OFFSET} {mirror_class} {rotation_deg}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
