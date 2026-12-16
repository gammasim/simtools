"""Commands for converting CORSIKA and camera photon streams."""

from importlib import import_module

from simtools.simulation_software.programs import program_command

SOFTWARE = "obdeect"
STREAM_TELESCOPE_ID_OFFSET = 1
FROM_CORSIKA_PROGRAM = "obdeect-stream-from-corsika"
TO_SIMTEL_PROGRAM = "obdeect-stream-to-simtel"
CAMERA_TRANSMISSION = "camera_transmission"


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
    return import_module("simtools.simulation_software.obdeect.simtel").unity_factors(
        telescope_models, traced
    )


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
    return import_module("simtools.simulation_software.obdeect.simtel").to_simtel_command(
        camera_map,
        input_file,
        allow_pending,
        scaled_factors,
        atmprof,
        bypass_optics,
        unity_factor_names,
    )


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
    return import_module("simtools.simulation_software.obdeect.simtel").write_camera_map(
        telescope_models, path
    )
