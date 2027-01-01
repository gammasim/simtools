"""Image parameters of the triggered telescopes of a gamma-ray production.

Both simulation chains write the true photo-electrons of each pixel to their EventIO output, so
the same analysis applies to sim_telarray and obdeect camera files. Night-sky background,
electronic noise and gains do not enter.
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from astropy.table import Table
from eventio import SimTelFile

from simtools.camera import image_parameters as ip
from simtools.io.science_products import IMAGE_PARAMETERS_FILE, IMAGE_PARAMETERS_PATH
from simtools.production_configuration.production_file_selection import (
    discover_manifests,
    filter_manifests,
    select_file_groups,
)
from simtools.sim_events.simtel_io_metadata import (
    get_sim_telarray_telescope_id_to_telescope_name_mapping,
)

_logger = logging.getLogger(__name__)

#: Manifest file types of the camera events (sim_telarray and obdeect chain).
EVENT_FILE_TYPES = ("sim_telarray", "eventio")
_INTEGER_COLUMNS = ("run", "event_id", "multiplicity", "n_pixels")
#: Per-shower quantities identifying the simulated shower (energy, height of first interaction
#: and core position); productions with the same seeds agree in all of them.
SHOWER_COLUMNS = ("energy", "h_first_int", "xcore", "ycore")
_FLOAT_COLUMNS = ("zenith", "azimuth", *SHOWER_COLUMNS, *ip.PARAMETERS)


def write_image_parameters(args):
    """Write one image-parameter table per telescope of a production.

    Parameters
    ----------
    args : dict
        Application arguments ``input_files`` or ``production_path`` (with ``select``,
        ``job_grid_file``, ``require_complete_runs``), ``telescopes``, ``picture_threshold``,
        ``boundary_threshold``, ``max_workers`` and ``output_path``.

    Returns
    -------
    list of pathlib.Path
        Written tables.

    Raises
    ------
    ValueError
        No matching production files, no triggered telescope image, or no image of a
        telescope survives the cleaning (for example, files without photo-electron lists).
    """
    jobs = _input_files(args)
    analyse = partial(
        analyse_file,
        telescopes=frozenset(args.get("telescopes") or ()),
        picture=args["picture_threshold"],
        boundary=args["boundary_threshold"],
    )
    rows = {}
    with ProcessPoolExecutor(max_workers=args.get("max_workers") or None) as executor:
        for result in executor.map(analyse, jobs):
            for telescope, columns in result.items():
                rows.setdefault(telescope, []).append(columns)
    if not rows:
        raise ValueError("No triggered telescope images in the selected production files.")
    empty = sorted(
        telescope
        for telescope, parts in rows.items()
        if not any(np.isfinite(part["size"]).any() for part in parts)
    )
    if empty:
        raise ValueError(
            f"No image survives the cleaning (photo-electron lists missing?): {', '.join(empty)}"
        )
    missing = sorted(set(args.get("telescopes") or ()) - set(rows))
    if missing:
        _logger.warning("No images of telescope(s): %s", ", ".join(missing))
    meta = {
        "picture_threshold_pe": args["picture_threshold"],
        "boundary_threshold_pe": args["boundary_threshold"],
        "neighbour_factor": ip.NEIGHBOUR_FACTOR,
        "units": "size: p.e.; width, length, distance, zenith, azimuth: deg; energy: TeV; "
        "h_first_int, xcore, ycore: m; time_gradient: ns/deg",
    }
    return [
        _write_table(Path(args["output_path"]) / telescope / IMAGE_PARAMETERS_FILE, parts, meta)
        for telescope, parts in sorted(rows.items())
    ]


def _input_files(args):
    """Return (file, zenith, azimuth, run number) of each selected camera-event file."""
    if args.get("input_files"):
        return [_file_job(path) for path in args["input_files"]]
    production_path = args["production_path"]
    selections = args.get("select")
    manifests = filter_manifests(discover_manifests(production_path), selections or [])
    if not manifests:
        raise ValueError(f"No matching production jobs in {production_path}.")
    listed = manifests[0].data.get("files", {})
    file_type = next((name for name in EVENT_FILE_TYPES if listed.get(name)), EVENT_FILE_TYPES[0])
    selection = select_file_groups(
        production_path,
        selections=selections,
        file_type=file_type,
        require_complete_runs=args.get("require_complete_runs", False),
        job_grid_file=args.get("job_grid_file"),
    )
    return [
        (
            file,
            _value(group.configuration["zenith_angle"]),
            _value(group.configuration["azimuth_angle"]),
            run_number,
        )
        for group in selection["groups"]
        for run_number, files in sorted(group.files_by_run_number.items())
        for file in files
    ]


def _file_job(path):
    """Return (file, zenith, azimuth, run number) from the header of a camera-event file."""
    with SimTelFile(str(path)) as stream:
        azimuth, altitude = (float(value) for value in stream.header["direction"])
        run_number = int(stream.header["run"])
    return (
        Path(path),
        round(90.0 - np.degrees(altitude), 3),
        round(np.degrees(azimuth) % 360, 3),
        run_number,
    )


def _value(quantity):
    """Return the value of a manifest quantity (in deg) or plain number."""
    return float(quantity["value"] if isinstance(quantity, dict) else quantity)


def analyse_file(job, telescopes, picture, boundary):
    """Analyse the triggered telescope images of one camera-event file.

    Parameters
    ----------
    job : tuple
        File path, zenith angle (deg), azimuth angle (deg) and run number.
    telescopes : set of str
        Telescopes to analyse; all if empty.
    picture, boundary : float
        Tail-cut thresholds in photo-electrons.

    Returns
    -------
    dict
        Column arrays by telescope name. Images removed by the cleaning have nan parameters.
    """
    path, zenith, azimuth, run_number = job
    names = get_sim_telarray_telescope_id_to_telescope_name_mapping(path)
    cameras, result = {}, {}
    with SimTelFile(str(path)) as stream:
        telescope_ids = [int(value) for value in stream.header["tel_id"]]
        for event in stream:
            # telescope_events also holds telescopes read out without having triggered
            triggered = [
                int(value) for value in event["trigger_information"]["triggered_telescopes"]
            ]
            shower = _shower(event)
            for telescope_id in triggered:
                name = names.get(telescope_id)
                if name is None or (telescopes and name not in telescopes):
                    continue
                if telescope_id not in cameras:
                    cameras[telescope_id] = _camera(stream.telescope_descriptions[telescope_id])
                # no list for NSB-only triggers with a handful of photo-electrons
                photoelectrons = (event.get("photoelectrons") or {}).get(
                    telescope_ids.index(telescope_id)
                )
                parameters = _analyse_image(
                    photoelectrons, cameras[telescope_id], picture, boundary
                )
                _append(
                    result,
                    name,
                    {
                        "run": run_number,
                        "event_id": event["event_id"],
                        "multiplicity": len(triggered),
                        "n_pixels": 0,
                        "zenith": zenith,
                        "azimuth": azimuth,
                        **shower,
                        **dict.fromkeys(ip.PARAMETERS, np.nan),
                        **(parameters or {}),
                    },
                )
    return {name: _as_arrays(columns) for name, columns in result.items()}


def _shower(event):
    """Return the quantities identifying the simulated shower of an event."""
    shower, array_event = event["mc_shower"], event.get("mc_event") or {}
    return {
        "energy": shower["energy"],
        "h_first_int": shower.get("h_first_int", np.nan),
        "xcore": array_event.get("xcore", np.nan),
        "ycore": array_event.get("ycore", np.nan),
    }


def _as_arrays(columns):
    """Return the columns of one telescope as compact arrays."""
    return {
        key: np.asarray(column, dtype=np.int64 if key in _INTEGER_COLUMNS else np.float32)
        for key, column in columns.items()
    }


def _append(result, telescope, values):
    """Append the values of one image to the columns of its telescope."""
    columns = result.setdefault(
        telescope, {key: [] for key in (*_INTEGER_COLUMNS, *_FLOAT_COLUMNS)}
    )
    for key, column in columns.items():
        column.append(values[key])


def _camera(description):
    """Return pixel positions (deg) and neighbour indices of a telescope."""
    settings = description["camera_settings"]
    focal_length = float(settings["focal_length"])
    x, y = (
        np.degrees(np.arctan(np.asarray(settings[key], dtype=float) / focal_length))
        for key in ("pixel_x", "pixel_y")
    )
    return x, y, ip.neighbour_indices(x, y)


def _analyse_image(photoelectrons, camera, picture, boundary):
    """Return the parameters of one photo-electron list, None if nothing survives cleaning."""
    if photoelectrons is None:
        return None
    x, y, neighbours = camera
    pixels = np.asarray(photoelectrons["pixel_id"], dtype=np.int64)
    valid = (pixels >= 0) & (pixels < x.size)
    pixels = pixels[valid]
    counts = np.bincount(pixels, minlength=x.size)
    sums = np.bincount(
        pixels, weights=np.asarray(photoelectrons["time"], dtype=float)[valid], minlength=x.size
    )
    times = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return ip.image_parameters(counts, times, x, y, neighbours, picture, boundary)


def _write_table(path, parts, meta):
    """Write the concatenated columns of one telescope."""
    table = Table(meta=meta)
    for key in (*_INTEGER_COLUMNS, *_FLOAT_COLUMNS):
        table[key] = np.concatenate([part[key] for part in parts])
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(
        path,
        format="hdf5",
        path=IMAGE_PARAMETERS_PATH,
        overwrite=True,
        serialize_meta=True,
        compression=True,
    )
    return path
