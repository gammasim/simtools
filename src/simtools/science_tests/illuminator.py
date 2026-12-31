"""Summarize the camera images of an illuminator simulation.

The photoelectrons per pixel of each event of a sim_telarray output give the total number of
photoelectrons, the image centroid and the image length and width (square roots of the
eigenvalues of the second moments). The values are means over events with the standard error
from the event-to-event scatter. Positions are in camera coordinates.
"""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import QTable
from eventio import SimTelFile

from simtools.data_model.metadata_collector import write_sidecar_metadata

SUMMARY_FILE = "illuminator_summary.ecsv"
PIXEL_FILE = "illuminator_pixels.ecsv"
QUANTITIES = ("pe_total", "centroid_x", "centroid_y", "length", "width")


def find_output(output_path, light_source, telescope):
    """Return the one sim_telarray output of an illuminator-telescope pair.

    Parameters
    ----------
    output_path : str or pathlib.Path
        Output path of ``simtools-simulate-illuminator``.
    light_source : str
        Illuminator name.
    telescope : str
        Telescope name.

    Returns
    -------
    pathlib.Path
        sim_telarray output file.

    Raises
    ------
    ValueError
        No or several output files (for example, one per wavelength).
    """
    pattern = f"illuminator_*_{light_source}_*_{telescope}_*.simtel.zst"
    files = sorted((Path(output_path) / "sim_telarray").glob(pattern))
    if len(files) != 1:
        raise ValueError(
            f"Expected one output matching {pattern} in {output_path}, found {len(files)}. "
            "Simulate one wavelength into an empty output path."
        )
    return files[0]


def read_images(simtel_file):
    """Read the camera geometry and the photoelectrons of each event.

    Parameters
    ----------
    simtel_file : str or pathlib.Path
        sim_telarray output of one telescope.

    Returns
    -------
    tuple
        Pixel x and y positions (m) and photoelectrons as array (events, pixels).

    Raises
    ------
    ValueError
        The file has fewer than two events with photoelectrons.
    """
    images, camera = [], None
    with SimTelFile(str(simtel_file), skip_non_triggered=False) as stream:
        for event in stream:
            photoelectrons = list(event.get("photoelectrons", {}).values())
            if photoelectrons:
                images.append(np.asarray(photoelectrons[0]["photoelectrons"], dtype=float))
                if camera is None:
                    camera = next(iter(stream.telescope_descriptions.values()))["camera_settings"]
    images = [image for image in images if image.sum() > 0]
    if len(images) < 2:
        raise ValueError(f"Fewer than two events with photoelectrons in {simtel_file}.")
    return (
        np.asarray(camera["pixel_x"], dtype=float),
        np.asarray(camera["pixel_y"], dtype=float),
        np.vstack(images),
    )


def image_moments(x, y, images):
    """Return total, centroid x, centroid y, length and width of each image (events, 5)."""
    total = images.sum(axis=1)
    centroid_x = images @ x / total
    centroid_y = images @ y / total
    dx = x[np.newaxis, :] - centroid_x[:, np.newaxis]
    dy = y[np.newaxis, :] - centroid_y[:, np.newaxis]
    covariance = np.empty((len(total), 2, 2))
    covariance[:, 0, 0] = np.sum(images * dx**2, axis=1) / total
    covariance[:, 1, 1] = np.sum(images * dy**2, axis=1) / total
    covariance[:, 0, 1] = covariance[:, 1, 0] = np.sum(images * dx * dy, axis=1) / total
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
    return np.column_stack(
        [total, centroid_x, centroid_y, np.sqrt(eigenvalues[:, 1]), np.sqrt(eigenvalues[:, 0])]
    )


def pixel_pitch(x, y):
    """Return the median distance of a pixel to its nearest neighbor."""
    distance = np.hypot(x[:, np.newaxis] - x, y[:, np.newaxis] - y)
    np.fill_diagonal(distance, np.inf)
    return float(np.median(distance.min(axis=1)))


def _mean_and_error(values):
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))


def image_tables(x, y, images, meta):
    """Return the image summary and the per-pixel table of a set of images.

    Parameters
    ----------
    x, y : numpy.ndarray
        Pixel positions (m).
    images : numpy.ndarray
        Photoelectrons as array (events, pixels).
    meta : dict
        Metadata of both tables.

    Returns
    -------
    tuple of astropy.table.QTable
        Summary (one row per quantity; positions and sizes in cm) and pixel table with the mean
        photoelectrons and the mean share of the image of each pixel.
    """
    meta = dict(meta, events=len(images), pixel_pitch_cm=100.0 * pixel_pitch(x, y))
    mean, error = _mean_and_error(image_moments(x, y, images))
    scale = np.array([1.0, 100.0, 100.0, 100.0, 100.0])
    summary = QTable(
        {
            "quantity": list(QUANTITIES),
            "mean": mean * scale,
            "error": error * scale,
            "unit": ["pe", "cm", "cm", "cm", "cm"],
        },
        meta=meta,
    )
    pe, pe_error = _mean_and_error(images)
    share, share_error = _mean_and_error(images / images.sum(axis=1, keepdims=True))
    pixels = QTable(
        {
            "pixel_id": np.arange(len(x)),
            "x": x * u.m,
            "y": y * u.m,
            "pe": pe,
            "pe_error": pe_error,
            "share": share,
            "share_error": share_error,
        },
        meta=meta,
    )
    return summary, pixels


def write_image_summary(context):
    """Write the image summary and pixel table of a simulated illuminator-telescope pair.

    Parameters
    ----------
    context : RunContext
        Application context of ``simtools-simulate-illuminator`` in single-pair mode.
    """
    args = context.args
    output_path = context.paths.get_output_directory()
    light_source, telescope = args["light_source"], args["telescope"]
    simtel_file = find_output(output_path, light_source, telescope)
    x, y, images = read_images(simtel_file)
    meta = {
        "telescope": telescope,
        "light_source": light_source,
        "simulation_software": list(args.get("simulation_software") or []),
    }
    for table, name in zip(
        image_tables(x, y, images, meta), (SUMMARY_FILE, PIXEL_FILE), strict=True
    ):
        table.write(output_path / name, format="ascii.ecsv", overwrite=True)
        write_sidecar_metadata(output_path / name, context=context)
