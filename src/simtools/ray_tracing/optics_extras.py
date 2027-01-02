"""D68, photon arrival times and incidence angles of the optics field-angle scan.

The values come from the photons of the ray-tracing images. Arrival times are taken at the
camera entrance; the delay is the mean arrival time relative to the on-axis image, as the
time zero differs between ray-tracing backends. Focal-surface incidence angles are relative
to the optical axis. Incidence angles on the primary mirror, and for dual-mirror telescopes on
the secondary mirror (relative to the local surface normal), come from one additional
ray-tracing run per offset.
"""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.table import QTable

from simtools.io import science_products
from simtools.ray_tracing.backends import interface
from simtools.ray_tracing.backends.interface import StarImageRequest
from simtools.simtel import simtel_seeds

logger = logging.getLogger(__name__)

D68_FRACTION = 0.68
# Photons of the additional run for the mirror incidence angles (test mode: TEST_PHOTONS).
MIRROR_PHOTONS = 1_000_000
TEST_PHOTONS = 5000


def export(ray, telescope_model, site_model, label, app_context):
    """
    Write ``results/optics_extras_*.ecsv`` with one row per off-axis angle.

    Parameters
    ----------
    ray : RayTracing
        Analysed ray tracing with its images.
    telescope_model, site_model : TelescopeModel, SiteModel
        Telescope and site models.
    label : str
        Label of the output file.
    app_context : object
        Application context with ``args`` and ``paths`` attributes.

    Returns
    -------
    pathlib.Path
        Written table.

    Raises
    ------
    RuntimeError
        If an image holds no photon arrival times.
    """
    rows = _image_rows(ray.psf_images)
    mirrors = ("primary", "secondary")
    if telescope_model.get_parameter_value("mirror_class") != 2:
        mirrors = mirrors[:1]
    _add_mirror_angles(rows, mirrors, telescope_model, site_model, label, app_context)

    table = QTable(rows=rows)
    for name in table.colnames:
        table[name].unit = science_products.optics_extras_unit(name)
    output_file = (
        Path(app_context.paths.get_output_directory())
        / "results"
        / f"optics_extras_{telescope_model.site}_{telescope_model.name}_{label}.ecsv"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.write(output_file, format="ascii.ecsv", overwrite=True)
    logger.info(f"Optics arrival times, D68 and incidence angles: {output_file}")
    return output_file


def _image_rows(images):
    """Return the values of each image, keyed by column name."""
    rows = []
    for (off_x, off_y), image in images.items():
        if image.photon_time_ns is None:
            raise RuntimeError(f"No photon arrival times for offset ({off_x}, {off_y}) deg")
        rows.append(
            {
                "off_x": off_x,
                "off_y": off_y,
                "d68": image.get_psf(D68_FRACTION, "cm"),
                "time_rms": float(np.std(image.photon_time_ns)),
                "time_delay": float(np.mean(image.photon_time_ns)),
                "incidence_focal_mean": float(np.mean(image.photon_incidence_deg)),
                "incidence_focal_rms": float(np.std(image.photon_incidence_deg)),
            }
        )
    on_axis = next(
        (row["time_delay"] for row in rows if not (row["off_x"] or row["off_y"])), np.nan
    )
    for row in rows:
        row["time_delay"] -= on_axis
    return rows


def _add_mirror_angles(rows, mirrors, telescope_model, site_model, label, app_context):
    """Add mean and RMS of the incidence angles on the given mirrors to each row."""
    args = app_context.args
    backend = interface.get_backend(context=app_context)(
        telescope_model,
        site_model,
        label,
        args["zenith_angle"].to_value(u.deg),
        False,
        context=app_context,
    )
    # One instrument realization for all field angles.
    seeds = tuple(simtel_seeds.instance_seed_pairs(context=app_context))
    for index, row in enumerate(rows):
        request = StarImageRequest(
            off_axis_x=row["off_x"],
            off_axis_y=row["off_y"],
            source_distance_km=args["source_distance"].to_value(u.km),
            seeds=seeds,
            photons_per_instance=TEST_PHOTONS if args.get("test") else MIRROR_PHOTONS,
        )
        with TemporaryDirectory(dir=app_context.paths.get_output_directory()) as directory:
            data, _ = backend.incidence_angles(
                request, Path(directory), f"{label}_{index}", with_mirrors=True
            )
        for mirror in mirrors:
            angles = np.asarray(data[f"angle_incidence_{mirror}"], dtype=float)
            angles = angles[np.isfinite(angles)]
            row[f"incidence_{mirror}_mean"] = float(np.mean(angles))
            row[f"incidence_{mirror}_rms"] = float(np.std(angles))
