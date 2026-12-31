"""Atmospheric and telescope transmission of one telescope with either simulation software.

``simtools-validate-transmission`` writes two tables for one telescope:

- ``atmospheric_transmission.ecsv``: transmission to the telescope platform (and through the
  path inside the telescope) against wavelength, emission altitude and zenith angle, for a
  flat and a CURVED atmosphere;
- ``telescope_transmission.ecsv``: telescope transmission against off-axis angle.

The column ``transmission`` is that of the selected software, ``reference`` the independent
expectation: the sim_telarray interpolation and formula, and the slant path through a
spherical atmosphere for obdeect with CURVED input. The sim_telarray backend evaluates the
sim_telarray expressions in simtools (no sim_telarray run), so both columns are equal.
"""

import dataclasses
import itertools
import logging
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from simtools.model.model_utils import initialize_simulation_models
from simtools.simtel import transmission as simtel
from simtools.simulation_software.atmosphere import (
    CURVATURE_CORSIKA,
    CURVATURE_NONE,
    build_atmosphere_request,
    write_obdeect_transmission,
)
from simtools.simulation_software.obdeect import transmission as obdeect

logger = logging.getLogger(__name__)

ATMOSPHERE_FILE = "atmospheric_transmission.ecsv"
TELESCOPE_FILE = "telescope_transmission.ecsv"
SIM_TELARRAY = "sim_telarray"
OBDEECT = "obdeect"
BACKENDS = (SIM_TELARRAY, OBDEECT)
FLAT = "flat"
CURVED = "curved"
#: Model of the CURVED atmosphere of each backend.
CURVED_MODELS = {SIM_TELARRAY: "plane_parallel", OBDEECT: "slant"}

WAVELENGTHS_NM = np.arange(250, 901, 10)
EMISSION_ALTITUDES_M = (3000.0, 4000.0, 6000.0, 8000.0, 10000.0, 15000.0, 20000.0)
ZENITH_ANGLES_DEG = (0.0, 20.0, 40.0, 55.0, 60.0, 65.0, 67.5)
OFF_AXIS_ANGLES_DEG = np.arange(0.0, 5.01, 0.5)


def validate_transmission(app_context):
    """Write the transmission tables of the telescope given by the application arguments.

    Parameters
    ----------
    app_context : ApplicationContext
        Application context with ``site``, ``telescope``, ``model_version`` and
        ``transmission_backend`` arguments.
    """
    args = app_context.args
    output = Path(app_context.paths.get_output_directory())
    telescope_model, site_model, _ = initialize_simulation_models(
        args.get("label"),
        args["model_version"],
        args["site"],
        args["telescope"],
        context=app_context,
    )
    backend = args["transmission_backend"]
    request = build_atmosphere_request(
        site_model, {telescope_model.name: telescope_model}, mode="weighted", directory=output
    )
    altitude = telescope_model.get_parameter_value_with_unit("array_element_position_utm")[2]
    meta = {
        "site": args["site"],
        "telescope": telescope_model.name,
        "model_version": str(telescope_model.model_version),
        "backend": backend,
        "curved_model": CURVED_MODELS[backend],
        "transmission_table": Path(request.transmission_file).name,
        "telescope_altitude_m": float(altitude.to_value(u.m)),
        "path_length_m": float(request.telescope_pathlen_m[1]),
    }
    atmosphere = atmosphere_table(backend, request, meta, output)
    atmosphere.write(output / ATMOSPHERE_FILE, format="ascii.ecsv", overwrite=True)
    telescope = telescope_table(backend, telescope_model, meta)
    telescope.write(output / TELESCOPE_FILE, format="ascii.ecsv", overwrite=True)
    logger.info(f"Transmission of {telescope_model.name} ({backend}) written to {output}")


def atmosphere_table(backend, request, meta, directory):
    """Return the atmospheric transmission of one telescope on the validation grid.

    Parameters
    ----------
    backend : str
        ``sim_telarray`` or ``obdeect``.
    request : AtmosphereRequest
        Atmosphere inputs of the telescope.
    meta : dict
        Table metadata with ``telescope_altitude_m`` and ``path_length_m``.
    directory : pathlib.Path
        Directory of intermediate files.

    Returns
    -------
    astropy.table.Table
        One row per curvature, wavelength, emission altitude and zenith angle.
    """
    wavelength, emission, zenith = (
        np.asarray(column)
        for column in zip(
            *itertools.product(WAVELENGTHS_NM, EMISSION_ALTITUDES_M, ZENITH_ANGLES_DEG),
            strict=True,
        )
    )
    table = simtel.read_transmission_table(request.transmission_file)
    altitude, path_length = meta["telescope_altitude_m"], meta["path_length_m"]
    # float32 direction cosines as in the photon stream
    sine = np.sin(np.radians(zenith)).astype(np.float32)
    cosine = np.sqrt(1.0 - sine.astype(float) ** 2)
    flat = simtel.atmospheric_transmission(
        table, wavelength, emission, cosine, altitude, path_length
    )
    values = {FLAT: (flat, flat), CURVED: (flat, flat)}
    if backend == OBDEECT:
        curved = _curved_reference(table, wavelength, emission, cosine, altitude, path_length)
        obdeect_table = write_obdeect_transmission(request.transmission_file, directory / "obdeect")
        for curvature, mode, reference in (
            (FLAT, CURVATURE_NONE, flat),
            (CURVED, CURVATURE_CORSIKA, curved),
        ):
            result = obdeect.atmospheric_transmission(
                dataclasses.replace(request, transmission_file=obdeect_table, curvature=mode),
                wavelength,
                emission,
                sine,
                altitude,
                directory,
            )
            values[curvature] = (result, reference)
    rows = wavelength.size
    return Table(
        {
            "curvature": np.repeat([FLAT, CURVED], rows),
            "wavelength": np.tile(wavelength, 2) * u.nm,
            "emission_altitude": np.tile(emission, 2) * u.m,
            "zenith_angle": np.tile(zenith, 2) * u.deg,
            "transmission": np.concatenate([values[FLAT][0], values[CURVED][0]]),
            "reference": np.concatenate([values[FLAT][1], values[CURVED][1]]),
        },
        meta=meta,
    )


def _curved_reference(table, wavelength, emission, cosine, altitude, path_length):
    """Return the CURVED slant-path expectation, one path per emission altitude and direction."""
    result = np.empty(wavelength.size)
    for emission_altitude, cos_zenith in set(zip(emission, cosine, strict=True)):
        selected = (emission == emission_altitude) & (cosine == cos_zenith)
        result[selected] = simtel.curved_atmospheric_transmission(
            table, wavelength[selected], emission_altitude, cos_zenith, altitude, path_length
        )
    return result


def telescope_table(backend, telescope_model, meta):
    """Return the telescope transmission against off-axis angle.

    Parameters
    ----------
    backend : str
        ``sim_telarray`` or ``obdeect``.
    telescope_model : TelescopeModel
        Telescope model.
    meta : dict
        Table metadata.

    Returns
    -------
    astropy.table.Table
        One row per off-axis angle.
    """
    camera_radius = telescope_model.get_parameter_value_with_unit("camera_body_diameter") / 2
    focal_length = telescope_model.get_parameter_value_with_unit("focal_length")
    reference = simtel.telescope_transmission(
        telescope_model.get_parameter_value("telescope_transmission"),
        OFF_AXIS_ANGLES_DEG,
        float((camera_radius / focal_length).to_value(u.dimensionless_unscaled)),
    )
    values = reference
    if backend == OBDEECT:
        values = obdeect.telescope_transmission(telescope_model, OFF_AXIS_ANGLES_DEG)
    return Table(
        {
            "off_axis_angle": OFF_AXIS_ANGLES_DEG * u.deg,
            "transmission": values,
            "reference": reference,
        },
        meta=meta,
    )
