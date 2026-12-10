"""Resolved model bundles of telescopes, the inputs of the obdeect backends.

simtools writes the telescope, site and global bundles of one instrument from the configured
model repository; obdeect reads them. Bundles are written to a directory of the caller;
obdeect's camera model and optical model are built from them.
"""

import json
from pathlib import Path

import astropy.units as u

from simtools.model_repository import source

SITE_NSB_SCALING = "conditions.night_sky.scaling"
TELESCOPE_BOUNDING_SPHERE = "telescope.optics.bounding_sphere"


def write_telescope_bundles(model_version, telescope, directory):
    """
    Write the bundles of one telescope into a new directory.

    Parameters
    ----------
    model_version : str
        Simulation model version.
    telescope : str
        Telescope name (instrument of the canonical model).
    directory : str or Path
        New directory (created); the bundles are written to ``directory/<instrument name>``
        (telescope, site and ``global``).

    Returns
    -------
    tuple of Path
        Telescope bundle and site bundle (OBS-North or OBS-South).
    """
    paths = source.repository_from_environment().write_telescope_bundles(
        str(model_version), str(telescope), Path(directory)
    )
    return paths["telescope"], paths["site"]


def site_nsb_scaling(site_bundle):
    """Return the night-sky scaling factor (``conditions.night_sky.scaling``) of a site bundle."""
    document = json.loads((Path(site_bundle) / "model.json").read_text(encoding="utf-8"))
    return float(document["parameters"][SITE_NSB_SCALING]["value"]["value"])


def telescope_bounding_sphere_m(telescope_bundle):
    """Return the bounding-sphere radius of the telescope optics (m) from a telescope bundle."""
    document = json.loads((Path(telescope_bundle) / "model.json").read_text(encoding="utf-8"))
    radius = document["parameters"][TELESCOPE_BOUNDING_SPHERE]["value"]
    return float(u.Quantity(radius["value"], radius["unit"]).to_value(u.m))
