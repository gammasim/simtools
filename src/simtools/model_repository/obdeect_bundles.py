"""Resolved model bundles of telescopes, the inputs of the obdeect backends.

simtools writes the telescope, site and global bundles of one telescope model (repository and
overrides of that model); obdeect reads them. Bundles are written to a directory of the caller;
obdeect's camera model and optical model are built from them.
"""

from pathlib import Path

import astropy.units as u

from simtools.model_repository import source
from simtools.model_repository.bundle import Bundle

TELESCOPE_BOUNDING_SPHERE = "telescope.optics.bounding_sphere"


def write_telescope_bundles(model_version, telescope, directory, *, model=None):
    """
    Write the bundles of one telescope into a new directory.

    With ``model``, the bundles are the in-memory bundles of that model (its repository and
    its overrides), so obdeect inputs and the sim_telarray configuration come from the same
    model. Without it, the canonical bundles are written from the environment repository.

    Parameters
    ----------
    model_version : str
        Simulation model version.
    telescope : str
        Telescope name (instrument of the canonical model).
    directory : str or Path
        New directory (created); the bundles are written to ``directory/<instrument name>``
        (telescope, site and ``global``).
    model : TelescopeModel, optional
        Telescope model whose bundles are written; its name and model version must match.

    Returns
    -------
    tuple of Path
        Telescope bundle and site bundle (OBS-North or OBS-South).

    Raises
    ------
    ValueError
        If ``model`` is not the telescope and model version given.
    """
    if model is None:
        paths = source.repository_from_environment().write_telescope_bundles(
            str(model_version), str(telescope), Path(directory)
        )
        return paths["telescope"], paths["site"]
    if model.name != str(telescope) or str(model.model_version) != str(model_version):
        raise ValueError(
            f"Model {model.name} ({model.model_version}) does not match the requested "
            f"telescope {telescope} ({model_version})."
        )
    bundles = model.bundles
    directory = Path(directory)
    telescope_path = bundles["instrument"].write(directory / bundles["instrument"].instrument)
    site_path = bundles["site"].write(directory / bundles["site"].instrument)
    bundles["global"].write(directory / bundles["global"].instrument)
    return telescope_path, site_path


def telescope_bounding_sphere_m(telescope_bundle):
    """Return the bounding-sphere radius of the telescope optics (m) from a telescope bundle."""
    bundle = Bundle.from_directory(telescope_bundle)
    radius = bundle.value(TELESCOPE_BOUNDING_SPHERE)
    return float(u.Quantity(radius["value"], radius["unit"]).to_value(u.m))
