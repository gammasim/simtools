"""Telescope optics of the simulation chain: the request of one telescope.

An :class:`OpticsRequest` describes what is traced for one telescope of an array model: the model
it is built from, the pointing, the seeds and the telescope transmission mode. It does not depend
on a program. The program modules (e.g. ``simtools.simulation_software.obdeect.optics``) write
the optical model file and the command line that traces a photon stream (ground or telescope
frame) through the optics to camera-frame photons.

Frames: the ground frame is the horizontal plane through the telescope sphere centre (x north,
y west, z up); the pointing is the telescope zenith and azimuth in that frame. The camera frame is
the position on the camera entrance, the direction and the time of the photons. The tracing moves
ground-frame photons to an input plane above the incoming obscurers by itself.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from simtools.model import mirrors
from simtools.utils.run_seeds import RunSeeds, derive_seed, record_seed, seed_of_run

#: Prefix of the seed string of a seed file, see ``SimtelSeeds``.
SEED_FILE_PREFIX = "file-by-run:"


@dataclass(frozen=True)
class OpticsRequest:
    """
    Optics job of one telescope of one array model.

    Parameters
    ----------
    telescope_type : str
        Telescope type (model name, e.g. ``LSTN-design``).
    telescope_name : str
        Array element name of the telescope.
    telescope_id : int
        Telescope id in the photon stream.
    model_version : str
        Model version.
    site : str
        Site (``North`` or ``South``).
    dual_mirror : bool
        Whether the telescope has two mirrors.
    zenith_deg, azimuth_deg : float
        Telescope pointing [deg] in the array frame (x north, y west).
    instrument_seed : int
        Seed of the random instrument (mirror errors) of this telescope.
    tracing_seed : int
        Seed of the random draws of the photon tracing.
    telescope_transmission : str
        Only ``full`` (the telescope transmission is applied completely).
    camera_window : str
        Trace the configured window shape ("sphere") or use the filter table ("flat").
    threads : int
        Tracing threads (0 uses all cores).
    """

    telescope_type: str
    telescope_name: str
    telescope_id: int
    model_version: str
    site: str
    dual_mirror: bool
    zenith_deg: float
    azimuth_deg: float
    instrument_seed: int
    tracing_seed: int
    telescope_transmission: str = "full"
    threads: int = 1
    camera_window: str = "sphere"

    def __post_init__(self):
        """Check the request."""
        if self.telescope_id < 0:
            raise ValueError("The telescope id of an optics request must not be negative.")
        if not 0.0 <= self.zenith_deg < 90.0:
            raise ValueError(f"Telescope zenith angle {self.zenith_deg} deg must lie in [0, 90).")
        if min(self.instrument_seed, self.tracing_seed) < 0:
            raise ValueError("Seeds of the optics must not be negative.")
        if self.threads < 0:
            raise ValueError("Threads of the optics must not be negative.")

    @property
    def model_file_name(self):
        """Name of the optical model file of this request (telescope, version, pointing, seed)."""
        suffix = "_flat" if self.camera_window == "flat" else ""
        return (
            f"optical_model_{self.telescope_name}_{self.model_version}"
            f"_zen{self.zenith_deg:g}_seed{self.instrument_seed}{suffix}.json"
        )


def seeds_of(sim_telarray_seed):
    """
    Return the instrument seed and the tracing seed of the sim_telarray seeds.

    The seeds are read from the seed string ("instrument seed,simulation seed"). For a seed file
    ("file-by-run:..."), the instrument seed is taken from the seed object and the simulation seed
    is the tracing seed.

    Parameters
    ----------
    sim_telarray_seed : SimtelSeeds
        Seeds of the sim_telarray simulations.

    Returns
    -------
    tuple of int
        Instrument seed and tracing seed.
    """
    seeds = RunSeeds.from_configuration(sim_telarray_seed)
    return seeds.instrument, seeds.simulation


def optics_requests(
    array_model,
    simulation_parameters,
    telescope_ids,
    *,
    stream_id_offset=0,
    telescope_transmission="full",
    threads=1,
    camera_window="sphere",
):
    """
    Return the optics requests of an array model, one per telescope.

    Each telescope has its own random instrument: its instrument seed is derived from the
    instrument seed and the telescope id, as in the shower route.

    Parameters
    ----------
    array_model : ArrayModel
        Telescope and site models, and the seeds.
    simulation_parameters : SimulationParameters
        Provides the telescope pointing.
    telescope_ids : dict
        IACT telescope id (position in the CORSIKA telescope list) of each array element name.
    stream_id_offset : int
        Added to the IACT telescope id to give the telescope id in the photon stream.
    telescope_transmission : str
        Telescope transmission mode.
    camera_window : str
        Trace the configured window shape ("sphere") or use the filter table ("flat").
    threads : int
        Tracing threads of each request.

    Returns
    -------
    list of OpticsRequest
        One request per telescope, in the order of the array.
    """
    instrument_seed = array_model.run_seeds.instrument
    tracing_seed = array_model.run_seeds.simulation
    return [
        OpticsRequest(
            telescope_type=telescope.name,
            telescope_name=name,
            telescope_id=int(telescope_ids[name]) + stream_id_offset,
            model_version=array_model.model_version,
            site=array_model.site,
            dual_mirror=mirrors.is_dual_mirror(telescope),
            zenith_deg=float(simulation_parameters.zenith_angle),
            azimuth_deg=float(simulation_parameters.azimuth_angle),
            instrument_seed=derive_seed(
                instrument_seed, f"telescope:{int(telescope_ids[name]) + stream_id_offset}"
            ),
            tracing_seed=tracing_seed,
            telescope_transmission=telescope_transmission,
            threads=threads,
            camera_window=camera_window,
        )
        for name, telescope in array_model.telescope_models.items()
    ]


def requests_of_run(requests, run_number, seed_file=None):
    """
    Return the optics requests of one run.

    The tracing seed of the run is derived from the simulation seed and the run number. Without a
    seed file, each telescope keeps the instrument seed of the array. With a seed file, the
    instrument seed of the run is the entry of the file for the run, and each telescope's
    instrument seed is derived from it.

    Parameters
    ----------
    requests : iterable of OpticsRequest
        Optics requests of an array model (seeds of the array, not of a run).
    run_number : int
        Run number.
    seed_file : pathlib.Path or None
        Instrument seed file of the array (``RunSeeds.run_file``).

    Returns
    -------
    list of OpticsRequest
        Requests of the run, in the same order.
    """
    run_instrument = seed_of_run(seed_file, run_number) if seed_file is not None else None
    result = []
    for request in requests:
        role = f"telescope:{request.telescope_id}"
        if run_instrument is None:
            instrument_seed = request.instrument_seed
            record_seed(role, instrument_seed)
        else:
            instrument_seed = derive_seed(run_instrument, role)
        result.append(
            replace(
                request,
                instrument_seed=instrument_seed,
                tracing_seed=derive_seed(request.tracing_seed, "optics", run_number),
            )
        )
    return result


def write_telescope_map(requests, path):
    """
    Write the telescopes of the optics requests as a JSON file (documentation of the job).

    Parameters
    ----------
    requests : iterable of OpticsRequest
        Optics requests of an array model.
    path : Path
        Output file.

    Returns
    -------
    Path
        The file written.
    """
    entries = {
        str(request.telescope_id): {
            "name": request.telescope_name,
            "model": request.telescope_type,
            "model_version": request.model_version,
            "site": request.site,
            "dual_mirror": request.dual_mirror,
            "theta_deg": request.zenith_deg,
            "phi_deg": request.azimuth_deg,
        }
        for request in requests
    }
    path = Path(path)
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return path
