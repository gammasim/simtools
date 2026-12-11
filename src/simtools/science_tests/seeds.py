"""Derive reproducible simulation seeds for science-test grid points.

Seeds depend only on the base seed, the grid point identifier and the run index. They are
computed with SHA-256 rather than Python's ``hash()``, which is randomised per process.
"""

import hashlib
import itertools

from simtools.constants import CORSIKA_MAX_SEED

SEED_MIN = 1
SEED_MAX = 2**31 - 1
N_CORSIKA_SEEDS = 4


def derive_seed(base_seed, grid_point_id, run_index):
    """Return a deterministic seed for one run of one grid point.

    Parameters
    ----------
    base_seed : int
        Base seed of the science-test campaign.
    grid_point_id : str
        Non-empty identifier of the grid point, for example ``north_LST_za20_az0``.
    run_index : int
        Zero-based run index within the grid point.

    Returns
    -------
    int
        Seed in the range ``[SEED_MIN, SEED_MAX]``.

    Raises
    ------
    ValueError
        If ``grid_point_id`` is empty or ``run_index`` is negative.
    """
    if not grid_point_id:
        raise ValueError("grid_point_id must be a non-empty string.")
    if run_index < 0:
        raise ValueError(f"run_index must be non-negative, got {run_index}.")
    digest = hashlib.sha256(f"{base_seed}:{grid_point_id}:{run_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % SEED_MAX + SEED_MIN


def derive_seeds(base_seed, grid_point_id, n_runs):
    """Return the seeds for runs ``0`` to ``n_runs - 1`` of one grid point.

    Parameters
    ----------
    base_seed : int
        Base seed of the science-test campaign.
    grid_point_id : str
        Non-empty identifier of the grid point.
    n_runs : int
        Number of runs; must be non-negative.

    Returns
    -------
    list of int
        One seed per run, in run-index order.

    Raises
    ------
    ValueError
        If ``n_runs`` is negative, or the arguments are invalid as in :func:`derive_seed`.
    RuntimeError
        If two runs of the grid point receive the same seed.
    """
    if n_runs < 0:
        raise ValueError(f"n_runs must be non-negative, got {n_runs}.")
    seeds = [derive_seed(base_seed, grid_point_id, run_index) for run_index in range(n_runs)]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError(
            f"Seed collision for grid point '{grid_point_id}' with base seed {base_seed}; "
            f"use fewer runs or another base seed."
        )
    return seeds


def derive_job_seeds(base_seed, grid_point_id, run_index):
    """Return the instrument, simulation and CORSIKA seeds of one run of one grid point.

    Stage seeds are derived from the grid point identifier with a stage tag appended
    (``:instrument``, ``:simulation``, ``:corsika0`` to ``:corsika3``), so stages receive
    independent seeds. Colliding CORSIKA seeds are redrawn with a ``:retryN`` tag.

    Parameters
    ----------
    base_seed : int
        Base seed of the science-test campaign.
    grid_point_id : str
        Non-empty identifier of the grid point.
    run_index : int
        Zero-based run index within the grid point.

    Returns
    -------
    dict
        ``instrument_seed`` and ``simulation_seed`` in ``[SEED_MIN, SEED_MAX]`` and
        ``corsika_seeds``, a list of four distinct integers in ``[1, CORSIKA_MAX_SEED]``.

    Raises
    ------
    ValueError
        If ``grid_point_id`` is empty or ``run_index`` is negative.
    """
    if not grid_point_id:
        raise ValueError("grid_point_id must be a non-empty string.")
    corsika_seeds = []
    for stage in range(N_CORSIKA_SEEDS):
        seed = _corsika_seed(base_seed, grid_point_id, run_index, stage, corsika_seeds)
        corsika_seeds.append(seed)
    return {
        "instrument_seed": derive_seed(base_seed, f"{grid_point_id}:instrument", run_index),
        "simulation_seed": derive_seed(base_seed, f"{grid_point_id}:simulation", run_index),
        "corsika_seeds": corsika_seeds,
    }


def _corsika_seed(base_seed, grid_point_id, run_index, stage, taken):
    """Return the first CORSIKA seed for ``stage`` that is not in ``taken``."""
    tags = (
        f"{grid_point_id}:corsika{stage}" + (f":retry{attempt}" if attempt else "")
        for attempt in itertools.count()
    )
    seeds = (derive_seed(base_seed, tag, run_index) % CORSIKA_MAX_SEED + 1 for tag in tags)
    return next(seed for seed in seeds if seed not in taken)
