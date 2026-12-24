"""Simulator-neutral instrument and simulation seed configuration and derivation."""

import contextlib
import contextvars
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Smallest derived seed.
SEED_MIN = 1
#: Largest derived seed (inclusive).
SEED_MAX = 2**31 - 1

_logger = logging.getLogger(__name__)
_derived_seeds = contextvars.ContextVar("derived_seeds", default=None)


def derive_seed(base_seed, role, run_number=None):
    """
    Return a reproducible seed for one stage role (and run) derived from a base seed.

    All stage seeds of a simulation are derived with this function. The role names the stage
    (or stage and telescope, or grid point and stage); the run number is omitted for seeds that
    do not change between runs. The same inputs always give the same seed, and different roles or
    run numbers give independent seeds. The derived seed is logged.

    Parameters
    ----------
    base_seed : int
        Non-negative base seed.
    role : str
        Non-empty name of the stage role, for example ``"optics"``.
    run_number : int or None
        Run number; None for seeds that do not depend on the run.

    Returns
    -------
    int
        Seed in the range ``[SEED_MIN, SEED_MAX]``.
    """
    if not role:
        raise ValueError("The role of a derived seed must be a non-empty string.")
    role_key = int.from_bytes(hashlib.sha256(role.encode()).digest()[:8], "big")
    keys = [int(base_seed), role_key]
    if run_number is not None:
        keys.append(int(run_number))
    state = int(np.random.SeedSequence(keys).generate_state(1, np.uint64)[0])
    seed = state % SEED_MAX + SEED_MIN
    _logger.info(f"Seed {seed} for {role!r} (base seed {base_seed}, run {run_number})")
    record = _derived_seeds.get()
    if record is not None:
        record[role] = seed
    return seed


@contextlib.contextmanager
def record_derived_seeds():
    """
    Record the seeds derived by :func:`derive_seed` within the block.

    Yields
    ------
    dict
        Seed of each role derived within the block (the last value of a repeated role).
    """
    record = {}
    token = _derived_seeds.set(record)
    try:
        yield record
    finally:
        _derived_seeds.reset(token)


def run_seed_record(derived, run_seeds, run_number):
    """
    Return the seeds of one run for its metadata.

    Parameters
    ----------
    derived : dict
        Seeds derived within the run, keyed by stage role (see :func:`record_derived_seeds`).
    run_seeds : RunSeeds or None
        Instrument and simulation seeds of the array model.
    run_number : int
        Run number.

    Returns
    -------
    dict
        ``derived`` (seeds of the stage roles) and, if the array model has run seeds,
        ``sim_telarray`` with the instrument seed of the run and the simulation seed.
    """
    record = {"derived": dict(sorted(derived.items()))}
    if run_seeds is not None:
        instrument = (
            seed_of_run(run_seeds.run_file, run_number)
            if run_seeds.run_file is not None
            else run_seeds.instrument
        )
        record["sim_telarray"] = {"instrument": instrument, "simulation": run_seeds.simulation}
    return record


@dataclass(frozen=True)
class RunSeeds:
    """Instrument and simulation seeds, with an optional per-run seed file.

    Parameters
    ----------
    instrument : int
        Seed for instrument variations.
    simulation : int
        Seed for simulation draws.
    run_file : pathlib.Path or None
        Optional file containing instrument seeds for individual runs.
    """

    instrument: int
    simulation: int
    run_file: Path | None = None

    @classmethod
    def from_configuration(cls, configuration):
        """Resolve a configured seed pair and optional per-run seed file.

        Parameters
        ----------
        configuration : object
            Seed configuration with a seed string and, for seed files, seed values.

        Returns
        -------
        RunSeeds
            Resolved seed configuration.
        """
        prefix = "file-by-run:"
        value = configuration.seed_string
        if value.startswith(prefix):
            if configuration.instrument_seed is None:
                raise ValueError("Instrument seed is not set for the seed file of sim_telarray")
            path = Path(value.removeprefix(prefix).rsplit(",", 1)[0])
            return cls(int(configuration.instrument_seed), int(configuration.simulation_seed), path)
        instrument, simulation = value.split(",")
        return cls(int(instrument), int(simulation))


def seed_of_run(run_file, run_number):
    """
    Return the instrument seed of one run from a seed file.

    The file lists one seed per line (``#`` starts a comment). The entries are used in turn,
    cycling over the run numbers, so run 1 takes the first entry.

    Parameters
    ----------
    run_file : pathlib.Path
        Seed file.
    run_number : int
        Run number (positive).

    Returns
    -------
    int
        Instrument seed of the run.
    """
    if run_number is None or run_number < 1:
        raise ValueError("A positive run number is required for file-by-run seeds.")
    seeds = []
    for line in run_file.read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip().split()
        if value and value[0].isdigit() and int(value[0]) > 0:
            seeds.append(int(value[0]))
    if not seeds:
        raise ValueError(f"No usable random seeds in {run_file}.")
    return seeds[(run_number - 1) % len(seeds)]
