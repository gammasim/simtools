"""Simulator-neutral instrument and simulation seed configuration."""

from dataclasses import dataclass
from pathlib import Path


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
