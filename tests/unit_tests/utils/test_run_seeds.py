"""Tests for simulator-neutral seed configuration."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.utils.run_seeds import RunSeeds


def test_fixed_seed_configuration():
    seeds = RunSeeds.from_configuration(SimpleNamespace(seed_string="11,22"))
    assert (seeds.instrument, seeds.simulation, seeds.run_file) == (11, 22, None)


def test_run_seed_file_configuration():
    source = SimpleNamespace(
        seed_string="file-by-run:seeds.txt,6", instrument_seed=5, simulation_seed=6
    )
    seeds = RunSeeds.from_configuration(source)
    assert (seeds.instrument, seeds.simulation, seeds.run_file) == (5, 6, Path("seeds.txt"))


def test_run_seed_file_needs_instrument_seed():
    source = SimpleNamespace(seed_string="file-by-run:seeds.txt", instrument_seed=None)
    with pytest.raises(ValueError, match="Instrument seed is not set"):
        RunSeeds.from_configuration(source)
