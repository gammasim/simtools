"""Tests for simulator-neutral seed configuration."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.utils.run_seeds import SEED_MAX, SEED_MIN, RunSeeds, derive_seed, seed_of_run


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


def test_derive_seed_is_reproducible_and_in_range():
    seed = derive_seed(11, "optics", 1)

    assert seed == derive_seed(11, "optics", 1)
    assert SEED_MIN <= seed <= SEED_MAX


def test_derive_seed_depends_on_base_seed_role_and_run_number():
    values = {
        derive_seed(11, "optics", 1),
        derive_seed(11, "optics", 2),
        derive_seed(11, "camera", 1),
        derive_seed(12, "optics", 1),
        derive_seed(11, "optics"),
    }

    assert len(values) == 5


@pytest.mark.parametrize("role", ["", None])
def test_derive_seed_rejects_empty_role(role):
    with pytest.raises(ValueError, match="non-empty string"):
        derive_seed(11, role, 1)


def test_seed_of_run_cycles_over_entries(tmp_path):
    run_file = tmp_path / "seeds.txt"
    run_file.write_text("# instrument seeds\n101\n\n202 # second\n", encoding="utf-8")

    assert [seed_of_run(run_file, run_number) for run_number in (1, 2, 3)] == [101, 202, 101]


@pytest.mark.parametrize("run_number", [None, 0])
def test_seed_of_run_needs_positive_run_number(tmp_path, run_number):
    run_file = tmp_path / "seeds.txt"
    run_file.write_text("101\n", encoding="utf-8")

    with pytest.raises(ValueError, match="positive run number"):
        seed_of_run(run_file, run_number)


def test_seed_of_run_rejects_file_without_seeds(tmp_path):
    run_file = tmp_path / "seeds.txt"
    run_file.write_text("# nothing here\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No usable random seeds"):
        seed_of_run(run_file, 1)
