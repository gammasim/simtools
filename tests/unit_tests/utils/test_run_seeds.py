"""Tests for simulator-neutral seed configuration."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.utils.run_seeds import (
    SEED_MAX,
    SEED_MIN,
    RunSeeds,
    derive_seed,
    record_derived_seeds,
    record_seed,
    run_seed_record,
    seed_of_run,
)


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


def test_record_derived_seeds_captures_roles_within_block():
    with record_derived_seeds() as record:
        optics = derive_seed(11, "optics", 1)
        camera = derive_seed(11, "camera", 1)
    derive_seed(11, "outside", 1)

    assert record == {"optics": optics, "camera": camera}


def test_run_seed_record_holds_derived_and_sim_telarray_seeds():
    run_seeds = RunSeeds(instrument=5, simulation=6)
    with record_derived_seeds() as derived:
        atmosphere = derive_seed(6, "atmosphere", 3)
        corsika = derive_seed(6, "corsika0", 3)

    record = run_seed_record(derived, {"7.0.0": run_seeds}, 3)

    assert record == {
        "derived": {"atmosphere": atmosphere, "corsika0": corsika},
        "sim_telarray": {"7.0.0": {"instrument": 5, "simulation": 6}},
    }


def test_run_seed_record_holds_sim_telarray_seeds_of_each_model_version():
    record = run_seed_record({}, {"6.0.2": RunSeeds(5, 6), "7.0.0": RunSeeds(15, 16)}, 1)

    assert record["sim_telarray"] == {
        "6.0.2": {"instrument": 5, "simulation": 6},
        "7.0.0": {"instrument": 15, "simulation": 16},
    }


def test_run_seed_record_takes_instrument_seed_of_run_from_seed_file(tmp_path):
    run_file = tmp_path / "seeds.txt"
    run_file.write_text("101\n202\n", encoding="utf-8")

    record = run_seed_record({}, {"7.0.0": RunSeeds(5, 6, run_file)}, 2)

    assert record == {
        "derived": {},
        "sim_telarray": {"7.0.0": {"instrument": 202, "simulation": 6}},
    }


def test_run_seed_record_without_run_seeds_has_no_sim_telarray_seeds():
    assert run_seed_record({"optics": 9}, {"7.0.0": None}, 1) == {"derived": {"optics": 9}}


def test_record_seed_overrides_derived_seed_and_is_ignored_outside_a_block():
    record_seed("outside", 3)
    with record_derived_seeds() as derived:
        derive_seed(11, "corsika0", 1)
        record_seed("corsika0", 7)

    assert derived == {"corsika0": 7}
