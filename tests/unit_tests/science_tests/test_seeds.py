import pytest

from simtools.science_tests import seeds

GRID_POINT = "north_LST_za20_az0"
OTHER_GRID_POINT = "south_LST_za20_az0"
# Seed for run 0 of GRID_POINT with base seed 1, computed once and pinned.
PINNED_SEED = 422534672
# Grid point and run count with a known seed collision between runs 11742 and 52509.
COLLISION_GRID_POINT = "collide"
COLLISION_N_RUNS = 52510


def test_derive_seed_rejects_negative_run_index():
    with pytest.raises(ValueError, match="run_index must be non-negative"):
        seeds.derive_seed(1, GRID_POINT, -1)


@pytest.mark.parametrize("grid_point_id", ["", None])
def test_derive_seed_rejects_empty_grid_point(grid_point_id):
    with pytest.raises(ValueError, match="grid_point_id must be a non-empty string"):
        seeds.derive_seed(1, grid_point_id, 0)


def test_derive_seeds_returns_one_seed_per_run():
    result = seeds.derive_seeds(1, GRID_POINT, 10)

    assert len(result) == 10
    assert len(set(result)) == 10
    assert result[0] == PINNED_SEED
    assert result == seeds.derive_seeds(1, GRID_POINT, 10)


def test_derive_seeds_rejects_negative_run_count():
    with pytest.raises(ValueError, match="n_runs must be non-negative"):
        seeds.derive_seeds(1, GRID_POINT, -1)


def test_derive_seeds_collision_raises():
    with pytest.raises(RuntimeError, match="Seed collision for grid point 'collide'"):
        seeds.derive_seeds(1, COLLISION_GRID_POINT, COLLISION_N_RUNS)


def test_derive_job_seeds_ranges():
    for run_index in range(50):
        job_seeds = seeds.derive_job_seeds(3, GRID_POINT, run_index)

        assert seeds.SEED_MIN <= job_seeds["instrument_seed"] <= seeds.SEED_MAX
        assert seeds.SEED_MIN <= job_seeds["simulation_seed"] <= seeds.SEED_MAX
        assert len(job_seeds["corsika_seeds"]) == 4
        assert all(1 <= value <= seeds.CORSIKA_MAX_SEED for value in job_seeds["corsika_seeds"])


def test_derive_job_seeds_stages_are_distinct():
    job_seeds = seeds.derive_job_seeds(1, GRID_POINT, 0)
    corsika_seeds = job_seeds["corsika_seeds"]

    assert len(set(corsika_seeds)) == 4
    assert job_seeds["instrument_seed"] != job_seeds["simulation_seed"]
    assert job_seeds["instrument_seed"] not in corsika_seeds
    assert job_seeds["simulation_seed"] not in corsika_seeds


def test_derive_job_seeds_differs_across_runs_and_grid_points():
    base = seeds.derive_job_seeds(1, GRID_POINT, 0)

    assert seeds.derive_job_seeds(1, GRID_POINT, 1) != base
    assert seeds.derive_job_seeds(1, OTHER_GRID_POINT, 0) != base
    assert seeds.derive_job_seeds(2, GRID_POINT, 0) != base


def test_derive_job_seeds_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="grid_point_id must be a non-empty string"):
        seeds.derive_job_seeds(1, "", 0)
    with pytest.raises(ValueError, match="run_index must be non-negative"):
        seeds.derive_job_seeds(1, GRID_POINT, -1)
