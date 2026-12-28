import numpy as np
import pytest

from smart_charging.algorithms import best_response, centralised, plug_and_charge, water_filling
from smart_charging.data import SLOTS, Fleet, load_fleet, load_grid, load_profile
from smart_charging.grid import Grid


@pytest.fixture(scope="module")
def winter():
    return load_profile("winter"), load_grid("winter", 0.8), load_fleet(60, cars_per_player=50_000)


def check_feasible(schedule, fleet):
    np.testing.assert_allclose(schedule.sum(axis=1), fleet.energy)
    assert (schedule >= -1e-6).all()
    assert (schedule <= fleet.max_per_slot[:, None] * (1 + 1e-9)).all()
    slots = np.arange(SLOTS)
    outside = (slots < fleet.start[:, None]) | (slots >= fleet.stop[:, None])
    assert np.abs(schedule[outside]).max() == 0


def test_emissions_follow_the_merit_order():
    grid = Grid.from_capacities({"gas": 10, "wind": 5, "coal": 1}, {"gas": 400, "wind": 0, "coal": 1000})
    assert grid.sources == ("wind", "gas", "coal")
    np.testing.assert_allclose(grid.emissions([5, 7, 15, 17]), [0, 800, 4000, 6000])


def test_water_filling_levels_the_load():
    load = np.array([1.0, 4.0, 2.0, 9.0])
    np.testing.assert_allclose(water_filling(load, 5.0, 100.0), [3, 0, 2, 0])  # common level 4
    np.testing.assert_allclose(water_filling(load, 5.0, 2.5), [2.5, 0.25, 2.25, 0])  # first slot capped


def test_water_filling_rejects_impossible_needs():
    with pytest.raises(ValueError):
        water_filling(np.zeros(4), 10.0, 2.0)


@pytest.mark.parametrize("seed", range(5))
def test_water_filling_beats_random_schedules(seed):
    rng = np.random.default_rng(seed)
    load, cap = rng.uniform(0, 10, 12), 3.0
    energy = rng.uniform(5, 30)
    best = np.square(load + water_filling(load, energy, cap)).sum()
    for _ in range(200):
        other = water_filling(rng.uniform(0, 10, 12), energy, cap)
        assert np.square(load + other).sum() >= best - 1e-9


def test_all_schedules_are_feasible(winter):
    base, grid, fleet = winter
    check_feasible(plug_and_charge(fleet), fleet)
    check_feasible(best_response(base, fleet)[0], fleet)
    check_feasible(centralised(base, fleet, grid), fleet)


def test_no_player_gains_by_deviating(winter):
    base, _, fleet = winter
    schedule, _ = best_response(base, fleet)
    total = base + schedule.sum(axis=0)
    for i in range(len(fleet)):
        window = slice(fleet.start[i], fleet.stop[i])
        answer = water_filling(total[window] - schedule[i, window], fleet.energy[i], fleet.max_per_slot[i])
        assert np.abs(answer - schedule[i, window]).max() < 1e-4 * total.max()


def test_equilibrium_reaches_the_central_optimum(winter):
    base, grid, fleet = winter
    game = grid.emissions(base + best_response(base, fleet)[0].sum(axis=0)).sum()
    optimum = grid.emissions(base + centralised(base, fleet, grid).sum(axis=0)).sum()
    plug = grid.emissions(base + plug_and_charge(fleet).sum(axis=0)).sum()
    assert game == pytest.approx(optimum, rel=1e-6)
    assert plug > 1.05 * optimum


def test_thesis_numbers():
    """Values of the thesis (June, 60 % of the nuclear capacity, 300 groups of 10,000 cars)."""
    base, grid, fleet = load_profile("summer"), load_grid("summer", 0.6), load_fleet(300, 10_000)
    game = grid.emissions(base + best_response(base, fleet)[0].sum(axis=0)).sum()
    plug = grid.emissions(base + plug_and_charge(fleet).sum(axis=0)).sum()
    assert game == pytest.approx(9481125116.67)
    assert plug == pytest.approx(18288760683.33)


def test_single_player_fleet():
    fleet = Fleet(np.array([4.0]), np.array([2.0]), np.array([10]), np.array([13]))
    np.testing.assert_allclose(plug_and_charge(fleet)[0, 10:13], [2, 2, 0])
