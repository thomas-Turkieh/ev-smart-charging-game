"""Three ways to schedule the fleet. Each returns an array (players, slots) in kWh."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, identity, vstack

from smart_charging.data import SLOTS, Fleet
from smart_charging.grid import Grid


def plug_and_charge(fleet: Fleet) -> np.ndarray:
    """Every car charges at full power as soon as it is plugged in."""
    slots = np.arange(SLOTS)
    elapsed = np.clip(slots - fleet.start[:, None], 0, None)
    remaining = fleet.energy[:, None] - elapsed * fleet.max_per_slot[:, None]
    schedule = np.clip(remaining, 0.0, fleet.max_per_slot[:, None])
    allowed = (slots >= fleet.start[:, None]) & (slots < fleet.stop[:, None])
    return np.where(allowed, schedule, 0.0)


def water_filling(load: np.ndarray, energy: float, max_per_slot: float) -> np.ndarray:
    """Best response of one player: fill the lowest slots of ``load`` up to a common level.

    The energy placed below a level is sum(clip(level - load, 0, max_per_slot)). It is piecewise
    linear and increasing in the level, so the level is found exactly between two breakpoints.
    """
    if energy > max_per_slot * len(load) * (1 + 1e-9):
        raise ValueError("the energy needed does not fit in the available slots")
    levels = np.sort(np.concatenate([load, load + max_per_slot]))
    placed = np.clip(levels[:, None] - load, 0.0, max_per_slot).sum(axis=1)
    level = np.interp(energy, placed, levels)
    return np.clip(level - load, 0.0, max_per_slot)


def best_response(
    base_load: np.ndarray, fleet: Fleet, tol: float = 1e-6, max_rounds: int = 1000
) -> tuple[np.ndarray, int]:
    """Best-response dynamics: players answer in turn to the total load, until nobody moves.

    A player only needs the total load. It never sees the schedule or the needs of another one.
    Stops when the total load changes by less than ``tol`` (relative) in a round.
    Returns the schedules and the number of rounds.
    """
    schedule = np.zeros((len(fleet), SLOTS))
    total = np.array(base_load, float)
    for round_ in range(1, max_rounds + 1):
        previous = total.copy()
        for i in range(len(fleet)):
            window = slice(fleet.start[i], fleet.stop[i])
            others = total[window] - schedule[i, window]
            schedule[i, window] = water_filling(others, fleet.energy[i], fleet.max_per_slot[i])
            total[window] = others + schedule[i, window]
        if np.abs(total - previous).max() <= tol * previous.max():
            return schedule, round_
    raise RuntimeError(f"no convergence after {max_rounds} rounds")


def centralised(base_load: np.ndarray, fleet: Fleet, grid: Grid) -> np.ndarray:
    """Global optimum: one operator knows every need and minimises the total emissions.

    Emissions are convex in the load, so the problem is a linear program: for each slot and
    source, an excess variable e >= load - threshold, weighted by the slope at that threshold.
    """
    player, slot = np.nonzero(
        (np.arange(SLOTS) >= fleet.start[:, None]) & (np.arange(SLOTS) < fleet.stop[:, None])
    )
    n, active = len(player), np.nonzero(grid.slopes > 0)[0]
    var = np.arange(n)
    per_slot = coo_matrix((np.ones(n), (slot, var)), shape=(SLOTS, n))
    per_player = coo_matrix((np.ones(n), (player, var)), shape=(len(fleet), n))
    scale = float(np.max(base_load))  # keeps the numbers close to 1 for the solver

    excess = vstack([hstack([per_slot, -_block(k, len(active))]) for k in range(len(active))])
    limits = np.concatenate([(grid.thresholds[k] - base_load) / scale for k in active])
    result = linprog(
        c=np.concatenate([np.zeros(n), np.repeat(grid.slopes[active], SLOTS)]),
        A_ub=excess,
        b_ub=limits,
        A_eq=hstack([per_player, coo_matrix((len(fleet), SLOTS * len(active)))]),
        b_eq=fleet.energy / scale,
        bounds=[(0, m / scale) for m in fleet.max_per_slot[player]] + [(0, None)] * (SLOTS * len(active)),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    schedule = np.zeros((len(fleet), SLOTS))
    schedule[player, slot] = result.x[:n] * scale
    return schedule


def _block(k: int, n_blocks: int):
    """Identity on the k-th group of excess variables, zero elsewhere."""
    return hstack([identity(SLOTS) if j == k else coo_matrix((SLOTS, SLOTS)) for j in range(n_blocks)])
