"""CO2 emissions of the grid as a function of the load (merit order)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# gCO2 per kWh, sources of the eCO2mix data. Nuclear and renewables count as zero.
EMISSION_FACTORS = {
    "hydro_pumping": 0.0,
    "solar": 0.0,
    "wind": 0.0,
    "nuclear": 0.0,
    "gas": 429.0,
    "bioenergy": 494.0,
    "fuel": 777.0,
    "coal": 986.0,
}


@dataclass(frozen=True)
class Grid:
    """Sources are switched on from the cleanest to the dirtiest.

    The emissions of a slot are convex and piecewise linear in its load. The last source has
    no upper limit, so that every load has a cost.
    """

    sources: tuple[str, ...]
    capacity: np.ndarray  # kWh per slot
    factor: np.ndarray  # gCO2 per kWh, increasing

    @classmethod
    def from_capacities(
        cls, capacity: dict[str, float], factors: dict[str, float] = EMISSION_FACTORS
    ) -> Grid:
        order = sorted(capacity, key=lambda s: (factors[s], capacity[s]))
        return cls(
            tuple(order),
            np.array([capacity[s] for s in order], float),
            np.array([factors[s] for s in order], float),
        )

    @property
    def thresholds(self) -> np.ndarray:
        """Load above which each source starts to be used."""
        return np.concatenate([[0.0], np.cumsum(self.capacity)[:-1]])

    @property
    def slopes(self) -> np.ndarray:
        """Increase of the marginal emissions at each threshold."""
        return np.diff(self.factor, prepend=0.0)

    def emissions(self, load) -> np.ndarray:
        """gCO2 emitted in each slot."""
        load = np.asarray(load, float)
        return np.maximum(load[..., None] - self.thresholds, 0.0) @ self.slopes
