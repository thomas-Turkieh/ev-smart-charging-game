"""French electricity data (RTE eCO2mix) and EV charging needs.

A day has 48 half-hour slots. Vehicles charge overnight, so every array here starts at noon:
slot 0 is 12:00-12:30 and slot 47 is 11:30-12:00 the next day.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from smart_charging.grid import EMISSION_FACTORS, Grid

DATA = Path(__file__).resolve().parents[1] / "data"
SLOTS = 48
MW_TO_KWH = 1000 * 0.5  # energy delivered in one half-hour slot at 1 MW
YEARS = (2019, 2020)


@dataclass(frozen=True)
class Fleet:
    """Charging needs: player i can use slots ``start[i] <= t < stop[i]``."""

    energy: np.ndarray  # kWh needed
    max_per_slot: np.ndarray  # kWh per slot
    start: np.ndarray
    stop: np.ndarray

    def __len__(self) -> int:
        return len(self.energy)


def _eco2mix(season: str, year: int) -> pd.DataFrame:
    path = DATA / f"eCO2mix_RTE_Annuel-Definitif_{year}_{season}.csv"
    return pd.read_csv(path, sep=";", parse_dates=["date"])


def load_profile(season: str = "summer") -> np.ndarray:
    """Average non-flexible consumption per slot (kWh), June for summer and January for winter."""
    profiles = []
    for year in YEARS:
        df = _eco2mix(season, year)
        slot = df["date"].dt.hour * 2 + df["date"].dt.minute // 30
        profiles.append(df.groupby(slot)["consumption"].mean().to_numpy())
    return np.roll(MW_TO_KWH * np.mean(profiles, axis=0), -SLOTS // 2)


def load_grid(season: str = "summer", nuclear_availability: float = 1.0) -> Grid:
    """Capacity of each source: its highest output over the month, averaged over the two years."""
    capacity = {}
    for source in EMISSION_FACTORS:
        peaks = [_eco2mix(season, year)[source].abs().max() for year in YEARS]
        capacity[source] = MW_TO_KWH * float(np.mean(peaks))
    capacity["nuclear"] *= nuclear_availability
    return Grid.from_capacities(capacity)


def load_fleet(n_players: int, cars_per_player: int = 1, max_kwh_per_slot: float = 7.0) -> Fleet:
    """First ``n_players`` charging needs of the scenarios, repeated if necessary.

    With ``cars_per_player`` > 1, a player is a group of identical cars.
    A car charges strictly between its arrival and departure slots.
    """
    df = pd.read_csv(DATA / "ev_scenarios.csv", sep=";")
    df = df.iloc[np.arange(n_players) % len(df)]
    noon = SLOTS // 2
    return Fleet(
        energy=df["energy_need (kWh)"].to_numpy(float) * cars_per_player,
        max_per_slot=np.full(n_players, max_kwh_per_slot * cars_per_player),
        start=df["time_slot_arr"].to_numpy(int) - noon,  # slots are numbered from 1 in the file
        stop=df["time_slot_dep"].to_numpy(int) - 1 + noon,
    )
