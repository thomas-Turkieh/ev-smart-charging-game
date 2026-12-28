# EV smart charging as a game

Bachelor thesis, *A game approach for privacy-preserving EV smart charging*, CMAP, École Polytechnique,
January to March 2024. Supervised by P. Capetillo.
The project dates from 2024. The code was cleaned up and reorganised in 2026.

If every electric car charges on arrival, the evening peak grows and fossil plants start. A central
operator could avoid this, but it would need the arrival time, departure time and energy need of every
car. Here each car (or group of cars) only sees the total load of the grid and answers with its own best
schedule. When nobody wants to change any more, the result is as good as the central optimum.

![Load over one night](figures/loads.png)

## Results

Three million cars, 22 GWh to charge in one night, French consumption of 2019 and 2020 (RTE).

| CO2 due to the cars (tonnes per night) | June, 60 % of nuclear | January, 80 % of nuclear |
|---|---|---|
| Plug and charge | 8,808 | 14,949 |
| **Game (water-filling)** | **0** | **4,417** |
| Central optimum | 0 | 4,417 |

- The June case is the one of the thesis. The total emissions of the grid fall by 48 %, from 18,289 to
  9,481 tonnes. The nuclear capacity is reduced, otherwise France needs no fossil fuel in June and there
  is nothing to compare.
- The January case was added later, to test a night where the cars cannot avoid fossil sources.
- With 10,000 players, the game takes about 1 s and the central problem about 5 s.

## Method

A night has 48 half-hour slots. Car $j$ chooses its load $l_j(t)$ between its arrival and its departure,
up to a maximum per slot, and must receive its energy $e_j$. The goal is

$$\min_{l} \sum_t f\Big(l_{NF}(t) + \sum_j l_j(t)\Big)$$

where $l_{NF}$ is the rest of the consumption and $f$ the emissions of the grid. Sources are used from the
cleanest to the dirtiest, so $f$ is convex and piecewise linear.

- **Water-filling.** The best response of a car is to fill the lowest slots up to a common level. It
  does not need $f$, only the total load. The level is computed exactly by sorting breakpoints.
- **Best-response dynamics.** Cars answer in turn until the load stops moving. The thesis models this as a
  non-atomic congestion game with capacities and proves that it converges to the optimum, up to an
  arbitrarily small error on the capacities.
- **Central optimum.** Because $f$ is convex, the full problem is a linear program, solved with HiGHS.

## Run it

```bash
git clone https://github.com/thomas-Turkieh/ev-smart-charging-game.git
cd ev-smart-charging-game
pip install -e ".[dev]"
pytest
jupyter lab notebooks/comparison.ipynb
```

```
smart_charging/   grid model, data loading, algorithms, figures
notebooks/        comparison of the three methods
data/             RTE eCO2mix series and charging needs
tests/            feasibility, equilibrium, optimality, numbers of the thesis
```

This is a rewrite of the original notebook, which is still in the Git history. The original solved the
central problem as a mixed-integer program with GLPK. Both versions give the same emissions.

## Limits

One average day per season, needs known in advance, no imports, and capacities taken from observed peaks.
Nuclear and renewables count as zero emissions.

## Data

- [RTE eCO2mix](https://www.rte-france.com/en/data-publications/eco2mix/download-indicators), June and January, 2019 and 2020.
- Emission factors: [ADEME Base Empreinte](https://base-empreinte.ademe.fr/).
- `data/ev_scenarios.csv`: arrival, departure and energy need of ten cars per day over one year.
