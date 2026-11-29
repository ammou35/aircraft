# Air Traffic Conflict Resolution

Comparison of geometric, model-based and model-free approaches
using BlueSky-Gym's `HorizontalCREnv-v0`.

## Environment

- Single controlled aircraft (ownship)
- 3, 5 or 8 intruders depending on traffic density
- Minimum separation: 5 NM
- Heading changes limited to ±45° for MPPI and PPO/SAC
- Simulation step: 5 s
- Gym decision interval: 50 s

## Controllers

| Controller | Approach |
|---|---|
| DIRECT | Navigation to the waypoint without conflict resolution |
| MVP | Native BlueSky geometric conflict resolution |
| MPPI | MPC with a learned intruder trajectory predictor |
| PPO/SAC | Model-free reinforcement learning |

## Model-based approach

The controller combines BlueSky's physical aircraft dynamics
with a learned model of intruder trajectories.

### Intruder prediction

A ridge regression model predicts intruder displacements over
the next 300 seconds using their current speed and recent
changes in speed and heading.

Predictions are expressed in each aircraft's local reference
frame. The model is trained offline on separate simulation
scenarios, and prediction errors are used to estimate
uncertainty at each future timestep.

### MPC with MPPI

MPPI follows the [course formulation](https://pierrelucbacon.com/rlbook/model-predictive-path-integral-control/).

- Prediction horizon: 300 s
- 256 candidate sequences per iteration
- 2 optimization iterations per decision
- Gaussian latent sampling with tanh-bounded actions
- Vectorized rollouts based on native BlueSky dynamics
- Cost derived from the native environment reward
- Separation constraint: 5 NM + twice the prediction uncertainty

Only the first optimized action is executed before observing
the environment and replanning.

A feasibility check and fallback mechanism are used when
the optimized trajectory violates separation constraints.

## Evaluation

All controllers are evaluated on the same initial scenarios
using common metrics:

- Native cumulative reward
- Loss of separation events and duration
- Minimum separation
- Excess path length
- Time to destination
- Arrival rate

The ownship prediction model is also validated against actual
BlueSky transitions, with a maximum position error of approximately
18 m per 50-s decision on the tested transitions.

## Limitations

- Native MVP operates every 5 s, while MPPI and PPO/SAC operate
  every 50 s.
- MPPI uses additional ownship state and performance parameters.
- Intruders mostly follow straight trajectories, limiting the
  complexity of the learned behavior.
- No wind or observation noise is modeled.
- PPO/SAC models require matching observation dimensions for
  each traffic density.
- Only horizontal conflict resolution is currently supported.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run experiments

```bash
python experiment.py --episodes 10 --densities low medium high
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Visualization

```bash
open results/horizontal/medium/replay.html
```

The interactive replay compares aircraft trajectories and
minimum separation over time using a shared simulation clock
and spatial scale.

Results, trained predictors and replays are generated in
`results/horizontal/`.

## Project structure

```text
aircraft/
├── mpc.py             # MPPI and learned predictor
├── experiment.py      # Simulation and evaluation
├── replay/            # Visualization template
├── tests/             # Unit tests
├── requirements.txt
└── results/           # Generated outputs (gitignored)
```