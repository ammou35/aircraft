# Air traffic conflict resolution: what is it worth to know where the others are going?

A starting point for the IFT 6162 project: a small simulator with real intent
uncertainty, a geometric baseline (MVP), an MPPI controller, and a fair way to compare
them. Everything runs on a laptop CPU.

## The question

A controller that avoids other aircraft has to guess where they will go. The usual
guess is constant velocity: everyone keeps flying straight. When an aircraft is about to
turn onto another route, that guess is wrong, and the controller reacts late or to a
conflict that will not happen.

The project measures what that guess costs, and how much of it a learned predictor
recovers:

- **constant velocity**: everyone keeps flying straight (no learning);
- **learned intent**: a classifier that says how likely each of the three routes is
  (this is your part);
- **true branch**: knows which route each aircraft will take, and nothing else. This is
  what a perfect classifier would give you, so it is the ceiling for your predictor.

A learned predictor is only interesting relative to the other two, so always report all
three, and report safety **and** delay. They can move in opposite directions.

There is a fourth reference, **exact future**, which reads the other aircraft's
noise-free future positions, including when they slow down. No classifier can reach it.
The gap between "true branch" and "exact future" is *not* about intent, so do not count
it as something your predictor could recover.

## Why not BlueSky-Gym's two environments

Look at their source (`horizontal_cr_env.py` and `merge_env.py`, checked on the main
branch on Nov 30, 2026). In `HorizontalCREnv` the intruders are created in conflict and
are never given a route or a command, so they fly straight; the docstring has a TODO
about waypoints. In `MergeEnv` every intruder flies to the same
final approach fix and then to the runway, starting at the same speed, with conflict
resolution turned off. So in both, the future of the other aircraft is known from their
current state. A predictor has nothing to learn and can do no better than constant
velocity (or the fixed route). This simulator keeps the same task, a heading command and
5 NM of separation, and gives the intruders an intent that the controller does not see.
(Their observation vector also looks suspicious: `x_difference_speed` and
`y_difference_speed` do not vanish when the two velocities are equal.)

Moving the final controller into BlueSky is a good optional step (last section).
Using BlueSky-Gym's training loop with PPO or SAC is **not** what this project is about.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

```bash
python scripts/run_baseline.py 200
```

```bash
python scripts/make_dataset.py
```

```bash
python scripts/build_explorer.py
```

Start with `run_baseline.py 20` to see it work (about two minutes). With 200 episodes
the comparison takes 15 to 20 minutes on a laptop that is doing nothing else, and it
rewrites `results/baseline.json`, which is already in the zip. Building the page takes
about 5 minutes; `build_explorer.py 12 60` is faster. `explorer.html` opens in a browser and shows the
same traffic under three controllers side by side, with what each one believes about the
others. It is one self-contained file, so it can be the base of your website. The
episodes it shows are picked because the controllers disagree on them; the charts at
the bottom use all of them.

## What is in the box

| File | Content |
|---|---|
| `conflict_intent/sector.py` | The airspace, the traffic streams and their branches, the intruders' flight, the observations |
| `conflict_intent/ownship.py` | Our aircraft: heading and speed autopilots with rate limits |
| `conflict_intent/mvp.py` | The geometric baseline |
| `conflict_intent/mppi.py` | MPPI over heading deviation and speed |
| `conflict_intent/predictors.py` | Constant velocity, the two references, the three-branch predictions, `features`, and the stub `learned` |
| `conflict_intent/evaluate.py` | Closed-loop episodes, vmapped over traffic samples, and the summary statistics |
| `scripts/make_dataset.py` | Training data for the predictor, from the simulator |
| `scripts/run_baseline.py`, `scripts/build_explorer.py` | The comparison and the page |

### The model

A 124 NM square. Our aircraft goes from the south to the north at 450 kt (nominal 880
seconds for the crossing). It commands a heading deviation from the direct course and a
speed; its turn rate (1.2 deg/s) and acceleration are limited. Intruders enter on three
streams, fly to the stream's fix, and take one of three branches. The branch depends on
the stream and the aircraft type (probabilities in `P_BRANCH`). Aircraft that will land
slow down before the fix, 85% of the time; others do so 15% of the time. Positions,
headings and speeds are observed with noise (0.05 NM, 0.6 deg, 3 kt). Intruders do not
react to us. A loss of separation (LoS) is any moment with less than 5 NM to an intruder.

So before the fix there are three clues to the branch: the stream, the type, and the
speed. They are partial. Right after the fix the heading gives it away, but then it is
late.

### MPPI, and why it fits

The decision variable is 9 knots of (heading deviation, speed) over 480 s, whatever the
traffic. Traffic enters through the cost: we evaluate rollouts against each intruder's
predicted positions. This is the argument you gave for MPPI, and it is right: the search
space does not grow with density. The cost is not smooth (separation is a threshold), it
has several local minima (pass on the left or on the right), and simulating is cheap, so
sampling suits it.

Two points to check in your own results:

- With two ways around an intruder that cost about the same, the softmax average of
  the samples can land between them. Look at the temperature `LAM`, at `N_ITER`, and at
  plans for a few bad episodes.
- The cost is a **sum over intruders**, so the *expected* cost only needs each
  intruder's own branch probabilities, never the joint combinations. That is why we can
  average over branches without sampling scenarios. It stops being true if you put a
  probabilistic constraint on the whole episode.

You do **not** need to start from the geometric baseline to formulate the MPC. MVP and
MPPI share only the model (the aircraft and the definition of a conflict), so that the
comparison is about the controller. MVP is the baseline to beat and can also be a
warm start if you want one.

## First results

200 episodes per cell, seed 0, the same traffic for every controller. Delay is relative to
a direct flight at 450 kt, so it can be negative: every controller except "direct" can
also change speed, up to 480 kt. The last column is the mean heading deviation in flight.
Brackets are 95% intervals.

| Intruders | Controller | Loss of separation | Delay | Deviation |
|---|---|---|---|---|
| 6 | direct (no avoidance) | 42.5% [36, 49] | 0 s | 0.0 deg |
| 6 | MVP | 5.5% [3, 10] | 12 s | 2.8 deg |
| 6 | MPPI, constant velocity | 3.5% [2, 7] | -5 s | 4.8 deg |
| 6 | MPPI, true branch | 0% [0, 2] | -12 s | 3.5 deg |
| 6 | MPPI, exact future | 0% [0, 2] | -12 s | 3.5 deg |
| 12 | direct (no avoidance) | 65.5% [59, 72] | 0 s | 0.0 deg |
| 12 | MVP | 14% [10, 19] | 30 s | 6.0 deg |
| 12 | MPPI, constant velocity | 6.5% [4, 11] | 14 s | 8.1 deg |
| 12 | MPPI, true branch | 0% [0, 2] | -4 s | 5.2 deg |
| 12 | MPPI, exact future | 0% [0, 2] | -6 s | 5.0 deg |
| 18 | direct (no avoidance) | 80% [74, 85] | 0 s | 0.0 deg |
| 18 | MVP | 36% [30, 43] | 68 s | 11.0 deg |
| 18 | MPPI, constant velocity | 15% [11, 21] | 43 s | 12.6 deg |
| 18 | MPPI, true branch | 0% [0, 2] | 7 s | 7.2 deg |
| 18 | MPPI, exact future | 0.5% [0, 3] | 5 s | 7.0 deg |

At 18 intruders, guessing straight lines instead of knowing the branch costs
15 points of loss of separation and 36 seconds. "Exact future" is
not better than "true branch", so almost all of that gap is about the branch.
The question is how much of it a predictor can recover.

Before you quote any of this: the simulator is small, its parameters are invented and not
fitted to traffic data, the intruders do not react, and this is one seed. MVP was designed
for aircraft that all cooperate, so it is at a disadvantage here. Of three rules for
returning to the route that were tried, the kit keeps the one that did best for MVP.

## Your part

1. **Reproduce the table** with several seeds (`evaluate.batch(seed, ...)`), and explain
   why MVP and constant velocity lose separation. Look at individual episodes in the
   explorer: late reactions, false alarms, crowding.
2. **The predictor.** `scripts/make_dataset.py` writes features and the branch each
   aircraft took. Fit a classifier (a small network or logistic regression), then
   implement `predictors.learned`, which returns the three branch predictions and their
   probabilities. Report accuracy and calibration as a function of distance to the fix.
   Do not touch `ep["true"]` or `ep["branch"]` at test time: that is the references.
   Most rows of the data set are after the fix, where the branch is obvious, so overall
   accuracy is misleading.
3. **Use it in closed loop** at 6, 12 and 18 intruders, with at least three seeds, and
   place it relative to constant velocity and true branch. Report safety and delay
   separately. Do not assume it lands between them on both: check whether hedging over
   branches costs time. With few losses of separation the intervals overlap, so use
   the same traffic for every controller and compare episode by episode.
4. **Choose how to hedge** (pick one, it is the part with ideas). The given cost is an
   expectation over branches. Try the worst case, or a CVaR over branches, or a
   chance constraint, by passing your own `sep_cost(d, w)` to `evaluate.batch`.
   When does the expectation fail? Relate it to traffic density.
5. **Stress it.** Train on one traffic mix, test on another (edit `P_BRANCH`, the noise,
   or `P_DECEL_LAND`). A predictor that is confidently wrong is worse than none.

Tasks 1 to 3 are the project. Tasks 4 and 5 are where you can go beyond it. Work on 4
**or** 5, not both, if time is short.

## Suggested calendar (poster: Thursday Dec 3, 13:30, at Mila)

| When | What |
|---|---|
| Tue Dec 1 | Run the kit, task 1, look at episodes in the explorer. Start task 2 in the evening. |
| Wed Dec 2 | Finish task 2, task 3 at 12 intruders first. Draft the poster while runs go. |
| Wed evening | 6 and 18 intruders, three seeds, figures, task 4 or 5 if it runs. |
| Thu Dec 3 morning | Website (the explorer page with your numbers) and poster. |

The poster can have: the question, the three predictors, one figure of the gap against
density, one calibration plot, and one episode. The website can be `explorer.html` with
your learned predictor in place of one of the maps (edit `CTRL` in `build_explorer.py`).

## Optional: fly it in BlueSky

BlueSky reads scenario files with one command per line
(`00:00:00.00>CRE KL001 A320 52.0 4.0 180 10000 250`, `ADDWPT`, ...). A traffic sample from
this simulator can be written out as such a file, and your controller can send
`HDG` and `SPD` commands. That would be a good demonstration of the gap between the
simulator you planned in and the one you flew in. We have not done it.

## References

- Hoekstra, van Gent, Ruigrok (2002). Designing for safety: the "free flight" air
  traffic management concept. *Reliability Engineering and System Safety*.
- BlueSky source: `bluesky/traffic/asas/mvp.py` and `statebased.py`,
  <https://github.com/TUDelft-CNS-ATM/bluesky>. The pairwise formulas in `mvp.py` here
  are the ones there.
- Groot et al. (2024). BlueSky-Gym. <https://github.com/TUDelft-CNS-ATM/bluesky-gym>
- Course book: [Model Predictive Path Integral Control](https://pierrelucbacon.com/rlbook/)
  (the aircraft example plans under several wind futures; this is the same idea with
  intent futures), and the sections on stochastic MPC and receding-horizon control.
