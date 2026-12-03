# What is it worth to know where the other aircraft are going?

IFT 6162 project (Amira, Ailin), built on Pierre-Luc Bacon's starter kit. Its README is
kept as `README_starter.md`. An aircraft crosses a sector and must stay 5 NM from
intruders, each of which takes one of three branches at a fix. How much of the gap
between a constant-velocity guess and knowing the branch can a learned intent predictor
recover, in **safety** and in **delay**?

**Answer.** It recovers about 90% of the safety gap and none of the delay gap. With the
kit's cost, an expectation over branches, it is slower than constant velocity. If the
same predictor's most likely branch is used instead, without hedging, about 90% of the
delay gap is recovered too, with comparable safety.

## Provided vs ours

| Provided by the kit (unchanged) | Ours |
|---|---|
| `conflict_intent/sector.py`, `ownship.py`, `mvp.py`, `mppi.py`, `evaluate.py`, and `predictors.py` except `learned` | `predictors.learned` (5 lines) |
| `scripts/make_dataset.py`, `run_baseline.py` | `conflict_intent/hedging.py`: two other separation costs (task 4) |
| `scripts/build_explorer.py`, `explorer_template.html` | `scripts/train_predictor.py`: the classifier, its accuracy and calibration (task 2) |
| | `scripts/run_intent.py`: every controller, 3 seeds × 3 densities (tasks 1, 3, 4) |
| | `scripts/why_los.py`: are losses of separation caused by turns? (task 1) |
| | `scripts/check_averaging.py`: does MPPI's average land between two options? |
| | `scripts/check_protocol.py`: leakage, identical traffic, arrival rate |
| | `scripts/make_figures.py`: `gap.png`, `hedging.png` |

Changes to the kit's explorer, each needed for our maps:
- `build_explorer.py`: the maps show MVP, constant velocity, learned and true branch. It
  exports what the learned predictor believes, and the charts read `intent.json`.
- `explorer_template.html`, four small edits:
  - a `branches` view draws each intruder's three futures with opacity equal to their
    probability;
  - chart colors follow the map order;
  - the "one random seed" sentence is updated;
  - four maps instead of three (MVP is back as the first, its plan still cut short).

## Formulation

- **Controller (provided): MPPI**, as in the course (*Model Predictive Path Integral
  Control*). It samples 384 control sequences (9 knots of heading deviation and speed,
  480 s) and averages them with weights `p_i ∝ exp(-J_i / λ)`. It re-plans every 10 s
  from the shifted previous plan. The number of decision variables does not depend on
  traffic density.
- **Cost (provided):** stochastic MPC with an expectation over scenarios that share one
  control sequence: `J = Σ_t Σ_j Σ_k w[j,k] · penalty(d_t[j,k]) + effort + distance to go`.
  Here `k` ranges over intruder `j`'s three branch futures. The cost is a sum over
  intruders, so only each intruder's own probabilities `w[j,k]` are needed, never joint
  scenarios.
- **The three predictors** differ only in their futures and in `w`:
  - constant velocity: 1 straight future;
  - **learned**: the 3 branch futures (the kit's `branch_modes`), with `w` from our
    classifier;
  - true branch: the 3 branch futures with `w` one-hot on the right branch. It is a
    perfect classifier, so it is the ceiling.
- **Classifier (ours):** `P(branch | features)` uses the kit's 10 `features` (distance to
  the fix, heading, speed and their recent changes, stream, type). It reads only `obs`,
  `stream` and `kind`, never `true` or `branch`.
- **Task 4 (ours):** two other ways to weight the branches, keeping the kit's
  `separation_cost` and changing only `w`:
  - **most likely**: `w` one-hot on the most probable branch (no hedging);
  - **worst case**: `w` one-hot on the closest branch among those with `w > 0.1`.

### Why a neural network rather than logistic regression

The branch depends on stream × type jointly (`P_BRANCH`). Which speed change announces
which branch also depends on the stream (`LAND`). After the fix, the branch is a
threshold on the heading. We tested the simpler alternatives (`train_predictor.py`),
measuring test log-loss (lower is better):

| Model | 30–60 NM before fix | 15–30 | 5–15 | 0–5 | past the fix |
|---|---|---|---|---|---|
| Prior `P_BRANCH[stream, type]` (no learning) | 0.94 | 0.93 | 0.92 | 0.92 | 0.93 |
| Logistic regression + stream interactions | 1.07 | 0.99 | 0.90 | 0.78 | 0.53 |
| **Network, 1 hidden layer of 32 ReLU** | 0.96 | 0.94 | **0.83** | **0.67** | **0.01** |

Even with the interactions added by hand, logistic regression is worse than the prior far
from the fix. It also does not read the branch off the heading after the fix. The network
is the smallest model we tried that does both.

## Protocol (`check_protocol.py`)

- **Leakage, found and fixed.** `make_dataset.py` draws training traffic from seed 1 and
  test traffic from seed 2. `jax.random.split(key, 200)` returns the first 200 keys of
  `split(key, 400)`, so evaluating on seed 1 replays all 200 training traffic samples,
  and seed 2 replays the 100 test samples. We evaluate on seeds **0, 3, 4**, which share
  0 samples with the data set. Our first run used seeds 0, 1, 2; all numbers below come
  from the corrected run.
- **Same traffic for every controller.** `evaluate.episode` draws the traffic from the
  key alone (checked: identical arrays for MVP and MPPI). This is why we compare
  controllers episode by episode.
- **Arrival rate** (`done`: the ownship reaches its destination). Every MPPI controller
  arrives in 100% of episodes at every density, so its delay is complete. MVP fails to
  arrive in 1, 7 and 10 of 600 episodes at 6, 12 and 18 intruders. Those episodes are
  cut at the end of the simulation, so their delay is underestimated. Removing them
  lowers MVP's mean delay from 9.7 to 9.0 s, 35.9 to 31.6 s and 76.1 to 70.7 s. MVP stays
  the slowest controller either way.

## Results

200 episodes × seeds 0, 3, 4 (600 per cell). Brackets are 95% intervals. Delay is
measured against a direct flight at 450 kt. "Recovered" is (CV − X) / (CV − true
branch): 0 means as good as constant velocity, 1 as good as true branch.

![](results/gap.png)

| Intruders | Controller | Loss of separation | Delay |
|---|---|---|---|
| 6 | direct (no avoidance) | 41.8% [38.0, 45.8] | 0 s |
| 6 | MVP | 5.8% [4.2, 8.0] | 10 s |
| 6 | MPPI, constant velocity | 1.8% [1.0, 3.3] | −5 s |
| 6 | **MPPI, learned intent** | **0.2% [0.0, 0.9]** | **−5 s** |
| 6 | MPPI, true branch | 0% [0, 0.6] | −11 s |
| 6 | MPPI, exact future | 0% [0, 0.6] | −12 s |
| 12 | direct (no avoidance) | 68.0% [64.2, 71.6] | 0 s |
| 12 | MVP | 20.2% [17.2, 23.6] | 36 s |
| 12 | MPPI, constant velocity | 6.8% [5.1, 9.1] | 16 s |
| 12 | **MPPI, learned intent** | **0.5% [0.2, 1.5]** | **20 s** |
| 12 | MPPI, true branch | 0.2% [0.0, 0.9] | −3 s |
| 12 | MPPI, exact future | 0.2% [0.0, 0.9] | −4 s |
| 18 | direct (no avoidance) | 82.3% [79.1, 85.2] | 0 s |
| 18 | MVP | 40.3% [36.5, 44.3] | 76 s |
| 18 | MPPI, constant velocity | 12.5% [10.1, 15.4] | 46 s |
| 18 | **MPPI, learned intent** | **2.0% [1.1, 3.5]** | **59 s** |
| 18 | MPPI, true branch | 0.8% [0.4, 1.9] | 8 s |
| 18 | MPPI, exact future | 0.7% [0.3, 1.7] | 5 s |

- **Task 1.** The whole kit table is reproduced on seeds 0, 3, 4, including direct
  flight and the exact-future oracle. On seed 0 alone the kit's numbers come back: MVP
  36% and constant velocity 13% at 18 intruders (kit: 36% and 15%). Seeds 3 and 4 give a
  higher MVP rate, hence 40% pooled. Exact future is no better than true branch, so the
  gap between constant velocity and true branch is about the branch, as the kit says.
- **Task 3.** Learned intent recovers 0.91 / 0.95 / 0.90 of the safety gap and −0.09 /
  −0.23 / −0.32 of the delay gap at 6 / 12 / 18 intruders. Paired on the same episodes at
  18, learned minus constant velocity is −10.5 points of LoS [−13.4, −7.6] and +12.5 s of
  delay [+7.9, +17.1].
- **Task 2.** `results/predictor.png`, by distance to the fix, on the test tracks:

  | Distance before the fix | 30–60 NM | 15–30 | 5–15 | 0–5 | past |
  |---|---|---|---|---|---|
  | Accuracy, network | 57% | 59% | 64% | 74% | 100% |
  | Accuracy, prior | 58% | 59% | 60% | 60% | 59% |
  | Calibration error (ECE), network | 0.026 | 0.022 | 0.030 | 0.021 | 0.002 |
  | Calibration error (ECE), prior | 0.005 | 0.009 | 0.016 | 0.012 | 0.006 |

  The network is calibrated in every band: its predicted probabilities are within
  about 0.03 of observed frequencies. The prior is the simulator's own table, so it is
  calibrated by construction. Each band has 900 to 2,400 test rows, so differences of
  about 0.01 are within noise.

![](results/hedging.png)

**Task 4.** Same learned predictor, same traffic; only the weighting of branches changes.

| Intruders | Weighting | Loss of separation | Delay | Recovered: safety / delay |
|---|---|---|---|---|
| 18 | expectation (kit) | 2.0% [1.1, 3.5] | 59 s | 0.90 / −0.32 |
| 18 | most likely branch | 1.8% [1.0, 3.3] | 12 s | 0.91 / 0.90 |
| 18 | worst case (w > 0.1) | 4.0% [2.7, 5.9] | 55 s | 0.73 / −0.22 |
| 12 | expectation / most likely / worst case | 0.5% / 0.7% / 0.8% | 20 / −1 / 18 s | |
| 6 | expectation / most likely / worst case | 0.2% / 0.2% / 0% | −5 / −11 / −6 s | |

### What is verified, and what is a hypothesis

Verified by an experiment in this repository:
1. **Constant velocity's losses of separation follow turns, MVP's mostly do not**
   (`why_los.py`, 18 intruders, seed 0). For constant velocity, in 76% of its losses the
   intruder involved had turned more than 20° in the previous 3 minutes (median 52°).
   For MVP, this holds in only 24% of losses (median 0°). This is an association: it shows
   that the straight-line guess fails on turning aircraft, not by how much.
2. **Far from the fix, the classifier knows no more than the prior.** The simulator gives
   no other cue there. Its accuracy rises only within about 15 NM, where landing traffic
   slows down.
3. **The learned controller's extra delay comes from hedging over branches.** Keeping
   the same predictor and putting all the weight on its most likely branch removes 47 s
   of delay at 18 intruders (59 s to 12 s). Safety is comparable: 2.0% [1.1, 3.5] vs
   1.8% [1.0, 3.3] LoS. The intervals overlap widely, which does not show that the two
   are equally safe, only that we see no difference.
4. **MPPI's weighted average landing between two options is not a major cause of the
   losses of separation in the analyzed episodes** (`check_averaging.py`, 18
   intruders, seed 0, 100 episodes, about 8,800 decisions per controller, replaying the
   flown plans exactly). The test compares the cost of the
   averaged plan `J(Σ p_i U_i)` with the cost of the samples it averages `Σ p_i J_i`. The
   median difference is −0.5: the average is usually cheaper. It is larger than one step
   inside the 5 NM zone in 0.22% (constant velocity), 0.15% (learned) and 0.80% (worst
   case) of decisions, and never in the 2 minutes before a loss of separation (14, 3 and
   5 failure episodes). `results/averaging.png` shows the samples and the plan in two
   failure episodes per controller, at the decision with the largest gap before the loss
   of separation. In all six, the heavily weighted samples form one group and the plan
   lies inside it, with no split between two ways around an aircraft.
   *Limits:* we test one sampling round around each flown plan, not MPPI's three
   internal iterations, and only 22 failure episodes. The effect can exist; it is
   not what made these episodes fail.

Hypotheses, consistent with the results but not isolated by an experiment:
- *Why "most likely" stays safe* although it is wrong about 40% of the time before the
  fix: the controller re-plans every 10 s, and once the intruder starts to turn, the
  classifier becomes confident and the plan changes in time. This is the
  receding-horizon argument of the course.
- *Why the worst case is less safe at 18 intruders:* covering every plausible branch of
  12 intruders in the sector may leave no conflict-free plan, so every plan pays some
  penalty. We first suspected MPPI averaging; point 4 makes it unlikely in the
  analyzed episodes.
- *Why MVP fails against straight-flying traffic:* the rule resolves one intruder at a
  time with a 300 s look-ahead, under rate limits, and returns to the route as soon as
  the direct course looks clear. We did not test each of these separately.

## Limitations

- The simulator is small and its parameters are invented (see `README_starter.md`).
  Intruders do not react to us.
- Losses of separation are rare for the good controllers (12 of 600 episodes for learned
  at 18 intruders, 5 for true branch). That is why we compare paired episodes as well
  as intervals.
- We did not tune MPPI (`LAM`, `N_ITER`, `R_MARGIN`) or the worst case's threshold
  `0.1`, and we did not do task 5.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/make_dataset.py           # training data (seconds)
python scripts/train_predictor.py        # classifier, predictor.png (1 min)
python scripts/run_intent.py 200         # tasks 1, 3, 4: intent.json, paired.json (about 2.5 h on a laptop)
python scripts/check_protocol.py         # leakage, identical traffic, arrival rate
python scripts/why_los.py 18 200         # task 1 diagnosis (2 min)
python scripts/check_averaging.py 18 100 # the MPPI averaging check, averaging.png (10 min)
python scripts/make_figures.py           # gap.png, hedging.png
python scripts/build_explorer.py 18 200  # explorer.html (10 min)
```

`run_intent.py 20` runs in a few minutes, as a check. `explorer.html` shows the same
traffic under constant velocity, learned intent and true branch.
