# Air traffic conflict resolution with learned intent

IFT 6162 course project. We test whether predicting which route other aircraft will take helps one controlled aircraft maintain separation and reach its destination. The learned model is a small multilayer perceptron (MLP). It predicts three branch probabilities per intruder. Model Predictive Path Integral control (MPPI) uses those probabilities to choose heading and speed commands.

The main experiment compares direct flight, Modified Voltage Potential (MVP), constant-velocity MPPI, MLP MPPI, and true-branch MPPI on matched traffic. Task 5 is the chosen extension. It evaluates the same frozen MLP after changing the landing-branch odds. Report safety and flight time separately.

## Run the project

Run the commands from the directory containing this README. Paths below are relative to that directory. The first positional argument in an evaluation command is the **number of episodes per seed and per intruder count**. For example, 200 episodes across three seeds gives 600 flights per controller at each intruder count.

### 1. Set up Python

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Mila, if you already have the project environment in `~/aircraft/.venv`, activate that environment. The following command checks for CUDA-enabled JAX in an allocated GPU session.

```bash
JAX_PLATFORMS=cuda python -c 'import jax; print(jax.devices())'
```

If that prints a CUDA device, you can prefix the training, evaluation, or explorer commands below with `JAX_PLATFORMS=cuda`. The commands also work on CPU without the prefix. If the environment has no `pip` module and you use `uv`, install the requirements with `uv pip install --python "$(command -v python)" -r requirements.txt`.

### 2. Task 1 — reproduce the baselines

```bash
python scripts/run_baseline.py 1 --seeds 0 --densities 6 \
  --output results/task1_smoke.json

python scripts/run_baseline.py 200 --seeds 0 10 20 --densities 6 12 18 \
  --output results/task1_baselines.json
```

With no `--model` argument, this runs direct flight, MVP, constant velocity, true branch, and exact future. Examine cases in which constant velocity misses a turn or MVP reacts to a conflict that eventually resolves. The starter's precomputed `results/baseline.json` is a separate reference file.

### 3. Task 2 — generate data and train the MLP

```bash
python scripts/make_dataset.py
python scripts/train_intent_mlp.py
```

The first command writes `results/intent_data.npz`. The second writes `results/intent_mlp.npz`. The command below uses the shared classification evaluator to print held-out accuracy and Brier score and save the MLP reliability plot.

```bash
python - <<'PY'
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from scripts import train_intent as metrics
from scripts.train_intent_mlp import load_model, predict_probabilities

results = Path("results")
with np.load(results / "intent_data.npz") as data:
    test = data["split"] == "test"
    probabilities = np.asarray(predict_probabilities(load_model(), data["X"][test]))
    with TemporaryDirectory() as tmp:
        metrics.RESULTS = Path(tmp)
        metrics.evaluate_classifier(probabilities, data["y"][test], data["along"][test])
        copyfile(metrics.RESULTS / "intent_calibration.png",
                 results / "intent_mlp_calibration.png")
PY
```

This calls the reporting functions in `train_intent.py` using predictions from the MLP checkpoint.

### 4. Task 3 — compare controllers on matched flights

Use the comparison script to include **direct and MVP** in the same output as the three intent comparisons. `--model mlp` selects the MLP as the learned predictor.

```bash
python scripts/compare_flight_controllers.py 1 --seeds 0 --densities 6 \
  --model mlp --output results/task3_smoke.json

python scripts/compare_flight_controllers.py 200 --seeds 0 10 20 --densities 6 12 18 \
  --model mlp --output results/task3_mlp_paired.json
```

The JSON includes pooled and per-seed summaries, per-episode loss flags and flight times, and paired comparisons between the MLP and each reference. If you only need the three intent controllers, `run_baseline.py ... --model mlp` also writes paired comparisons in a different JSON layout.

On Mila, `scripts/task3_gpu.sh` is an optional Slurm array job for densities 6, 12, and 18. It uses the paths and GPU settings saved in the script and writes one JSON per density.

```bash
TASK3_MODEL=mlp sbatch scripts/task3_gpu.sh 200 0 10 20
```

### 5. Task 5 — test the same MLP under shifted traffic

```bash
python scripts/test_traffic_shift.py 1 --seeds 30 --densities 6 \
  --landing-factor 0.3333333333333333 --output results/task5_smoke.json

python scripts/test_traffic_shift.py 200 --seeds 30 40 50 --densities 6 12 18 \
  --landing-factor 0.3333333333333333 --output results/task5_traffic_shift.json
```

The shift script evaluates constant-velocity, MLP, and true-branch MPPI under **both traffic regimes**. The MLP checkpoint is loaded once and reused. The JSON stores the branch probabilities used in each regime and the corresponding closed-loop summaries. The checked-in shift runner supports densities 6, 12, and 18.

### 6. Build the interactive explorer

```bash
python scripts/build_explorer.py 18 25 --seed 0 \
  --results results/task1_baselines.json --output explorer_task1.html

python scripts/build_explorer.py 18 25 --seed 0 \
  --results results/task3_mlp_paired.json --output explorer_task3.html

python scripts/build_explorer.py 18 25 --seed 30 \
  --results results/task5_traffic_shift.json --regime nominal \
  --output explorer_task5_nominal.html

python scripts/build_explorer.py 18 25 --seed 30 \
  --results results/task5_traffic_shift.json --regime shifted \
  --output explorer_task5_shifted.html
```

Open the generated HTML files in a browser. Here, `18 25` means **18 intruders and 25 candidate replay episodes**. The explorer simulates those candidates with the MLP checkpoint and chooses examples where controllers behave differently. Its aggregate charts use the supplied JSON. With Task 5 JSON it also reads the saved branch table, so the replays use the selected regime. The dataset used to train the MLP is separate from both the replays and the aggregate charts.

For the Slurm run, pass its three matching result files after `--results` to combine their aggregates. The files must cover distinct density/controller pairs. For Task 5, pass one file and select the regime. The explorer displays paired counts when they are present in the input JSON.

## Simulator and controllers

The sector is a 124 NM square. The ownship starts at `(0, −55)` NM and reaches the goal when it comes within 3 NM of `(0, 55)` NM. One simulation step is 5 s. The ownship updates its command every 10 s and holds it between decisions.

An ownship command is $u=(\Delta\psi,v_{\rm cmd})$. The heading command is the current course to the goal plus the offset $\Delta\psi$. The offset is limited to ±60°, and speed commands are limited to 420–480 kt. The ownship changes heading at up to 1.2°/s and speed at up to 0.4 kt/s. Using the rate-limited heading $\psi'$ and speed $v'$, its position update is

$$
(x',y')=(x,y)+\Delta t\,v'(\cos\psi',\sin\psi').
$$

Each intruder is assigned one of 36 entry slots across three streams, with at most one aircraft per slot. It flies to its stream’s fix and takes one of three branches. The branch is drawn from $P(b\mid s,c)$, where $s$ is the stream and $c$ is the aircraft type. Landing aircraft slow down with probability 0.85, compared with 0.15 for other aircraft. The slowdown starts 8–18 NM before the fix and targets 380 kt. Observations add independent Gaussian noise with standard deviations of 0.05 NM per position coordinate, 0.6° in heading, and 3 kt in speed. Intruders do not respond to the ownship.

| Controller | How it chooses the ownship command |
|---|---|
| Direct | Flies toward the goal at a commanded 450 kt with zero heading offset. Used as the flight-time reference. |
| MVP | Projects relative motion at constant velocity and pushes the ownship velocity away from predicted conflicts. |
| MPPI, constant velocity | Uses one straight-line future per intruder, with probability 1. |
| MPPI, learned MLP | Uses three branch paths per intruder, with probabilities from the MLP. |
| MPPI, true branch | Uses the same branch path model with probability 1 on the actual branch. This isolates what perfect branch labels can provide. |
| MPPI, exact future | Uses the simulator’s exact future positions. This reference also knows timing and speed changes. |

For MVP, let $r=p_{\rm intruder}-p_{\rm ownship}$ and $v_{\rm rel}=v_{\rm intruder}-v_{\rm ownship}$. It computes the time and displacement at closest approach as $t_{\rm CPA}=-r^\top v_{\rm rel}/\|v_{\rm rel}\|^2$ and $r_{\rm CPA}=r+t_{\rm CPA}v_{\rm rel}$. It checks entry into a buffered 5.25 NM zone over a 300 s lookahead. When avoidance is needed, the per-intruder velocity corrections are added together. The rule returns toward the goal when the direct course is clear with an extra margin.

## MLP features, training, and evaluation

### Data and leakage controls

The dataset uses 24 intruders per traffic episode and samples 12 observation times per episode. Rows for inactive aircraft are discarded. Each row stores ten observed features in `X`, the eventual branch label in `y`, and its stream, type, signed distance to the fix, and split.

| Seed | Purpose |
|---|---|
| 1 | Generates 400 training traffic episodes. |
| 2 | Generates 100 separate held-out traffic episodes. |
| 21 | Initializes the MLP and drives its minibatch sampling. |
| 0, 10, 20 | Example matched closed-loop seeds for Tasks 1 and 3. |
| 30, 40, 50 | Matched nominal and shifted traffic seeds in the reported Task 5 run. |

The dataset is split at traffic generation. Observations of the same aircraft from one episode stay on the same side of the split. Normalization statistics come from training rows. During inference the MLP uses current and historical observations, along with stream and type. The realized branch is reserved for supervised training, held-out scoring, and the separate true-branch reference. The scripts define a training split and a held-out test split. A hyperparameter search would need a separate validation split to keep the final test set independent of model selection.

### Features and forward pass

The signed distance $a$ to the fix is the projection of the vector from the observed position $p$ to the stream’s fix $F_s$ onto the inbound direction $e_s=(F_s-E_s)/\|F_s-E_s\|$, where $E_s$ is the stream entry. Thus $a=(F_s-p)^\top e_s$. Positive values are before the fix.

The MLP uses four groups of features.

1. Signed distance $a/40$ and its clipped version $\operatorname{clip}(a/40,-1,0)$.
2. Wrapped heading relative to the inbound leg and wrapped change in heading over the last 120 s.
3. Mean speed from the six most recent observations, scaled as $\bar v_{\rm recent}/450-1$, and the change from an earlier six-observation mean, scaled as $(\bar v_{\rm recent}-\bar v_{\rm old})/50$. These speeds are in knots.
4. Three one-hot stream indicators and one binary aircraft-type indicator.

Training normalizes each feature by $\tilde x=(x-\mu)/\max(\sigma,10^{-6})$ using training means and standard deviations. The architecture is **10 → 32 → 16 → 3**. The two hidden layers use tanh.

$$
h_1=\tanh(\tilde xW_1+b_1),\qquad
h_2=\tanh(h_1W_2+b_2),\qquad
z=h_2W_3+b_3,\qquad
p_b=\frac{\exp(z_b)}{\sum_{k=0}^2\exp(z_k)}.
$$

The network can combine cues such as slowdown, stream, and type to learn nonlinear relationships. The output is a probability distribution over the intruder’s three branches.

### Loss and optimizer

For a minibatch $B$, the model minimizes weighted cross-entropy with an L2 penalty on the weight matrices.

$$
\mathcal L_B
=\frac{\sum_{i\in B}w_i[-\log p_{i,y_i}]}{\sum_{i\in B}w_i}
+10^{-4}\sum_{\ell=1}^3\|W_\ell\|_F^2,
\qquad
w_i=\begin{cases}2,&a_i\ge 0,\\1,&a_i<0.\end{cases}
$$

Cross-entropy penalizes assigning low probability to the branch actually taken. The weight of 2 gives observations before the fix more influence, when advance knowledge can help the planner. The L2 term discourages large weights. Biases are excluded from that term.

Weights start as independent Gaussian draws scaled by $1/\sqrt{d_{\rm in}}$ and biases start at zero. Training uses 2,400 Adam steps with minibatches of 1,024 rows sampled with replacement, learning rate 0.002, moment coefficients $(0.9,0.999)$, and epsilon $10^{-8}$. The checkpoint stores each layer’s weights and biases and the training normalization statistics.

### Accuracy and calibration

- **Accuracy** is the fraction of rows for which the highest-probability branch matches the label.
- **Multiclass Brier score** is the average of $\sum_b(p_b-\mathbf 1[b=y])^2$. Lower is better. It uses all three probabilities.
- **Reliability** compares mean maximum predicted probability with observed accuracy in confidence bins. Points near the diagonal indicate that confidence in the predicted class agrees with how often it is correct.

The evaluator groups observations into five distance bins. Overall accuracy mixes difficult pre-fix predictions with easier post-fix predictions. Use the pre-fix bins to describe how early the model predicts useful intent. The saved checkpoint in this checkout gives the following held-out scores.

| Distance to fix | Rows | Accuracy | Brier score |
|---|---:|---:|---:|
| 30+ NM before | 1,236 | 58.0% | 0.562 |
| 15–30 NM before | 2,353 | 58.8% | 0.557 |
| 5–15 NM before | 1,735 | 64.5% | 0.476 |
| 0–5 NM before | 924 | 73.5% | 0.387 |
| After the fix | 14,808 | 99.4% | 0.011 |
| All test rows | 21,056 | 88.4% | 0.159 |

## How MPPI uses branch probabilities

At each decision, the predictor produces trajectories $q_{jbt}$ and weights $p_{jb}$ for intruder $j$, branch $b$, and future time $t$. The branch simulator starts from the current noisy observation and propagates one path for each branch, with a modeled slowdown for the landing path. The MLP supplies the weights. For a candidate ownship plan with positions $x_t$, MPPI computes each distance $d_{jbt}=\|x_t-q_{jbt}\|$ and applies the following distance penalty.

$$
\phi(d)=
\operatorname{clip}\!\left(\frac{5.7-d}{0.7},0,1\right)^2
+\mathbf 1[d<5]\left(1+\frac{5-d}{5}\right).
$$

The per-step separation cost is $60\sum_j\sum_b p_{jb}\phi(d_{jbt})$. A branch with 20% probability contributes 20% of its proximity penalty. MPPI evaluates each branch’s distance before weighting the penalty. Inactive intruders are placed outside the relevant distance range. The additive cost lets the planner use each intruder’s marginal probabilities without enumerating combinations of all their branches. The result is an expected penalty, with evaluation still checking for actual losses of separation.

The rollout cost adds this separation cost before the ownship reaches the goal and the following control effort at each step.

$$
0.6\,(\Delta\psi_t)^2+\frac{0.3}{48}\left(\frac{v_t^{\rm kt}-450}{30}\right)^2.
$$

Here the heading offset is in radians and $v_t^{\rm kt}$ is the commanded speed in knots. The total cost also includes terminal distance to the goal. The heading term discourages large deviations, and the speed term discourages commands far from 450 kt. Actual flight time is measured in evaluation.

A plan has **nine heading/speed knots** interpolated across 48 steps of 10 s, for a 480 s horizon. Each decision performs three updates with 384 candidate plans per update. Candidates add Gaussian perturbations with standard deviations of 22° and 15 kt to the current plan. One candidate preserves the current plan. Commands are clipped to their limits. With candidate costs $J_r$, MPPI updates the plan as follows.

$$
\alpha_r=\frac{\exp[-(J_r-\min_k J_k)/0.35]}
{\sum_s\exp[-(J_s-\min_k J_k)/0.35]},\qquad
\bar U=\sum_r\alpha_r U_r.
$$

The first plan starts with zero offset and 450 kt at every knot. The controller executes the first command, shifts the plan forward, and uses it to start the next update. Branch probabilities weight **separation penalties**, and MPPI sample weights average **candidate commands**. When left and right maneuvers have similar costs, the command average can fall between them. The current experiment uses the original update and expected separation cost.

## Task 5 distribution shift

The shift changes **which branch is sampled**, while the number of intruders is controlled by `--densities`. Within each stream and aircraft type, multiply the landing branch’s weight by $f=1/3$, leave the other weights as they are, and normalize the row. If the original landing probability is $p$, the shifted probability and odds are given by

$$
p' = \frac{fp}{1-p+fp},\qquad
\frac{p'}{1-p'}=f\frac{p}{1-p}.
$$

For example, the West stream’s regional aircraft have a nominal landing probability of 0.55. The right branch leads to the landing route, so its probability drops to about 0.289 after renormalization.

| Stream | Aircraft type | Landing branch | Nominal (left, straight, right) | Shifted (left, straight, right) |
|---|---|---|---|---|
| West | Long-haul | Right | (0.200, 0.700, 0.100) | (0.214, 0.750, 0.036) |
| West | Regional | Right | (0.100, 0.350, 0.550) | (0.158, 0.553, 0.289) |
| East | Long-haul | Left | (0.150, 0.600, 0.250) | (0.056, 0.667, 0.278) |
| East | Regional | Left | (0.550, 0.300, 0.150) | (0.289, 0.474, 0.237) |
| North | Long-haul | Left | (0.100, 0.650, 0.250) | (0.036, 0.696, 0.268) |
| North | Regional | Left | (0.500, 0.250, 0.250) | (0.250, 0.375, 0.375) |

The conditional slowdown rates, observation noise, and motion rules remain the same. Fewer landing routes can change how often slowdowns and conflicts occur, even though those rules are fixed.

In the recorded Task 5 run at 18 intruders, with 600 episodes per controller and regime, the MLP’s loss-of-separation rate was 3.67% in both regimes. Under the shift, constant-velocity MPPI was at 13.00% and true-branch MPPI was at 0.83%. Against constant velocity on the same shifted episodes, the MLP prevented 71 losses and introduced 15, with about 19 extra seconds per flight. This supports a safety benefit for the tested branch-frequency shift and shows the flight-time trade-off. The Task 5 runner measures closed-loop performance. Shifted classifier calibration would require labeled observations from shifted traffic.

## Reading the results

| Field | Meaning |
|---|---|
| `los` | Fraction of episodes with at least one sampled ownship-to-intruder distance below 5 NM. |
| `lo`, `hi` | Lower and upper limits of the 95% Wilson interval for that fraction. |
| `delay` | Mean simulated flight time minus the direct-flight reference. Negative values are possible because controllers can command above 450 kt. Check completion alongside delay. |
| `done` | Fraction of episodes that reached the goal by the end of the simulation. |
| `dev_deg` | Mean absolute commanded heading deviation in degrees, averaged over the decisions while flying. |
| `saved`, `made_worse` | On matched episodes, counts of losses avoided or introduced by the learned controller relative to a named reference. |
| `both_completed`, `mean_delay_change_seconds` | Number of episodes completed by both controllers and mean MLP minus reference time for those episodes. |

A zero observed loss rate is a finite-sample result. The comparisons describe this synthetic sector with one controlled aircraft and non-reactive intruders. Use the aggregate results for claims about rates and the selected replays to explain individual outcomes.

## File guide

| File | Role |
|---|---|
| `requirements.txt` | JAX, NumPy, and Matplotlib dependencies for the simulation and reporting workflow. |
| `conflict_intent/__init__.py` | Marks the simulator directory as a Python package. |
| `conflict_intent/sector.py` | Defines sector geometry, branch probabilities, intruder motion, and noisy observations. Accepts an alternate branch table for Task 5. |
| `conflict_intent/ownship.py` | Defines the ownship state, rate-limited motion, control limits, and goal check. |
| `conflict_intent/mvp.py` | Implements the geometric closest-approach baseline. |
| `conflict_intent/predictors.py` | Computes the ten features, constructs candidate branch trajectories, and defines constant-velocity, true-branch, exact-future, and legacy linear predictors. |
| `conflict_intent/mppi.py` | Interpolates command knots, rolls out and scores plans, updates the plan, and shifts it for the next decision. |
| `conflict_intent/evaluate.py` | Runs closed-loop episodes, batches them with JAX, and summarizes separation, flight time, completion, and heading deviation. |
| `scripts/make_dataset.py` | Generates separate nominal training and test traffic and writes the labeled feature dataset. |
| `scripts/train_intent_mlp.py` | Trains, saves, and loads the MLP and exposes its branch predictor for MPPI. |
| `scripts/train_intent.py` | Contains the legacy linear classifier and the shared held-out accuracy, Brier, and reliability reporting functions. |
| `scripts/run_baseline.py` | Runs the baseline suite or the three intent controllers, and provides checkpoint loading and paired summaries. |
| `scripts/compare_flight_controllers.py` | Runs the full Task 3 comparison including direct, MVP, and the three MPPI variants. |
| `scripts/test_traffic_shift.py` | Builds nominal and shifted branch tables and evaluates the frozen MLP and its two MPPI references. |
| `scripts/task3_gpu.sh` | Optional Mila job array for running the Task 3 densities separately. |
| `scripts/build_explorer.py` | Simulates selected replays, reads aggregate JSON, and inserts the replay and result data into the HTML template. |
| `scripts/explorer_template.html` | Source of the interactive plots, maps, controls, and tables. |
| `explorer.html` | Supplied standalone explorer. The commands above save separate HTML files for each experiment. |
| `results/` | The labeled dataset, trained checkpoints, calibration images, and saved evaluation JSON. |

The two inputs you need to rerun the MLP workflow are the source code and its Python dependencies. The dataset and checkpoint can be recreated with the commands above. Preserve the evaluation JSON, calibration figure, and final HTML files used in the report.
