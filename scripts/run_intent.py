"""Tasks 1, 3 and 4 (ours): every controller on the same traffic, 3 seeds, 3 densities.

Usage: run_intent.py [episodes per seed]

Seeds 0, 3, 4: make_dataset.py draws its training and test traffic from seeds 1 and 2,
and jax.random.split(key, 200) gives the first 200 keys of split(key, 400), so
evaluating on seeds 1 or 2 would replay the training traffic.

For a given seed, every controller sees the same traffic, because evaluate.batch draws
the traffic from the seed alone. Writes results/intent.json (one summary per density
and controller, in the format of the kit's baseline.json) and results/paired.json.
"""
import json
import pathlib
import sys
from functools import partial

import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import evaluate, mppi, predictors  # noqa: E402
from conflict_intent.hedging import most_likely_cost, worst_case_cost  # noqa: E402

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEEDS = [0, 3, 4]
DENSITIES = [6, 12, 18]
params = {name: jnp.asarray(value) for name, value in np.load(ROOT / "results" / "predictor.npz").items()}
learned = partial(predictors.learned, params)
# name -> (predictor, separation cost)
CONTROLLERS = {
    "direct (no avoidance)": ("direct", mppi.separation_cost),   # rules: evaluate ignores the cost
    "MVP": ("mvp", mppi.separation_cost),
    "MPPI, constant velocity": (predictors.constant_velocity, mppi.separation_cost),
    "MPPI, learned intent": (learned, mppi.separation_cost),
    "MPPI, true branch": (predictors.true_branch, mppi.separation_cost),
    "MPPI, exact future": (predictors.oracle, mppi.separation_cost),
    "MPPI, learned, most likely branch": (learned, most_likely_cost),
    "MPPI, learned, worst case": (learned, worst_case_cost),
}

summaries, paired = {}, {}
for n in DENSITIES:
    t_direct = evaluate.batch(0, 1, n, "direct")["time"][0]
    los, delay = {}, {}
    for name, (controller, cost) in CONTROLLERS.items():
        runs = [evaluate.batch(seed, EPISODES, n, controller, cost) for seed in SEEDS]
        pooled = {key: np.concatenate([run[key] for run in runs]) for key in runs[0]}
        los[name] = pooled["los"].astype(float)
        delay[name] = pooled["time"] - t_direct
        s = evaluate.summary(pooled, t_direct)
        summaries[f"{n}|{name}"] = s
        print(f"{n:2d} {name:34s} LoS {s['los']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]   delay {s['delay']:6.1f} s", flush=True)

    # Paired comparison: same episodes, so we look at the per-episode difference.
    for name in CONTROLLERS:
        for reference in ["MPPI, constant velocity", "MPPI, true branch"]:
            for metric, values in [("los", los), ("delay", delay)]:
                difference = values[name] - values[reference]
                half_width = 1.96 * difference.std() / np.sqrt(len(difference))
                paired[f"{n}|{name} minus {reference}|{metric}"] = [
                    float(difference.mean()), float(difference.mean() - half_width), float(difference.mean() + half_width)]

    # Share of the gap recovered: 0 = as bad as constant velocity, 1 = as good as true branch.
    for name in CONTROLLERS:
        for metric, values in [("los", los), ("delay", delay)]:
            cv = values["MPPI, constant velocity"].mean()
            ceiling = values["MPPI, true branch"].mean()
            paired[f"{n}|{name}|recovered {metric}"] = float((cv - values[name].mean()) / (cv - ceiling))
        print(f"   {name:34s} recovered: LoS {paired[f'{n}|{name}|recovered los']:5.2f}"
              f"   delay {paired[f'{n}|{name}|recovered delay']:5.2f}")

(ROOT / "results" / "intent.json").write_text(json.dumps(summaries, indent=1))
(ROOT / "results" / "paired.json").write_text(json.dumps(paired, indent=1))
