"""Ours: checks of the experimental protocol.

1. Leakage: the evaluation traffic must differ from make_dataset.py's training and
   test traffic (seeds 1 and 2).
2. Identical traffic: every controller must fly against the same intruders.
3. Arrival rate: how often the ownship reaches its destination, and whether the
   episodes where it does not bias the delay.
"""
import json
import pathlib
import sys

import jax
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import evaluate, predictors  # noqa: E402
from conflict_intent import sector as sec  # noqa: E402

DATASET_SEEDS = [1, 2]        # make_dataset.py: make(1, 400) for training, make(2, 100) for testing
EVALUATION_SEEDS = [0, 3, 4]  # run_intent.py


def traffic_keys(seed, episodes):
    """The keys sample_traffic receives, in make_dataset.draw and in evaluate.episode
    (both take the first half of split(key))."""
    episode_keys = jax.random.split(jax.random.PRNGKey(seed), episodes)
    return {tuple(np.asarray(jax.random.key_data(jax.random.split(k)[0]))) for k in episode_keys}


print("1. Leakage: traffic samples shared between the dataset and the evaluation")
train, test = traffic_keys(1, 400), traffic_keys(2, 100)
print(f"   dataset train vs test: {len(train & test)} shared")
dataset = train | test
for seed in [1, 2] + EVALUATION_SEEDS:
    print(f"   evaluation seed {seed}: {len(traffic_keys(seed, 200) & dataset)} of 200 episodes"
          + ("   (seed used by the dataset)" if seed in DATASET_SEEDS else ""))

print("2. Identical traffic: same intruders for MVP and for MPPI with constant velocity")
key = jax.random.split(jax.random.PRNGKey(0), 200)[7]
traffic_mvp = evaluate.episode(key, 12, "mvp")["ep"]
traffic_mppi = evaluate.episode(key, 12, predictors.constant_velocity)["ep"]
print("   identical:", all(np.array_equal(traffic_mvp[k], traffic_mppi[k]) for k in traffic_mvp))

print("3. Arrival rate: share of episodes where the ownship reaches its destination (seeds 0, 3, 4)")
results = json.loads((ROOT / "results" / "intent.json").read_text())
for key, summary in results.items():
    print(f"   {key:45s} {summary['done']:.2%}")
# An episode that does not arrive is cut at the end of the simulation, so its "delay"
# is only a lower bound. Only MVP has such episodes: compare its delay with and without them.
for n in [6, 12, 18]:
    t_direct = evaluate.batch(0, 1, n, "direct")["time"][0]
    runs = [evaluate.batch(seed, 200, n, "mvp") for seed in EVALUATION_SEEDS]
    delay = np.concatenate([run["time"] for run in runs]) - t_direct
    arrived = np.concatenate([run["done"] for run in runs])
    print(f"   MVP, {n:2d} intruders: {np.sum(~arrived)} of {len(arrived)} do not arrive;"
          f" mean delay {delay.mean():.1f} s with them, {delay[arrived].mean():.1f} s without")
