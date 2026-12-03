"""Task 1 (ours): do MVP and constant velocity lose separation because of intent?

Both controllers assume the others fly straight. If that assumption causes a loss of
separation, the intruder involved should have just turned onto its branch. For each
episode with a loss of separation, we find the intruder closest to us at the first
moment below 5 NM and measure how much its true heading changed in the 3 minutes before.

Usage: why_los.py [intruders] [episodes]     (seed 0, as run_baseline.py)
"""
import pathlib
import sys

import jax
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import evaluate, predictors  # noqa: E402
from conflict_intent import sector as sec  # noqa: E402

N_INTRUDERS = int(sys.argv[1]) if len(sys.argv) > 1 else 18
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 200
LOOKBACK = int(180 / sec.DT)    # 3 minutes, in simulation steps
TURNED = 20                     # degrees: more than this counts as "it turned"

keys = jax.random.split(jax.random.PRNGKey(0), EPISODES)     # the same keys as evaluate.batch(0, ...)
for name, controller in [("MVP", "mvp"), ("MPPI, constant velocity", predictors.constant_velocity)]:
    run_all = jax.jit(jax.vmap(lambda key: evaluate.episode(key, N_INTRUDERS, controller)))
    out = jax.device_get(run_all(keys))

    heading_changes = []
    for e in np.flatnonzero(out["los"]):
        step = np.argmax(out["dist"][e] < sec.R_SEP)    # first simulation step below 5 NM
        ownship_xy = out["traj"][e][step, :2]
        i = sec.I0 + step + 1                          # dist[step] compares with the traffic at index I0 + step + 1
        intruders = out["ep"]["true"][e][:, i]          # (n, 4) = x, y, heading, speed
        distance = np.linalg.norm(intruders[:, :2] - ownship_xy, axis=1)
        distance[~out["ep"]["active"][e][:, i]] = np.inf
        j = np.argmin(distance)
        heading_before = out["ep"]["true"][e][j, i - LOOKBACK, 2]
        heading_changes.append(np.rad2deg(abs(sec.wrap(intruders[j, 2] - heading_before))))

    heading_changes = np.array(heading_changes)
    print(f"{name}: {len(heading_changes)} of {EPISODES} episodes lose separation")
    print(f"   intruder turned more than {TURNED} deg in the 3 min before: {np.mean(heading_changes > TURNED):.0%}"
          f"   (median heading change {np.median(heading_changes):.0f} deg)")
