"""Ours: does MPPI's weighted average land between two ways around an aircraft?

MPPI's new plan is the weighted average of its samples, U = sum_i p_i U_i with
p_i proportional to exp(-J_i / LAM). If the cheap samples split into two groups (pass
left, pass right), U lies between them and its own cost J(U) is much higher than the
cost of the samples it averages, sum_i p_i J_i. If the cheap samples form one group,
J(U) is about the same or lower. So we measure, at every decision of real episodes:

    averaging gap = J(U) - sum_i p_i J_i       (cost units; 60 = one 10 s step inside 5 NM)

To test the plans that were actually flown, we replay each episode decision by decision
with the same keys, states and warm starts as evaluate.episode, and check that we get
the same plans. Then, around each plan, we draw one more round of samples as MPPI does.

The figure results/averaging.png shows, for the first two episodes with a loss of
separation of each controller, the samples (darker = more weight) and their average at
the decision with the largest gap in the 2 minutes before the loss of separation.

Usage: check_averaging.py [intruders] [episodes]     (seed 0)
"""
import pathlib
import sys
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import evaluate, mppi, predictors  # noqa: E402
from conflict_intent import ownship as own  # noqa: E402
from conflict_intent import sector as sec  # noqa: E402
from conflict_intent.hedging import worst_case_cost  # noqa: E402

N_INTRUDERS = int(sys.argv[1]) if len(sys.argv) > 1 else 18
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 40
LARGE_GAP = 60.0     # as costly as one extra step inside the 5 NM zone
BEFORE_LOS = 12      # decisions (2 minutes) before a loss of separation


def mppi_round(key, s0, plan, modes, w, cost):
    """One MPPI round around `plan`, sampled and clipped as in mppi.plan.
    Returns the averaging gap, the samples, their weights and their average."""
    noise = jax.random.normal(key, (mppi.N_SAMP, mppi.N_KNOT, 2)) * mppi.SIG
    samples = plan + noise
    samples = samples.at[..., 0].set(jnp.clip(samples[..., 0], -own.DH_MAX, own.DH_MAX))
    samples = samples.at[..., 1].set(jnp.clip(samples[..., 1], own.V_MIN, own.V_MAX))
    J = jax.vmap(lambda u: mppi.plan_cost(s0, u, modes, w, cost))(samples)
    p = jax.nn.softmax(-(J - J.min()) / mppi.LAM)
    average = jnp.sum(p[:, None, None] * samples, axis=0)
    gap = mppi.plan_cost(s0, average, modes, w, cost) - jnp.sum(p * J)
    return gap, samples, p, average


params = {name: jnp.asarray(value) for name, value in np.load(ROOT / "results" / "predictor.npz").items()}
learned = partial(predictors.learned, params)
CONTROLLERS = {
    "MPPI, constant velocity": (predictors.constant_velocity, mppi.separation_cost),
    "MPPI, learned intent": (learned, mppi.separation_cost),
    "MPPI, learned, worst case": (learned, worst_case_cost),
}
keys = jax.random.split(jax.random.PRNGKey(0), EPISODES)    # the same keys as evaluate.batch(0, ...)
fig, axes = plt.subplots(2, len(CONTROLLERS), figsize=(4 * len(CONTROLLERS), 8))

for name, (predictor, cost) in CONTROLLERS.items():
    out = jax.device_get(jax.jit(jax.vmap(lambda k: evaluate.episode(k, N_INTRUDERS, predictor, cost)))(keys))
    traffic = out["ep"]
    # the keys evaluate.episode used for its decisions
    decision_keys = jax.vmap(lambda k: jax.random.split(jax.random.split(k)[1], evaluate.N_DEC))(keys)
    # the ownship's state at the start of each decision
    states = np.concatenate([np.tile(own.START, (EPISODES, 1, 1)),
                             out["traj"][:, evaluate.SUB - 1::evaluate.SUB][:, :-1]], axis=1)
    decision_start_time = np.arange(evaluate.N_DEC) * evaluate.SUB * sec.DT
    flying = decision_start_time[None, :] < out["time"][:, None]       # (episodes, decisions)

    plan_step = jax.jit(jax.vmap(lambda k, s, m, ep, i: mppi.plan(k, s, m, *predictor(ep, i), cost),
                                 in_axes=(0, 0, 0, 0, None)))
    gap_step = jax.jit(jax.vmap(lambda k, s, m, ep, i: mppi_round(k, s, m, *predictor(ep, i), cost)[0],
                                in_axes=(0, 0, 0, 0, None)))
    path_step = jax.jit(jax.vmap(mppi.plan_path))

    plan = jnp.broadcast_to(mppi.U0, (EPISODES, mppi.N_KNOT, 2))
    gaps, plans, largest_path_error = [], [], 0.0
    for k in range(evaluate.N_DEC):
        i = sec.I0 + k * evaluate.SUB
        plan = plan_step(decision_keys[:, k], states[:, k], plan, traffic, i)
        plans.append(plan)
        path_error = np.abs(path_step(states[:, k], plan) - out["plans"][:, k])[flying[:, k]]
        largest_path_error = max(largest_path_error, float(path_error.max(initial=0.0)))
        gaps.append(gap_step(jax.random.split(jax.random.PRNGKey(k), EPISODES), states[:, k], plan, traffic, i))
        plan = jax.vmap(mppi.shift)(plan)
    gaps = np.stack(gaps, axis=1)                    # (episodes, decisions)

    # decisions in the 2 minutes before the first loss of separation of each episode
    first_los_decision = np.argmax(out["dist"] < sec.R_SEP, axis=1) // evaluate.SUB
    before_los = np.zeros_like(flying)
    for e in np.flatnonzero(out["los"]):
        before_los[e, max(first_los_decision[e] - BEFORE_LOS, 0):first_los_decision[e] + 1] = True

    print(f"{name}   (replayed plans match the episodes to {largest_path_error:.1e} NM)")
    print(f"   all decisions: median gap {np.median(gaps[flying]):6.2f}, 99th percentile {np.percentile(gaps[flying], 99):6.1f},"
          f" share above {LARGE_GAP:.0f}: {np.mean(gaps[flying] > LARGE_GAP):.2%}")
    if before_los.any():
        print(f"   2 min before a loss of separation ({out['los'].sum()} episodes):"
              f" share above {LARGE_GAP:.0f}: {np.mean(gaps[before_los] > LARGE_GAP):.2%}")

    # Inspect the candidate plans in the first two episodes with a loss of separation.
    for row, e in enumerate(np.flatnonzero(out["los"])[:2]):
        k = int(np.argmax(np.where(before_los[e], gaps[e], -np.inf)))     # the worst decision in the window
        i = sec.I0 + k * evaluate.SUB
        episode_e = {a: v[e] for a, v in traffic.items()}
        modes, w = predictor(episode_e, i)
        gap, samples, p, average = mppi_round(jax.random.split(jax.random.PRNGKey(k), EPISODES)[e],
                                              states[e, k], plans[k][e], modes, w, cost)
        sample_paths = jax.vmap(lambda u: mppi.plan_path(states[e, k], u))(samples)     # (samples, 12, 2)
        ax = axes[row, list(CONTROLLERS).index(name)]
        for n in np.argsort(p):                                             # heaviest samples drawn last
            ax.plot(sample_paths[n, :, 0], sample_paths[n, :, 1], color="#2a78d6", lw=0.8,
                    alpha=float(0.03 + 0.97 * p[n] / p.max()))
        average_path = mppi.plan_path(states[e, k], average)
        ax.plot(average_path[:, 0], average_path[:, 1], color="black", lw=2, label="average (the plan)")
        for j in np.flatnonzero(episode_e["active"][:, i]):                 # predicted futures, 3 min
            for b in range(w.shape[1]):
                ax.plot(modes[j, b, :18, 0], modes[j, b, :18, 1], color="#c2417f", lw=1, alpha=float(0.15 + 0.85 * w[j, b]))
        ax.plot(*states[e, k, :2], "k^")
        ax.set(xlim=(states[e, k, 0] - 35, states[e, k, 0] + 35), ylim=(states[e, k, 1] - 10, states[e, k, 1] + 60),
               aspect="equal", title=f"{name}\nepisode {e}, t = {k * 10} s, gap {float(gap):.1f}")
        ax.title.set_fontsize(9)
axes[0, 0].legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(ROOT / "results" / "averaging.png", dpi=130)
