"""Closed-loop episodes and their metrics."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import mppi, mvp
from . import ownship as own
from . import sector as sec
from .predictors import DT_PLAN, SUB

N_DEC = int(sec.T1 / DT_PLAN) - 1


def episode(key, n, controller, sep_cost=mppi.separation_cost, *, branch_probs=None):
    """controller: "direct", "mvp", or a predictor function for MPPI."""
    k_tr, k_c = jax.random.split(key)
    ep = sec.sample_traffic(k_tr, n, branch_probs=branch_probs)
    mean0 = jnp.broadcast_to(mppi.U0, (mppi.N_KNOT, 2))

    def dec(carry, x):
        s, mean, done = carry
        j, k = x
        i = sec.I0 + j * SUB
        plan = None
        if controller == "direct":
            u = mppi.U0
        elif controller == "mvp":
            u = mvp.control(s, ep["obs"][:, i], ep["active"][:, i])
        else:
            modes, w = controller(ep, i)
            mean = mppi.plan(k, s, mean, modes, w, sep_cost)
            u = mean[0]
            plan = mppi.plan_path(s, mean)
            mean = mppi.shift(mean)
        if plan is None:   # rules do not plan: draw the commanded velocity, held
            psi = own.course(s) + u[0]
            t = DT_PLAN * mppi.PLAN_EVERY * jnp.arange(1, 13)
            plan = s[:2] + (u[1] * t)[:, None] * jnp.array([jnp.cos(psi), jnp.sin(psi)])

        def sim(c, m):
            s, done = c
            s2 = jnp.where(done, s, own.step(s, u, sec.DT))
            done = done | own.at_goal(s2)
            tr, act = ep["true"][:, i + m + 1, :2], ep["active"][:, i + m + 1]
            d = jnp.where(act, jnp.linalg.norm(tr - s2[:2], axis=-1), 1e3).min()
            d = jnp.where(done, 1e3, d)
            return (s2, done), (s2, d, ~done)
        (s, done), (tr, d, fl) = jax.lax.scan(sim, (s, done), jnp.arange(SUB))
        return (s, mean, done), (tr, d, fl, u, plan)

    xs = (jnp.arange(N_DEC), jax.random.split(k_c, N_DEC))
    carry0 = (own.START, mean0, jnp.array(False))
    (*_, done), (tr, d, fl, u, plans) = jax.lax.scan(dec, carry0, xs)
    tr, d, fl = tr.reshape(-1, 4), d.reshape(-1), fl.reshape(-1)
    los = d < sec.R_SEP
    flying = fl.reshape(N_DEC, SUB)[:, 0]
    dev = jnp.sum(jnp.abs(u[:, 0]) * flying) / jnp.maximum(flying.sum(), 1)
    return dict(min_dist=d.min(), los=los.any(), los_steps=los.sum(), time=fl.sum() * sec.DT,
                done=done, dev=dev, traj=tr, dist=d, plans=plans, ep=ep)


def batch(seed, m, n, controller, sep_cost=mppi.separation_cost, chunk=25, *, branch_probs=None):
    f = jax.jit(jax.vmap(lambda k: {a: v for a, v in episode(k, n, controller, sep_cost, branch_probs=branch_probs).items()
                                    if a not in ("traj", "dist", "plans", "ep")}))
    keys = jax.random.split(jax.random.PRNGKey(seed), m)
    out = [jax.device_get(f(keys[i:i + chunk])) for i in range(0, m, chunk)]
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def summary(r, t_direct):
    """Loss-of-separation rate (95% Wilson interval), delay, and workload."""
    p, n = float(r["los"].mean()), len(r["los"])
    z = 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(n=n, los=p, lo=float(c - h), hi=float(c + h), delay=float((r["time"] - t_direct).mean()),
                dev_deg=float(np.rad2deg(r["dev"]).mean()), done=float(r["done"].mean()))
