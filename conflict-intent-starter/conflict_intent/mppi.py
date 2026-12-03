"""MPPI over the ownship's heading deviation and speed.

The decision variable is a piecewise-linear control sequence given by N_KNOT knots of
(heading deviation, speed). Its size does not depend on the traffic: intruders enter
only through the cost, which sums over intruders and over their possible futures.
Because the cost is a sum over intruders, the *expected* cost needs each intruder's
own branch probabilities and never the joint combinations.
"""
import jax
import jax.numpy as jnp

from . import ownship as own
from .predictors import DT_PLAN, H
from .sector import KT, R_SEP

N_SAMP = 384
N_KNOT = 9
N_ITER = 3
LAM = 0.35
SIG = jnp.array([22 * jnp.pi / 180, 15 * KT])
U0 = jnp.array([0.0, 450 * KT])

R_MARGIN = 0.7      # plan for 5.7 NM, so that noise does not eat the last tenth
W_SEP = 60.0        # NM of cost per step fully inside the zone
W_DH, W_V = 0.6, 0.3
W_DH, W_V = 1.2, 0.3

TK = jnp.linspace(0.0, H - 1, N_KNOT)


def knots_to_controls(k):
    return jnp.stack([jnp.interp(jnp.arange(H), TK, k[:, j]) for j in range(2)], -1)


def separation_cost(d, w):
    """d: (n, K) distances at one step, w: (n, K) probabilities. Expected penalty."""
    pen = jnp.clip((R_SEP + R_MARGIN - d) / R_MARGIN, 0, 1) ** 2 + (d < R_SEP) * (1 + (R_SEP - d) / R_SEP)
    return W_SEP * jnp.sum(w * pen)


def plan_cost(s0, k, modes, w, sep_cost=separation_cost):
    u = knots_to_controls(k)

    def f(carry, x):
        s, done = carry
        uu, m = x
        s2 = own.step(s, uu, DT_PLAN)
        s2 = jnp.where(done, s, s2)
        done = done | own.at_goal(s2)
        d = jnp.linalg.norm(m - s2[:2], axis=-1)
        c = jnp.where(done, 0.0, sep_cost(d, w))
        c += W_DH * uu[0] ** 2 + W_V * ((uu[1] / KT - 450.) / 30.) ** 2 / H
        return (s2, done), c

    (sT, _), c = jax.lax.scan(f, (s0, own.at_goal(s0)), (u, jnp.moveaxis(modes, 2, 0)))
    togo = jnp.hypot(own.GOAL[0] - sT[0], own.GOAL[1] - sT[1])
    return jnp.sum(c) + togo


def plan(key, s0, mean, modes, w, sep_cost=separation_cost):
    """N_ITER MPPI updates of the knot mean. Returns the new mean."""
    def it(mean, key):
        eps = jax.random.normal(key, (N_SAMP, N_KNOT, 2)) * SIG
        eps = eps.at[0].set(0.0)
        ks = mean + eps
        ks = ks.at[..., 0].set(jnp.clip(ks[..., 0], -own.DH_MAX, own.DH_MAX))
        ks = ks.at[..., 1].set(jnp.clip(ks[..., 1], own.V_MIN, own.V_MAX))
        J = jax.vmap(lambda k: plan_cost(s0, k, modes, w, sep_cost))(ks)
        p = jax.nn.softmax(-(J - J.min()) / LAM)
        return jnp.sum(p[:, None, None] * ks, 0), J.min()

    mean, _ = jax.lax.scan(it, mean, jax.random.split(key, N_ITER))
    return mean


PLAN_EVERY = 4      # plan_path keeps one point every 40 s


def plan_path(s0, mean):
    """Positions along the plan, for drawing."""
    def f(s, u):
        s2 = jnp.where(own.at_goal(s), s, own.step(s, u, DT_PLAN))
        return s2, s2[:2]
    return jax.lax.scan(f, s0, knots_to_controls(mean))[1][PLAN_EVERY - 1::PLAN_EVERY]


def shift(mean):
    """Warm start: move the plan one decision forward."""
    u = knots_to_controls(mean)
    u = jnp.concatenate([u[1:], u[-1:]], 0)
    return u[TK.astype(jnp.int32)]
