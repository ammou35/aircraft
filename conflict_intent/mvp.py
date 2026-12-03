"""Geometric baseline: Modified Voltage Potential (Hoekstra et al. 2002).

For each intruder, extrapolate both aircraft in a straight line to the closest point
of approach (CPA). If the predicted distance there is below the separation minimum,
push the ownship's velocity away from the intruder by just enough to reach it. The
pushes add up over intruders. The pairwise formula is the one in BlueSky's
`asas/mvp.py`.

Differences with BlueSky: one aircraft resolves and the others do not cooperate, the
turn and the speed change are rate-limited, and the aircraft returns to its route as
soon as the direct velocity is clear of conflicts (BlueSky waits until each pair is
past its CPA).
"""
import jax.numpy as jnp

from .ownship import DH_MAX, V_MAX, V_MIN, course
from .sector import KT, R_SEP, wrap

LOOKAHEAD = 300.0   # s, BlueSky's default
MARGIN = 1.05
RPZ = R_SEP * MARGIN
HYST = 1.1          # the direct course must be clear by this extra factor


def pairwise(p, v, intr):
    """Relative motion of every intruder with respect to a velocity v of the ownship."""
    r = intr[:, :2] - p
    vi = intr[:, 3:4] * jnp.stack([jnp.cos(intr[:, 2]), jnp.sin(intr[:, 2])], -1)
    vrel = vi - v
    dist = jnp.linalg.norm(r, axis=-1) + 1e-6
    v2 = jnp.sum(vrel ** 2, -1) + 1e-12
    tcpa = -jnp.sum(r * vrel, -1) / v2
    dcpa = r + vrel * tcpa[:, None]
    return r, vrel, dist, v2, tcpa, dcpa


def clear(s, v, intr, active, margin):
    """Is velocity v free of predicted conflicts with every active intruder?"""
    *_, v2, tcpa, dcpa = pairwise(s[:2], v, intr)
    dabs = jnp.linalg.norm(dcpa, axis=-1)
    tin = tcpa - jnp.sqrt(jnp.clip((RPZ * margin) ** 2 - dabs ** 2, 0) / v2)
    return ~jnp.any(active & (dabs < RPZ * margin) & (tcpa > 0) & (tin < LOOKAHEAD))


def control(s, intr, active):
    """s: ownship state; intr: (n, 4) observed states now; active: (n,) bool.

    Three cases: the direct course is clear, so take it; the current velocity is clear,
    so keep it; otherwise push the velocity out of conflict (MVP).
    """
    c = course(s)
    direct = 450. * KT * jnp.array([jnp.cos(c), jnp.sin(c)])
    v = s[3] * jnp.array([jnp.cos(s[2]), jnp.sin(s[2])])
    r, vrel, dist, v2, tcpa, dcpa = pairwise(s[:2], v, intr)
    dabs = jnp.linalg.norm(dcpa, axis=-1)
    tin = tcpa - jnp.sqrt(jnp.clip(RPZ ** 2 - dabs ** 2, 0) / v2)
    conflict = active & (dabs < RPZ) & (tcpa > 0) & (tin < LOOKAHEAD)

    # push each conflict out to the edge of the protected zone at the CPA
    perp = jnp.stack([r[:, 1], -r[:, 0]], -1) / dist[:, None]
    dcpa = jnp.where((dabs < 0.01)[:, None], perp * 0.01, dcpa)
    dabs = jnp.maximum(dabs, 0.01)
    err = jnp.cos(jnp.arcsin(jnp.clip(RPZ / dist, 0, .999)) - jnp.arcsin(jnp.clip(dabs / dist, 0, .999)))
    mag = jnp.where(dist > RPZ, RPZ / err - dabs, RPZ - dabs) / jnp.abs(tcpa)
    dv = jnp.sum((conflict * mag / dabs)[:, None] * dcpa, 0)

    new = jnp.where(clear(s, direct, intr, active, HYST), direct, jnp.where(conflict.any(), v - dv, v))
    dh = wrap(jnp.arctan2(new[1], new[0]) - c)
    return jnp.array([jnp.clip(dh, -DH_MAX, DH_MAX), jnp.clip(jnp.linalg.norm(new), V_MIN, V_MAX)])
