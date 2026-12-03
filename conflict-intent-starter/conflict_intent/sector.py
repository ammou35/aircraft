"""The sector: three traffic streams that branch, and the traffic that flies them.

Units: nautical miles, seconds, radians. x is east, y is north, headings are
measured counterclockwise from east. Speeds are in NM/s (1 kt = 1/3600 NM/s).

Each intruder enters on one of three streams, flies to the stream's fix, and there
takes one of three branches. Which branch is its *intent*. Before the fix, position
and heading say nothing about it. Three other things do, a little: the stream, the
aircraft type, and (for aircraft that will land) a speed reduction before the fix.
"""
import jax
import jax.numpy as jnp

KT = 1.0 / 3600.0
DT = 5.0            # simulation step
T0, T1 = -300.0, 1260.0
NT = int((T1 - T0) / DT) + 1
I0 = int(-T0 / DT)  # index of t = 0 on the time grid

R_SEP = 5.0         # separation minimum, NM
TURN = 1.2 * jnp.pi / 180   # intruder turn rate, rad/s
ACC = 0.7 * KT              # intruder speed change, NM/s^2
HALF = 62.0                 # sector half-width

# stream -> entry, fix, and the exits of the (left, straight, right) branches
ENTRY = jnp.array([[-60., 15.], [60., -10.], [40., 60.]])
FIX = jnp.array([[-22., 15.], [22., -10.], [18., 22.]])
EXIT = jnp.array([
    [[16., 60.], [60., 15.], [20., -60.]],
    [[-20., -60.], [-60., -10.], [-16., 60.]],
    [[10., -60.], [-29.5, -60.], [-60., 10.]],
])
# the branch of each stream that leads to the airport in the south
LAND = jnp.array([2, 0, 0])

# P(branch | stream, type), type 0 = long-haul, 1 = regional
P_BRANCH = jnp.array([
    [[0.20, 0.70, 0.10], [0.10, 0.35, 0.55]],
    [[0.15, 0.60, 0.25], [0.55, 0.30, 0.15]],
    [[0.10, 0.65, 0.25], [0.50, 0.25, 0.25]],
])
P_DECEL_LAND = 0.85   # landing aircraft slow down before the fix, most of the time
P_DECEL_OTHER = 0.15  # others sometimes do too (spacing instructions)
V_SLOW = 380.0 * KT

N_SLOT = 12           # entry slots per stream, 90 s apart


def wrap(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


def step_intruder(s, stream, branch, decel, d_dec, v_slow):
    """One DT step. s = (x, y, psi, v, passed) with passed = 1 after the fix."""
    x, y, psi, v, passed = s
    fix, exit_ = FIX[stream], EXIT[stream, branch]
    d_fix = jnp.hypot(fix[0] - x, fix[1] - y)
    passed = jnp.where(d_fix < 1.5, 1.0, passed)
    tgt = jnp.where(passed > 0.5, exit_, fix)
    psi_des = jnp.arctan2(tgt[1] - y, tgt[0] - x)
    psi = psi + jnp.clip(wrap(psi_des - psi), -TURN * DT, TURN * DT)
    slow = decel & ((passed > 0.5) | (d_fix < d_dec))
    v_des = jnp.where(slow, v_slow, v)
    v = v + jnp.clip(v_des - v, -ACC * DT, ACC * DT)
    return jnp.array([x + v * DT * jnp.cos(psi), y + v * DT * jnp.sin(psi), psi, v, passed])


def sample_traffic(key, n, noise=1.0, *, branch_probs=None):
    """Sample n intruders over one episode. Intruders do not react to the ownship.

    Returns a dict of arrays: `true` and `obs` (n, NT, 4) = (x, y, psi, v), `active`
    (n, NT), `stream`, `branch`, `kind` (n,).
    """
    ks = jax.random.split(key, 9)
    slots = jax.random.choice(ks[0], 3 * N_SLOT, (n,), replace=False)
    stream = slots // N_SLOT
    t_in = T0 + 90.0 * (slots % N_SLOT) + jax.random.uniform(ks[1], (n,), minval=-20., maxval=20.) + 20.
    kind = jax.random.bernoulli(ks[2], 0.5, (n,)).astype(jnp.int32)
    # branch = jax.random.categorical(ks[3], jnp.log(P_BRANCH[stream, kind]))
    branch_probs = P_BRANCH if branch_probs is None else jnp.asarray(branch_probs)
    branch = jax.random.categorical(ks[3], jnp.log(branch_probs[stream, kind]))
    v0 = (450. + 12. * jax.random.normal(ks[4], (n,))) * KT
    land = branch == LAND[stream]
    decel = jax.random.uniform(ks[5], (n,)) < jnp.where(land, P_DECEL_LAND, P_DECEL_OTHER)
    d_dec = jax.random.uniform(ks[6], (n,), minval=8., maxval=18.)
    i_in = jnp.round((t_in - T0) / DT).astype(jnp.int32)

    d = FIX[stream] - ENTRY[stream]
    psi0 = jnp.arctan2(d[:, 1], d[:, 0])
    s0 = jnp.stack([ENTRY[stream][:, 0], ENTRY[stream][:, 1], psi0, v0, jnp.zeros(n)], -1)

    def one(s0, st, br, dc, dd, i0):
        def f(s, i):
            s2 = step_intruder(s, st, br, dc, dd, V_SLOW)
            s2 = jnp.where(i >= i0, s2, s)
            return s2, s2[:4]
        return jax.lax.scan(f, s0, jnp.arange(NT))[1]

    true = jax.vmap(one)(s0, stream, branch, decel, d_dec, i_in)
    idx = jnp.arange(NT)[None]
    inside = (jnp.abs(true[..., 0]) < HALF) & (jnp.abs(true[..., 1]) < HALF)
    active = (idx > i_in[:, None]) & inside
    sd = noise * jnp.array([0.05, 0.05, 0.6 * jnp.pi / 180, 3.0 * KT])
    obs = true + sd * jax.random.normal(ks[7], true.shape)
    return dict(true=true, obs=obs, active=active, stream=stream, branch=branch, kind=kind)