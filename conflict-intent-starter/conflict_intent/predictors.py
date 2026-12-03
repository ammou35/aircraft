"""What will the intruders do? Each predictor answers with K possible futures.

A predictor is a function

    predict(ep, i) -> modes (n, K, H, 2), w (n, K)

`ep` is one episode from `sector.sample_traffic`, `i` the current index on the time
grid. `modes[j, k]` are positions at times t + DT_PLAN, ..., t + H * DT_PLAN of
intruder j if it follows future k, and `w[j, k]` is the probability of that future.
A predictor may look at ep["obs"][:, :i+1], ep["stream"] and ep["kind"]. It must not
look at ep["true"] or ep["branch"]. Two references do, on purpose:

- `true_branch` knows which branch each aircraft will take and nothing else. It is what
  a perfect classifier would give you, so it is the ceiling for your predictor.
- `oracle` reads the exact future positions: no noise, exact speed changes. No
  classifier can reach it. It is there to show how much is *not* about the branch.

Intruders that are not in the sector get positions far away, so they cost nothing.
"""
import jax
import jax.numpy as jnp

from . import sector as sec

DT_PLAN = 10.0
H = 48                       # 480 s
SUB = int(DT_PLAN / sec.DT)
FAR = 1e3


def _mask(active, modes):
    return jnp.where(active[:, None, None, None], modes, FAR)


def constant_velocity(ep, i):
    o = ep["obs"][:, i]
    t = DT_PLAN * jnp.arange(1, H + 1)
    vel = o[:, 3:4] * jnp.stack([jnp.cos(o[:, 2]), jnp.sin(o[:, 2])], -1)
    pos = o[:, None, :2] + t[None, :, None] * vel[:, None]
    return _mask(ep["active"][:, i], pos[:, None]), jnp.ones((o.shape[0], 1))


def oracle(ep, i):
    """The exact future positions. Beyond what any intent predictor can know."""
    idx = jnp.clip(i + SUB * jnp.arange(1, H + 1), 0, sec.NT - 1)
    act = ep["active"][:, idx]
    pos = jnp.where(act[..., None], ep["true"][:, idx, :2], FAR)
    pos = jnp.where(ep["active"][:, i][:, None, None], pos, FAR)
    return pos[:, None], jnp.ones((pos.shape[0], 1))


def branch_modes(ep, i):
    """The three futures of every intruder: from where it is now, take each branch."""
    o, st = ep["obs"][:, i], ep["stream"]
    d = sec.FIX[st] - sec.ENTRY[st]
    d = d / jnp.linalg.norm(d, axis=-1, keepdims=True)
    along = jnp.sum((sec.FIX[st] - o[:, :2]) * d, -1)
    passed = (along < 1.5).astype(jnp.float32)

    def one(oi, s, ps, b):
        s0 = jnp.array([oi[0], oi[1], oi[2], oi[3], ps])
        land = b == sec.LAND[s]

        def f(x, _):
            x2 = sec.step_intruder(x, s, b, land, 13.0, sec.V_SLOW)
            return x2, x2[:2]
        tr = jax.lax.scan(f, s0, None, length=H * SUB)[1]
        return tr[SUB - 1::SUB]

    m = jax.vmap(lambda oi, s, ps: jax.vmap(lambda b: one(oi, s, ps, b))(jnp.arange(3)))(o, st, passed)
    return _mask(ep["active"][:, i], m)


def true_branch(ep, i):
    """A perfect classifier: all the probability on the branch that will be taken."""
    return branch_modes(ep, i), jax.nn.one_hot(ep["branch"], 3)


def features(ep, i, w=24):
    """Inputs you may use to predict the branch. Start from these, change them freely.

    Per intruder: distance to the fix, heading and speed now, speed and heading change
    over the last w * DT = 120 s, plus the stream and the type (one-hot).
    """
    o = ep["obs"]
    st = ep["stream"]
    now, past = o[:, i], o[:, jnp.maximum(i - w, 0)]
    d = sec.FIX[st] - now[:, :2]
    e = sec.FIX[st] - sec.ENTRY[st]
    along = jnp.sum(d * e, -1) / jnp.linalg.norm(e, axis=-1)
    psi_in = jnp.arctan2(e[:, 1], e[:, 0])
    recent = o[:, jnp.maximum(i - jnp.arange(6), 0), 3].mean(-1)      # 30 s mean
    old = o[:, jnp.maximum(i - w + jnp.arange(6), 0), 3].mean(-1)
    x = jnp.stack([along / 40., jnp.clip(along / 40., -1, 0), sec.wrap(now[:, 2] - psi_in),
                   sec.wrap(now[:, 2] - past[:, 2]), recent / sec.KT / 450. - 1,
                   (recent - old) / sec.KT / 50.], -1)
    return jnp.concatenate([x, jax.nn.one_hot(st, 3), ep["kind"][:, None].astype(x.dtype)], -1)


# def learned(params, ep, i):
#     """YOUR PART (task 2). Return branch_modes(ep, i) and the probability of each branch.

#     The signature adds `params`, so use it as  partial(learned, params).
#     """
#     raise NotImplementedError("task 2: fit a classifier on make_dataset.py's output")

def branch_logits(params, features):
    """Standardize the features and return one score per branch."""
    standardized = (features - params["mean"]) / params["scale"]
    return standardized @ params["weights"] + params["bias"]

def learned(params, ep, i):
    """Return three possible paths per intruder and their learned probabilities."""
    probabilities = jax.nn.softmax(branch_logits(params, features(ep, i)), axis=-1)
    return branch_modes(ep, i), probabilities
