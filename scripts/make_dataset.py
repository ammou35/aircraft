"""Training data for the intent predictor: features now, branch taken later.

Writes results/intent_data.npz with X (N, 10), y (N,), stream, kind, along (distance
to the fix along the inbound leg, NM; negative once past it), split ("train"/"test").
The test tracks come from different traffic samples than the training tracks.
"""
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import predictors as pr  # noqa: E402
from conflict_intent import sector as sec  # noqa: E402

N_INTR, N_T = 24, 12


def draw(key):
    k1, k2 = jax.random.split(key)
    ep = sec.sample_traffic(k1, N_INTR)
    idx = jax.random.randint(k2, (N_T,), sec.I0, sec.NT - 1)

    def at(i):
        x = pr.features(ep, i)
        return x, ep["branch"], ep["active"][:, i], ep["stream"], ep["kind"], x[:, 0] * 40.
    return jax.vmap(at)(idx)


def make(seed, n_ep):
    x, y, act, st, kd, al = jax.jit(jax.vmap(draw))(jax.random.split(jax.random.PRNGKey(seed), n_ep))
    keep = np.asarray(act).reshape(-1)
    f = lambda a: np.asarray(a).reshape((-1,) + a.shape[3:])[keep]
    return f(x), f(y), f(st), f(kd), f(al)


tr, te = make(1, 400), make(2, 100)
out = {k: np.concatenate([a, b]) for k, a, b in zip(("X", "y", "stream", "kind", "along"), tr, te)}
out["split"] = np.array(["train"] * len(tr[1]) + ["test"] * len(te[1]))
(ROOT / "results").mkdir(exist_ok=True)
np.savez_compressed(ROOT / "results" / "intent_data.npz", **out)
print({k: v.shape for k, v in out.items()})
for lo, hi in [(30, 60), (15, 30), (5, 15), (0, 5), (-100, 0)]:
    m = (out["along"] >= lo) & (out["along"] < hi)
    print(f"  {lo:5d} to {hi:3d} NM before the fix: {m.sum():6d} rows")
