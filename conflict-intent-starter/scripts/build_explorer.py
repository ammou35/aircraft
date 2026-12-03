"""Build explorer.html: the same traffic flown by three controllers, side by side.

Usage: build_explorer.py [intruders] [episodes]

To add your own controller, add one line to CTRL. The page shows up to three maps; the
results charts show every controller found in results/baseline.json.
The episodes are the first ones of seed 0, as in run_baseline.py. The few that are shown
are chosen because the controllers disagree on them. They are not typical.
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

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
M = int(sys.argv[2]) if len(sys.argv) > 2 else 200
# key -> (title, controller, how it pictures the others' future: "straight" or "route")
CTRL = {
    "mvp": ("MVP (geometric rule)", "mvp", "straight"),
    "cv": ("MPPI, constant velocity", predictors.constant_velocity, "straight"),
    "branch": ("MPPI, true branch", predictors.true_branch, "route"),
}
A, B, C = CTRL     # A: rule, B: guesses, C: knows

keys = jax.random.split(jax.random.PRNGKey(0), M)
res, ep = {}, None
for k, (_, c, _) in CTRL.items():
    f = jax.jit(jax.vmap(lambda key, c=c: evaluate.episode(key, N, c)))
    out = [jax.device_get(f(keys[i:i + 20])) for i in range(0, M, 20)]
    res[k] = {a: np.concatenate([o[a] for o in out]) for a in out[0] if a != "ep"}
    if ep is None:
        ep = {a: np.concatenate([o["ep"][a] for o in out]) for a in out[0]["ep"]}
t_direct = float(evaluate.batch(0, 1, N, "direct")["time"][0])
los = {k: res[k]["los"] for k in res}
count = {k: int(v.sum()) for k, v in los.items()}


def first(mask, order, n, taken):
    idx = [int(i) for i in order if mask[i] and int(i) not in taken][:n]
    taken.update(idx)
    return idx


taken = set()
gap = res[B]["time"] - res[C]["time"]
by_gap, by_dist = np.argsort(-gap), np.argsort(res[B]["min_dist"])
groups = [
    ("the straight-line guess fails", first(los[B] & ~los[C], by_dist, 2, taken)),
    ("the rule fails, planning does not", first(los[A] & ~los[B] & ~los[C], by_gap, 2, taken)),
    ("everyone is safe, one is late", first(~los[A] & ~los[B] & ~los[C], by_gap, 1, taken)),
    ("knowing the branch is not enough", first(los[C], np.argsort(res[C]["min_dist"]), 1, taken)),
]

STEP = evaluate.SUB      # one frame per decision (10 s)
i0 = sec.I0
groups = [g for g in groups if g[1]]
eps = []
for why, idx in groups:
    for e in idx:
        tr, act = ep["true"][e][:, i0::STEP], ep["active"][e][:, i0::STEP]
        n_fr = evaluate.N_DEC
        item = {"id": e, "why": why, "ctrl": {}, "intr": []}
        for j in range(N):
            if act[j, :n_fr].any():
                item["intr"].append({"x": np.round(tr[j, :, 0], 2).tolist(), "y": np.round(tr[j, :, 1], 2).tolist(),
                                     "a": "".join("1" if q else "0" for q in act[j])})
        for k in CTRL:
            r = res[k]
            # traj[i] is the state after simulation step i; frame j is the start of decision j
            xy = np.concatenate([[[0., -55.]], r["traj"][e][STEP - 1::STEP, :2]])
            d = np.concatenate([[99.], r["dist"][e].reshape(-1, STEP).min(1)])
            end = int(r["time"][e] / (sec.DT * STEP))
            item["ctrl"][k] = {"x": np.round(xy[:end + 1, 0], 2).tolist(), "y": np.round(xy[:end + 1, 1], 2).tolist(),
                               "d": np.round(np.minimum(d[:end + 1], 99), 2).tolist(),
                               "p": np.round(r["plans"][e][:end].reshape(end, -1), 1).tolist(),
                               "min": round(float(r["min_dist"][e]), 2), "time": float(r["time"][e]),
                               "los": bool(los[k][e]), "done": bool(r["done"][e])}
        eps.append(item)

bl = ROOT / "results" / "baseline.json"
payload = {
    "net": {"entry": np.asarray(sec.ENTRY).tolist(), "fix": np.asarray(sec.FIX).tolist(),
            "exit": np.asarray(sec.EXIT).tolist(), "land": np.asarray(sec.LAND).tolist(),
            "name": ["WEST", "EAST", "NORTH"]},
    "n": N, "m": M, "dt": sec.DT * STEP, "t_direct": t_direct, "half": sec.HALF, "count": count,
    "ctrl": {k: {"title": t, "view": v} for k, (t, _, v) in CTRL.items()}, "eps": eps,
    "base": json.loads(bl.read_text()) if bl.exists() else {},
}
tpl = (ROOT / "scripts" / "explorer_template.html").read_text()
(ROOT / "explorer.html").write_text(tpl.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
print(f"explorer.html {(ROOT / 'explorer.html').stat().st_size // 1024} KB")
for g in groups:
    print("  ", g)
print("   losses of separation:", count, "of", M)
