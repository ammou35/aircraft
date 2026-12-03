"""Compare the controllers on the same traffic. Usage: run_baseline.py [episodes]"""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from conflict_intent import evaluate, predictors  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTROLLERS = {"direct (no avoidance)": "direct", "MVP": "mvp",
               "MPPI, constant velocity": predictors.constant_velocity,
               "MPPI, true branch": predictors.true_branch,
               "MPPI, exact future": predictors.oracle}
DENSITY = [6, 12, 18]

out = {}
for n in DENSITY:
    t_direct = evaluate.batch(0, 1, n, "direct")["time"][0]
    print(f"\n{n} intruders, {M} episodes, seed 0")
    for name, c in CONTROLLERS.items():
        t0 = time.time()
        s = evaluate.summary(evaluate.batch(0, M, n, c), t_direct)
        print(f"  {name:28s} LoS {s['los']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  delay {s['delay']:6.1f} s"
              f"  mean |dev| {s['dev_deg']:4.1f} deg  ({time.time()-t0:.0f} s)", flush=True)
        out[f"{n}|{name}"] = s
(ROOT / "results" / "baseline.json").write_text(json.dumps(out, indent=1))
