"""Compare the controllers on the same traffic. Usage: run_baseline.py [episodes]"""
import json
import pathlib
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from conflict_intent import evaluate, predictors  # noqa: E402

# M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
DENSITIES = (6, 12, 18)
ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTROLLERS = {"direct (no avoidance)": "direct", "MVP": "mvp",
               "MPPI, constant velocity": predictors.constant_velocity,
               "MPPI, true branch": predictors.true_branch,
               "MPPI, exact future": predictors.oracle}
# DENS = [6, 12, 18]

# out = {}
# for n in DENS:
#     t_direct = evaluate.batch(0, 1, n, "direct")["time"][0]
#     print(f"\n{n} intruders, {M} episodes, seed 0")
#     for name, c in CONTROLLERS.items():
#         t0 = time.time()
#         s = evaluate.summary(evaluate.batch(0, M, n, c), t_direct)
#         print(f"  {name:28s} LoS {s['los']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  delay {s['delay']:6.1f} s"
#               f"  mean |dev| {s['dev_deg']:4.1f} deg  ({time.time()-t0:.0f} s)", flush=True)
#         out[f"{n}|{name}"] = s
# (ROOT / "results" / "baseline.json").write_text(json.dumps(out, indent=1))

def run_comparison(seeds, episode_count):
    """Return per-seed and pooled summaries for all densities and controllers."""
    results = {
        "seeds": seeds,
        "episodes_per_seed": episode_count,
        "per_seed": {},
        "pooled": {},
    }

    for density in DENSITIES:
        direct_time = evaluate.batch(seeds[0], 1, density, "direct")["time"][0]

        for name, controller in CONTROLLERS.items():
            key = f"{density}|{name}"
            batches = []
            results["per_seed"][key] = {}

            for seed in seeds:
                start = time.perf_counter()
                metrics = evaluate.batch(seed, episode_count, density, controller)
                batches.append(metrics)

                summary = evaluate.summary(metrics, direct_time)
                results["per_seed"][key][str(seed)] = summary

                print(
                    f"{density:2d} intruders  seed {seed}  {name:28s} "
                    f"LoS {summary['los']:6.1%}  delay {summary['delay']:6.1f} s  "
                    f"({time.perf_counter() - start:.1f} s)",
                    flush=True,
                )

            pooled = {
                metric: np.concatenate([batch[metric] for batch in batches])
                for metric in batches[0]
            }
            results["pooled"][key] = evaluate.summary(pooled, direct_time)

    return results

def main():
    """Read run settings and write the multi-seed comparison to a separate file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "episodes", nargs="?", type=int, default=200,
        help="episodes per seed and density",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--output", type=pathlib.Path,
        default=ROOT / "results" / "task1_baselines.json",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("episodes must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")

    results = run_comparison(args.seeds, args.episodes)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()