"""Compare the controllers on the same traffic. Usage: run_baseline.py [episodes]"""
import json
import pathlib
import sys
import time
import argparse
import numpy as np
from functools import partial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from conflict_intent import evaluate, predictors  # noqa: E402

# M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
DENSITIES = (6, 12, 18, 24)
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

def load_controller(model):
    """Load the selected checkpoint and return its named MPPI predictor."""
    if model == "logistic":
        path = ROOT / "results" / "intent_model.npz"
        with np.load(path) as saved:
            params = dict(saved)
        return "MPPI, learned logistic", partial(predictors.learned, params)

    if model == "mlp":
        from scripts.train_intent_mlp import learned, load_model

        return "MPPI, learned MLP", partial(learned, load_model())

    raise ValueError(f"Unknown model: {model}")

def compare_flights(reference, learned):
    """Compare safety and flight time on matched episodes."""
    both_completed = reference["done"] & learned["done"]
    time_change = learned["time"][both_completed] - reference["time"][both_completed]

    return {
        "saved": int((reference["los"] & ~learned["los"]).sum()),
        "made_worse": int((~reference["los"] & learned["los"]).sum()),
        "both_completed": int(both_completed.sum()),
        "mean_delay_change_seconds": (
            float(time_change.mean()) if time_change.size else None
        ),
    }


def run_comparison(seeds, episode_count, controllers, *, densities=DENSITIES, branch_probs=None):
    """Return per-seed and pooled summaries for all densities and controllers."""
    results = {
        "seeds": seeds,
        "episodes_per_seed": episode_count,
        "per_seed": {},
        "pooled": {},
        "paired": {},
    }

    for density in densities:
        direct_time = evaluate.batch(seeds[0], 1, density, "direct", branch_probs=branch_probs)["time"][0]
        pooled_by_controller = {}
        for name, controller in controllers.items():
            key = f"{density}|{name}"
            batches = []
            results["per_seed"][key] = {}

            for seed in seeds:
                start = time.perf_counter()
                metrics = evaluate.batch(seed, episode_count, density, controller, branch_probs=branch_probs)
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
            pooled_by_controller[name] = pooled

        for name in ("MPPI, learned logistic", "MPPI, learned MLP"):
            if name not in pooled_by_controller:
                continue

            results["paired"][f"{density}|{name}"] = {
                reference: compare_flights(pooled_by_controller[reference], pooled_by_controller[name],)
                for reference in ("MPPI, constant velocity", "MPPI, true branch")
            }
    return results

def main():
    """Choose which models to compare and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="?", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--densities", nargs="+", type=int, choices=(6, 12, 18, 24), default=DENSITIES)
    parser.add_argument("--model", choices=("logistic", "mlp", "both"))
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("episodes must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")

    controllers = CONTROLLERS.copy()
    if args.model:
        models = ("logistic", "mlp") if args.model == "both" else (args.model,)
        for model in models:
            try:
                name, controller = load_controller(model)
            except FileNotFoundError:
                script = "train_intent.py" if model == "logistic" else "train_intent_mlp.py"
                parser.error(f"Train {model} first with python scripts/{script}")
            controllers[name] = controller

    filename = f"task3_{args.model}.json" if args.model else "task1_baselines.json"
    output = args.output or ROOT / "results" / filename
    results = run_comparison(args.seeds, args.episodes, controllers, densities=args.densities)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results saved to {output}")

if __name__ == "__main__":
    main()