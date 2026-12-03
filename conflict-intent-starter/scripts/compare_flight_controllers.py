"""Compare intent predictors on matched closed-loop MPPI flights."""
import argparse
from functools import partial
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conflict_intent import evaluate, predictors

RESULTS = ROOT / "results"
CONSTANT = "constant_velocity"
TRUE_BRANCH = "true_branch"

def load_controller(model):
    """Bind the saved parameters to the selected predictor."""
    if model == "mlp":
        from scripts.train_intent_mlp import learned, load_model

        return partial(learned, load_model())

    with np.load(RESULTS / "intent_model.npz") as saved:
        params = dict(saved)
    return partial(predictors.learned, params)

def compare_flights(reference, learned):
    """Count paired changes in separation and compare jointly completed flights."""
    completed = reference["done"] & learned["done"]
    time_change = learned["time"][completed] - reference["time"][completed]

    return {
        "saved": int((reference["los"] & ~learned["los"]).sum()),
        "made_worse": int((~reference["los"] & learned["los"]).sum()),
        "both_completed": int(completed.sum()),
        "mean_delay_change_seconds": (
            float(time_change.mean()) if completed.any() else None
        ),
    }

def run_comparison(seeds, episodes, densities, learned_controllers):
    """Return summaries and paired episode outcomes for each density."""
    controllers = {
        "direct": "direct",
        "mvp": "mvp",
        CONSTANT: predictors.constant_velocity,
        **learned_controllers,
        TRUE_BRANCH: predictors.true_branch,
    }
    results = {
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "densities": {},
    }

    for density in densities:
        direct = evaluate.batch(seeds[0], 1, density, "direct")
        direct_time = float(direct["time"][0])
        summary, raw, pooled = {}, {}, {}

        for name, controller in controllers.items():
            batches = []
            per_seed = {}
            raw[name] = {}

            for seed in seeds:
                metrics = evaluate.batch(seed, episodes, density, controller)
                batches.append(metrics)

                stats = evaluate.summary(metrics, direct_time)
                per_seed[str(seed)] = stats
                raw[name][str(seed)] = {
                    key: metrics[key].tolist()
                    for key in ("los", "time", "done")
                }

                print(
                    f"{density:2d} intruders | seed {seed} | {name:17s} | "
                    f"LoS {stats['los']:.1%} | delay {stats['delay']:+.1f} s",
                    flush=True,
                )

            pooled[name] = {
                key: np.concatenate([batch[key] for batch in batches])
                for key in batches[0]
            }
            summary[name] = {
                "pooled": evaluate.summary(pooled[name], direct_time),
                "per_seed": per_seed,
            }

        paired = {
            name: {
                reference: compare_flights(pooled[reference], pooled[name])
                for reference in controllers if reference not in learned_controllers
            }
            for name in learned_controllers
        }

        results["densities"][str(density)] = {
            "direct_time_seconds": direct_time,
            "summary": summary,
            "paired": paired,
            "per_episode": raw,
        }

    return results

def main():
    """Read experiment settings, run Task 3, and save the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="?", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[610, 611, 612])
    parser.add_argument(
        "--densities", nargs="+", type=int,
        choices=(6, 12, 18), default=[6, 12, 18],
    )
    parser.add_argument("--model", choices=("logistic", "mlp", "both"), default="mlp")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("episodes must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    if len(set(args.densities)) != len(args.densities):
        parser.error("densities must be distinct")

    models = ("logistic", "mlp") if args.model == "both" else (args.model,)
    learned_controllers = {}

    for model in models:
        try:
            learned_controllers[model] = load_controller(model)
        except FileNotFoundError:
            script = "train_intent_mlp.py" if model == "mlp" else "train_intent.py"
            parser.error(f"Train {model} first with python scripts/{script}")

    output = args.output or RESULTS / f"task3_{args.model}.json"
    results = run_comparison(
        args.seeds, args.episodes, args.densities, learned_controllers
    )
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results saved to {output}")

if __name__ == "__main__":
    main()
    