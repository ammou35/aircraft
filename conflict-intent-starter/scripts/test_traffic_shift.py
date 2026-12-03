"""Run the baseline comparison on nominal traffic and traffic with fewer landings."""
import argparse
import json
from pathlib import Path
import sys

import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conflict_intent import sector
from scripts.run_baseline import CONTROLLERS, DENSITIES, load_controller, run_comparison

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("episodes", nargs="?", type=int, default=200)
parser.add_argument("--seeds", nargs="+", type=int, default=[920, 921, 922])
parser.add_argument("--densities", nargs="+", type=int, choices=DENSITIES, default=DENSITIES)
parser.add_argument("--output", type=Path, default=ROOT / "results" / "task5_traffic_shift.json")
args = parser.parse_args()

name, mlp = load_controller("mlp")
controllers = {
    "MPPI, constant velocity": CONTROLLERS["MPPI, constant velocity"],
    "MPPI, true branch": CONTROLLERS["MPPI, true branch"],
    name: mlp,
}

landing = jnp.arange(sector.P_BRANCH.shape[-1]) == sector.LAND[:, None]
shifted = sector.P_BRANCH * jnp.where(landing[:, None, :], 1 / 3, 1)
shifted = shifted / shifted.sum(axis=-1, keepdims=True)

results = {"landing_odds_factor": 1 / 3, "regimes": {}}
for regime, probabilities in (("nominal", sector.P_BRANCH), ("shifted", shifted)):
    print(f"\n{regime} traffic", flush=True)
    results["regimes"][regime] = {
        "branch_probabilities": probabilities.tolist(),
        "closed_loop": run_comparison(
            args.seeds, args.episodes, controllers,
            densities=args.densities, branch_probs=probabilities,
        ),
    }

args.output.write_text(json.dumps(results, indent=2) + "\n")
print(f"Saved {args.output}")