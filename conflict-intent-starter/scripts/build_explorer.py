"""Build matched replays for MVP, constant-velocity MPPI, learned MLP, and true branch."""
import argparse
from functools import partial
import json
import pathlib
import sys

import jax
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conflict_intent import evaluate, predictors
from conflict_intent import sector as sec
from scripts.train_intent_mlp import learned, load_model


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("intruders", nargs="?", type=int, choices=(6, 12, 18), default=12)
parser.add_argument("episodes", nargs="?", type=int, default=25)
parser.add_argument("--seed", type=int, default=610)
parser.add_argument("--regime", choices=("nominal", "shifted"))
parser.add_argument("--results", nargs="+", type=pathlib.Path)
parser.add_argument("--output", type=pathlib.Path, default=ROOT / "explorer.html")
args = parser.parse_args()

N, M = args.intruders, args.episodes
if M < 1:
    parser.error("episodes must be positive")


def load_results(paths):
    """Load aggregate results from the baseline or Task 3 runner."""
    names = {
        "direct": "direct (no avoidance)",
        "mvp": "MVP",
        "constant_velocity": "MPPI, constant velocity",
        "true_branch": "MPPI, true branch",
        "mlp": "MPPI, learned MLP",
        "logistic": "MPPI, learned logistic",
    }
    combined = {}
    paired = {}
    branch_probs = None
    for path in paths:
        data = json.loads(path.read_text())
        if "regimes" in data:
            if args.regime is None or len(paths) != 1:
                parser.error("For Task 5, supply one results file and --regime nominal or shifted.")
            regime = data["regimes"][args.regime]
            branch_probs = np.asarray(regime["branch_probabilities"], dtype=np.float32)
            data = regime["closed_loop"]
        if "densities" in data:
            rows = {
                f"{density}|{names.get(name, name)}": summary["pooled"]
                for density, entry in data["densities"].items()
                for name, summary in entry["summary"].items()
            }
            comparisons = {
                f"{density}|{names.get(name, name)}": references
                for density, entry in data["densities"].items()
                for name, references in entry.get("paired", {}).items()
            }
        else:
            rows = data.get("pooled", data)
            comparisons = data.get("paired", {})

        if combined.keys() & rows.keys():
            parser.error("Choose one aggregate result per density and controller.")
        combined.update(rows)
        for key, references in comparisons.items():
            density, name = key.split("|", 1)
            if name != "MPPI, learned MLP":
                continue

            comparison = references.get("MPPI, constant velocity")
            if comparison is None:
                comparison = references.get("constant_velocity")

            if comparison is not None:
                paired[int(density)] = comparison

        return combined, paired, branch_probs


default_results = ROOT / "results" / "task3_mlp.json"
if not default_results.exists():
    default_results = ROOT / "results" / "baseline.json"
base, paired, branch_probs = load_results(args.results or ([default_results] if default_results.exists() else []))

try:
    learned_controller = partial(learned, load_model())
except FileNotFoundError:
    parser.error("Missing results/intent_mlp.npz. Train the MLP before rebuilding the explorer.")

CTRL = {
    "cv": ("MPPI, constant velocity", predictors.constant_velocity),
    "mlp": ("MPPI, learned MLP", learned_controller),
    "branch": ("MPPI, true branch", predictors.true_branch),
    "mvp": ("MVP (geometric rule)", "mvp"),
}

STEP = evaluate.SUB
i0 = sec.I0
forecast_times = i0 + STEP * np.arange(evaluate.N_DEC)

forecast = {
    name: jax.jit(jax.vmap(controller, in_axes=(None, 0)))
    for name, (_, controller) in CTRL.items()
    if name != "mvp"
}
forecast["mvp"] = forecast["cv"]  # MVP assumes constant velocity for intruders.

keys = jax.random.split(jax.random.PRNGKey(args.seed), M)
res, ep = {}, None

for name, (_, controller) in CTRL.items():
    run = jax.jit(jax.vmap(lambda key, c=controller: evaluate.episode(key, N, c, branch_probs=branch_probs)))
    batches = [jax.device_get(run(keys[i:i + 25])) for i in range(0, M, 25)]

    res[name] = {
        field: np.concatenate([batch[field] for batch in batches])
        for field in batches[0]
        if field != "ep"
    }
    if ep is None:
        ep = {
            field: np.concatenate([batch["ep"][field] for batch in batches])
            for field in batches[0]["ep"]
        }

t_direct = float(evaluate.batch(args.seed, 1, N, "direct")["time"][0])
los = {name: res[name]["los"] for name in CTRL}
count = {name: int(losses.sum()) for name, losses in los.items()}


def first(mask, order, n, taken):
    """Pick up to n matching episodes that have not been selected."""
    indices = [int(i) for i in order if mask[i] and int(i) not in taken][:n]
    taken.update(indices)
    return indices


def replay_forecasts(name, episode):
    """Return the probability and three-minute path for each forecast branch."""
    paths, weights = map(np.asarray, forecast[name](episode, forecast_times))
    paths = paths[..., 2:18:3, :].reshape(*weights.shape, -1)

    # Store the observed start, followed by one forecast point every 30 seconds.
    start = episode["obs"][:, forecast_times, :2].transpose(1, 0, 2)
    start = np.broadcast_to(start[:, :, None, :], (*weights.shape, 2))

    data = np.concatenate((weights[..., None], start, paths), axis=-1)
    return np.round(data.astype(np.float64), 3).tolist()


taken = set()
gap = res["cv"]["time"] - res["mlp"]["time"]
by_gap = np.argsort(-np.abs(gap))
all_mppi_safe = ~los["cv"] & ~los["mlp"] & ~los["branch"]

groups = [
    ("learned intent prevents a loss",
     first(los["cv"] & ~los["mlp"], by_gap, 2, taken)),
    ("learned intent still loses separation",
     first(los["mlp"], by_gap, 2, taken)),
    ("MVP loses separation, MPPI stays clear",
     first(los["mvp"] & all_mppi_safe, by_gap, 1, taken)),
    ("separated, with different flight times",
     first(~los["mvp"] & all_mppi_safe, by_gap, 1, taken)),
]
groups = [group for group in groups if group[1]] or [
    ("compare the four controllers", [0])
]

eps = []
for reason, indices in groups:
    for e in indices:
        tracks = ep["true"][e][:, i0::STEP]
        active = ep["active"][e][:, i0::STEP]
        episode = {field: values[e] for field, values in ep.items()}
        item = {"id": e, "why": reason, "ctrl": {}, "intr": []}

        for j in range(N):
            if active[j, :evaluate.N_DEC].any():
                item["intr"].append({
                    "id": j,
                    "x": np.round(tracks[j, :, 0], 2).tolist(),
                    "y": np.round(tracks[j, :, 1], 2).tolist(),
                    "a": "".join("1" if flag else "0" for flag in active[j]),
                })

        for name in CTRL:
            result = res[name]

            # Frame 0 starts at the departure point. Later frames follow the simulation.
            xy = np.concatenate([[[0.0, -55.0]], result["traj"][e][STEP - 1::STEP, :2]])
            distance = np.concatenate([[99.0], result["dist"][e].reshape(-1, STEP).min(1)])
            end = int(result["time"][e] / (sec.DT * STEP))

            item["ctrl"][name] = {
                "x": np.round(xy[:end + 1, 0], 2).tolist(),
                "y": np.round(xy[:end + 1, 1], 2).tolist(),
                "d": np.round(np.minimum(distance[:end + 1], 99), 2).tolist(),
                "p": np.round(result["plans"][e][:end].reshape(end, -1), 1).tolist(),
                "min": round(float(result["min_dist"][e]), 2),
                "time": float(result["time"][e]),
                "los": bool(los[name][e]),
                "done": bool(result["done"][e]),
                "forecast": replay_forecasts(name, episode),
            }

        eps.append(item)

payload = {
    "net": {
        "entry": np.asarray(sec.ENTRY).tolist(),
        "fix": np.asarray(sec.FIX).tolist(),
        "exit": np.asarray(sec.EXIT).tolist(),
        "land": np.asarray(sec.LAND).tolist(),
        "name": ["WEST", "EAST", "NORTH"],
    },
    "n": N,
    "m": M,
    "seed": args.seed,
    "dt": sec.DT * STEP,
    "t_direct": t_direct,
    "half": sec.HALF,
    "count": count,
    "ctrl": {name: {"title": title} for name, (title, _) in CTRL.items()},
    "eps": eps,
    "base": base,
    "paired": paired,
}

template = (ROOT / "scripts" / "explorer_template.html").read_text()
args.output.write_text(template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))

print(f"Saved {args.output} ({args.output.stat().st_size // 1024} KB)")
for group in groups:
    print("  ", group)
print("   losses of separation:", count, "of", M)