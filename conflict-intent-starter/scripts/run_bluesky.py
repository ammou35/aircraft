"""Test the existing MPPI controllers on matched flights in headless BlueSky."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import evaluate, mppi, ownship, sector  # noqa: E402
from conflict_intent.predictors import SUB  # noqa: E402
from scripts.run_baseline import CONTROLLERS, load_controller

try:
    from scripts.run_baseline import compare_flights
except ImportError:
    def compare_flights(reference, learned):
        """Compare matched flight outcomes."""
        completed = reference["done"] & learned["done"]
        time_change = learned["time"][completed] - reference["time"][completed]
        return {
            "saved": int((reference["los"] & ~learned["los"]).sum()),
            "made_worse": int((~reference["los"] & learned["los"]).sum()),
            "both_completed": int(completed.sum()),
            "mean_delay_change_seconds": float(time_change.mean()) if completed.any() else None,
        }

INTENT_REFERENCES = ("MPPI, constant velocity", "MPPI, true branch")

ALTITUDE_FT = 25_000
TYPES = ("B763", "E190")
BS_STEP = 1.0


def add_aircraft(bs, name, aircraft_type, state, route_points=()):
    """Create an aircraft from a local state and optionally assign a waypoint route."""
    from bluesky.tools.aero import ft, nm, tas2cas

    x, y, heading, speed = state
    altitude = ALTITUDE_FT * ft
    course = (90.0 - np.degrees(heading)) % 360.0
    bs.traf.cre(name, aircraft_type, float(y / 60), float(x / 60),
                course, altitude, tas2cas(speed * nm, altitude))
    index = bs.traf.id2idx(name)
    if route_points:
        route = bs.traf.ap.route[index]
        route.swflyby = False
        for number, (wx, wy) in enumerate(route_points):
            route.addwpt(index, f"{name}{number}", route.wplatlon, float(wy / 60), float(wx / 60))
        route.direct(index, route.wpname[0])
        bs.traf.ap.setLNAV(index, True)
    return index


def read_aircraft(bs, indices):
    """Read BlueSky positions and ground motion in the units the planner expects."""
    from bluesky.tools.aero import nm

    traffic = bs.traf
    return np.stack((60 * traffic.lon[indices], 60 * traffic.lat[indices],
                     np.radians(90 - traffic.trk[indices]), traffic.gs[indices] / nm), axis=-1)


def make_planner(predictor):
    """Compile one controller decision using the existing predictor and MPPI planner."""
    @jax.jit
    def choose(key, state, mean, observations, index):
        modes, weights = predictor(observations, index)
        plan = mppi.plan(key, state, mean, modes, weights)
        return plan[0], mppi.shift(plan)

    return choose


def fly(bs, traffic, control_keys, choose=None, true_branch=False):
    """Fly one BlueSky episode and return separation, flight time, and completion metrics."""
    from bluesky.core.simtime import setdt
    from bluesky.tools.aero import nm, tas2cas

    bs.sim.reset()
    setdt(BS_STEP)
    bs.traf.cr.setmethod("OFF")
    bs.sim.op()

    stream, kind, branch = (traffic[name] for name in ("stream", "kind", "branch"))
    fixes = np.asarray(sector.FIX)[stream]
    exits = np.asarray(sector.EXIT)[stream, branch]
    reference = traffic["true"]
    entries = traffic["active"].argmax(axis=1)
    noise = traffic["obs"] - reference
    history = reference[:, :1] + noise
    active = np.zeros_like(traffic["active"])
    indices = np.full(len(stream), -1)
    slowing = np.zeros(len(stream), dtype=bool)
    # The reference traffic supplies the slowdown cue; BlueSky flies the response.
    speed_drops = reference[:, 1:, 3] < reference[:, :-1, 3] - 1e-6
    slowdown_at = reference[np.arange(len(stream)), speed_drops.argmax(axis=1), :2]
    slowdown_distance = np.where(speed_drops.any(axis=1), np.linalg.norm(fixes - slowdown_at, axis=1), -1)
    goal = np.asarray(ownship.GOAL)
    mean = jnp.broadcast_to(mppi.U0, (mppi.N_KNOT, 2))
    control = np.asarray(mppi.U0)
    min_distance, los_steps, deviation, decisions = float("inf"), 0, 0.0, 0
    own_index = None
    last = sector.I0 + evaluate.N_DEC * SUB

    for i in range(last + 1):
        for j in np.flatnonzero(entries == i):
            indices[j] = add_aircraft(bs, f"IN{j:02}", TYPES[kind[j]], reference[j, i],
                                      (fixes[j], exits[j]))
        present = indices >= 0
        states = read_aircraft(bs, indices[present])
        history[present, i] = states + noise[present, i]
        active[present, i] = (np.abs(states[:, :2]) < sector.HALF).all(axis=1)
        near_fix = np.linalg.norm(states[:, :2] - fixes[present], axis=1) <= slowdown_distance[present]
        for j in np.flatnonzero(present)[near_fix & ~slowing[present]]:
            ac = indices[j]
            speed = tas2cas(float(sector.V_SLOW) * nm, bs.traf.alt[ac])
            bs.traf.ap.selspdcmd(ac, speed)
            slowing[j] = True

        if i == sector.I0:
            own_index = add_aircraft(bs, "OWN", "A320", np.asarray(ownship.START))
        if own_index is not None:
            state = read_aircraft(bs, [own_index])[0]
            to_goal = goal - state[:2]
            done = np.linalg.norm(to_goal) < ownship.GOAL_R
            if i > sector.I0:
                distance = np.linalg.norm(states[active[present, i], :2] - state[:2], axis=1)
                nearest = float(distance.min(initial=np.inf))
                min_distance = min(min_distance, nearest)
                los_steps += nearest < sector.R_SEP
            if done or i == last:
                return dict(los=los_steps > 0, los_steps=los_steps, min_dist=min_distance,
                            time=(i - sector.I0) * sector.DT, done=done,
                            dev=deviation / max(decisions, 1))
            if (i - sector.I0) % SUB == 0:
                if choose is not None:
                    observations = dict(obs=history, active=active, stream=stream, kind=kind)
                    if true_branch:
                        observations["branch"] = branch
                    control, mean = choose(control_keys[decisions], state.astype(np.float32),
                                           mean, observations, i)
                    control = np.asarray(control)
                heading = np.arctan2(to_goal[1], to_goal[0]) + control[0]
                bs.traf.ap.selhdgcmd(own_index, (90.0 - np.degrees(heading)) % 360.0)
                bs.traf.ap.selspdcmd(own_index, tas2cas(control[1] * nm, bs.traf.alt[own_index]))
                deviation += abs(control[0])
                decisions += 1
        for _ in range(round(sector.DT / BS_STEP)):
            bs.sim.step()


def run_regime(bs, args, probabilities, planners, learned_name):
    """Reuse the baseline summaries and paired comparisons for one traffic regime."""
    results = dict(seeds=args.seeds, episodes_per_seed=args.episodes,
                   per_seed={}, pooled={}, paired={})
    for density in args.densities:
        draw = jax.jit(lambda key: sector.sample_traffic(key, density, branch_probs=probabilities))
        records = {name: [] for name in planners}
        direct_time = None
        for seed in args.seeds:
            by_seed = {name: [] for name in planners}
            for key in jax.random.split(jax.random.PRNGKey(seed), args.episodes):
                traffic_key, control_key = jax.random.split(key)
                traffic = jax.device_get(draw(traffic_key))
                control_keys = jax.random.split(control_key, evaluate.N_DEC)
                if direct_time is None:
                    direct_time = fly(bs, traffic, control_keys)["time"]
                for name, planner in planners.items():
                    by_seed[name].append(fly(bs, traffic, control_keys, planner,
                                             true_branch=name == INTENT_REFERENCES[1]))
            for name, flights in by_seed.items():
                metrics = {field: np.asarray([flight[field] for flight in flights])
                           for field in flights[0]}
                records[name].append(metrics)
                summary = evaluate.summary(metrics, direct_time)
                results["per_seed"].setdefault(f"{density}|{name}", {})[str(seed)] = summary
                print(f"{density:2d} intruders | seed {seed} | {name:25s} | "
                      f"LoS {summary['los']:.1%} | delay {summary['delay']:+.1f} s | "
                      f"completed {summary['done']:.1%}", flush=True)
        pooled = {
            name: {field: np.concatenate([batch[field] for batch in batches]) for field in batches[0]}
            for name, batches in records.items()
        }
        for name, metrics in pooled.items():
            results["pooled"][f"{density}|{name}"] = evaluate.summary(metrics, direct_time)
        results["paired"][f"{density}|{learned_name}"] = {
            name: compare_flights(pooled[name], pooled[learned_name]) for name in INTENT_REFERENCES
        }
    return results


def main():
    """Run selected BlueSky traffic regimes and save their results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="?", default=1, type=int)
    parser.add_argument("--seeds", nargs="+", default=[30], type=int)
    parser.add_argument("--densities", nargs="+", default=[6], type=int, choices=(6, 12, 18, 24))
    parser.add_argument("--regime", choices=("nominal", "shifted", "both"), default="nominal")
    parser.add_argument("--results", type=Path, help="Existing Task 5 JSON with branch probabilities")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "bluesky.json")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.densities)) != len(args.densities):
        parser.error("seeds and densities must be distinct")
    regimes = ("nominal", "shifted") if args.regime == "both" else (args.regime,)
    if args.results is None and "shifted" in regimes:
        parser.error("pass --results with your Task 5 JSON for shifted traffic")
    source = json.loads(args.results.read_text()) if args.results else {}
    probabilities = {
        regime: jnp.asarray(source["regimes"][regime]["branch_probabilities"], dtype=jnp.float32)
        if source else sector.P_BRANCH
        for regime in regimes
    }
    if args.results and args.results.resolve() == args.output.resolve():
        parser.error("--output must differ from the existing --results file")
    try:
        import bluesky as bs
    except ImportError:
        parser.error("Install BlueSky with: uv pip install 'bluesky-simulator[headless]==1.1.1'")
    try:
        learned_name, learned = load_controller("mlp")
    except FileNotFoundError:
        parser.error("Missing results/intent_mlp.npz. Train the MLP first.")
    planners = {name: make_planner(CONTROLLERS[name]) for name in INTENT_REFERENCES}
    planners[learned_name] = make_planner(learned)
    results = dict(simulator="BlueSky", regimes={})
    if "landing_odds_factor" in source:
        results["landing_odds_factor"] = source["landing_odds_factor"]
    with TemporaryDirectory(prefix="intent-bluesky-") as workdir:
        bs.init(mode="sim", detached=True, workdir=workdir)
        for regime in regimes:
            print(f"\n{regime} traffic", flush=True)
            results["regimes"][regime] = {
                "branch_probabilities": probabilities[regime].tolist(),
                "closed_loop": run_regime(bs, args, probabilities[regime], planners, learned_name),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
