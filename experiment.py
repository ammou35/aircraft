"""Compare DIRECT, native MVP, MPPI and PPO/SAC on HorizontalCREnv-v0."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np
import bluesky as bs
from bluesky_gym.envs import horizontal_cr_env as horizontal_cr

from environment import DENSITY, make_environment
from mpc import NM, MPPI, IntentModel, Tracker, rollout, wrap


SIM_DT = 5.0
HORIZON = 12
MPPI_BLOCK_STEPS = 5

R_EARTH = 6371000.0
OWNSHIP_ID = "KL001"

# ============================================================
# 1. MAIN EXPERIMENT
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--decisions", type=int, default=60)
    parser.add_argument("--train-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--densities", nargs="+", choices=DENSITY, default=["medium"])
    parser.add_argument("--rl-model")
    parser.add_argument("--rl-algo", choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    if min(args.episodes, args.train_episodes, args.decisions) < 1:
        parser.error("Episode and decision counts must be positive")

    output = Path(args.output) / "horizontal"
    output.mkdir(parents=True, exist_ok=True)

    policies = ["DIRECT", "MVP", "MPPI"]
    if args.rl_model:
        policies.append("RL")

    episode_results = []
    predictor_results = []
    validation_results = []

    for density in args.densities:
        env = make_environment(density)

        try:
            # 1. Validate our physical model against BlueSky.
            validation = validate(env, range(30000, 30003), 10)
            validation_results.append({"density": density, **validation})

            # 2. Train and test the intruder predictor.
            predictor, errors = train_predictor(env, density, args.train_episodes, output)
            predictor_results.extend(errors)

            # 3. Load the trained PPO/SAC policy.
            rl_model = load_rl_model(args, density, env)

            # 4. Compare controllers on identical scenarios.
            replay = {}

            for seed in range(args.seed, args.seed + args.episodes):
                same_scenario_results = []

                for policy in policies:
                    result, frames, goals = run_episode(
                        env, policy, seed, args.decisions,
                        predictor, density, rl_model
                    )

                    episode_results.append(result)
                    same_scenario_results.append(result)

                    if seed == args.seed:
                        replay[policy] = {
                            "frames": frames,
                            "goals": goals,
                            "metrics": result
                        }

                    print(
                        f"{density} | {policy} | seed={seed} | "
                        f"reward={result['env_return']} | "
                        f"LoS={result['loss_events']} | "
                        f"reached={result['reached']}"
                    )

                # Verify that all controllers started from the same scenario.
                signatures = {result["initial_state"] for result in same_scenario_results}

                if len(signatures) != 1:
                    raise RuntimeError("Initial scenarios differ")

            # 5. Generate the comparative animation.
            replay_folder = output / density
            replay_folder.mkdir(exist_ok=True)
            write_replay(replay_folder, replay)

        finally:
            env.close()

    # 6. Save experimental results.
    write_csv(output / "episodes.csv", episode_results)
    write_csv(output / "summary.csv", summarise(episode_results))
    write_csv(output / "intent_model.csv", predictor_results)
    write_csv(output / "validation.csv", validation_results)

    print(f"Results saved in {output}")


def load_rl_model(args, density, env):
    if not args.rl_model:
        return None

    from stable_baselines3 import PPO, SAC

    model_path = args.rl_model.format(density=density)
    algorithm = PPO if args.rl_algo == "PPO" else SAC
    model = algorithm.load(model_path, device="cpu")

    # Each traffic density has a different observation size.
    if model.observation_space != env.observation_space:
        raise ValueError(f"RL observation space incompatible with {density}")

    if model.action_space != env.action_space:
        raise ValueError("RL action space incompatible with environment")

    return model


# ============================================================
# 2. SIMULATION
# ============================================================

def run_episode(env, policy, seed, decisions, predictor, density, rl_model=None):
    """Run one controller and record its performance."""

    observation, center, goal = reset_episode(env, seed)
    fleet = read_traffic(center)
    initial_state = signature(fleet, goal)

    # Initialize the selected controller.
    if policy == "MVP":
        enable_mvp(env, fleet)

    if policy == "MPPI":
        reward_terms = {
            "reach": horizontal_cr.REACH_REWARD,
            "drift": horizontal_cr.DRIFT_PENALTY,
            "intrusion": horizontal_cr.INTRUSION_PENALTY,
            "reach_m": 1000 * horizontal_cr.DISTANCE_MARGIN,
            "intrusion_m": horizontal_cr.INTRUSION_DISTANCE * NM
        }

        controller = MPPI(
            substeps=MPPI_BLOCK_STEPS,
            horizon=HORIZON,
            max_dhdg=np.radians(horizontal_cr.D_HEADING),
            seed=seed,
            reward=reward_terms,
            replan_steps=1,
            arrival_interval=horizontal_cr.ACTION_FREQUENCY
        )

        tracker = Tracker()

    # Initialize evaluation metrics.
    scores = Scores(
        fleet, {OWNSHIP_ID: goal},
        dt=SIM_DT,
        limit_nm=horizontal_cr.INTRUSION_DISTANCE
    )

    frames = [record(0, fleet, native_separation())]
    decision_times_ms = []

    episode_reward = 0.0
    fallbacks = 0
    reached_goal = False
    elapsed_time = 0.0
    start_time = float(bs.sim.simt)

    # Record the actual state after every 5-second simulator step.
    def record_step():
        nonlocal fleet, elapsed_time

        elapsed_time = float(bs.sim.simt) - start_time
        fleet = read_traffic(center)
        separation = native_separation()

        scores.update(fleet, separation)
        frames.append(record(elapsed_time, fleet, separation))

    def choose_mppi_action(steps_until_reward):
        nonlocal fallbacks

        computation_start = perf_counter()

        observation = env.unwrapped._get_obs()

        own = read_ownship()
        intruders, relative_goal = decode(observation, own, horizontal_cr)

        tracker.update(intruders)
        forecast, uncertainty = tracker.forecast(predictor, intruders)

        action, fallback = controller.act(
            own, relative_goal, forecast, uncertainty,
            steps_until_reward=steps_until_reward
        )

        fallbacks += int(fallback)

        decision_times_ms.append(
            1000 * (perf_counter() - computation_start)
        )

        return action

    if bs.sim.simt > 0 and not np.isclose(bs.sim.simdt, SIM_DT):
        raise RuntimeError(f"Expected simulator timestep of {SIM_DT} s")

    # Main control loop: observe -> decide -> act.
    for _ in range(decisions):
        computation_start = perf_counter()

        if policy == "DIRECT":
            drift = np.arctan2(
                observation["sin_drift"][0],
                observation["cos_drift"][0]
            )

            action = np.array([
                -drift / np.radians(horizontal_cr.D_HEADING)
            ])

        elif policy in ("MVP", "MPPI"):
            action = None

        elif policy == "RL":
            action, _ = rl_model.predict(observation, deterministic=True)

        else:
            raise ValueError(f"Unknown policy: {policy}")

        if policy not in ("MVP", "MPPI"):
            decision_times_ms.append(
                1000 * (perf_counter() - computation_start)
            )

        observation, reward, terminated, truncated, _ = advance_simulation(
            env,
            action,
            record_step,
            choose_action=choose_mppi_action if policy == "MPPI" else None
        )

        episode_reward += float(reward)
        reached_goal = bool(terminated)

        if terminated or truncated:
            break

    mean_decision_time = round(mean(decision_times_ms), 3) if decision_times_ms else None

    result = {
        "policy": policy,
        "density": density,
        "seed": seed,
        "initial_state": initial_state,
        "intruders": len(fleet) - 1,
        "sim_time_s": elapsed_time,
        "env_return": round(episode_reward, 3),
        "reached": reached_goal,
        "time_to_goal_s": elapsed_time if reached_goal else None,
        "fallbacks": fallbacks if policy == "MPPI" else None,
        "mean_decision_ms": mean_decision_time,
        **scores.summary(fleet)
    }

    return result, frames, {OWNSHIP_ID: goal.tolist()}


def reset_episode(env, seed):
    """Generate a reproducible initial scenario."""

    # HorizontalCR also uses NumPy's global random generator.
    np.random.seed(seed)
    observation, _ = env.reset(seed=seed)

    # Disable native conflict resolution unless MVP is selected.
    bs.stack.stack("ASAS OFF")
    bs.stack.process()

    # Initialize performance limits before the first MPPI decision.
    bs.traf.perf.update(SIM_DT)

    center = (float(bs.traf.lat[0]), float(bs.traf.lon[0]))

    goal = xy_from_latlon(
        env.unwrapped.wpt_lat[0],
        env.unwrapped.wpt_lon[0],
        center
    )

    return observation, center, goal


def advance_simulation(env, action, on_sample, choose_action=None):
    """Execute a native Gym step, optionally replanning at each simulator step."""

    native_env = env.unwrapped
    original_step = bs.sim.step
    original_action = native_env._get_action

    step_index = 0

    def step_and_record(*args, **kwargs):
        nonlocal step_index

        if choose_action is not None:
            steps_until_reward = horizontal_cr.ACTION_FREQUENCY - step_index

            new_action = choose_action(steps_until_reward)
            original_action(new_action)

        original_step(*args, **kwargs)
        on_sample()

        step_index += 1

    with patch.object(bs.sim, "step", new=step_and_record):

        if action is None or choose_action is not None:
            # MVP controls the aircraft internally.
            # MPPI provides its own commands every simulator step.
            with patch.object(native_env, "_get_action", new=lambda action: None):
                return env.step(np.zeros(1))

        return env.step(np.asarray(np.clip(action, -1, 1), dtype=float))


def enable_mvp(env, fleet):
    """Activate native BlueSky MVP and waypoint navigation."""

    waypoint_lat = env.unwrapped.wpt_lat[0]
    waypoint_lon = env.unwrapped.wpt_lon[0]

    intruder_ids = [
        aircraft_id for aircraft_id in fleet
        if aircraft_id != OWNSHIP_ID
    ]

    commands = [
        "ASAS ON",
        "CDMETHOD StateBased",
        "RESO MVP",
        "ZONER 5",
        "ZONEDH 1000",
        "DTLOOK 300",
        f"ADDWPT {OWNSHIP_ID} {waypoint_lat} {waypoint_lon}",
        f"LNAV {OWNSHIP_ID} ON",
        "RESOOFF " + " ".join(intruder_ids)
    ]

    bs.stack.stack("; ".join(commands))
    bs.stack.process()


# ============================================================
# 3. MPPI PREPARATION
# ============================================================

def read_ownship():
    """Read the ownship's state and physical maneuvering limits."""

    traffic = bs.traf

    speed_target = traffic.perf.limits(
        traffic.ap.tas[:1],
        traffic.ap.vs[:1],
        traffic.ap.alt[:1],
        traffic.ax[:1]
    )[0][0]

    return {
        "xy": np.zeros(2),  # Local frame centered on the ownship
        "heading": np.radians(float(traffic.hdg[0])),
        "speed": float(traffic.gs[0]),
        "tas": float(traffic.tas[0]),
        "tas_target": float(speed_target),
        "axmax": float(traffic.perf.axmax[0]),
        "bank": float(traffic.ap.bankdef[0]),
        "simdt": SIM_DT
    }


def decode(observation, own, env_config):
    """Convert native observations into physical aircraft states."""

    own_heading = own["heading"]
    own_speed = own["speed"]

    # Undo BlueSky-Gym's normalization.
    distance_scale_m = 1000 * env_config.WAYPOINT_DISTANCE_MAX
    speed_scale = env_config.AC_SPD

    distances_m = observation["intruder_distance"] * distance_scale_m

    # Recover the bearing from its sine and cosine.
    relative_bearings = np.arctan2(
        observation["sin_difference_pos"],
        observation["cos_difference_pos"]
    )

    absolute_bearings = own_heading - relative_bearings

    # Invert BlueSky-Gym's relative velocity encoding.
    velocity_component_x = -observation["x_difference_speed"] * speed_scale
    velocity_component_y = own_speed - observation["y_difference_speed"] * speed_scale

    intruders = {}

    for i in range(len(distances_m)):
        distance = distances_m[i]
        bearing = absolute_bearings[i]

        # Position relative to the ownship in north/east metres.
        north = distance * np.cos(bearing)
        east = distance * np.sin(bearing)

        relative_heading = np.arctan2(velocity_component_y[i], velocity_component_x[i])
        heading = wrap(own_heading - relative_heading)
        speed = np.hypot(velocity_component_x[i], velocity_component_y[i])

        intruders[str(i)] = {
            "xy": np.array([north, east]),
            "heading": heading,
            "speed": float(speed)
        }

    # Decode the waypoint using the same convention.
    drift = np.arctan2(observation["sin_drift"][0], observation["cos_drift"][0])
    waypoint_bearing = own_heading - drift
    waypoint_distance = observation["waypoint_distance"][0] * distance_scale_m

    goal = waypoint_distance * np.array([
        np.cos(waypoint_bearing),
        np.sin(waypoint_bearing)
    ])

    return intruders, goal


def collect_tracks(env, seeds, samples):
    """Collect intruder trajectories at 5-second intervals for supervised learning."""

    tracks = []

    for seed in seeds:
        _, center, _ = reset_episode(env, seed)
        aircraft_tracks = {}

        for _ in range(samples):
            observation = env.unwrapped._get_obs()
            own = read_ownship()
            intruders, _ = decode(observation, own, horizontal_cr)

            own_position = xy_from_latlon(
                float(bs.traf.lat[0]),
                float(bs.traf.lon[0]),
                center
            )

            for aircraft_id, intruder in intruders.items():
                # Convert ownship-relative positions into a fixed frame.
                position = own_position + intruder["xy"]
                sample = [position[0], position[1], intruder["heading"], intruder["speed"]]

                aircraft_tracks.setdefault(aircraft_id, []).append(sample)

            # Collect training data without issuing a new control command.
            bs.sim.step()

        for track in aircraft_tracks.values():
            tracks.append(np.array(track))

    return tracks


def train_predictor(env, density, train_episodes, output):
    """Train and evaluate the predictor on separate scenarios."""

    prediction_steps = MPPI_BLOCK_STEPS * HORIZON

    predictor = IntentModel(steps=prediction_steps, dt=SIM_DT, lag=1)

    track_length = prediction_steps + 60

    training_seeds = range(10000, 10000 + train_episodes)

    test_episodes = max(2, train_episodes // 4)
    test_seeds = range(20000, 20000 + test_episodes)

    predictor.fit(collect_tracks(env, training_seeds, track_length))
    test_rmse = predictor.error(collect_tracks(env, test_seeds, track_length))
    predictor.save(output / f"intent_model_{density}.npz")

    results = []

    # Report prediction errors at 5, 150 and 300 seconds.
    for step in (0, prediction_steps // 2 - 1, prediction_steps - 1):
        results.append({
            "density": density,
            "lead_time_s": (step + 1) * SIM_DT,
            "train_sigma_m": round(float(predictor.sigma[step]), 1),
            "heldout_rmse_m": round(float(test_rmse[step]), 1)
        })

    print(f"{density}: predictor RMSE = {test_rmse[-1]:.0f} m")

    return predictor, results


def validate(env, seeds, decisions):
    """Compare our internal model with actual BlueSky transitions."""

    rng = np.random.default_rng(0)

    position_errors = []
    heading_errors = []
    speed_errors = []
    observation_errors = []

    for seed in seeds:
        observation, center, _ = reset_episode(env, seed)

        for _ in range(decisions):
            own = read_ownship()
            fleet = read_traffic(center)
            own_position = fleet[OWNSHIP_ID]["xy"]

            # Validate observation decoding.
            intruders, _ = decode(observation, own, horizontal_cr)

            for aircraft_id, intruder in intruders.items():
                actual_position = fleet[aircraft_id]["xy"]
                decoded_position = own_position + intruder["xy"]

                distance = np.linalg.norm(actual_position - own_position)
                error = np.linalg.norm(decoded_position - actual_position)

                observation_errors.append((distance, error))

            # Predict the result of a random action.
            action = rng.uniform(-1, 1, size=1)

            predicted_positions, predicted_headings, predicted_speeds = rollout(
                own,
                action[None],
                horizontal_cr.ACTION_FREQUENCY,
                np.radians(horizontal_cr.D_HEADING)
            )

            # Record the actual states produced by BlueSky.
            actual_states = []

            def record_actual_state():
                aircraft = read_traffic(center)[OWNSHIP_ID]

                actual_states.append((
                    aircraft["xy"] - own_position,
                    aircraft["heading"],
                    float(bs.traf.tas[0])
                ))

            observation, _, terminated, truncated, _ = advance_simulation(
                env, action, record_actual_state
            )

            # Compare predicted and actual states every 5 seconds.
            for step, actual in enumerate(actual_states):
                actual_position, actual_heading, actual_speed = actual

                position_error = np.linalg.norm(predicted_positions[0, step] - actual_position)
                heading_error = abs(np.degrees(wrap(predicted_headings[0, step] - actual_heading)))
                speed_error = abs(predicted_speeds[0, step] - actual_speed)

                position_errors.append(position_error)
                heading_errors.append(heading_error)
                speed_errors.append(speed_error)

            if terminated or truncated:
                break

    nearby_errors = [
        error for distance, error in observation_errors
        if distance < 50000
    ]

    relative_errors = [
        error / distance for distance, error in observation_errors
        if distance > 0
    ]

    return {
        "transitions": len(position_errors),
        "max_position_error_m": round(max(position_errors), 3),
        "mean_position_error_m": round(mean(position_errors), 3),
        "max_heading_error_deg": round(max(heading_errors), 4),
        "max_speed_error_ms": round(max(speed_errors), 4),
        "max_decode_error_within_50km_m": round(max(nearby_errors or [0]), 3),
        "max_decode_error_pct_of_range": round(100 * max(relative_errors or [0]), 3)
    }


# ============================================================
# 4. EVALUATION AND VISUALIZATION
# ============================================================

def xy_from_latlon(lat, lon, center):
    """Convert geographic coordinates into local north/east metres."""

    north = np.radians(lat - center[0]) * R_EARTH
    east = np.radians(lon - center[1]) * R_EARTH * np.cos(np.radians(lat))

    return np.array([north, east])


def read_traffic(center):
    """Read simulator truth for evaluation, not MPPI prediction."""

    fleet = {}

    for i, aircraft_id in enumerate(bs.traf.id):
        latitude = float(bs.traf.lat[i])
        longitude = float(bs.traf.lon[i])

        fleet[str(aircraft_id)] = {
            "xy": xy_from_latlon(latitude, longitude, center),
            "heading": np.radians(float(bs.traf.hdg[i])),
            "speed": float(bs.traf.gs[i]),
            "alt": float(bs.traf.alt[i]),
            "lat": latitude,
            "lon": longitude
        }

    return fleet


def native_separation():
    """Measure separation using BlueSky's native distance function."""

    distances = {}

    for i in range(1, bs.traf.ntraf):
        _, distance_nm = bs.tools.geo.kwikqdrdist(
            bs.traf.lat[0], bs.traf.lon[0],
            bs.traf.lat[i], bs.traf.lon[i]
        )

        distances[str(bs.traf.id[i])] = float(distance_nm)

    return distances


class Scores:
    """Track safety and route efficiency throughout an episode."""

    def __init__(self, initial, goals, dt=1.0, limit_nm=5.0):
        self.start = initial[OWNSHIP_ID]["xy"].copy()
        self.previous = self.start.copy()
        self.goal = goals[OWNSHIP_ID]

        self.dt = dt
        self.limit_nm = limit_nm

        self.distance = 0.0
        self.active = set()
        self.events = 0
        self.seconds_in_loss = 0
        self.closest_nm = float("inf")

    def update(self, fleet, separation_nm):
        current_position = fleet[OWNSHIP_ID]["xy"]

        # Distance actually flown by the ownship.
        self.distance += np.linalg.norm(current_position - self.previous) / NM
        self.previous = current_position.copy()

        if separation_nm:
            self.closest_nm = min(self.closest_nm, min(separation_nm.values()))

        # Identify aircraft currently violating minimum separation.
        current_losses = {
            aircraft_id for aircraft_id, distance in separation_nm.items()
            if distance < self.limit_nm
        }

        # Count each new violation once.
        self.events += len(current_losses - self.active)

        # Duration summed over all conflicting aircraft pairs.
        self.seconds_in_loss += len(current_losses) * self.dt
        self.active = current_losses

    def summary(self, fleet):
        initial_distance = np.linalg.norm(self.start - self.goal)
        remaining_distance = np.linalg.norm(fleet[OWNSHIP_ID]["xy"] - self.goal)

        progress_nm = (initial_distance - remaining_distance) / NM
        excess_distance_nm = self.distance - progress_nm

        return {
            "loss_events": self.events,
            "pair_seconds_in_loss": self.seconds_in_loss,
            "min_separation_nm": round(self.closest_nm, 3),
            "mean_goal_progress_nm": round(float(progress_nm), 3),
            "mean_distance_flown_nm": round(float(self.distance), 3),
            "mean_path_excess_nm": round(float(excess_distance_nm), 3)
        }


def signature(fleet, goal):
    """Identify the initial scenario to verify fair comparisons."""

    data = {}

    for aircraft_id, aircraft in fleet.items():
        data[aircraft_id] = [
            round(aircraft["lat"], 7),
            round(aircraft["lon"], 7),
            round(aircraft["heading"], 6),
            round(aircraft["speed"], 3),
            round(aircraft["alt"], 1)
        ]

    data["goal"] = list(np.round(goal, 1))
    encoded_data = json.dumps(data, sort_keys=True).encode()

    return hashlib.sha256(encoded_data).hexdigest()[:16]


def record(time_s, fleet, separation_nm):
    """Save one animation frame."""

    aircraft_data = {}

    for aircraft_id, aircraft in fleet.items():
        aircraft_data[aircraft_id] = {
            "xy": [round(float(x), 1) for x in aircraft["xy"]],
            "alt_m": aircraft["alt"],
            "gs": round(aircraft["speed"], 2)
        }

    minimum_separation = min(separation_nm.values(), default=float("nan"))

    return {
        "t": int(time_s),
        "min_sep_nm": round(minimum_separation, 3),
        "aircraft": aircraft_data
    }


def summarise(results):
    """Compute mean and standard deviation for each controller."""

    metrics = [
        "env_return",
        "loss_events",
        "pair_seconds_in_loss",
        "min_separation_nm",
        "mean_goal_progress_nm",
        "mean_path_excess_nm",
        "time_to_goal_s",
        "fallbacks",
        "mean_decision_ms"
    ]

    summary = []

    densities = dict.fromkeys(row["density"] for row in results)
    policies = dict.fromkeys(row["policy"] for row in results)

    for density in densities:
        for policy in policies:
            episodes = [
                row for row in results
                if row["density"] == density and row["policy"] == policy
            ]

            row = {
                "density": density,
                "policy": policy,
                "episodes": len(episodes),
                "reach_rate": mean(float(episode["reached"]) for episode in episodes)
            }

            for metric in metrics:
                values = [
                    episode[metric] for episode in episodes
                    if episode.get(metric) is not None
                ]

                if values:
                    row[f"mean_{metric}"] = round(mean(values), 3)
                    row[f"std_{metric}"] = round(float(np.std(values)), 3)

            summary.append(row)

    return summary


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_replay(folder, episodes):
    template_path = Path(__file__).parent / "replay" / "template.html"
    template = template_path.read_text()

    first_episode = next(iter(episodes.values()))

    data = {
        "interval_s": first_episode["frames"][1]["t"],
        "policies": episodes
    }

    replay_json = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = template.replace("/*DATA*/", replay_json)

    (folder / "replay.html").write_text(html)
    (folder / "replay_data.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
