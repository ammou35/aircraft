"""MPPI (learned intruder predictor) vs native MVP vs PPO/SAC on HorizontalCREnv-v0.

Usage:
    python experiment.py --episodes 10 --densities low medium high
    python experiment.py --rl-model ppo.zip --rl-algo PPO     # teammate's policy

Every policy uses the same interface as HorizontalCREnv.step(): it sees the
native observation, outputs one action in [-1, 1] (heading change of up to 45
degrees) every 50 s, and gets the native reward. Steps per run:
1. Validate MPPI's ownship rollout and the observation decoding against BlueSky.
2. Train the intruder predictor OFFLINE on decoded observations (training seeds).
3. Run every policy from identical initial states (evaluation seeds) and score
   each run every simulator step (5 s).
"""

import argparse
import csv
import hashlib
import json
from statistics import mean
from time import perf_counter
from pathlib import Path

import numpy as np

from mpc import NM, MPPI, IntentModel, Tracker, rollout, wrap

GYM_ID = 'HorizontalCREnv-v0'
HORIZON = 6                      # decisions (6 x 50 s = 300 s, = MVP's lookahead)
DENSITY = {'low': 3, 'medium': 5, 'high': 8}   # NUM_INTRUDERS
TRAIN_SEED_OFFSET = 10_000
R_EARTH = 6371000.0              # bluesky.tools.aero.Rearth
SIM_DT = 5.0                     # HorizontalCR runs BlueSky with 'DT 5'


def patch_bluesky():
    """BlueSky's Windfield.getdata calls float() on a 1-element array, which
    NumPy >= 2.4 rejects (crashes HorizontalCR's creconfs). Return scalars."""
    from bluesky.traffic import windfield
    original = windfield.Windfield.getdata
    if getattr(original, 'patched', False):
        return

    def getdata(self, lat, lon, alt=0.0):
        if isinstance(lat, (np.ndarray, list)):
            return original(self, lat, lon, alt)
        n, e = original(self, np.array([lat]), np.array([lon]), alt)
        return float(np.ravel(n)[0]), float(np.ravel(e)[0])
    getdata.patched = True
    windfield.Windfield.getdata = getdata


def xy_from_latlon(lat, lon, center):
    """Local north/east metres around `center` (BlueSky's own spherical update)."""
    north = np.radians(lat - center[0]) * R_EARTH
    east = np.radians(lon - center[1]) * R_EARTH * np.cos(np.radians(lat))
    return np.array([north, east])


def truth(bs, center):
    """Simulator state of every aircraft: used only for scoring, replay and validation."""
    return {str(acid): {
        'xy': xy_from_latlon(float(bs.traf.lat[i]), float(bs.traf.lon[i]), center),
        'heading': np.radians(float(bs.traf.hdg[i])), 'speed': float(bs.traf.gs[i]),
        'alt': float(bs.traf.alt[i]), 'lat': float(bs.traf.lat[i]), 'lon': float(bs.traf.lon[i]),
    } for i, acid in enumerate(bs.traf.id)}


def ownship(bs):
    """The ownship's own state and BlueSky performance parameters (index 0 = KL001)."""
    t = bs.traf
    # Speed target as BlueSky applies it: autopilot speed through perf.limits (pure function).
    tas_target = t.perf.limits(t.ap.tas[:1], t.ap.vs[:1], t.ap.alt[:1], t.ax[:1])[0][0]
    return {'xy': np.zeros(2), 'heading': np.radians(float(t.hdg[0])),
            'tas': float(t.tas[0]), 'tas_target': float(tas_target),
            'axmax': float(t.perf.axmax[0]), 'bank': float(t.ap.bankdef[0]),
            'simdt': SIM_DT}  # bs.sim.simdt only becomes 5 s after the first step


def decode(obs, own, module):
    """Native HorizontalCR observation -> intruders and waypoint relative to the ownship.

    Inverts HorizontalCR._get_obs: distance (km / WAYPOINT_DISTANCE_MAX), bearing
    b = hdg - qdr, and x_dif = -cos(dh) gs_i, y_dif = gs_own - sin(dh) gs_i with
    dh = hdg - hdg_i (both / AC_SPD). Needs only the ownship's heading and speed.
    """
    h, v = own['heading'], own['speed']
    km = 1000. * module.WAYPOINT_DISTANCE_MAX
    d = obs['intruder_distance'] * km
    qdr = h - np.arctan2(obs['sin_difference_pos'], obs['cos_difference_pos'])
    along = -obs['x_difference_speed'] * module.AC_SPD # gs_i cos(dh)
    side = v - obs['y_difference_speed'] * module.AC_SPD # gs_i sin(dh)
    intruders = {str(i): {'xy': d[i] * np.array([np.cos(qdr[i]), np.sin(qdr[i])]),
                          'heading': wrap(h - np.arctan2(side[i], along[i])),
                          'speed': float(np.hypot(along[i], side[i]))}
                 for i in range(len(d))}
    wq = h - np.arctan2(obs['sin_drift'][0], obs['cos_drift'][0])
    goal = obs['waypoint_distance'][0] * km * np.array([np.cos(wq), np.sin(wq)])
    return intruders, goal


def record(t, fleet, separation_nm):
    return {'t': int(t), 'min_sep_nm': round(min(separation_nm.values(), default=float('nan')), 3),
            'aircraft': {acid: {
        'xy': [round(float(x), 1) for x in ac['xy']], 'alt_m': ac['alt'], 'gs': round(ac['speed'], 2)}
        for acid, ac in fleet.items()}}


def signature(fleet, goal):
    data = {acid: [round(ac['lat'], 7), round(ac['lon'], 7), round(ac['heading'], 6),
                   round(ac['speed'], 3), round(ac['alt'], 1)] for acid, ac in fleet.items()}
    data['goal'] = list(np.round(goal, 1))
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def native_separation(bs):
    """Ownship-intruder distances (NM) exactly as HorizontalCR._check_intrusion computes them."""
    return {str(bs.traf.id[i]): float(bs.tools.geo.kwikqdrdist(bs.traf.lat[0], bs.traf.lon[0],
                                                              bs.traf.lat[i], bs.traf.lon[i])[1])
            for i in range(1, bs.traf.ntraf)}


class Scores:
    """Metrics every simulator step. Loss of separation as HorizontalCR defines it:
    ownship-intruder distance below INTRUSION_DISTANCE (5 NM), horizontal only."""

    def __init__(self, initial, goals, dt=1.0, limit_nm=5.0):
        self.initial, self.goals, self.dt, self.limit_nm = initial, goals, dt, limit_nm
        self.previous = {k: v['xy'].copy() for k, v in initial.items()}
        self.distance = {k: 0. for k in initial}
        self.active = set()
        self.events = 0
        self.seconds_in_loss = 0
        self.closest_nm = float('inf')

    def update(self, fleet, separation_nm):
        for acid, ac in fleet.items():
            if acid in self.previous:
                self.distance[acid] += np.linalg.norm(ac['xy'] - self.previous[acid]) / NM
            self.previous[acid] = ac['xy'].copy()
        if separation_nm:
            self.closest_nm = min(self.closest_nm, min(separation_nm.values()))
        pairs = {acid for acid, d in separation_nm.items() if d < self.limit_nm}
        self.events += len(pairs - self.active)
        self.seconds_in_loss += len(pairs) * self.dt
        self.active = pairs

    def summary(self, fleet):
        progress, distance = [], []
        for acid, goal in self.goals.items():
            if acid in fleet:
                before = np.linalg.norm(self.initial[acid]['xy'] - goal) / NM
                after = np.linalg.norm(fleet[acid]['xy'] - goal) / NM
                progress.append(before - after)
                distance.append(self.distance[acid])
        r = lambda x: round(float(x), 3)
        return {'loss_events': self.events, 'pair_seconds_in_loss': self.seconds_in_loss,
                'min_separation_nm': r(self.closest_nm),
                'mean_goal_progress_nm': r(np.mean(progress)) if progress else None,
                'mean_distance_flown_nm': r(np.mean(distance)) if distance else None,
                # Route disruption: path flown that did not bring the aircraft closer to its goal.
                'mean_path_excess_nm': r(np.mean(distance) - np.mean(progress)) if progress else None}


# ---------------------------------------------------------------- environment loop

def reset(env, seed):
    """Native reset (SectorCR/HorizontalCR draw traffic from NumPy's GLOBAL RNG)."""
    import bluesky as bs
    np.random.seed(seed)
    obs, _ = env.reset(seed=seed)
    bs.stack.stack('ASAS OFF')
    bs.stack.process()
    # BlueSky only evaluates the performance model (flight phase, speed limits,
    # axmax) inside the first step; do it now so the controller reads the limits
    # that step will apply. Verified: trajectories are bit-identical either way.
    bs.traf.perf.update(SIM_DT)
    u = env.unwrapped
    center = (float(bs.traf.lat[0]), float(bs.traf.lon[0]))
    return obs, center, xy_from_latlon(u.wpt_lat[0], u.wpt_lon[0], center)


def step(env, action, on_sample):
    """HorizontalCREnv.step() without its rendering and final aircraft deletion,
    calling `on_sample` after every simulator step so scores see 5-s resolution."""
    import bluesky as bs
    from bluesky_gym.envs import horizontal_cr_env as module
    u = env.unwrapped
    if action is not None:   # None: native MVP flies the aircraft (no Gym action)
        u._get_action(np.asarray(action, float))
    for _ in range(module.ACTION_FREQUENCY):
        bs.sim.step()
        on_sample()
    obs = u._get_obs()
    reward, terminated = u._get_reward()
    return obs, reward, bool(terminated)


def run(env, policy, seed, decisions, model, density, rl=None):
    import bluesky as bs
    from bluesky_gym.envs import horizontal_cr_env as module
    obs, center, goal = reset(env, seed)
    fleet = truth(bs, center)
    start_signature = signature(fleet, goal)
    if policy == 'MVP':
        # Native BlueSky MVP, unchanged: ASAS detects and resolves every simulator
        # step; LNAV flies to the env's waypoint and resumes after conflicts.
        # Intruders do not resolve (in the Gym env they are not controlled either).
        u = env.unwrapped
        bs.stack.stack('ASAS ON; CDMETHOD StateBased; RESO MVP; ZONER 5; ZONEDH 1000; DTLOOK 300; '
                       f'ADDWPT KL001 {u.wpt_lat[0]} {u.wpt_lon[0]}; LNAV KL001 ON; '
                       'RESOOFF ' + ' '.join(a for a in fleet if a != 'KL001'))
        bs.stack.process()  # apply now, without advancing simulation time
    reward_terms = dict(reach=module.REACH_REWARD, drift=module.DRIFT_PENALTY,
                        intrusion=module.INTRUSION_PENALTY, reach_m=1000. * module.DISTANCE_MARGIN,
                        intrusion_m=module.INTRUSION_DISTANCE * NM)
    controller = MPPI(module.ACTION_FREQUENCY, HORIZON, np.radians(module.D_HEADING),
                      seed=seed, reward=reward_terms)
    tracker = Tracker()
    scores = Scores(fleet, {'KL001': goal}, dt=SIM_DT, limit_nm=module.INTRUSION_DISTANCE)
    frames, decision_ms, fallbacks = [record(0, fleet, native_separation(bs))], [], 0
    env_return, reached_at = 0., None
    clock = {'t': 0.}

    def on_sample():
        nonlocal fleet
        clock['t'] = float(bs.sim.simt) - t0
        fleet = truth(bs, center)
        separation = native_separation(bs)
        scores.update(fleet, separation)
        frames.append(record(clock['t'], fleet, separation))

    t0 = float(bs.sim.simt)
    if abs(float(bs.sim.simdt) - SIM_DT) > 1e-9 and bs.sim.simt > 0:
        raise RuntimeError(f'Expected BlueSky DT {SIM_DT}, got {bs.sim.simdt}')
    for _ in range(decisions):
        start = perf_counter()
        if policy == 'DIRECT': # rule-based reference: steer to the waypoint, no resolution
            drift = np.arctan2(obs['sin_drift'][0], obs['cos_drift'][0])
            action = np.array([np.clip(-drift / np.radians(module.D_HEADING), -1, 1)])
        elif policy == 'MVP':
            action = None
        elif policy == 'MPPI':
            own = ownship(bs)
            own['speed'] = float(bs.traf.gs[0])
            intruders, rel_goal = decode(obs, own, module)
            tracker.update(intruders)
            forecast, sigma = tracker.forecast(model, intruders)
            action, used = controller.act(own, rel_goal, forecast, sigma)
            fallbacks += used
        else: # PPO/SAC: native observation in, native action out
            action, _ = rl.predict(obs, deterministic=True)
        decision_ms.append((perf_counter() - start) * 1000)
        obs, reward, terminated = step(env, None if action is None else np.clip(action, -1, 1), on_sample)
        env_return += reward
        if terminated:
            reached_at = clock['t']
            break

    row = {'policy': policy, 'density': density, 'seed': seed, 'initial_state': start_signature,
           'intruders': len(fleet) - 1, 'sim_time_s': clock['t'], 'env_return': round(env_return, 3),
           'reached': reached_at is not None, 'time_to_goal_s': reached_at,
           'fallbacks': fallbacks if policy == 'MPPI' else None,
           'mean_decision_ms': round(float(np.mean(decision_ms)), 3), **scores.summary(fleet)}
    return row, frames, {'KL001': [float(v) for v in goal]}


# ---------------------------------------------------------------- training and validation

def collect_tracks(env, seeds, samples):
    """Training data from the native observation only: intruder states decoded every
    simulator step, placed in a fixed frame with the ownship's own position."""
    import bluesky as bs
    from bluesky_gym.envs import horizontal_cr_env as module
    tracks = []
    for seed in seeds:
        _, center, _ = reset(env, seed)
        logs = {}
        for _ in range(samples):
            own = ownship(bs)
            own['speed'] = float(bs.traf.gs[0])
            here = xy_from_latlon(float(bs.traf.lat[0]), float(bs.traf.lon[0]), center)
            intruders, _ = decode(env.unwrapped._get_obs(), own, module)
            for slot, ac in intruders.items():
                logs.setdefault(slot, []).append([*(here + ac['xy']), ac['heading'], ac['speed']])
            bs.sim.step()
        tracks += [np.array(v) for v in logs.values()]
    return tracks


def validate(env, seeds, decisions):
    """Ownship rollout vs actual BlueSky transitions (random native actions), and
    decoded observation vs simulator truth. Returns one row of maximum errors."""
    import bluesky as bs
    from bluesky_gym.envs import horizontal_cr_env as module
    rng = np.random.default_rng(0)
    pos_err, hdg_err, spd_err, obs_err = [], [], [], []
    for seed in seeds:
        obs, center, goal = reset(env, seed)
        for _ in range(decisions):
            own = ownship(bs)
            own['speed'] = float(bs.traf.gs[0])
            here = xy_from_latlon(float(bs.traf.lat[0]), float(bs.traf.lon[0]), center)
            intruders, rel_goal = decode(obs, own, module)
            fleet = truth(bs, center)
            # (range, error): the native observation uses flat-earth kwikqdrdist,
            # so its position error grows with range.
            obs_err += [(np.linalg.norm(fleet[str(i)]['xy'] - here),
                         np.linalg.norm(here + ac['xy'] - fleet[str(i)]['xy']))
                        for i, ac in intruders.items()]
            action = rng.uniform(-1, 1, size=1)
            pos, hdg, tas = rollout(own, action[None], module.ACTION_FREQUENCY, np.radians(module.D_HEADING))
            actual = []

            def sample():
                ac = truth(bs, center)['KL001']
                actual.append((ac['xy'] - here, ac['heading'], float(bs.traf.tas[0])))
            obs, _, terminated = step(env, action, sample)
            for k, (xy, h, v) in enumerate(actual):
                pos_err.append(np.linalg.norm(pos[0, k] - xy))
                hdg_err.append(abs(np.degrees(wrap(hdg[0, k] - h))))
                spd_err.append(abs(tas[0, k] - v))
            if terminated:
                break
    return {'transitions': len(pos_err), 'max_position_error_m': round(max(pos_err), 3),
            'mean_position_error_m': round(float(np.mean(pos_err)), 3),
            'max_heading_error_deg': round(max(hdg_err), 4), 'max_speed_error_ms': round(max(spd_err), 4),
            'max_decode_error_within_50km_m': round(max([e for r, e in obs_err if r < 50e3] or [0]), 3),
            'max_decode_error_pct_of_range': round(100 * max(e / r for r, e in obs_err), 3)}


# ---------------------------------------------------------------- output

def write_replay(folder, episodes):
    template = (Path(__file__).parent / 'replay' / 'template.html').read_text()
    payload = {'interval_s': episodes[next(iter(episodes))]['frames'][1]['t'], 'policies': episodes}
    safe = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    (folder / 'replay.html').write_text(template.replace('/*DATA*/', safe))
    (folder / 'replay_data.json').write_text(json.dumps(payload, indent=2))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows):
    keys = ['env_return', 'loss_events', 'pair_seconds_in_loss', 'min_separation_nm',
            'mean_goal_progress_nm', 'mean_path_excess_nm', 'time_to_goal_s', 'fallbacks',
            'mean_decision_ms']
    out = []
    for density in dict.fromkeys(r['density'] for r in rows):
        for policy in dict.fromkeys(r['policy'] for r in rows):
            subset = [r for r in rows if r['density'] == density and r['policy'] == policy]
            line = {'density': density, 'policy': policy, 'episodes': len(subset),
                    'reach_rate': mean(float(r['reached']) for r in subset)}
            for k in keys:
                values = [r[k] for r in subset if r.get(k) is not None]
                if values:
                    line[f'mean_{k}'] = round(mean(values), 3)
                    line[f'std_{k}'] = round(float(np.std(values)), 3)
            out.append(line)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--episodes', type=int, default=5, help='Paired evaluation seeds')
    parser.add_argument('--decisions', type=int, default=60, help='Max 50-s decisions per episode')
    parser.add_argument('--train-episodes', type=int, default=20, help='Seeds used to fit the predictor')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--densities', nargs='+', choices=list(DENSITY), default=['medium'])
    parser.add_argument('--rl-model', help='Stable-Baselines3 .zip trained on HorizontalCREnv-v0')
    parser.add_argument('--rl-algo', choices=['PPO', 'SAC'], default='PPO')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    if args.episodes < 1 or args.train_episodes < 1 or args.decisions < 1:
        parser.error('episodes and decisions must be positive')

    patch_bluesky()
    import bluesky_gym
    import gymnasium as gym
    from bluesky_gym.envs import horizontal_cr_env as module
    bluesky_gym.register_envs()
    env = None
    rl = None
    if args.rl_model:
        import stable_baselines3
        rl = getattr(stable_baselines3, args.rl_algo).load(args.rl_model)
    policies = ['DIRECT', 'MVP', 'MPPI'] + (['RL'] if rl else [])
    out = Path(args.output) / 'horizontal'
    out.mkdir(parents=True, exist_ok=True)
    original = module.NUM_INTRUDERS
    samples = module.ACTION_FREQUENCY * HORIZON
    rows, model_rows, checks = [], [], []
    try:
        for density in args.densities:
            # The env reads this module constant in __init__ (observation_space), reset
            # and _get_obs; set it first, then build a fresh env. No source edits.
            module.NUM_INTRUDERS = DENSITY[density]
            if env is not None:
                env.close()
            env = gym.make(GYM_ID, render_mode=None, disable_env_checker=True)
            assert env.observation_space['intruder_distance'].shape == (DENSITY[density],)

            check = {'density': density, **validate(env, range(3 * TRAIN_SEED_OFFSET, 3 * TRAIN_SEED_OFFSET + 3), 10)}
            checks.append(check)
            print(f'{density:6} rollout vs BlueSky: max position error {check["max_position_error_m"]} m, '
                  f'heading {check["max_heading_error_deg"]} deg, speed {check["max_speed_error_ms"]} m/s; '
                  f'observation decode {check["max_decode_error_within_50km_m"]} m within 50 km')

            train = range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + args.train_episodes)
            held = range(2 * TRAIN_SEED_OFFSET, 2 * TRAIN_SEED_OFFSET + max(2, args.train_episodes // 4))
            length = samples + 60
            model = IntentModel(samples, SIM_DT, lag=module.ACTION_FREQUENCY)
            model.fit(collect_tracks(env, train, length))
            test_err = model.error(collect_tracks(env, held, length))
            model.save(out / f'intent_model_{density}.npz')
            for k in (0, samples // 2 - 1, samples - 1):
                model_rows.append({'density': density, 'lead_time_s': (k + 1) * 5,
                                   'train_sigma_m': round(float(model.sigma[k]), 1),
                                   'heldout_rmse_m': round(float(test_err[k]), 1)})
            print(f'{density:6} predictor: held-out RMSE at {samples * 5} s = {test_err[-1]:.0f} m')

            first = {}
            for seed in range(args.seed, args.seed + args.episodes):
                trial = []
                for policy in policies:
                    row, frames, goals = run(env, policy, seed, args.decisions, model, density, rl)
                    trial.append(row)
                    rows.append(row)
                    if seed == args.seed:
                        first[policy] = {'frames': frames, 'goals': goals, 'metrics': row}
                    print(f'{density:6} {policy:6} seed={seed}: return={row["env_return"]}, '
                          f'LoS events={row["loss_events"]}, min sep={row["min_separation_nm"]} NM, '
                          f'path excess={row["mean_path_excess_nm"]} NM, reached={row["reached"]}')
                if len({r['initial_state'] for r in trial}) != 1:
                    raise RuntimeError('Initial aircraft/waypoints differ: invalid paired test')
            (out / density).mkdir(exist_ok=True)
            write_replay(out / density, first)
    finally:
        module.NUM_INTRUDERS = original
        if env is not None:
            env.close()

    write_csv(out / 'episodes.csv', rows)
    write_csv(out / 'summary.csv', summarise(rows))
    write_csv(out / 'intent_model.csv', model_rows)
    write_csv(out / 'validation.csv', checks)
    print(f'Scores: {out / "summary.csv"} · Replay: {out / args.densities[0] / "replay.html"}')


if __name__ == '__main__':
    main()
