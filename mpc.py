"""MPPI with a learned, uncertainty-aware intruder predictor (HorizontalCR, 2-D).

- rollout: BlueSky's own ownship update (traffic.update_airspeed /
  update_groundspeed / update_pos, no wind), vectorised over samples.

- IntentModel: trained OFFLINE on intruder tracks decoded from the native
  observation (ridge regression). Input: an intruder's speed and its heading
  and speed change since the previous observation. Output: its displacement at
  every simulator step of the horizon, in its own body frame, plus the
  residual standard deviation at each lead time (uncertainty).

- Tracker: previous observation per intruder slot, to build those features.

- MPPI: path-integral update on the native reward, with the 5 NM separation as a
  hard constraint, a feasibility check and a fallback.

"""

import numpy as np

NM = 1852.0
SEPARATION = 5 * NM
G0 = 9.80665  # bluesky.tools.aero.g0

# HorizontalCR's native reward (bluesky_gym/envs/horizontal_cr_env.py);
# experiment.py passes the env module's own values.
NATIVE_REWARD = dict(reach=1., drift=-.1, intrusion=-1., reach_m=5000., intrusion_m=5 * NM)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def velocity(h, speed):
    """Aviation bearing: north is 0 rad; east is +pi/2. Returns (north, east)."""
    return np.stack((speed * np.cos(h), speed * np.sin(h)), axis=-1)


def to_body(d, h):
    """World (north, east) displacement -> (along-track, cross-track)."""
    c, s = np.cos(h)[..., None], np.sin(h)[..., None]
    return np.concatenate((d[..., :1] * c + d[..., 1:] * s,
                           -d[..., :1] * s + d[..., 1:] * c), axis=-1)


def to_world(b, h):
    c, s = np.cos(h), np.sin(h)
    return np.stack((b[..., 0] * c - b[..., 1] * s, b[..., 0] * s + b[..., 1] * c), axis=-1)


def rollout(own, actions, substeps, max_dhdg, block_steps=None):
    """Predict aircraft trajectories using BlueSky's physical dynamics."""

    K, N = actions.shape
    dt = own["simdt"]

    pos = np.repeat(np.asarray(own["xy"], float)[None], K, axis=0)
    hdg = np.full(K, float(own["heading"]))
    tas = np.full(K, float(own["tas"]))

    positions, headings, speeds = [], [], []

    if block_steps is None:
        block_steps = [substeps] * N

    for t, duration in enumerate(block_steps):
        target = hdg + max_dhdg * actions[:, t]

        for _ in range(duration):
            # Update airspeed.
            dv = own["tas_target"] - tas
            tas = np.where(
                np.abs(dv) > dt * own["axmax"],
                tas + np.sign(dv) * own["axmax"] * dt,
                own["tas_target"]
            )

            # Update heading within the aircraft's turning limits.
            rate = G0 * np.tan(own["bank"]) / np.maximum(tas, 1e-8)
            dh = wrap(target - hdg)

            hdg = np.where(
                np.abs(dh) > dt * rate,
                hdg + dt * rate * np.sign(dh),
                target
            )

            # Update position.
            pos = pos + velocity(hdg, tas) * dt

            positions.append(pos)
            headings.append(hdg)
            speeds.append(tas)

    return (
        np.stack(positions, axis=1),
        np.stack(headings, axis=1),
        np.stack(speeds, axis=1)
    )


def features(speed, dpsi, dspeed):
    """Regressors; v*dpsi drives cross-track motion, dspeed along-track."""
    speed, dpsi, dspeed = map(np.asarray, (speed, dpsi, dspeed))
    return np.stack((np.ones_like(speed), speed, dspeed, speed * dpsi, dpsi), axis=-1)


class IntentModel:
    """Learned predictor: features -> future body-frame displacement, with sigma.

    `lag` = samples between two observations (one decision interval), so the
    features use exactly what the controller sees at decision time.
    """

    def __init__(self, steps, dt, lag=1, ridge=1e-3):
        self.steps, self.dt, self.lag, self.ridge = steps, dt, lag, ridge
        self.W = None # (features, steps * 2)
        self.sigma = None # (steps,) metres, isotropic residual std

    def dataset(self, tracks):
        """tracks: list of (T, 4) arrays [north, east, heading, speed], one row per dt."""
        X, Y = [], []
        for tr in tracks:
            for t in range(self.lag, len(tr) - self.steps):
                h = tr[t, 2]
                X.append(features(tr[t, 3], wrap(h - tr[t - self.lag, 2]), tr[t, 3] - tr[t - self.lag, 3]))
                d = tr[t + 1:t + 1 + self.steps, :2] - tr[t, :2]
                Y.append(to_body(d, np.full(self.steps, h)).ravel())
        return np.array(X), np.array(Y)

    def fit(self, tracks):
        X, Y = self.dataset(tracks)
        if len(X) < 10:
            raise ValueError('Not enough training samples for the intent model')
        A = X.T @ X + self.ridge * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, X.T @ Y)
        resid = (Y - X @ self.W).reshape(len(X), self.steps, 2)
        self.sigma = np.sqrt(np.mean(resid ** 2, axis=(0, 2)))
        return self

    def error(self, tracks):
        """RMS position error per step on held-out tracks (metres)."""
        X, Y = self.dataset(tracks)
        resid = (Y - X @ self.W).reshape(len(X), self.steps, 2)
        return np.sqrt(np.mean(np.sum(resid ** 2, axis=2), axis=0))

    def predict(self, xy, heading, speed, dpsi, dspeed):
        """Absolute positions (steps, n, 2) and sigma (steps,) for n aircraft."""
        body = (features(speed, dpsi, dspeed) @ self.W).reshape(len(xy), self.steps, 2)
        world = to_world(body, np.asarray(heading)[:, None])
        return np.asarray(xy)[None] + world.transpose(1, 0, 2), self.sigma

    def save(self, path):
        np.savez(path, W=self.W, sigma=self.sigma, steps=self.steps, dt=self.dt, lag=self.lag)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        model = cls(int(d['steps']), float(d['dt']), int(d['lag']))
        model.W, model.sigma = d['W'], d['sigma']
        return model


class Tracker:
    """Previous observation per intruder (the native observation slot is its identity)."""

    def __init__(self):
        self.previous, self.change = {}, {}

    def update(self, traffic):
        for acid, ac in traffic.items():
            if acid in self.previous:
                h, v = self.previous[acid]
                self.change[acid] = (wrap(ac['heading'] - h), ac['speed'] - v)
            self.previous[acid] = (ac['heading'], ac['speed'])

    def forecast(self, model, traffic):
        ids = list(traffic)
        if not ids:
            return np.empty((model.steps, 0, 2)), model.sigma
        ch = np.array([self.change.get(i, (0., 0.)) for i in ids])
        return model.predict(np.array([traffic[i]['xy'] for i in ids]),
                             np.array([traffic[i]['heading'] for i in ids]),
                             np.array([traffic[i]['speed'] for i in ids]),
                             ch[:, 0], ch[:, 1])


class MPPI:
    """MPPI with separation constraints and move blocking."""

    def __init__(self, substeps, horizon, max_dhdg,
                 noise=0.5, temperature=0.05,
                 samples=256, iterations=2, seed=0,
                 reward=NATIVE_REWARD,
                 replan_steps=None, arrival_interval=None):

        self.substeps = substeps
        self.horizon = horizon
        self.max_dhdg = max_dhdg

        self.replan_steps = substeps if replan_steps is None else replan_steps
        self.arrival_interval = substeps if arrival_interval is None else arrival_interval

        if self.replan_steps not in (1, substeps):
            raise ValueError("Replan after one simulator step or one full block")

        self.noise = noise
        self.temperature = temperature
        self.samples = samples
        self.iterations = iterations
        self.reward = reward

        self.rng = np.random.default_rng(seed)

        # Nominal latent control sequence.
        self.Z = np.zeros(horizon)

        # Track the remaining duration of the first control block.
        self.phase = 0
        self.first_target = None

        self.fallbacks = 0

    @property
    def steps(self):
        return self.substeps * self.horizon

    @property
    def block_steps(self):
        """Control block durations over the prediction horizon."""

        if self.phase == 0:
            return [self.substeps] * self.horizon

        return ([self.substeps - self.phase] + [self.substeps] * (self.horizon - 1) + [self.phase])

    def evaluate(self, own, goal, forecast, sigma, actions,
                 steps_until_reward=None):
        """Evaluate flight efficiency and predicted separation."""

        positions, headings, _ = rollout(
            own, actions, self.substeps, self.max_dhdg,
            block_steps=self.block_steps
        )

        if steps_until_reward is None:
            steps_until_reward = self.arrival_interval

        cost = np.zeros(len(actions))
        min_separation = np.full(len(actions), np.inf)
        active = np.ones(len(actions), dtype=bool)

        previous_position = own["xy"]
        previous_heading = own["heading"]
        previous_turn = np.zeros(len(actions))

        arrival_radius = self.reward["reach_m"]

        for k in range(self.steps):
            position = positions[:, k]

            # Distance flown during this simulator step (NM).
            distance_flown = np.linalg.norm(
                position - previous_position, axis=1
            ) / NM

            # Distance remaining to the arrival zone (NM).
            remaining = np.maximum(np.linalg.norm(goal - position, axis=1) - arrival_radius, 0) / NM

            # Actual heading change and variation in turning.
            turn = wrap(headings[:, k] - previous_heading)

            cost += active * (distance_flown + 0.5 * remaining / self.steps + 0.1 * turn ** 2 + 0.1 * (turn - previous_turn) ** 2)

            # Hard separation constraint: no additional safety margin.
            if forecast.shape[1]:
                distances = np.linalg.norm(
                    position[:, None] - forecast[k][None], axis=2
                )

                min_separation = np.where(
                    active,
                    np.minimum(min_separation, distances.min(axis=1)),
                    min_separation
                )

            # Match BlueSky-Gym's native arrival checks.
            if (k + 1 - steps_until_reward) % self.arrival_interval == 0:
                active &= (
                    np.linalg.norm(goal - position, axis=1)
                    >= arrival_radius
                )

            previous_position = position
            previous_heading = headings[:, k]
            previous_turn = turn

        # Terminal cost: remaining distance after the prediction horizon.
        cost += active * remaining

        # Discourage unnecessary changes to the previous heading command.
        if self.first_target is not None:
            target_heading = own["heading"] + self.max_dhdg * actions[:, 0]

            target_change = wrap(target_heading - self.first_target)

            cost += 1.0 * target_change ** 2

        return cost, min_separation

    def act(self, own, goal, forecast, sigma, steps_until_reward=None):
        """Optimize the control sequence and return its first action."""

        # Preserve the previous target heading when replanning
        # before the first control block has finished.
        if self.phase:
            remaining_turn = wrap(self.first_target - own["heading"]) / self.max_dhdg
            self.Z[0] = np.arctanh(np.clip(remaining_turn, -0.999, 0.999))

        best_feasible = None
        best_margin = None

        for _ in range(self.iterations):
            # Sample candidate control sequences in latent space.
            noise = self.noise * self.rng.standard_normal((self.samples, len(self.Z)))

            candidates = self.Z + noise

            costs, margins = self.evaluate(own, goal, forecast, sigma, np.tanh(candidates), steps_until_reward)

            feasible = margins >= SEPARATION

            if feasible.any():

                # Keep the best feasible candidate for the fallback.
                i = np.argmin(np.where(feasible, costs, np.inf))

                if best_feasible is None or costs[i] < best_feasible[0]:
                    best_feasible = (costs[i], candidates[i])

                # Importance sampling correction.
                corrected_cost = (
                    costs[feasible]
                    + self.temperature
                    * (noise[feasible] @ self.Z)
                    / self.noise**2
                )

                # MPPI weighted update.
                weights = np.exp(
                    -(corrected_cost - corrected_cost.min())
                    / self.temperature
                )

                self.Z += (weights / weights.sum()) @ noise[feasible]

            # Emergency fallback if no feasible trajectory exists.
            i = np.argmax(margins)

            if best_margin is None or margins[i] > best_margin[0]:
                best_margin = (margins[i], candidates[i])

        # Verify the feasibility of the updated control sequence.
        _, margin = self.evaluate(own, goal, forecast, sigma, np.tanh(self.Z)[None], steps_until_reward)

        fallback = bool(margin[0] < SEPARATION)

        if fallback:
            self.fallbacks += 1
            self.Z = (best_feasible or best_margin)[1].copy()

        # Execute only the first action.
        action = np.tanh(self.Z[0])

        self.first_target = own["heading"] + self.max_dhdg * action

        # Shift the nominal sequence as simulation time advances.
        if self.replan_steps == self.substeps:
            self.Z = np.append(self.Z[1:], 0.0)

        else:
            if self.phase == 0:
                self.Z = np.append(self.Z, 0.0)

            self.phase = (self.phase + 1) % self.substeps

            if self.phase == 0:
                self.Z = self.Z[1:]

        return np.array([action]), fallback