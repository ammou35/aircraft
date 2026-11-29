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


def rollout(own, actions, substeps, max_dhdg):
    """BlueSky's ownship equations, vectorised over K action sequences.

    own: xy (m), heading (rad), tas and tas_target (m/s), axmax (m/s^2),
    bank (rad, ap.bankdef), simdt (s). actions: (K, N) in [-1, 1]; each
    decision sets the target heading to heading + max_dhdg * a (HorizontalCR's
    _get_action). Returns positions, headings and speeds after every simulator
    step, shapes (K, N * substeps, 2), (K, N * substeps), (K, N * substeps).
    """
    K, N = actions.shape
    dt = own['simdt']
    pos = np.repeat(np.asarray(own['xy'], float)[None], K, axis=0)
    hdg = np.full(K, float(own['heading']))
    tas = np.full(K, float(own['tas']))
    positions, headings, speeds = [], [], []
    for t in range(N):
        target = hdg + max_dhdg * actions[:, t]
        for _ in range(substeps):
            dv = own['tas_target'] - tas
            tas = np.where(np.abs(dv) > dt * own['axmax'], tas + np.sign(dv) * own['axmax'] * dt,
                           own['tas_target'])
            rate = G0 * np.tan(own['bank']) / np.maximum(tas, 1e-8)
            dh = wrap(target - hdg)
            hdg = np.where(np.abs(dh) > dt * rate, hdg + dt * rate * np.sign(dh), target)
            pos = pos + velocity(hdg, tas) * dt
            positions.append(pos)
            headings.append(hdg)
            speeds.append(tas)
    return np.stack(positions, axis=1), np.stack(headings, axis=1), np.stack(speeds, axis=1)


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
    """Path-integral MPC over `horizon` decisions of `substeps` simulator steps.

    Bounded controls (course: "Sampling in a bounded control space"): the
    Gaussians live on a latent sequence Z, and the action is u = tanh(z) in
    [-1, 1], so no clipping changes the sampling density. Reference p0 = N(0, Sigma),
    proposal q = N(Z, Sigma), Sigma = noise^2 I. Per observation, `iterations`
    times: Z_i = Z + eps_i; S~_i = S(tanh Z_i) + lambda * sum_k z_k Sigma^-1 eps_k;
    w_i ~ exp(-(S~_i - min S~) / lambda); Z <- Z + sum_i w_i eps_i. Then
    tanh(z_0) is applied and Z is shifted, repeating the last element.

    S is minus the native HorizontalCR reward summed at decision instants
    (reach, drift, intrusion), stopping once the goal is reached, as the env
    terminates. Any predicted separation below 5 NM + z * sigma_k at any
    simulator step makes a sample infeasible (S = inf, zero weight).
    """

    def __init__(self, substeps, horizon, max_dhdg, z=2.0, noise=.5, temperature=.05,
                 samples=256, iterations=2, seed=0, reward=NATIVE_REWARD):
        self.substeps, self.horizon, self.max_dhdg, self.z = substeps, horizon, max_dhdg, z
        self.noise, self.temperature = noise, temperature
        self.samples, self.iterations = samples, iterations
        self.reward = reward
        self.rng = np.random.default_rng(seed)
        self.Z = np.zeros(horizon) # latent nominal sequence; u = tanh(z)
        self.fallbacks = 0

    @property
    def steps(self):
        return self.substeps * self.horizon

    def evaluate(self, own, goal, forecast, sigma, actions):
        """Native cost S and predicted separation margin (m, inflated) per sequence."""
        r = self.reward
        pos, hdg, _ = rollout(own, actions, self.substeps, self.max_dhdg)
        goal = np.asarray(goal, float)
        K = len(actions)
        active = np.ones(K, bool) # not yet terminated (goal not reached)
        cost = np.zeros(K)
        margin = np.full(K, np.inf)
        intrusions = 0
        for k in range(self.steps):
            if forecast.shape[1]:
                dist = np.linalg.norm(pos[:, k, None] - forecast[k][None], axis=2)
                inflated = dist.min(axis=1) - self.z * sigma[k]
                margin = np.where(active, np.minimum(margin, inflated), margin)
            if (k + 1) % self.substeps:
                continue

            # Decision instant: HorizontalCR's _get_reward.
            to_goal = goal - pos[:, k]
            reached = np.linalg.norm(to_goal, axis=1) < r['reach_m']
            drift = np.abs(wrap(hdg[:, k] - np.arctan2(to_goal[:, 1], to_goal[:, 0])))
            if forecast.shape[1]:
                intrusions = np.sum(dist < r['intrusion_m'], axis=1)
            reward = r['reach'] * reached + r['drift'] * drift + r['intrusion'] * intrusions
            cost -= active * reward
            active &= ~reached
        return cost, margin

    def act(self, own, goal, forecast, sigma):
        """Returns (action in [-1, 1], used_fallback)."""
        inv = 1 / self.noise ** 2
        best_feasible, best_margin = None, None # latent sequences for the fallback
        for _ in range(self.iterations):
            eps = self.noise * self.rng.standard_normal((self.samples, self.horizon))
            Z = self.Z + eps # Gaussian in latent space (no clipping)
            S, margin = self.evaluate(own, goal, forecast, sigma, np.tanh(Z))
            feasible = margin >= SEPARATION
            if feasible.any():
                i = np.argmin(np.where(feasible, S, np.inf))
                if best_feasible is None or S[i] < best_feasible[0]:
                    best_feasible = (S[i], Z[i])
                # Importance correction log(p0/q) in latent space: lambda * z_nom^T Sigma^-1 eps.
                S_tilde = S[feasible] + self.temperature * inv * eps[feasible] @ self.Z
                w = np.exp(-(S_tilde - S_tilde.min()) / self.temperature)
                self.Z = self.Z + (w / w.sum()) @ eps[feasible]
            j = np.argmax(margin)
            if best_margin is None or margin[j] > best_margin[0]:
                best_margin = (margin[j], Z[j])

        # Feasibility check of the updated sequence, then fallback.
        _, margin = self.evaluate(own, goal, forecast, sigma, np.tanh(self.Z)[None])
        fallback = bool(margin[0] < SEPARATION)
        if fallback:
            self.fallbacks += 1
            self.Z = (best_feasible or best_margin)[1].copy() # Best feasible sample if any, else the sample with the largest separation margin.
        action = np.tanh(self.Z[0])
        self.Z = np.append(self.Z[1:], self.Z[-1]) # warm start: shift, repeat last
        return np.array([action]), fallback
