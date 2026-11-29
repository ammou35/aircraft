"""Tests that do not require BlueSky to run."""
import unittest
from types import SimpleNamespace
import numpy as np
from mpc import IntentModel, MPPI, NM, SEPARATION, Tracker, rollout, velocity
from experiment import decode

DT = 5.0
OWN = dict(xy=np.zeros(2), heading=0., tas=140., tas_target=89., axmax=2., bank=np.radians(25), simdt=DT)


def track(heading, speed, turn=0., decel=0., n=40):
    """Synthetic (T, 4) track: [north, east, heading, speed]."""
    rows, pos = [], np.zeros(2)
    for _ in range(n):
        rows.append([*pos, heading, speed])
        pos = pos + velocity(heading, speed) * DT
        heading, speed = heading + turn * DT, max(60., speed - decel * DT)
    return np.array(rows)


def aircraft(x, heading=0., speed=150.):
    return {'xy': np.array([x, 0.]), 'heading': heading, 'speed': speed}


class TestRollout(unittest.TestCase):
    def test_matches_bluesky_update_equations(self):
        """Scalar transcription of traffic.update_airspeed/update_groundspeed/update_pos (deg)."""
        a = .7
        pos, hdg, spd = rollout(OWN, np.array([[a]]), 10, np.radians(45))
        tas, h, n, e = 140., 0., 0., 0.
        target = (0 + a * 45) % 360
        for k in range(10):
            dv = 89. - tas
            tas = tas + np.sign(dv) * 2. * DT if abs(dv) > DT * 2. else 89.
            rate = np.degrees(9.80665 * np.tan(np.radians(25)) / tas)
            dh = (target - h + 180) % 360 - 180
            h = (h + DT * rate * np.sign(dh)) % 360 if abs(dh) > abs(DT * rate) else target
            n += DT * tas * np.cos(np.radians(h))
            e += DT * tas * np.sin(np.radians(h))
            np.testing.assert_allclose(pos[0, k], [n, e], atol=1e-6)
            self.assertAlmostEqual(np.degrees(hdg[0, k]) % 360, h, places=6)
            self.assertAlmostEqual(spd[0, k], tas, places=9)


class TestDecode(unittest.TestCase):
    def test_inverts_native_observation(self):
        """Build HorizontalCR._get_obs from known states, then decode it."""
        env = SimpleNamespace(WAYPOINT_DISTANCE_MAX=150, AC_SPD=150)
        h, v = np.radians(20.), 120.
        rel = np.array([[30000., -8000.]]); hi, vi = np.radians(250.), 140.
        goal = np.array([90000., 15000.])
        qdr = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])); dist = np.linalg.norm(rel, axis=1)
        b = np.radians(np.degrees(h) - qdr); dh = h - hi
        wq = np.degrees(np.arctan2(goal[1], goal[0])); drift = np.radians(np.degrees(h) - wq)
        obs = {'intruder_distance': dist / 1000 / 150, 'cos_difference_pos': np.cos(b), 'sin_difference_pos': np.sin(b),
               'x_difference_speed': np.array([-np.cos(dh) * vi]) / 150,
               'y_difference_speed': np.array([v - np.sin(dh) * vi]) / 150,
               'waypoint_distance': np.array([np.linalg.norm(goal) / 1000 / 150]),
               'cos_drift': np.array([np.cos(drift)]), 'sin_drift': np.array([np.sin(drift)])}
        intruders, g = decode(obs, {'heading': h, 'speed': v}, env)
        np.testing.assert_allclose(intruders['0']['xy'], rel[0], atol=1e-6)
        self.assertAlmostEqual(np.cos(intruders['0']['heading']), np.cos(hi))
        self.assertAlmostEqual(intruders['0']['speed'], vi)
        np.testing.assert_allclose(g, goal, atol=1e-6)


class TestIntentModel(unittest.TestCase):
    def test_learns_constant_velocity(self):
        tracks = [track(h, v) for h in (0, 1, 2, -2) for v in (100, 150, 200)]
        model = IntentModel(steps=6, dt=DT, lag=2).fit(tracks)
        mean, sigma = model.predict(np.zeros((1, 2)), [np.pi / 2], [150.], [0.], [0.])
        np.testing.assert_allclose(mean[-1, 0], [0, 150 * 6 * DT], atol=1.)
        self.assertLess(sigma.max(), 1.)

    def test_learns_turning_and_reports_uncertainty(self):
        tracks = [track(h, 150, turn=t) for h in (0, 1) for t in (-.02, 0, .02)]
        model = IntentModel(steps=6, dt=DT).fit(tracks)
        left, _ = model.predict(np.zeros((1, 2)), [0.], [150.], [-.1], [0.])
        right, _ = model.predict(np.zeros((1, 2)), [0.], [150.], [.1], [0.])
        self.assertLess(left[-1, 0, 1], 0)
        self.assertGreater(right[-1, 0, 1], 0)
        self.assertTrue(np.all(np.diff(model.sigma) >= -1e-9))  # grows with lead time

    def test_tracker_feeds_observed_change(self):
        model = IntentModel(steps=2, dt=DT).fit([track(0, 150), track(1, 120)])
        tracker = Tracker()
        tracker.update({'0': aircraft(20000, 0., 150.)})
        tracker.update({'0': aircraft(20750, .1, 140.)})
        self.assertAlmostEqual(tracker.change['0'][0], .1)
        forecast, _ = tracker.forecast(model, {'0': aircraft(20750, .1, 140.)})
        self.assertEqual(forecast.shape, (2, 1, 2))


class TestMPPI(unittest.TestCase):
    def setUp(self):
        self.model = IntentModel(steps=60, dt=DT).fit([track(h, 150, n=80) for h in (0, 1, 2, 3)])

    def controller(self, seed=5):
        return MPPI(substeps=10, horizon=6, max_dhdg=np.radians(45), seed=seed, samples=128)

    def forecast(self, intruders):
        tracker = Tracker()
        tracker.update(intruders)
        return tracker.forecast(self.model, intruders)

    def test_reproducible_bounded_and_heads_to_goal(self):
        goal = np.array([30 * NM, 30 * NM])      # 45 deg to the right
        empty = (np.empty((60, 0, 2)), self.model.sigma)
        a, fa = self.controller().act(OWN, goal, *empty)
        b, _ = self.controller().act(OWN, goal, *empty)
        np.testing.assert_allclose(a, b)
        self.assertFalse(fa)
        self.assertEqual(a.shape, (1,))
        self.assertTrue(.5 < a[0] <= 1)

    def test_avoids_head_on_intruder(self):
        forecast, sigma = self.forecast({'0': aircraft(20 * NM, np.pi, 150.)})
        mppi = self.controller()
        action, fallback = mppi.act(OWN, np.array([60 * NM, 0]), forecast, sigma)
        self.assertGreater(abs(action[0]), .1)
        self.assertFalse(fallback)

    def test_fallback_when_no_feasible_plan(self):
        forecast, sigma = self.forecast({'0': aircraft(1 * NM, 0., 140.)})  # already in loss
        mppi = self.controller()
        action, fallback = mppi.act(OWN, np.array([60 * NM, 0]), forecast, sigma)
        self.assertTrue(fallback)
        self.assertTrue(np.isfinite(action).all() and abs(action[0]) <= 1)


if __name__ == '__main__':
    unittest.main()
