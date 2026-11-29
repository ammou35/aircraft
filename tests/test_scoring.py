"""Score tests, without invoking BlueSky."""
import unittest
import numpy as np
from experiment import Scores, signature
from mpc import NM


def ac(x, y=0, alt=0):
    return {'xy': np.array([x, y], float), 'alt': alt, 'lat': 52., 'lon': 4.,
            'heading': 0., 'speed': 150.}


class TestScoring(unittest.TestCase):
    def test_loss_counted_once_until_separated(self):
        fleet = {'KL001': ac(0), '0': ac(4 * NM)}
        scores = Scores(fleet, {'KL001': np.array([10 * NM, 0])}, dt=5.)
        scores.update(fleet, {'0': 4.})
        scores.update(fleet, {'0': 4.})
        self.assertEqual(scores.events, 1)
        self.assertEqual(scores.seconds_in_loss, 10)
        scores.update(fleet, {'0': 6.})
        scores.update(fleet, {'0': 4.})
        self.assertEqual(scores.events, 2)
        self.assertEqual(scores.closest_nm, 4.)

    def test_native_definition_is_horizontal_only(self):
        """HorizontalCR counts an intrusion on horizontal distance alone."""
        fleet = {'KL001': ac(0), '0': ac(0, alt=3000)}
        scores = Scores(fleet, {'KL001': np.zeros(2)})
        scores.update(fleet, {'0': 4.9})
        self.assertEqual(scores.events, 1)

    def test_signature_changes_with_goal(self):
        t = {'A': ac(0)}
        self.assertNotEqual(signature(t, np.array([1., 2.])), signature(t, np.array([1., 3.])))


if __name__ == '__main__':
    unittest.main()
