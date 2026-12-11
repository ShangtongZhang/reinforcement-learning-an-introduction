import unittest
from unittest.mock import patch

import numpy as np

from chapter02.ten_armed_testbed import Bandit


class GradientBanditTest(unittest.TestCase):
    def test_large_preferences_produce_valid_probabilities(self):
        bandit = Bandit(k_arm=2, gradient=True, step_size=1.0, true_reward=2000.0)
        with patch('numpy.random.randn', side_effect=[np.zeros(2), 0.0]):
            bandit.reset()
            action = bandit.act()
            bandit.step(action)

        with np.errstate(over='raise'):
            self.assertEqual(bandit.act(), action)
        self.assertEqual(bandit.action_prob[action], 1.0)
