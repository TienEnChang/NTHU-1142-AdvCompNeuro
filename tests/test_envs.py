import unittest

import numpy as np

from v1.envs import SimpleGridEnvironment


class Config:
    random_seed = 123
    max_episode_steps = 4


class SimpleGridEnvironmentTest(unittest.TestCase):
    def test_random_start_is_seeded_and_never_goal(self):
        first = SimpleGridEnvironment(Config())
        second = SimpleGridEnvironment(Config())
        starts_a = []
        starts_b = []
        for _ in range(20):
            starts_a.append(tuple(first.new_random_game()[0]))
            starts_b.append(tuple(second.new_random_game()[0]))
            self.assertNotEqual(first.agent_pos, first.goal_pos)
            self.assertNotEqual(second.agent_pos, second.goal_pos)
        self.assertEqual(starts_a, starts_b)

    def test_episode_terminates_at_time_limit(self):
        env = SimpleGridEnvironment(Config())
        env.reset()
        for _ in range(Config.max_episode_steps - 1):
            _state, reward, terminal = env.act(0)
            self.assertEqual(reward, -0.01)
            self.assertFalse(terminal)
        state, reward, terminal = env.act(0)
        np.testing.assert_allclose(state, [-1.0, -1.0])
        self.assertEqual(reward, -0.01)
        self.assertTrue(terminal)

    def test_goal_terminates_with_positive_reward(self):
        env = SimpleGridEnvironment(Config())
        env.reset()
        env.agent_pos = [3, 4]
        _state, reward, terminal = env.act(3)
        self.assertEqual(reward, 1.0)
        self.assertTrue(terminal)


if __name__ == '__main__':
    unittest.main()
