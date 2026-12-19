import unittest
from dataclasses import replace
from itertools import product

from test_episode_benchmark import direct_window_cost
from test_voxel_episode import fixture

from mcstego.parity_v2 import Edit, active_options, render_stego

try:
    import gymnasium as gym
    import numpy as np

    from mcstego.rl_env import VoxelParityEnv
except ModuleNotFoundError as exc:
    if exc.name != "gymnasium":
        raise
    raise unittest.SkipTest("Install mcstego[rl] to run the Gymnasium tests") from exc


class VoxelParityEnvTests(unittest.TestCase):
    def test_all_paths_match_explicit_windows_including_a_positive_reward(self):
        cube = render_stego(fixture(), (Edit((0, 0, 4), 1),))
        options = active_options(cube, "10")
        env = VoxelParityEnv([(cube, "10")])
        for a, b in product(range(4), repeat=2):
            with self.subTest(path=(a, b)):
                env.reset()
                _, first, done, truncated, _ = env.step(np.int64(a))
                self.assertEqual((first, done, truncated), (-512, False, False))
                obs, second, done, truncated, info = env.step(b)
                cost = direct_window_cost((options[0][a], options[1][b]), 8)
                self.assertEqual((done, truncated), (True, False))
                self.assertEqual((info["cost"], first + second), (cost, -cost))
                self.assertEqual((info["changed_blocks"], info["bit_errors"]), (2, 0))
                self.assertIn(obs, env.observation_space)
                if (a, b) == (3, 0):
                    self.assertEqual(second, 384)

    def test_observation_shows_future_then_remembers_only_the_chosen_edit(self):
        env = VoxelParityEnv([(fixture(), "11")])
        obs, _ = env.reset()
        before = obs.copy()
        after = env.step(2)[0].reshape(2, 4, 4)
        np.testing.assert_array_equal(before, obs)
        np.testing.assert_array_equal(after[0], before.reshape(2, 4, 4)[1])
        np.testing.assert_array_equal(after[1, :, 3], [0, 0, 1, 0])
        np.testing.assert_array_equal(after[1, 2], before.reshape(2, 4, 4)[0, 2])

    def test_seed_replays_sequence_and_explicit_index_replays_case(self):
        env = VoxelParityEnv([(fixture(), bits) for bits in ("01", "10", "11")])

        def replay():
            return [env.reset(seed=s)[1]["episode_id"] for s in (100, None, None, None)]

        self.assertEqual(replay(), replay())
        env.reset(options={"episode_id": 1})
        _, _, done, _, info = env.step(0)
        self.assertTrue(done)
        self.assertEqual((info["episode_id"], info["changed_blocks"]), (1, 1))

    def test_invalid_moves_never_advance_the_episode(self):
        env = VoxelParityEnv([(fixture(), "01")])
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(0)
        env.reset()
        for action in (True, -1, 4, 1.5, np.array([2])):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual((env.path, env.cost), ((), 0))
        env.step(3)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(2)

    def test_no_fake_action_for_an_already_encoded_message(self):
        env = VoxelParityEnv([(fixture(), "00"), (fixture(), "11")])
        self.assertEqual(env.reset(seed=1)[1]["episode_id"], 1)
        for index in (-1, 0, 2, True):
            with self.assertRaises(ValueError):
                env.reset(options={"episode_id": index})
        with self.assertRaises(ValueError):
            VoxelParityEnv([(fixture(), "00")])

    def test_nontraining_sources_rejected(self):
        for split in ("validation", "test"):
            with self.assertRaises(ValueError):
                VoxelParityEnv([(replace(fixture(), source={"split": split}), "11")])
