"""Gymnasium adapter for the in-memory voxel-parity-v2 pilot."""

from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
import numpy as np

from mcstego.episode_sampler import SIZE
from mcstego.parity_v2 import active_options, decode_v2, render_stego
from mcstego.voxel_episode import GROUP_SIZE
from mcstego.voxels.cube import VoxelCube
from mcstego.window_cost import WindowProblem


class VoxelParityEnv(gym.Env):
    """Each action chooses one edit in the current mismatched parity group."""

    def __init__(self, cases: Sequence[tuple[VoxelCube, str]]) -> None:
        self._cases = tuple(cases)
        self._problems = []
        for cover, payload in self._cases:
            if max(cover.shape) > SIZE or cover.source.get("split", "train") != "train":
                raise ValueError(f"Expected training cubes with sides at most {SIZE}")
            self._problems.append(WindowProblem(active_options(cover, payload)))

        # Already encoded messages have cost zero and no transition to learn from.
        self._playable = [i for i, p in enumerate(self._problems) if p.options]
        if not self._playable:
            raise ValueError("At least one case must require a parity change")
        self._bits = max(len(payload) for _, payload in self._cases)
        self.action_space = gym.spaces.Discrete(GROUP_SIZE)
        self.observation_space = gym.spaces.Box(
            -1, 1, shape=(self._bits * GROUP_SIZE * 4,), dtype=np.float32
        )
        self._done = True

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "episode_id" in options:
            index = options["episode_id"]
            if type(index) is not int or index not in self._playable:
                raise ValueError("Unknown episode or payload already encoded")
        else:
            index = int(self.np_random.choice(self._playable))
        self._index = index
        self._problem = self._problems[index]
        self.path: tuple[int, ...] = ()
        self.cost = 0
        self._done = False
        self._rows = np.zeros((self._bits, GROUP_SIZE, 4), dtype=np.float32)
        for i, row in enumerate(self._problem.options):
            self._rows[i] = [(*edit.position, edit.delta) for edit in row]
        self._rows[:, :, :3] /= SIZE - 1
        return self._observation(), {"episode_id": index, "cost": 0}

    def _observation(self) -> np.ndarray:
        # Current group first, then future groups, padding and past choices.
        # A fresh array keeps the previous observation unchanged after step().
        return np.roll(self._rows, -len(self.path), axis=0).ravel()

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Call reset() before taking another action")
        if isinstance(action, bool) or not self.action_space.contains(action):
            raise ValueError(f"Invalid block index: {action!r}")

        action = int(action)
        increment = self._problem.increments(self.path)[action]
        self._rows[len(self.path), np.arange(GROUP_SIZE) != action] = 0
        self.path += (action,)
        self.cost += increment
        self._done = len(self.path) == len(self._problem.options)
        info = {"episode_id": self._index, "cost": self.cost}
        if self._done:
            cover, payload = self._cases[self._index]
            stego = render_stego(cover, self._problem.edits(self.path))
            changes = sum(
                cover.palette[a] != stego.palette[b]
                for a, b in zip(cover.iter_ids(), stego.iter_ids(), strict=True)
            )
            if changes != len(self.path) or decode_v2(stego, len(payload)) != payload:
                raise RuntimeError("Unexpected edit count or parity-v2 decoding failure")
            info.update(changed_blocks=changes, bit_errors=0)
        return self._observation(), float(-increment), self._done, False, info
