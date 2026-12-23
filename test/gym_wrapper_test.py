# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Dict, List, Optional, Tuple

import gymnasium
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from mava.wrappers.gym import (
    GymRecordEpisodeMetrics,
    GymToJumanji,
    UoeWrapper,
    async_multiagent_worker,
)

NUM_AGENTS = 2
EPISODE_LENGTH = 3


class DummyUoeEnv(gymnasium.Env):
    """A minimal env with the RWARE/LBF API that terminates after `EPISODE_LENGTH` steps."""

    def __init__(self) -> None:
        self.action_space = spaces.Tuple([spaces.Discrete(2)] * NUM_AGENTS)
        self.observation_space = spaces.Tuple(
            [spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)] * NUM_AGENTS
        )
        self.t = 0

    def _obs(self) -> Tuple[NDArray, ...]:
        return tuple(np.zeros(3, dtype=np.float32) for _ in range(NUM_AGENTS))

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[Tuple[NDArray, ...], Dict]:
        self.t = 0
        return self._obs(), {}

    def step(self, actions: List) -> Tuple[Tuple[NDArray, ...], List[float], bool, bool, Dict]:
        self.t += 1
        return self._obs(), [1.0] * NUM_AGENTS, self.t >= EPISODE_LENGTH, False, {}


def _make_env() -> gymnasium.Env:
    return GymRecordEpisodeMetrics(UoeWrapper(DummyUoeEnv()))


def test_gym_auto_reset_step_count() -> None:
    """The observation returned on an auto-reset is the first observation of the next episode,
    so its step count must be 0. The step count of the terminal observation belongs in
    `real_next_obs`.
    """
    envs = GymToJumanji(
        gymnasium.vector.AsyncVectorEnv([_make_env], worker=async_multiagent_worker)
    )
    actions = np.zeros((1, NUM_AGENTS), dtype=np.int64)

    try:
        timestep = envs.reset()
        np.testing.assert_array_equal(timestep.observation.step_count, 0)

        for t in range(1, EPISODE_LENGTH):
            timestep = envs.step(actions)
            assert not timestep.last().any()
            np.testing.assert_array_equal(timestep.observation.step_count, t)
            np.testing.assert_array_equal(timestep.extras["real_next_obs"].step_count, t)

        # The episode ends here and the env is automatically reset.
        timestep = envs.step(actions)
        assert timestep.last().all()
        np.testing.assert_array_equal(timestep.extras["real_next_obs"].step_count, EPISODE_LENGTH)
        np.testing.assert_array_equal(timestep.observation.step_count, 0)

        # First step of the second episode.
        timestep = envs.step(actions)
        np.testing.assert_array_equal(timestep.observation.step_count, 1)
    finally:
        envs.close()
