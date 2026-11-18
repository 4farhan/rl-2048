"""Gymnasium wrappers shared by the SB3 agents (PPO now, maybe others later).

Why one-hot instead of the raw log2 board?
The raw observation is a 4x4 grid of log2 tile values (1 = tile 2, 2 = tile 4, ... 11 = 2048). Fed straight into
an MLP, those integers act like magnitudes: the net sees "4" as twice "2", and a 2048 tile as just a big number.
But in 2048 tiles are *symbols*: what matters is which tiles are equal (they can merge), not their arithmetic size.
One-hot gives every (cell, value) pair its own input unit, so "a 2 in cell 5" and "a 4 in cell 5" are unrelated
features the net can weight independently. 16 cells x 16 values = 256 binary inputs.

(Farhan's DQN does its own encoding inside rl2048/dqn.py; this module is for the SB3 tooling.)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

N_VALUES = 16  # log2 values 0..15 (15 = tile 32768); anything higher is clipped to 15
OBS_DIM = 16 * N_VALUES


def one_hot(board) -> np.ndarray:
    """4x4 log2 board -> float32 vector of shape (256,), with index = cell * 16 + log2 value.

    Cells are numbered row-major (cell = row * 4 + col). Value 0 means "empty", so every cell sets exactly one unit.
    """
    values = np.clip(np.asarray(board, dtype=np.int64).reshape(16), 0, N_VALUES - 1)
    out = np.zeros(OBS_DIM, dtype=np.float32)
    out[np.arange(16) * N_VALUES + values] = 1.0
    return out


class OneHotObs(gym.ObservationWrapper):
    """Replaces the 4x4 log2 observation with its 256-dim one-hot encoding (see module docstring)."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)

    def observation(self, observation):
        return one_hot(observation)


class ScaleReward(gym.RewardWrapper):
    """Multiplies every reward by `scale` (e.g. 0.01: merge points / 100, as in PLAN.md).

    Merge rewards range from 4 to thousands; scaling keeps value targets in a range where the default
    learning rates and loss scales behave, without changing which policy is optimal.
    The env's score in `info` is untouched, so reported scores stay in real game points.
    """

    def __init__(self, env, scale: float):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        return reward * self.scale
