"""Your hand-written DQN. Fill in the TODOs yourself; that's the point of this file.

Suggested order:
  1. QNetwork: input = board (try one-hot: 16 cells x 16 possible values), output = 4 Q-values.
  2. ReplayBuffer: store (state, action, reward, next_state, done); sample random minibatches.
  3. Epsilon-greedy action selection (only pick among legal actions).
  4. Training step: loss between Q(s, a) and r + gamma * max_a' Q_target(s', a').
  5. Copy online -> target network every N steps.
  6. Evaluate with rl2048.baselines.evaluate and compare against greedy.

Reading: Mnih et al. 2015, "Human-level control through deep reinforcement learning".
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: define layers
        raise NotImplementedError

    def forward(self, x):
        # TODO
        raise NotImplementedError


class ReplayBuffer:
    def __init__(self, capacity):
        # TODO
        raise NotImplementedError

    def push(self, state, action, reward, next_state, done):
        # TODO
        raise NotImplementedError

    def sample(self, batch_size):
        # TODO
        raise NotImplementedError


def train():
    # TODO: the main training loop
    raise NotImplementedError


if __name__ == "__main__":
    train()
