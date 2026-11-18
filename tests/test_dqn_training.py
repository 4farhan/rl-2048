"""End-to-end smoke tests for the DQN training loop (rl2048/dqn.py).

tests/test_dqn_interface.py checks each piece on its own; these check that the pieces still run *together*:
a few thousand steps of real training on 2048 and CartPole, the runner adapter, and a checkpoint round trip.
They are deliberately tiny and say nothing about how well the agent plays.
"""

import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from rl2048 import dqn
from rl2048.env import Game2048Env

TINY = {"learning_starts": 200, "buffer_size": 2_000, "batch_size": 16, "target_sync": 100, "log_every": 250}


def test_train_loop_runs_on_2048_and_learns_something_finite():
    logs, vals = [], []

    def validate_fn(step, net):
        vals.append(step)
        q = net(torch.as_tensor(dqn.one_hot_boards(np.zeros((1, 4, 4), dtype=np.int64))))
        assert torch.isfinite(q).all(), "Q-values became NaN/inf during training"

    net = dqn.train_loop(Game2048Env(), total_steps=1_000, hparams=TINY, encode=dqn.one_hot_boards, in_dim=256,
                         n_actions=4, obs_shape=(4, 4), obs_dtype=np.uint8, legal_actions_fn=lambda e, b: e.legal_actions(b),
                         seed=0, reset_seed=1_000_000, reward_scale=0.01,
                         log_fn=lambda step, **row: logs.append((step, row)), validate_fn=validate_fn, n_validations=4)

    assert vals == [250, 500, 750, 1_000], "validate_fn should run every total/n_validations steps"
    assert [s for s, _ in logs] == [250, 500, 750, 1_000]
    trained = [row for _, row in logs if "loss" in row]
    assert trained, "no gradient steps happened after learning_starts"
    assert all(np.isfinite(row["loss"]) for row in trained)
    assert logs[-1][1]["epsilon"] == pytest.approx(0.05), "epsilon should have finished decaying"
    assert isinstance(net, dqn.QNetwork)


def test_train_loop_is_env_agnostic_cartpole():
    net = dqn.train_loop(gym.make("CartPole-v1"), total_steps=500, hparams=TINY,
                         encode=lambda x: np.asarray(x, dtype=np.float32), in_dim=4, n_actions=2, obs_shape=(4,),
                         obs_dtype=np.float32, legal_actions_fn=lambda e, o: [0, 1], seed=0, reset_seed=0)
    out = net(torch.zeros(3, 4))
    assert out.shape == (3, 2)


def test_same_seed_same_training():
    def run():
        torch.manual_seed(0)
        net = dqn.train_loop(Game2048Env(), total_steps=400, hparams=TINY, encode=dqn.one_hot_boards, in_dim=256,
                             n_actions=4, obs_shape=(4, 4), obs_dtype=np.uint8,
                             legal_actions_fn=lambda e, b: e.legal_actions(b), seed=3, reset_seed=1_003_000)
        return torch.cat([p.detach().flatten() for p in net.parameters()])
    assert torch.equal(run(), run()), "two runs with the same seeds should give identical weights"


def test_runner_adapter_and_checkpoint_round_trip(tmp_path):
    """dqn.train(ctx) -> ctx.validate saves best.pt -> dqn.load_policy gives a legal-moves-only 2048 policy."""
    saved = []

    class FakeCtx:
        run_dir = tmp_path
        config = {"total_env_steps": 600, "reward_scale": 0.01, "hparams": TINY}
        seed = 0
        train_seed = 1_000_000
        checkpoint_path = tmp_path / "checkpoints" / dqn.CHECKPOINT_NAME

        def log(self, env_steps, **metrics):
            pass

        def validate(self, policy, env_steps, save_fn):
            env = Game2048Env()
            board, _ = env.reset(seed=100_000)
            for _ in range(20):
                a = policy(env, board)
                assert a in env.legal_actions(board), "validation policy played an illegal move"
                board, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    break
            if not saved:
                save_fn(self.checkpoint_path)
                saved.append(env_steps)
            return {"val_mean": 0.0, "is_best": len(saved) == 1}

    torch.manual_seed(0)
    dqn.train(FakeCtx())
    assert saved and FakeCtx.checkpoint_path.exists()

    policy = dqn.load_policy(FakeCtx.checkpoint_path)
    env = Game2048Env()
    board, _ = env.reset(seed=0)
    for _ in range(50):
        a = policy(env, board)
        assert a in env.legal_actions(board)
        board, _, term, _, _ = env.step(a)
        if term:
            break
