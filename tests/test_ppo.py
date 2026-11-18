"""Tests for rl2048.wrappers and rl2048.ppo (uses a fake RunContext so it doesn't depend on the runner)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rl2048.env import Game2048Env
from rl2048.wrappers import OneHotObs, ScaleReward, one_hot

ROOT = Path(__file__).resolve().parents[1]


# ---------- wrappers ----------

def test_one_hot_shape_and_one_unit_per_cell():
    board = np.arange(16).reshape(4, 4)
    x = one_hot(board)
    assert x.shape == (256,) and x.dtype == np.float32
    assert x.sum() == 16
    assert np.all(x.reshape(16, 16).sum(axis=1) == 1)
    for cell in range(16):
        assert x[cell * 16 + cell] == 1.0


def test_one_hot_2048_tile_index_and_clipping():
    board = np.zeros((4, 4), dtype=np.int64)
    board[2, 1] = 11  # 2048 tile in cell 9
    board[0, 3] = 20  # out of range -> clipped to 15
    x = one_hot(board)
    assert x[9 * 16 + 11] == 1.0
    assert x[3 * 16 + 15] == 1.0
    assert x[0 * 16 + 0] == 1.0  # empty cell -> value 0


def test_wrappers_on_env():
    env = OneHotObs(ScaleReward(Game2048Env(), 0.01))
    assert env.observation_space.shape == (256,)
    obs, info = env.reset(seed=0)
    assert obs.shape == (256,) and obs.sum() == 16
    assert env.observation_space.contains(obs)
    base = env.unwrapped
    for a in range(4):
        _, points, changed = base.move(base.board, a)
        if changed:
            _, r, *_ = env.step(a)
            assert r == pytest.approx(points * 0.01)
            break


# ---------- PPO ----------

class FakeCtx:
    def __init__(self, run_dir, seed=0, total=2048):
        self.run_dir = Path(run_dir)
        self.seed = seed
        self.train_seed = 1_000_000 + 1000 * seed
        self.config = {
            "name": "ppo-test", "algo_module": "rl2048.ppo", "total_env_steps": total, "reward_scale": 0.01,
            "hparams": {"n_envs": 2, "n_steps": 64, "batch_size": 64, "n_epochs": 2, "lr": 3e-4, "gamma": 0.99,
                        "gae_lambda": 0.95, "ent_coef": 0.01, "clip": 0.2, "net_arch": [32, 32]},
        }
        self.checkpoint_path = self.run_dir / "checkpoints" / "best.zip"
        self.logs, self.val_steps = [], []

    def log(self, env_steps, **metrics):
        self.logs.append((env_steps, metrics))

    def validate(self, policy, env_steps, save_fn):
        env = Game2048Env()
        for s in range(3):
            board, _ = env.reset(seed=100_000 + s)
            for _ in range(30):
                a = policy(env, board)
                assert a in env.legal_actions(board)
                board, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    break
        if not self.val_steps:
            save_fn(self.checkpoint_path)
        self.val_steps.append(env_steps)
        return {"val_mean": 0.0, "is_best": len(self.val_steps) == 1}


def test_train_smoke_and_load_policy(tmp_path):
    from rl2048 import ppo

    ctx = FakeCtx(tmp_path, total=2048)
    ppo.train(ctx)

    # 2048 steps / 128-step rollouts = 16 rollouts; 9 intermediate validations + 1 at the end
    assert len(ctx.val_steps) == 10
    assert ctx.val_steps == sorted(ctx.val_steps) and ctx.val_steps[-1] >= 2048
    assert len(ctx.logs) == 16 and all("steps_per_sec" in m for _, m in ctx.logs)
    json.dumps([m for _, m in ctx.logs])  # rows must be JSON-serializable

    # save_fn wrote exactly the requested path (no "best.zip.zip")
    assert ctx.checkpoint_path.exists()
    assert sorted(p.name for p in ctx.checkpoint_path.parent.iterdir()) == ["best.zip"]

    policy = ppo.load_policy(ctx.checkpoint_path)
    env = Game2048Env()
    board, _ = env.reset(seed=123)
    for _ in range(50):
        a = policy(env, board)
        assert a in env.legal_actions(board)
        board, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break


def _first_rollout(seed, tmp_path):
    from rl2048 import ppo

    ctx = FakeCtx(tmp_path, seed=seed)
    model = ppo.build_model(ctx)
    model.learn(total_timesteps=128)  # exactly one rollout of 2 envs x 64 steps
    buf = model.rollout_buffer
    return buf.actions.copy(), buf.observations.copy()


def test_seeds_reproducible(tmp_path):
    a1, o1 = _first_rollout(0, tmp_path)
    a2, o2 = _first_rollout(0, tmp_path)
    a3, o3 = _first_rollout(1, tmp_path)
    assert np.array_equal(a1, a2) and np.array_equal(o1, o2)
    assert not np.array_equal(o1, o3)  # different training seed -> different games


def test_env_seeding_uses_train_seed_block(tmp_path):
    from rl2048 import ppo

    ctx = FakeCtx(tmp_path, seed=2)
    model = ppo.build_model(ctx)
    obs = model.env.reset()
    for i in range(2):
        board, _ = Game2048Env().reset(seed=ctx.train_seed + i)
        assert np.array_equal(obs[i], one_hot(board))


def test_config_file_matches_contract():
    cfg = json.loads((ROOT / "configs" / "ppo_sanity.json").read_text())
    assert cfg["name"] == "ppo-sanity" and cfg["algo_module"] == "rl2048.ppo"
    assert isinstance(cfg["total_env_steps"], int) and cfg["total_env_steps"] > 0
    hp = cfg["hparams"]
    for key in ("n_envs", "n_steps", "batch_size", "n_epochs", "lr", "gamma", "gae_lambda", "ent_coef", "clip",
                "net_arch"):
        assert key in hp
    assert (hp["n_envs"] * hp["n_steps"]) % hp["batch_size"] == 0
