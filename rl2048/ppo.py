"""PPO sanity agent (stable-baselines3) for the experiment pipeline.

Role (PLAN.md §6): night N1 runs this with 3 seeds to check that the runner, validation, checkpointing, eval and
plots all work end to end. Landing below greedy is expected and is not a failure.

Setup: SB3 PPO, MlpPolicy, on OneHotObs(ScaleReward(Game2048Env(), reward_scale)), with `n_envs` copies of the game
in one process (DummyVecEnv). Implements the algorithm-module contract: CHECKPOINT_NAME, train(ctx), load_policy(path).

Known limitation (fine for a sanity check): no action masking during training. Plain SB3 PPO can't mask, and
MaskablePPO lives in sb3-contrib, which we don't install. The agent instead learns to avoid invalid moves from the
env's -1 penalty (scaled by reward_scale), and an episode is truncated after 20 invalid moves in a row. Some of its
training experience is wasted on invalid moves. The *eval* policy (validation, final eval) is masked: it picks the
most probable **legal** action.
"""

import time
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from rl2048.env import Game2048Env
from rl2048.wrappers import OneHotObs, ScaleReward, one_hot

CHECKPOINT_NAME = "best.zip"

TRAIN_METRICS = ("entropy_loss", "policy_gradient_loss", "value_loss", "approx_kl", "clip_fraction",
                 "explained_variance")


def make_env(reward_scale: float):
    return OneHotObs(ScaleReward(Game2048Env(), reward_scale))


def build_model(ctx) -> PPO:
    """Creates the vec env and the PPO model, seeded from ctx.seed (model) and ctx.train_seed (games)."""
    cfg, hp = ctx.config, ctx.config["hparams"]
    vec_env = DummyVecEnv([lambda: make_env(cfg["reward_scale"]) for _ in range(hp["n_envs"])])
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=hp["n_steps"],
        batch_size=hp["batch_size"],
        n_epochs=hp["n_epochs"],
        learning_rate=hp["lr"],
        gamma=hp["gamma"],
        gae_lambda=hp["gae_lambda"],
        ent_coef=hp["ent_coef"],
        clip_range=hp["clip"],
        policy_kwargs={"net_arch": list(hp["net_arch"])},
        seed=ctx.seed,
        device="cpu",
        verbose=0,
    )
    # PPO(seed=...) also seeds the envs with ctx.seed + i. Override that so env i plays training games seeded
    # ctx.train_seed + i (inside this training seed's block of 1000; see the contract). The seeds apply at the
    # first reset; later games continue each env's own RNG stream, so the run stays reproducible.
    vec_env.seed(ctx.train_seed)
    return model


def make_policy(sb3_policy):
    """Eval policy (contract `Policy`): the most probable legal action under the PPO policy. Deterministic."""
    sb3_policy.set_training_mode(False)

    def policy(env, board) -> int:
        legal = env.legal_actions(board)
        if not legal:  # game over; the eval loop never asks here, but stay total
            return 0
        obs = th.as_tensor(one_hot(board)[None])
        with th.no_grad():
            probs = sb3_policy.get_distribution(obs).distribution.probs[0].numpy()
        return int(max(legal, key=lambda a: probs[a]))

    return policy


def load_policy(path):
    model = PPO.load(str(path), device="cpu")
    return make_policy(model.policy)


class PipelineCallback(BaseCallback):
    """Validates every 10% of the budget (and at the end) and logs light per-rollout stats via ctx."""

    def __init__(self, ctx, total_env_steps: int):
        super().__init__()
        self.ctx = ctx
        self.total = total_env_steps
        self.val_points = [total_env_steps * k // 10 for k in range(1, 10)]  # 10%..90%; 100% at training end
        self.last_val_steps = None
        self._reset_stats()

    def _reset_stats(self):
        self.ep_scores, self.ep_tiles, self.ep_truncated = [], [], 0
        self.n_steps, self.n_invalid = 0, 0
        self.t0, self.steps0 = time.perf_counter(), self.num_timesteps

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        self.n_steps += len(rewards)
        self.n_invalid += int(np.sum(rewards < 0))  # only invalid moves give a negative reward
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.ep_scores.append(info["score"])
                self.ep_tiles.append(info["max_tile"])
                self.ep_truncated += bool(info.get("TimeLimit.truncated", False))
        return True

    def _on_rollout_end(self) -> None:
        # SB3 order per iteration: collect rollout -> on_rollout_end -> dump logs -> train. So the train/* values in
        # the logger here are from the previous update.
        elapsed = time.perf_counter() - self.t0
        row = {
            "episodes": len(self.ep_scores),
            "invalid_frac": self.n_invalid / max(self.n_steps, 1),
            "steps_per_sec": (self.num_timesteps - self.steps0) / max(elapsed, 1e-9),
        }
        if self.ep_scores:
            row.update(ep_score_mean=float(np.mean(self.ep_scores)), ep_score_max=int(np.max(self.ep_scores)),
                       ep_max_tile_mean=float(np.mean(self.ep_tiles)), ep_max_tile_max=int(np.max(self.ep_tiles)),
                       ep_truncated=self.ep_truncated)
        for key in TRAIN_METRICS:
            if f"train/{key}" in self.logger.name_to_value:
                row[key] = float(self.logger.name_to_value[f"train/{key}"])
        self.ctx.log(self.num_timesteps, **row)
        self._reset_stats()

        while self.val_points and self.num_timesteps >= self.val_points[0]:
            self.val_points.pop(0)
            if self.last_val_steps != self.num_timesteps:
                self._validate()

    def _on_training_end(self) -> None:
        if self.last_val_steps != self.num_timesteps:  # don't re-validate a step we just validated
            self._validate()

    def _validate(self):
        model = self.model

        def save_fn(path):
            path = Path(path)
            assert path.suffix == ".zip", "SB3 appends .zip to suffix-less paths; keep the name exact"
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save(path)

        self.ctx.validate(make_policy(model.policy), env_steps=model.num_timesteps, save_fn=save_fn)
        self.last_val_steps = model.num_timesteps


def train(ctx) -> None:
    total = int(ctx.config["total_env_steps"])
    model = build_model(ctx)
    # Note: PPO collects whole rollouts (n_envs * n_steps steps), so it may overshoot `total` by < one rollout.
    model.learn(total_timesteps=total, callback=PipelineCallback(ctx, total))
