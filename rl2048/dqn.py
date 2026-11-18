"""DQN for 2048, co-written by Farhan (ReplayBuffer) and Claude (the rest), piece by piece.

Pieces, in the order they were built:
  1. one_hot_boards / encode_board + QNetwork : what the network sees, and the network itself
  2. make_target / sync_target                : the frozen copy that supplies TD targets
  3. td_target / td_loss                      : the masked, Huber TD loss
  4. select_action                            : epsilon-greedy over legal actions only
  5. train (+ the runner adapter)             : the training loop

Config and protocol: PLAN.md §4. Reading: Mnih et al. 2015, "Human-level control through deep RL".
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReplayBuffer:
    # Design decisions:
    #
    # 1. Storage: preallocated NumPy arrays with a circular write index.
    #    Writing is O(1), reading any position is O(1), and states[indices] grabs a
    #    whole batch in one vectorized call. A deque is O(1) only at its ends; indexing
    #    into the middle is O(n), and sampling does 64 random middle reads every step.
    #
    # 2. Board format: store the raw log2 board (16 uint8 values = 16 bytes) and convert
    #    to one-hot only for the sampled batch, right before the network sees it.
    #    One-hot is 256 float32 = 1 KB per board; x 200k x 2 (state + next_state) ~ 400 MB.
    #    Raw boards for the same buffer are about 6 MB.
    #
    # 3. For Q8, each transition also stores next_legal: a bool mask of which of the
    #    4 actions are legal in next_state, so the target max can skip illegal moves
    #    without re-simulating 4 moves for every sampled transition.
    #
    # 4. Store only `terminated` as done. The future value is zeroed only when the game
    #    really ended. Truncation (the invalid-move limit) is an artificial cutoff, not a
    #    real end, so the target still bootstraps from next_state.
    #
    # obs_shape / obs_dtype make it env-agnostic, so the same buffer works for CartPole
    # (obs_shape=(4,), obs_dtype=np.float32, n_actions=2, next_legal all True).

    def __init__(self, capacity, obs_shape=(4, 4), obs_dtype=np.uint8, n_actions=4, seed=None):
        self.capacity = capacity
        self.states = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_legal = np.zeros((capacity, n_actions), dtype=bool)
        self.idx = 0   # where the next transition gets written
        self.size = 0  # how many slots are filled
        self.rng = np.random.default_rng(seed)

    def push(self, state, action, reward, next_state, done, next_legal):
        i = self.idx
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.next_legal[i] = next_legal
        self.idx = (i + 1) % self.capacity          # wrap around: overwrite the oldest
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)  # only filled slots
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.next_legal[idx],
        )

    def __len__(self):
        return self.size

# ---------------------------------------------------------------------------------------------------------
# Piece 1: what the network sees, and the network
# ---------------------------------------------------------------------------------------------------------

N_VALUES = 16  # log2 tile values 0 (empty) .. 15 (32768); 2048 is 11
_EYE = np.eye(N_VALUES, dtype=np.float32)


def one_hot_boards(boards):
    """Raw log2 boards [..., 4, 4] -> one-hot float32 [..., 256].

    Each cell becomes 16 slots with a single 1 at its value (index = cell * 16 + value, cells row-major),
    so "4" and "8" are different symbols to the network rather than the numbers 2 and 3.
    Works on one board or a whole sampled batch (one table lookup, no Python loop).
    """
    boards = np.clip(np.asarray(boards, dtype=np.int64), 0, N_VALUES - 1)
    flat = boards.reshape(*boards.shape[:-2], 16)        # [..., 16] cells
    return _EYE[flat].reshape(*boards.shape[:-2], 16 * N_VALUES)


def encode_board(board):
    """One 4x4 board -> float32 vector [256]."""
    return one_hot_boards(board)


class QNetwork(nn.Module):
    """MLP: in_dim -> hidden -> hidden -> n_actions. One Q-value per action.

    Env-agnostic: QNetwork() is the 2048 net (256 one-hot inputs, 4 moves);
    QNetwork(in_dim=4, n_actions=2) is the CartPole net used by validity gate 2.
    """

    def __init__(self, in_dim=256, n_actions=4, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------------------------------------
# Piece 2: the target network
# ---------------------------------------------------------------------------------------------------------

def make_target(online):
    """A frozen copy of the online network, used only to compute TD targets.

    Without it, every gradient step would also move the target it's chasing. Gradients are switched off so the
    optimizer can never touch it; it only changes when sync_target copies the online weights in.
    """
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()
    return target


@torch.no_grad()
def sync_target(online, target):
    """Copy online weights into target, in place. They stay two independent networks (no shared tensors)."""
    target.load_state_dict(online.state_dict())


# ---------------------------------------------------------------------------------------------------------
# Piece 3: the TD loss
# ---------------------------------------------------------------------------------------------------------

@torch.no_grad()
def td_target(rewards, next_q, dones, next_legal_mask, gamma):
    """y = r + gamma * max over LEGAL a' of next_q[a'], or y = r when the game ended (done = 1).

    Illegal next actions are set to -inf before the max (not multiplied by 0: with all-negative Q-values a
    zeroed illegal action would win the max). A next state with no legal action has max = -inf, and
    0 * -inf = NaN, so its future value is set to 0 explicitly before any multiplication. In 2048, "no legal
    moves" means game over, so 0 is the true value, not just a patch. No gradient flows through the target.
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    next_q = torch.as_tensor(next_q, dtype=torch.float32)
    dones = torch.as_tensor(dones, dtype=torch.float32)
    legal = torch.as_tensor(next_legal_mask, dtype=torch.bool)

    masked = next_q.masked_fill(~legal, float("-inf"))           # out-of-place: inputs untouched
    best_next = masked.max(dim=1).values                          # -inf where nothing is legal
    has_legal = legal.any(dim=1)
    best_next = torch.where(has_legal, best_next, torch.zeros_like(best_next))  # the explicit NaN guard
    return rewards + gamma * (1.0 - dones) * best_next


def td_loss(online, target_net, batch, gamma, encode):
    """Huber TD loss on one replay batch. Returns (loss, stats).

    batch = ReplayBuffer.sample(...) output (raw observations); encode turns raw observations into network
    inputs (one_hot_boards for 2048, a float cast for CartPole).
    """
    states, actions, rewards, next_states, dones, next_legal = batch
    s = torch.as_tensor(encode(states), dtype=torch.float32)
    s2 = torch.as_tensor(encode(next_states), dtype=torch.float32)
    a = torch.as_tensor(actions, dtype=torch.int64)

    q_taken = online(s).gather(1, a.unsqueeze(1)).squeeze(1)     # Q(s, a) for the action actually played
    with torch.no_grad():
        y = td_target(rewards, target_net(s2), dones, next_legal, gamma)
    loss = F.smooth_l1_loss(q_taken, y)                           # Huber, delta = 1
    stats = {"q_mean": q_taken.detach().mean().item(), "target_mean": y.mean().item()}
    return loss, stats


# ---------------------------------------------------------------------------------------------------------
# Piece 4: epsilon-greedy action selection with masking
# ---------------------------------------------------------------------------------------------------------

def epsilon_at(step, total_steps, start=1.0, end=0.05, decay_frac=0.2):
    """Linear decay from start to end over the first decay_frac of training, then flat (PLAN.md §4)."""
    decay_steps = max(1, int(decay_frac * total_steps))
    frac = min(1.0, step / decay_steps)
    return start + frac * (end - start)


@torch.no_grad()
def greedy_legal_action(q_net, state, legal_actions):
    """argmax of Q over legal actions only (illegal ones set to -inf, never multiplied by 0)."""
    q = q_net(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)).squeeze(0)
    mask = torch.full_like(q, float("-inf"))
    mask[list(legal_actions)] = 0.0
    return int(torch.argmax(q + mask))


def select_action(q_net, state, legal_actions, epsilon, rng):
    """Epsilon-greedy over legal actions. Randomness comes only from rng (reproducible runs).

    state: encoded network input; legal_actions: list of ints (env.legal_actions()).
    """
    if rng.random() < epsilon:
        return int(legal_actions[rng.integers(len(legal_actions))])   # explore: uniform over legal moves
    return greedy_legal_action(q_net, state, legal_actions)          # exploit: best legal move


# ---------------------------------------------------------------------------------------------------------
# Piece 5: the training loop (env-agnostic), and the runner adapter for 2048
# ---------------------------------------------------------------------------------------------------------

DEFAULT_HPARAMS = {               # PLAN.md §4; lr / target_sync / gamma are swept on N3
    "hidden": 256,
    "lr": 3e-4,
    "gamma": 0.99,
    "buffer_size": 200_000,
    "batch_size": 64,
    "target_sync": 1_000,          # env steps between online -> target copies
    "learning_starts": 5_000,      # fill the buffer a bit before the first gradient step
    "train_freq": 1,               # gradient steps happen every train_freq env steps
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_frac": 0.2,
    "log_every": 5_000,
}


def train_loop(env, *, total_steps, hparams, encode, in_dim, n_actions, obs_shape, obs_dtype, legal_actions_fn,
               seed, reset_seed, reward_scale=1.0, log_fn=None, validate_fn=None, n_validations=10):
    """Vanilla DQN. Works for any env with discrete actions; nothing here is 2048-specific.

    encode(raw_obs_batch) -> network inputs; legal_actions_fn(env, obs) -> list of legal action ints.
    validate_fn(env_steps, online_net) is called every total_steps / n_validations steps (and at the end).
    Returns the trained online network.
    """
    hp = {**DEFAULT_HPARAMS, **(hparams or {})}
    rng = np.random.default_rng(seed)
    online = QNetwork(in_dim, n_actions, hp["hidden"])
    target = make_target(online)
    opt = torch.optim.Adam(online.parameters(), lr=hp["lr"])
    buffer = ReplayBuffer(hp["buffer_size"], obs_shape=obs_shape, obs_dtype=obs_dtype, n_actions=n_actions,
                          seed=seed)

    val_points = {total_steps * k // n_validations for k in range(1, n_validations + 1)}
    obs, _ = env.reset(seed=reset_seed)
    ep_return, ep_returns, ep_infos = 0.0, [], []
    losses, q_means = [], []
    t_last, step_last = _now(), 0

    for step in range(1, total_steps + 1):
        eps = epsilon_at(step, total_steps, hp["eps_start"], hp["eps_end"], hp["eps_decay_frac"])
        legal = legal_actions_fn(env, obs)
        action = select_action(online, encode(obs), legal, eps, rng)
        next_obs, reward, terminated, truncated, info = env.step(action)

        next_legal = np.zeros(n_actions, dtype=bool)
        if not terminated:
            next_legal[legal_actions_fn(env, next_obs)] = True    # game over -> no legal moves (all False)
        buffer.push(obs, action, reward * reward_scale, next_obs, terminated, next_legal)

        ep_return += reward
        obs = next_obs
        if terminated or truncated:
            ep_returns.append(ep_return)
            ep_infos.append(info)
            ep_return = 0.0
            obs, _ = env.reset()

        if len(buffer) >= hp["learning_starts"] and step % hp["train_freq"] == 0:
            loss, stats = td_loss(online, target, buffer.sample(hp["batch_size"]), hp["gamma"], encode)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            q_means.append(stats["q_mean"])

        if step % hp["target_sync"] == 0:
            sync_target(online, target)

        if log_fn is not None and step % hp["log_every"] == 0:
            now = _now()
            row = {"epsilon": eps, "steps_per_sec": (step - step_last) / max(now - t_last, 1e-9),
                   "buffer": len(buffer), "episodes": len(ep_returns)}
            if losses:
                row.update(loss=float(np.mean(losses)), q_mean=float(np.mean(q_means)))
            if ep_returns:
                row["ep_return_mean"] = float(np.mean(ep_returns))
            if ep_infos and "score" in ep_infos[0]:
                row["ep_score_mean"] = float(np.mean([i["score"] for i in ep_infos]))
                row["ep_max_tile_max"] = int(max(i["max_tile"] for i in ep_infos))
            log_fn(step, **row)
            ep_returns, ep_infos, losses, q_means = [], [], [], []
            t_last, step_last = now, step

        if validate_fn is not None and step in val_points:
            online.eval()
            validate_fn(step, online)
            online.train()

    return online


def _now():
    return time.perf_counter()


# ----- 2048 adapter: the algorithm-module contract the runner expects (rl2048/runner.py) -----

CHECKPOINT_NAME = "best.pt"


def _legal_2048(env, board):
    return env.legal_actions(board)


def make_policy(q_net):
    """Greedy, legal-actions-only 2048 policy (env, board) -> action, for validation and final eval."""
    def policy(env, board):
        return greedy_legal_action(q_net, encode_board(board), env.legal_actions(board))
    return policy


def train(ctx):
    """Runner entry point: python -m rl2048.runner --config configs/dqn_*.json --seed N"""
    from rl2048.env import Game2048Env

    hp = {**DEFAULT_HPARAMS, **ctx.config.get("hparams", {})}

    def validate_fn(env_steps, online):
        def save_fn(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": online.state_dict(), "in_dim": 256, "n_actions": 4,
                        "hidden": hp["hidden"]}, path)
        ctx.validate(make_policy(online), env_steps=env_steps, save_fn=save_fn)

    train_loop(Game2048Env(), total_steps=int(ctx.config["total_env_steps"]), hparams=hp,
               encode=one_hot_boards, in_dim=256, n_actions=4, obs_shape=(4, 4), obs_dtype=np.uint8,
               legal_actions_fn=_legal_2048, seed=ctx.seed, reset_seed=ctx.train_seed,
               reward_scale=float(ctx.config.get("reward_scale", 0.01)),
               log_fn=ctx.log, validate_fn=validate_fn)


def load_policy(path):
    ckpt = torch.load(path, map_location="cpu")
    net = QNetwork(ckpt["in_dim"], ckpt["n_actions"], ckpt["hidden"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return make_policy(net)
