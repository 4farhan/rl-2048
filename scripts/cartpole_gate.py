"""Validity gate 2 (PLAN.md §3): the same DQN code must solve CartPole-v1.

Pass = the best-on-validation checkpoint averages >= 475 return over 100 fresh episodes.
CartPole is known-easy, so failing here means a bug in the DQN, not a hard environment.

    python scripts/cartpole_gate.py --seeds 0 1 2

Writes results/cartpole-gate-s<seed>/{config.json, result.json, metrics.jsonl}.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl2048 import dqn  # noqa: E402
from rl2048.runner import git_info, results_root  # noqa: E402

PASS_RETURN = 475.0
HPARAMS = {                     # CartPole-sized; the algorithm is identical to 2048's
    "hidden": 256, "lr": 1e-3, "gamma": 0.99, "buffer_size": 50_000, "batch_size": 64,
    "target_sync": 500, "learning_starts": 1_000, "train_freq": 1,
    "eps_start": 1.0, "eps_end": 0.02, "eps_decay_frac": 0.1, "log_every": 5_000,
}
TOTAL_STEPS = 100_000
N_VALIDATIONS = 20
VAL_EPISODES, VAL_SEED = 10, 100_000
FINAL_EPISODES, FINAL_SEED = 100, 0
TRAIN_SEED_BASE = 1_000_000


def greedy_return(net, n_episodes, seed_start):
    env = gym.make("CartPole-v1")
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed_start + i)
        done, total = False, 0.0
        while not done:
            a = dqn.greedy_legal_action(net, np.asarray(obs, np.float32), [0, 1])
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        returns.append(total)
    return float(np.mean(returns)), returns


def run(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_dir = results_root() / f"cartpole-gate-s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"name": "cartpole-gate", "env": "CartPole-v1", "total_env_steps": TOTAL_STEPS, "hparams": HPARAMS,
              "val": [VAL_EPISODES, VAL_SEED], "final": [FINAL_EPISODES, FINAL_SEED], "pass_return": PASS_RETURN}
    (run_dir / "config.json").write_text(json.dumps({"config": config, "seed": seed, "git": git_info()}, indent=2))
    metrics = open(run_dir / "metrics.jsonl", "w")
    best = {"val": -1.0, "state": None, "step": None}

    def log_fn(step, **row):
        metrics.write(json.dumps({"kind": "train", "env_steps": step, **row}) + "\n")
        metrics.flush()

    def validate_fn(step, net):
        val, _ = greedy_return(net, VAL_EPISODES, VAL_SEED)
        is_best = val > best["val"]
        if is_best:
            best.update(val=val, state=copy.deepcopy(net.state_dict()), step=step)
        metrics.write(json.dumps({"kind": "val", "env_steps": step, "val_mean": val, "is_best": is_best}) + "\n")
        metrics.flush()
        print(f"  seed {seed}  step {step:>7}  val return {val:6.1f}{'  *' if is_best else ''}", flush=True)

    dqn.train_loop(gym.make("CartPole-v1"), total_steps=TOTAL_STEPS, hparams=HPARAMS,
                   encode=lambda x: np.asarray(x, dtype=np.float32), in_dim=4, n_actions=2,
                   obs_shape=(4,), obs_dtype=np.float32, legal_actions_fn=lambda env, obs: [0, 1],
                   seed=seed, reset_seed=TRAIN_SEED_BASE + 1000 * seed, log_fn=log_fn,
                   validate_fn=validate_fn, n_validations=N_VALIDATIONS)
    metrics.close()

    net = dqn.QNetwork(4, 2, HPARAMS["hidden"])
    net.load_state_dict(best["state"])
    net.eval()
    final_mean, returns = greedy_return(net, FINAL_EPISODES, FINAL_SEED)
    result = {"seed": seed, "best_val": best["val"], "best_step": best["step"], "final_mean": final_mean,
              "final_min": min(returns), "passed": final_mean >= PASS_RETURN, "returns": returns}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    torch.save({"state_dict": best["state"], "in_dim": 4, "n_actions": 2, "hidden": HPARAMS["hidden"]},
               run_dir / "best.pt")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    torch.set_num_threads(1)
    results = [run(s) for s in args.seeds]
    print("\nCartPole gate (pass = mean return >= 475 over 100 episodes, best-on-validation checkpoint)")
    for r in results:
        print(f"  seed {r['seed']}: final mean {r['final_mean']:.1f} (min {r['final_min']:.0f}), "
              f"best val {r['best_val']:.1f} @ {r['best_step']}  -> {'PASS' if r['passed'] else 'FAIL'}")
    all_pass = all(r["passed"] for r in results)
    print(f"Gate 2: {'PASSED' if all_pass else 'NOT PASSED'} ({sum(r['passed'] for r in results)}/{len(results)} seeds)")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
