"""DQN checkpoint diagnostics for the research log: action gap, illegal top moves, Q calibration, epsilon cost.

    python scripts/diagnostics.py results/dqn-preview-s0 results/dqn-n2-s{0,1,2,3}

For each run, loads checkpoints/best.pt and plays validation seeds 100,000-100,019 greedily over legal moves
(never the eval seeds 0-199, PLAN.md §4). Writes results/<run>/diagnostics.json with:

  positions                 number of positions seen (one per move)
  median_value_points       median over positions of the best legal Q, x 1/reward_scale (expected future points)
  median_gap_points         median of (best - second-best legal Q) in points, positions with >= 2 legal moves
  gap_pct_of_value          median_gap_points / median_value_points, in %
  pct_gap_under_5_points    share of those positions whose gap is under 5 points
  pct_illegal_top           share of positions where an illegal move has the highest Q (masking stops it)
  mean_q_chosen_points      mean Q of the move actually played, in points
  mean_return_points        mean real discounted return from those positions: sum_k gamma^k r_{t+k}, in points
  overestimate_pct          mean_q_chosen_points / mean_return_points - 1, in %
  eps05_val_mean            mean score on all 50 validation seeds with epsilon = 0.05 (rng seed 0), for the
                            cost of exploration; compare with the checkpoint's validation mean (epsilon = 0)

The checkpoints are local only (not in git), so this file is the record the log cites.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl2048 import dqn  # noqa: E402
from rl2048.env import Game2048Env  # noqa: E402
from rl2048.evaluation import VAL_N_GAMES, VAL_SEED_START  # noqa: E402

N_GAMES = 20


def load(run):
    cfg = json.loads((run / "config.json").read_text())["config"]
    ck = torch.load(run / "checkpoints" / dqn.CHECKPOINT_NAME, map_location="cpu")
    net = dqn.QNetwork(ck["in_dim"], ck["n_actions"], ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, float(cfg.get("reward_scale", 0.01)), float(cfg["hparams"]["gamma"])


def q_values(net, board):
    with torch.no_grad():
        return net(torch.as_tensor(dqn.encode_board(board)).unsqueeze(0)).squeeze(0).numpy()


def diagnose(run):
    net, scale, gamma = load(run)
    values, gaps, illegal_top, q_chosen, returns = [], [], 0, [], []
    for g in range(N_GAMES):
        env = Game2048Env()
        board, _ = env.reset(seed=VAL_SEED_START + g)
        qs, rs = [], []
        while True:
            legal = env.legal_actions(board)
            if not legal:
                break
            q = q_values(net, board)
            illegal_top += int(np.argmax(q)) not in legal
            ql = np.sort(q[legal])[::-1]
            values.append(ql[0] / scale)
            if len(ql) >= 2:
                gaps.append((ql[0] - ql[1]) / scale)
            a = int(np.array(legal)[np.argmax(q[legal])])
            qs.append(q[a] / scale)
            board, r, term, trunc, _ = env.step(a)
            rs.append(float(r))
            if term or trunc:
                break
        ret, out = 0.0, []
        for r in reversed(rs):
            ret = r + gamma * ret
            out.append(ret)
        q_chosen += qs
        returns += out[::-1]

    rng = np.random.default_rng(0)
    eps_scores = []
    for g in range(VAL_N_GAMES):
        env = Game2048Env()
        board, _ = env.reset(seed=VAL_SEED_START + g)
        while True:
            legal = env.legal_actions(board)
            if not legal:
                break
            a = dqn.select_action(net, dqn.encode_board(board), legal, 0.05, rng)
            board, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        eps_scores.append(env.score)

    gaps, values = np.array(gaps), np.array(values)
    med_gap, med_val = float(np.median(gaps)), float(np.median(values))
    mq, mr = float(np.mean(q_chosen)), float(np.mean(returns))
    best = json.loads((run / "checkpoints" / "best.json").read_text())
    return {
        "run": run.name, "checkpoint_env_steps": best["env_steps"], "checkpoint_val_mean": best["val_mean"],
        "seeds": [VAL_SEED_START, VAL_SEED_START + N_GAMES - 1], "gamma": gamma, "reward_scale": scale,
        "positions": len(values),
        "median_value_points": round(med_val, 2), "median_gap_points": round(med_gap, 3),
        "gap_pct_of_value": round(100 * med_gap / med_val, 3),
        "pct_gap_under_5_points": round(100 * float(np.mean(gaps < 5)), 1),
        "pct_illegal_top": round(100 * illegal_top / len(values), 1),
        "mean_q_chosen_points": round(mq, 1), "mean_return_points": round(mr, 1),
        "overestimate_pct": round(100 * (mq / mr - 1), 1),
        "eps05_val_mean": round(float(np.mean(eps_scores)), 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    for run in args.runs:
        d = diagnose(run)
        (run / "diagnostics.json").write_text(json.dumps(d, indent=2) + "\n")
        print(json.dumps(d))


if __name__ == "__main__":
    main()
