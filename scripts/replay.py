"""Play one 2048 game per agent and save each move, for watching agents play (docs/visualization.md §1, JSON part).

    python scripts/replay.py --seed 100000 random greedy results/dqn-preview-s0 results/ppo-sanity-s1

Each agent writes results/replays/<agent>_<seed>.json with, for every move: the board (log2 values), which moves
were legal, the agent's view of each move, the move it chose, the points it scored and the running score.
"The agent's view" depends on the agent:
  - DQN:    Q-values converted back to game points (Q / reward_scale): expected future points for each move
  - PPO:    the policy's probability for each move
  - greedy: the points each move would score right now
  - random: nothing (it doesn't look)
Each move also records "tiles" ([source cell, destination cell, value] for every tile), "merges" ([cell, new value])
and "spawn" ([cell, value] of the tile added after the slide), so viewers can animate slides and merges
(rl2048/tile_moves.py; cells are 0-15, row-major).
MP4/GIF rendering (the rest of docs/visualization.md §1) can be built on top of these files later.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl2048.baselines import greedy_agent, random_agent  # noqa: E402
from rl2048.env import Game2048Env  # noqa: E402
from rl2048.tile_moves import slide_with_origins, spawned_tile  # noqa: E402

MOVES = ["up", "right", "down", "left"]


def make_agent(spec):
    """Returns (name, value_label, fn) where fn(env, board) -> (action, values or None)."""
    if spec == "random":
        return "random", None, lambda env, b: (random_agent(env, b), None)
    if spec == "greedy":
        def greedy(env, b):
            vals = [float(env.move(b, a)[1]) if a in env.legal_actions(b) else None for a in range(4)]
            return greedy_agent(env, b), vals
        return "greedy", "Points this move", greedy

    run = Path(spec)
    cfg = json.loads((run / "config.json").read_text())["config"]
    module = cfg["algo_module"]
    if module == "rl2048.dqn":
        from rl2048 import dqn
        ck = torch.load(run / "checkpoints" / dqn.CHECKPOINT_NAME, map_location="cpu")
        net = dqn.QNetwork(ck["in_dim"], ck["n_actions"], ck["hidden"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        scale = float(cfg.get("reward_scale", 0.01))

        def dqn_agent(env, b):
            legal = env.legal_actions(b)
            with torch.no_grad():
                q = net(torch.as_tensor(dqn.encode_board(b)).unsqueeze(0)).squeeze(0).numpy()
            action = int(max(legal, key=lambda a: q[a]))
            return action, [float(v / scale) for v in q]
        return run.name, "Q-value: expected future points", dqn_agent

    if module == "rl2048.ppo":
        from stable_baselines3 import PPO
        from rl2048.wrappers import one_hot
        tmp = Path(tempfile.mkdtemp()) / "best.zip"
        shutil.copy(run / "checkpoints" / "best.zip", tmp)       # training may rewrite it mid-read
        model = PPO.load(str(tmp), device="cpu")
        model.policy.set_training_mode(False)

        def ppo_agent(env, b):
            legal = env.legal_actions(b)
            with torch.no_grad():
                p = model.policy.get_distribution(torch.as_tensor(one_hot(b)[None])).distribution.probs[0].numpy()
            return int(max(legal, key=lambda a: p[a])), [float(v) for v in p]
        return run.name, "Policy probability", ppo_agent

    raise SystemExit(f"don't know how to replay {spec} (algo_module {module})")


def play(spec, seed):
    name, value_label, agent = make_agent(spec)
    env = Game2048Env()
    board, _ = env.reset(seed=seed)
    moves = []
    while True:
        legal = env.legal_actions(board)
        if not legal:
            break
        action, values = agent(env, board)
        before = env.score
        slide = slide_with_origins(board, action)            # where every tile goes, for animation
        nxt, _, term, trunc, info = env.step(action)
        moves.append({"board": board.flatten().tolist(), "legal": [a in legal for a in range(4)],
                      "values": values, "action": action, "points": int(env.score - before), "score": int(env.score),
                      "tiles": slide["tiles"], "merges": slide["merges"], "spawn": spawned_tile(slide["after"], nxt)})
        board = nxt
        if term or trunc:
            break
    return {"agent": name, "spec": spec, "seed": seed, "value_label": value_label, "moves": moves,
            "final": {"board": board.flatten().tolist(), "score": int(env.score),
                      "max_tile": int(2 ** board.max()), "n_moves": len(moves)}}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("agents", nargs="+", help="random, greedy, or a run dir like results/dqn-preview-s0")
    p.add_argument("--seed", type=int, default=100_000, help="game seed (default: first validation seed)")
    p.add_argument("--out-dir", default=str(ROOT / "results" / "replays"))
    p.add_argument("--allow-eval-seeds", action="store_true",
                   help="allow seeds 0-199. They are the held-out eval games (PLAN.md §4): use validation seeds instead")
    args = p.parse_args()
    from rl2048.evaluation import EVAL_N_GAMES, EVAL_SEED_START
    if EVAL_SEED_START <= args.seed < EVAL_SEED_START + EVAL_N_GAMES and not args.allow_eval_seeds:
        p.error(f"seed {args.seed} is a held-out eval game (seeds {EVAL_SEED_START}-{EVAL_SEED_START + EVAL_N_GAMES - 1}); "
                f"replay a validation seed (100,000-100,049) instead, or pass --allow-eval-seeds on purpose")
    torch.set_num_threads(1)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for spec in args.agents:
        game = play(spec, args.seed)
        path = out / f"{game['agent']}_{args.seed}.json"
        path.write_text(json.dumps(game))
        f = game["final"]
        print(f"{game['agent']:>18}: score {f['score']:>6,}  max tile {f['max_tile']:>5}  moves {f['n_moves']:>4}  -> {path}")


if __name__ == "__main__":
    main()
