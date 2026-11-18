"""Baseline agents for 2048. Run: python -m rl2048.baselines

These are the numbers your RL agent needs to beat.
"""

import numpy as np
from rl2048.env import Game2048Env


def random_agent(env, board):
    """Picks a random legal move."""
    return int(env.np_random.choice(env.legal_actions(board)))


def greedy_agent(env, board):
    """Picks the legal move that scores the most points right now (ties: most empty cells)."""
    best, best_key = None, None
    for a in env.legal_actions(board):
        new_board, points, _ = env.move(board, a)
        key = (points, np.sum(new_board == 0))
        if best_key is None or key > best_key:
            best, best_key = a, key
    return best


def evaluate(agent, n_games=200, seed=0):
    env = Game2048Env()
    scores, max_tiles = [], []
    for i in range(n_games):
        board, info = env.reset(seed=seed + i)
        done = False
        while not done:
            board, _, terminated, truncated, info = env.step(agent(env, board))
            done = terminated or truncated
        scores.append(info["score"])
        max_tiles.append(info["max_tile"])
    return np.array(scores), np.array(max_tiles)


if __name__ == "__main__":
    for name, agent in [("random", random_agent), ("greedy", greedy_agent)]:
        scores, tiles = evaluate(agent)
        print(f"\n== {name} ({len(scores)} games) ==")
        print(f"mean score {scores.mean():.0f}  median {np.median(scores):.0f}  best {scores.max()}")
        values, counts = np.unique(tiles, return_counts=True)
        for v, c in zip(values, counts):
            print(f"  reached {v:>5}: {100 * c / len(tiles):5.1f}%")
