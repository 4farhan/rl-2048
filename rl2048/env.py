"""2048 as a Gymnasium environment.

Observation: 4x4 int array of log2 tile values (0 = empty, 1 = tile 2, 2 = tile 4, ... 11 = 2048).
Actions: 0 = up, 1 = right, 2 = down, 3 = left.
Reward: points scored by merges this move (same as the real game's score).
Invalid moves (board doesn't change) give `invalid_move_penalty` and don't spawn a tile.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class Game2048Env(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, render_mode=None, invalid_move_penalty=-1.0, max_invalid_streak=20):
        super().__init__()
        self.observation_space = spaces.Box(low=0, high=16, shape=(4, 4), dtype=np.int64)
        self.action_space = spaces.Discrete(4)
        self.render_mode = render_mode
        self.invalid_move_penalty = invalid_move_penalty
        self.max_invalid_streak = max_invalid_streak  # stops agents stuck spamming invalid moves
        self.board = np.zeros((4, 4), dtype=np.int64)
        self.score = 0
        self._invalid_streak = 0

    # ---------- core game logic ----------

    @staticmethod
    def _merge_row_left(row):
        """Slide and merge one row to the left. Returns (new_row, points)."""
        tiles = row[row != 0]
        out, points, i = [], 0, 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                merged = tiles[i] + 1          # log2 values: 2+2 -> 4 means k,k -> k+1
                out.append(merged)
                points += 2 ** merged
                i += 2
            else:
                out.append(tiles[i])
                i += 1
        out += [0] * (4 - len(out))
        return np.array(out, dtype=np.int64), points

    @classmethod
    def move(cls, board, action):
        """Apply a move to a board without changing env state. Returns (new_board, points, changed)."""
        # Rotate so every move becomes "left", merge, rotate back.
        rotations = {0: 1, 1: 2, 2: 3, 3: 0}[action]
        rotated = np.rot90(board, rotations)
        new_rows, points = [], 0
        for row in rotated:
            new_row, p = cls._merge_row_left(row)
            new_rows.append(new_row)
            points += p
        new_board = np.rot90(np.array(new_rows), -rotations)
        return new_board, points, not np.array_equal(new_board, board)

    def _spawn_tile(self):
        empty = np.argwhere(self.board == 0)
        if len(empty) == 0:
            return
        r, c = empty[self.np_random.integers(len(empty))]
        self.board[r, c] = 1 if self.np_random.random() < 0.9 else 2  # 90% a 2, 10% a 4

    def legal_actions(self, board=None):
        board = self.board if board is None else board
        return [a for a in range(4) if self.move(board, a)[2]]

    def is_game_over(self):
        return len(self.legal_actions()) == 0

    # ---------- Gymnasium API ----------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = np.zeros((4, 4), dtype=np.int64)
        self.score = 0
        self._invalid_streak = 0
        self._spawn_tile()
        self._spawn_tile()
        return self.board.copy(), self._info()

    def step(self, action):
        new_board, points, changed = self.move(self.board, action)
        truncated = False
        if changed:
            self.board = new_board
            self.score += points
            self._spawn_tile()
            reward = float(points)
            self._invalid_streak = 0
        else:
            reward = self.invalid_move_penalty
            self._invalid_streak += 1
            truncated = self._invalid_streak >= self.max_invalid_streak
        terminated = self.is_game_over()
        if self.render_mode == "human":
            self.render()
        return self.board.copy(), reward, terminated, truncated, self._info()

    def _info(self):
        return {"score": self.score, "max_tile": int(2 ** self.board.max()) if self.board.max() else 0}

    def render(self):
        text = "\n".join(
            " ".join(f"{(2 ** v if v else '.'):>5}" for v in row) for row in self.board
        ) + f"\nscore: {self.score}\n"
        if self.render_mode == "ansi":
            return text
        print(text)
