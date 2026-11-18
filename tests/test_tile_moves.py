"""rl2048/tile_moves.py must agree with the real game rules (Game2048Env.move) on every board and move."""

import numpy as np
import pytest

from rl2048.env import Game2048Env
from rl2048.tile_moves import slide_with_origins, spawned_tile

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


def rebuild(result):
    """Rebuild the after-board from the tile list alone, the way an animation would end."""
    b = np.zeros(16, dtype=np.int64)
    for src, dst, v in result["tiles"]:
        b[dst] = max(b[dst], v)
    for dst, v in result["merges"]:
        b[dst] = v
    return b.reshape(4, 4)


@pytest.mark.parametrize("seed", range(300))
def test_matches_env_move_on_random_boards(seed):
    rng = np.random.default_rng(seed)
    board = rng.choice([0, 0, 0, 1, 1, 2, 2, 3, 4, 5], size=(4, 4))
    for action in range(4):
        expected, points, _ = Game2048Env.move(board, action)
        got = slide_with_origins(board, action)
        assert np.array_equal(got["after"], expected), f"after-board differs for action {action}"
        assert got["points"] == points
        assert np.array_equal(rebuild(got), expected), "tiles + merges don't rebuild the after-board"
        assert sorted(t[0] for t in got["tiles"]) == sorted(int(i) for i in np.flatnonzero(board)), \
            "every non-empty cell must appear exactly once as a source"


def test_merge_example_by_hand():
    board = np.array([[1, 1, 2, 0], [0] * 4, [0] * 4, [0] * 4])   # row: 2 2 4 .
    got = slide_with_origins(board, LEFT)
    assert got["tiles"] == [[0, 0, 1], [1, 0, 1], [2, 1, 2]]     # both 2s go to cell 0, the 4 slides to cell 1
    assert got["merges"] == [[0, 2]]
    assert got["points"] == 4


def test_moves_in_every_direction_track_the_right_cells():
    board = np.zeros((4, 4), dtype=np.int64)
    board[1, 1] = 3                                              # a single 8 at row 1, col 1 (cell 5)
    assert slide_with_origins(board, UP)["tiles"] == [[5, 1, 3]]
    assert slide_with_origins(board, RIGHT)["tiles"] == [[5, 7, 3]]
    assert slide_with_origins(board, DOWN)["tiles"] == [[5, 13, 3]]
    assert slide_with_origins(board, LEFT)["tiles"] == [[5, 4, 3]]


def test_spawned_tile_found_by_diff():
    env = Game2048Env()
    board, _ = env.reset(seed=7)
    action = env.legal_actions(board)[0]
    after = slide_with_origins(board, action)["after"]
    nxt, *_ = env.step(action)
    cell, value = spawned_tile(after, nxt)
    assert after.flatten()[cell] == 0 and nxt.flatten()[cell] == value and value in (1, 2)
