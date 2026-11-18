"""Tests for the 2048 game logic. Run: pytest

These protect the environment: if an agent (or you) breaks the rules, training results become meaningless.
Board values are log2 tiles: 1 = 2, 2 = 4, 3 = 8, ...
"""

import numpy as np
import pytest

from rl2048.env import Game2048Env

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


@pytest.mark.parametrize(
    "row, expected, points",
    [
        ([1, 1, 0, 0], [2, 0, 0, 0], 4),        # 2+2 -> 4
        ([1, 1, 1, 1], [2, 2, 0, 0], 8),        # two separate merges
        ([1, 1, 1, 0], [2, 1, 0, 0], 4),        # leftmost pair merges first
        ([2, 1, 1, 0], [2, 2, 0, 0], 4),        # merged tile doesn't merge again this move
        ([0, 0, 0, 1], [1, 0, 0, 0], 0),        # slide only
        ([1, 2, 3, 4], [1, 2, 3, 4], 0),        # nothing to do
    ],
)
def test_merge_row_left(row, expected, points):
    new_row, p = Game2048Env._merge_row_left(np.array(row))
    assert new_row.tolist() == expected
    assert p == points


def test_all_four_directions():
    board = np.array([
        [1, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 0, 0, 0],
    ])
    left, _, _ = Game2048Env.move(board, LEFT)
    assert left[0].tolist() == [2, 0, 0, 0]
    right, _, _ = Game2048Env.move(board, RIGHT)
    assert right[0].tolist() == [0, 0, 0, 2]
    up, _, _ = Game2048Env.move(board, UP)
    assert up[:, 0].tolist() == [2, 0, 0, 0]
    down, _, _ = Game2048Env.move(board, DOWN)
    assert down[:, 0].tolist() == [0, 0, 0, 2]


def test_invalid_move_does_not_change_board_or_spawn():
    env = Game2048Env()
    env.reset(seed=0)
    env.board = np.array([
        [1, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ])
    before = env.board.copy()
    _, reward, _, _, _ = env.step(UP)  # tiles already at top
    assert np.array_equal(env.board, before)
    assert reward == env.invalid_move_penalty


def test_valid_move_spawns_exactly_one_tile():
    env = Game2048Env()
    env.reset(seed=0)
    env.board = np.zeros((4, 4), dtype=np.int64)
    env.board[0, 3] = 1
    env.step(LEFT)
    assert np.count_nonzero(env.board) == 2


def test_game_over_detection():
    env = Game2048Env()
    env.reset(seed=0)
    env.board = np.array([
        [1, 2, 1, 2],
        [2, 1, 2, 1],
        [1, 2, 1, 2],
        [2, 1, 2, 1],
    ])
    assert env.is_game_over()


def test_reset_is_reproducible_with_seed():
    a, _ = Game2048Env().reset(seed=42)
    b, _ = Game2048Env().reset(seed=42)
    assert np.array_equal(a, b)
