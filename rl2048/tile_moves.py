"""Where every tile goes in one move: the data that slide/merge animations need (docs/visualization.md §2).

Game2048Env.move() returns only the board after the slide. This module redoes the same slide while tracking each
tile's start and end cell, so a viewer can animate it without re-implementing the rules itself.
tests/test_tile_moves.py checks that the result always equals Game2048Env.move().

Cells are numbered 0..15 row-major (cell = 4 * row + col). Values are log2 (1 = tile 2, 11 = tile 2048).
"""

import numpy as np

# Same rotation trick as Game2048Env.move: rotate so the move becomes "left", slide each row left, rotate back.
_ROTATIONS = {0: 1, 1: 2, 2: 3, 3: 0}  # action -> number of np.rot90 turns


def slide_with_origins(board, action):
    """Returns {"after": 4x4 board after the slide, "tiles": [[src, dst, value], ...], "merges": [[dst, new_value]],
    "points": int}. Every non-empty source cell appears exactly once in "tiles"; two tiles share a dst when they merge.
    """
    board = np.asarray(board, dtype=np.int64)
    k = _ROTATIONS[action]
    cells = np.rot90(np.arange(16).reshape(4, 4), k)   # which original cell sits at each rotated position
    rotated = np.rot90(board, k)
    after_rot = np.zeros((4, 4), dtype=np.int64)
    tiles, merges, points = [], [], 0
    for i in range(4):
        row = [(int(cells[i, j]), int(rotated[i, j])) for j in range(4) if rotated[i, j] != 0]
        out, j = 0, 0
        while j < len(row):
            dst = int(cells[i, out])
            if j + 1 < len(row) and row[j][1] == row[j + 1][1]:
                v = row[j][1] + 1
                tiles += [[row[j][0], dst, row[j][1]], [row[j + 1][0], dst, row[j + 1][1]]]
                merges.append([dst, v])
                points += 2 ** v
                after_rot[i, out] = v
                j += 2
            else:
                tiles.append([row[j][0], dst, row[j][1]])
                after_rot[i, out] = row[j][1]
                j += 1
            out += 1
    return {"after": np.rot90(after_rot, -k), "tiles": tiles, "merges": merges, "points": points}


def spawned_tile(after, next_board):
    """The tile the game added after the slide: [cell, value], or None (e.g. a game-over or invalid move)."""
    diff = np.argwhere((np.asarray(after) == 0) & (np.asarray(next_board) != 0))
    if len(diff) == 0:
        return None
    r, c = diff[0]
    return [int(4 * r + c), int(np.asarray(next_board)[r, c])]
