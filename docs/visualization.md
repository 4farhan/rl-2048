# Visualization backlog

**Status: backlog. Not part of the 2026-11-18 → 11-25 sprint** (PLAN.md §9). Pick it up after the sprint, or when
watching games would help debug an agent.

## 1. `scripts/replay.py`: watch one game

Play one game with a trained agent and save it as video.

```bash
python scripts/replay.py results/<run> --seed 0                   # full game -> MP4 (default)
python scripts/replay.py results/<run> --seed 0 --gif --last 50   # GIF of the last 50 moves
```

- **Default output:** an MP4 of the whole game.
- **`--gif --last N`:** a GIF of only the last N moves. That's where games are lost, and it keeps the file small.
- **Each frame shows:** the board, the current score, and the Q-value of each of the 4 moves, with the chosen move highlighted.
- **Agent:** loaded from the run's best checkpoint via its algorithm module's `load_policy` (the same path the runner
  uses). Q-values come from the network; agents without Q-values (random, greedy, PPO) show their own scores or none.
- **Every replay is also saved as data:** `results/replays/<run>_<seed>.json`, one entry per move with board, action,
  points, score, Q-values and the spawned tile. Videos are rendered from this JSON, so the 3D viewer below can reuse it.
- **Open questions for later:** MP4 needs an encoder (ffmpeg via matplotlib's writer, or imageio-ffmpeg, which would be
  a new dependency); frame rate; whether to show the afterstate between the slide and the spawn.

## 2. Three.js 3D viewer: later

A browser viewer that plays the replay JSON files.

- **Tiles:** blocks whose height scales with log2(value).
- **Animation:** slides and merges between moves.
- **Camera:** orbits the board and can be dragged.
- **Q-values:** shown as arrows in the 4 move directions, sized by value.
- **Recording:** saves the animation as MP4.
- **Input:** loads `results/replays/*.json`, so nothing new is needed on the Python side once `replay.py` exists.
