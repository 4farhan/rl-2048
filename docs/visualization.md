# Visualization backlog

**Status: backlog. Not part of the 2026-11-18 → 11-25 sprint** (PLAN.md §9). Pick it up after the sprint, or when
watching games would help debug an agent.

## Status (2026-11-18)

Part of §1 was pulled forward on Day 1:

- **Built:** `scripts/replay.py` records games as `results/replays/<agent>_<seed>.json`, for random, greedy, and any
  DQN or PPO run directory. `scripts/render_replays.py` renders one or more replays side by side as a GIF, or as an MP4
  when ffmpeg works, with `--first N`, `--last N` and `--every k`. A browser replay viewer (claude.ai artifact) plays
  the same JSON. GIFs used in the research log live in `docs/media/`.
- **Differs from the plan below:** rendering is a separate script rather than `replay.py --gif`, so one renderer
  handles any number of agents.
- **3D viewer, Day 1 version (built 2026-11-18):** `viewers/replay3d.tmpl.html`, built into a self-contained page by
  `python scripts/build_viewers.py` (the 2D viewer is `viewers/replay2d.tmpl.html`). It covers §2's look and motion:
  tray, equal-height rounded tiles, eased slides, merge pop, cinematic orbit with drag, soft shadows, move arrows,
  play/pause/speed. Slides come from real tile movements recorded by `replay.py` via `rl2048/tile_moves.py`, which
  `tests/test_tile_moves.py` checks against the game rules.
- **Deviations from §2:** tile colours are a heat map on a black stage (pale yellow 2 → orange → red → deep red
  2048, big tiles glow), chosen 2026-11-18 instead of the original game's colours. An optional "height grows with
  value" toggle (off by default) lets taller tiles mean bigger values. Three.js is loaded at r147 (`three@0.147.0`), the last release with the classic
  OrbitControls script build.
- **One look everywhere (2026-11-18, after N2):** the 2D viewer, the 3D viewer and the GIFs from
  `scripts/render_replays.py` now share the same black stage, ember accents and heat-map tile ramp (`HEAT`, defined
  in each of the three files; keep them in sync). Both viewers include the best N2 DQN (seed 2) next to the Day 1
  preview. Fixed the same day: the 3D page set `THREE.ColorManagement.legacyMode = false`, because r147's default
  washed every dark colour out to tan; the 2D page's "Game over" overlay was always visible and dimmed every board;
  narrow screens no longer scroll sideways.
- **3D board clip (2026-11-18):** `python scripts/capture_3d.py` writes `docs/media/board3d_orbit.gif`, one 360°
  camera orbit around a finished game's board with no UI. The 3D page has a capture mode (`?capture=N`) that renders
  the N frames itself; the script reads them through headless Chrome. The game is `CAPTURE_GAME` in
  `scripts/build_viewers.py`. Same day: lower exposure and glow, and the top of the heat ramp moved from crimson to
  red, so big tiles read red rather than pink under the lights.
- **Still open:** MP4 recording. Pages published as artifacts can't save files, so recording needs either a local
  page or the GIF/MP4 renderer. MP4 also needs a working ffmpeg (on 2026-11-18 Homebrew's ffmpeg was broken by an
  x265 upgrade; fix with `brew reinstall ffmpeg`).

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

## 2. Three.js 3D replay viewer: later

**Status: backlog, not this week.** Spec updated 2026-11-18; it replaces the earlier sketch, where tile height scaled
with log2(value).

**What it is:** a 3D *presentation* of the normal 2D 4×4 board. It is not a 3D game: the rules, the grid and the
moves are exactly the ones in `rl2048/env.py`, and the viewer only plays back recorded games.

### Look

- **Board:** a physical-looking tray resting on a surface.
- **Tiles:** slightly thick blocks with rounded edges, **all the same height**, with the number on the top face.
- **Colour:** like classic 2048, getting warmer as values grow.
- **Lighting:** studio-style lights with soft shadows.

### Motion

- **Slides:** tiles slide to their new cells with smooth, eased animation.
- **Merges:** a merge does a small pop.
- **Camera:** slowly orbits and tilts around the board, cinematic by default. Dragging takes over and orbits by hand.
- **Optional:** Q-value arrows around the board's edges, one per move direction, sized by value. This uses the
  `values` already stored in each replay move.

### Playback and recording

- **Input:** plays replay JSON files from `scripts/replay.py` (`results/replays/<agent>_<seed>.json`).
- **Controls:** play/pause and speed.
- **Recording:** saves the animation as MP4.

### Implementation notes for later

- **Animation data:** each replay move stores the board before the move and the chosen action. Sliding and merging
  need to know where each tile came from, so the viewer must recompute the move with the same rules as
  `Game2048Env.move`, or `replay.py` must also record tile origins. Recording them is safer: one source of truth.
- **New tiles:** they appear after each move. The next move's board contains them, so the viewer can find them by
  diffing.

### References (look and feel only)

Use these for look and feel only. **Don't copy their code or assets.**

- Codrops, "Buildings Wave Animation with Three.js": lighting, fog, camera movement and easing.
- LightningChart's rounded 3D boxes: tile shape.
- ziap.github.io/2048-ai: the UI around the board.
