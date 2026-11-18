"""Render replay JSON files (from scripts/replay.py) as a side-by-side GIF or MP4 (docs/visualization.md §1).

    # all four agents, whole game, every 2nd move
    python scripts/render_replays.py results/replays/{random,greedy,ppo-sanity-s1,dqn-preview-s0}_100000.json \\
        --out docs/media/four_agents_100000.gif --every 2

    # one agent, last 40 moves (where games are lost)
    python scripts/render_replays.py results/replays/dqn-preview-s0_100000.json --last 40 --out docs/media/dqn_endgame.gif

The output format follows the extension: .gif (Pillow) or .mp4 (needs ffmpeg).
Each panel shows the board, the score, and the agent's view of each move under it; the chosen move is highlighted.
"""

import argparse
import colorsys
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ARROWS = ["↑", "→", "↓", "←"]
NAMES = ["up", "right", "down", "left"]
# Same look as the 2D and 3D viewers: black stage, ember accents, heat-map tiles.
C = {"bg": "#0c0a09", "panel": "#161210", "fg": "#f6efe7", "muted": "#a8998a", "line": "#2e2621", "cell": "#221b17",
     "accent": "#ff6a2b", "bar": "#4a2a1c", "illegal": "#5d5049", "board": "#100c0a"}
TITLES = [("dqn-n2", "DQN N2"), ("dqn-preview", "DQN preview"), ("random", "Random"), ("greedy", "Greedy"),
          ("ppo", "PPO"), ("dqn", "DQN")]
KIND = {"Q-value: expected future points": "q", "Policy probability": "prob", "Points this move": "points"}
# (log2 value, hue, saturation, lightness): pale yellow 2 -> amber -> orange -> red -> deep red 2048. Shared with viewers/.
HEAT = [(1, 52, .95, .78), (3, 40, .95, .60), (5, 24, .92, .52), (7, 8, .85, .46), (9, -5, .80, .38), (11, -12, .85, .30)]


def tile_colors(v):
    """Heat-map tile colour and text colour for a log2 value (0 = empty)."""
    if not v:
        return C["cell"], C["fg"]
    x = min(v, 11)
    i = 0
    while i < len(HEAT) - 2 and x > HEAT[i + 1][0]:
        i += 1
    (v0, h0, s0, l0), (v1, h1, s1, l1) = HEAT[i], HEAT[i + 1]
    k = max(0.0, (x - v0) / (v1 - v0))
    h, sat, light = ((h0 + (h1 - h0) * k) % 360) / 360, s0 + (s1 - s0) * k, l0 + (l1 - l0) * k
    r, g, b = colorsys.hls_to_rgb(h, light, sat)
    return (r, g, b), ("#1a100a" if light > 0.5 else "#fff6ee")


def title_for(game):
    a = game["agent"]
    for key, title in TITLES:
        if a.startswith(key):
            return title
    return a


def draw_panel(ax, game, t):
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.62, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=C["panel"], ec=C["line"], lw=1))
    moves, done = game["moves"], t >= len(game["moves"])
    m = None if done else moves[t]
    board = game["final"]["board"] if done else m["board"]
    score = game["final"]["score"] if done else (moves[t - 1]["score"] if t > 0 else 0)

    ax.text(0.06, 1.53, title_for(game), fontsize=13, fontweight="bold", color=C["fg"], va="center")
    ax.text(0.94, 1.53, f"{score:,}", fontsize=13, fontweight="bold", color=C["fg"], va="center", ha="right")

    x0, y0, size, gap = 0.06, 0.55, 0.88, 0.018
    ax.add_patch(FancyBboxPatch((x0, y0), size, size, boxstyle="round,pad=0,rounding_size=0.025", fc=C["board"], ec="none"))
    cell = (size - 5 * gap) / 4
    for i, v in enumerate(board):
        r, c = divmod(i, 4)
        cx, cy = x0 + gap + c * (cell + gap), y0 + size - gap - (r + 1) * cell - r * gap
        bg, fg = tile_colors(v)
        ax.add_patch(FancyBboxPatch((cx, cy), cell, cell, boxstyle="round,pad=0,rounding_size=0.015", fc=bg, ec="none"))
        if v:
            label = str(2 ** v)
            ax.text(cx + cell / 2, cy + cell / 2, label, ha="center", va="center", color=fg, fontweight="bold",
                    fontsize=13 if len(label) <= 2 else 11 if len(label) == 3 else 9)
    if done:
        ax.add_patch(Rectangle((x0, y0), size, size, fc=C["panel"], alpha=0.93, ec="none", zorder=4))   # above tile labels
        f = game["final"]
        ax.text(0.5, y0 + size / 2 + 0.06, "Game over", ha="center", va="center", fontsize=13, fontweight="bold", color=C["fg"], zorder=5)
        ax.text(0.5, y0 + size / 2 - 0.06, f"max tile {f['max_tile']} · {f['n_moves']} moves", ha="center",
                va="center", fontsize=9, color=C["muted"], zorder=5)

    label = game.get("value_label")
    kind = KIND.get(label)
    if not label:
        ax.text(0.06, 0.40, "Picks a random legal move;\nit doesn't evaluate the options.", fontsize=8.5, color=C["muted"], va="center")
        return
    ax.text(0.06, 0.49, label, fontsize=7.5, color=C["muted"], va="center")
    if m is None:
        return
    vals, legal = m["values"], m["legal"]
    legal_vals = [v for v, ok in zip(vals, legal) if ok and v is not None]
    top = max([abs(v) for v in legal_vals] + [1e-9])
    for a in range(4):
        y = 0.39 - a * 0.095
        chosen, ok, v = m["action"] == a, legal[a], vals[a]
        col = C["accent"] if chosen else (C["illegal"] if not ok else C["muted"])
        ax.text(0.09, y, ARROWS[a], ha="center", va="center", fontsize=11, color=col, fontweight="bold" if chosen else "normal")
        ax.add_patch(FancyBboxPatch((0.16, y - 0.025), 0.56, 0.05, boxstyle="round,pad=0,rounding_size=0.025", fc=C["cell"], ec="none"))
        if ok and v is not None:
            w = v if kind == "prob" else max(0.0, v / top)
            if 0.56 * min(1.0, w) >= 0.05:                    # skip slivers thinner than the rounded end cap
                ax.add_patch(FancyBboxPatch((0.16, y - 0.025), 0.56 * min(1.0, w), 0.05, boxstyle="round,pad=0,rounding_size=0.025",
                                            fc=C["accent"] if chosen else C["bar"], ec="none"))
            text = f"{v * 100:.0f}%" if kind == "prob" else f"{v:,.0f}"
        else:
            text = "illegal" if not ok else "–"
        ax.text(0.94, y, text, ha="right", va="center", fontsize=8.5, color=col, fontweight="bold" if chosen else "normal")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("replays", nargs="+", help="replay JSON files, one panel each")
    p.add_argument("--out", required=True, help=".gif or .mp4")
    p.add_argument("--last", type=int, help="only the last N moves (of the longest game)")
    p.add_argument("--first", type=int, help="only the first N moves")
    p.add_argument("--every", type=int, default=1, help="show every k-th move (keeps GIFs small)")
    p.add_argument("--fps", type=float, default=8)
    p.add_argument("--hold", type=int, default=10, help="extra frames holding the final position")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    games = [json.loads(Path(f).read_text()) for f in args.replays]
    n = len(games)
    longest = max(len(g["moves"]) for g in games)
    start = max(0, longest - args.last) if args.last else 0
    end = min(longest, args.first) if args.first else longest
    frames = list(range(start, end + 1, args.every))
    if frames[-1] != end:
        frames.append(end)
    frames += [end] * args.hold

    fig, axes = plt.subplots(1, n, figsize=(max(2.55 * n, 3.6), 4.35), dpi=90)
    axes = [axes] if n == 1 else list(axes)
    fig.patch.set_facecolor(C["bg"])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02, wspace=0.06)
    title = args.title or f"Seed {games[0]['seed']:,}"
    header = fig.text(0.02, 0.95, "", fontsize=11 if n > 1 else 9, color=C["fg"], fontweight="bold", va="center")

    def update(t):
        header.set_text(f"{title}   ·   move {t}")
        for ax, g in zip(axes, games):
            draw_panel(ax, g, t)
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, bitrate=1800) if out.suffix == ".mp4" else PillowWriter(fps=args.fps)
    anim.save(out, writer=writer, savefig_kwargs={"facecolor": C["bg"]})
    plt.close(fig)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
