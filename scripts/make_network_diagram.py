"""Draw the DQN as an SVG for the README: one real decision through the real network, and the training loop.

    python scripts/make_network_diagram.py          # -> docs/media/dqn_network.svg

Top: Entry 3 §4.1's board (N2 seed 2, validation game 100,000, move 101) pushed through results/dqn-n2-s2's
best checkpoint. Every lit square is a real activation: the 16 one-hot inputs, which of the 256 units in each
hidden layer fire, and the 4 Q-values. Bottom: how the weights are trained (rl2048/dqn.py). Needs the local-only
checkpoint (not in git); the SVG itself is committed.
"""

import argparse
import sys
from html import escape
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl2048 import dqn  # noqa: E402
from rl2048.env import Game2048Env  # noqa: E402
from rl2048.evaluation import VAL_SEED_START  # noqa: E402

RUN, GAME, MOVE = "dqn-n2-s2", VAL_SEED_START, 100      # move index 100 = the 101st move
BG, INK, INK2, MUTED, LINE, OFF = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#ecebe5"
ACCENT, ACCENT_SOFT = "#eb6834", "#fde6db"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]
HEAT = [[1, 52, .95, .78], [3, 40, .95, .60], [5, 24, .92, .52], [7, 8, .85, .46], [9, 0, .82, .40], [11, -4, .88, .32]]
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
ACTIONS = ["up", "right", "down", "left"]
ARROWS = ["↑", "→", "↓", "←"]


def tile_color(e):
    """Same heat ramp as the viewers and GIFs (exp -> hsl)."""
    if e <= HEAT[0][0]:
        h, s, l = HEAT[0][1:]
    elif e >= HEAT[-1][0]:
        h, s, l = HEAT[-1][1:]
    else:
        for a, b in zip(HEAT, HEAT[1:]):
            if a[0] <= e <= b[0]:
                t = (e - a[0]) / (b[0] - a[0])
                h, s, l = (a[i] + t * (b[i] - a[i]) for i in (1, 2, 3))
                break
    return f"hsl({h % 360:.0f},{s * 100:.0f}%,{l * 100:.0f}%)", ("#1c1408" if l > 0.44 else "#fff8f0")


def forward(net, board):
    x = torch.as_tensor(dqn.encode_board(board)).unsqueeze(0)
    with torch.no_grad():
        h1 = torch.relu(net.net[0](x))
        h2 = torch.relu(net.net[2](h1))
        q = net.net[4](h2)
    return x[0].numpy(), h1[0].numpy(), h2[0].numpy(), q[0].numpy()


def live_units(net, n_games=20):
    """How many layer-2 units ever fire over n_games greedy validation games (dead-ReLU count)."""
    ever, positions = np.zeros(256, bool), 0
    for g in range(n_games):
        env = Game2048Env()
        b, _ = env.reset(seed=VAL_SEED_START + g)
        while True:
            legal = env.legal_actions(b)
            if not legal:
                break
            _, _, h2, q = forward(net, b)
            ever |= h2 > 0
            positions += 1
            b, _, term, trunc, _ = env.step(int(np.array(legal)[np.argmax(q[legal])]))
            if term or trunc:
                break
    return int(ever.sum()), positions


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, rx=0, stroke=None, sw=1, extra=""):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{extra}/>')

    def text(self, x, y, s, size=14, fill=INK, weight=400, anchor="start", italic=False):
        it = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                 f'text-anchor="{anchor}"{it}>{escape(s)}</text>')

    def arrow(self, pts, color=INK2, dashed=False, width=1.6):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#ah)"/>')

    def render(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">'
                f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>'
                f'<rect width="100%" height="100%" fill="{BG}"/>')
        return head + "".join(self.parts) + "</svg>\n"


def grid16(svg, x, y, values, cell=10, gap=1, on=None):
    """16x16 squares. values: 256 floats; 0 -> OFF, >0 -> blue by size (or `on` colour if given)."""
    vmax = max(float(values.max()), 1e-9)
    for i, v in enumerate(values):
        r, c = divmod(i, 16)
        if v <= 0:
            col = OFF
        elif on:
            col = on
        else:
            col = BLUES[min(len(BLUES) - 1, int((v / vmax) ** 0.5 * len(BLUES)))]
        svg.rect(x + c * (cell + gap), y + r * (cell + gap), cell, cell, col, rx=2)
    return 16 * (cell + gap) - gap


def box(svg, x, y, w, h, title, sub, accent=False):
    svg.rect(x, y, w, h, ACCENT_SOFT if accent else "#ffffff", rx=10, stroke=ACCENT if accent else LINE, sw=1.4)
    svg.text(x + w / 2, y + 27, title, 15, INK, 650, "middle")
    for i, line in enumerate(sub):
        svg.text(x + w / 2, y + 48 + 18 * i, line, 13, INK2, 400, "middle")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "media" / "dqn_network.svg")
    args = p.parse_args(argv)
    torch.set_num_threads(1)

    ck = torch.load(ROOT / "results" / RUN / "checkpoints" / dqn.CHECKPOINT_NAME, map_location="cpu")
    net = dqn.QNetwork(ck["in_dim"], ck["n_actions"], ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    n_params = sum(p.numel() for p in net.parameters())

    env = Game2048Env()
    board, _ = env.reset(seed=GAME)
    for _ in range(MOVE):                                     # replay the greedy game to the chosen move
        legal = env.legal_actions(board)
        q = forward(net, board)[3]
        board, *_ = env.step(int(np.array(legal)[np.argmax(q[legal])]))
    x, h1, h2, q = forward(net, board)
    legal = env.legal_actions(board)
    chosen = int(np.array(legal)[np.argmax(q[legal])])
    pts = q * 100                                              # network output x 1/reward_scale = points
    live, positions = live_units(net)

    W, H = 1200, 800
    s = Svg(W, H)
    s.text(32, 44, "Inside the DQN", 24, INK, 700)
    s.text(32, 70, "One real decision, layer by layer: every lit square below is a real activation of the trained "
                   f"N2 network ({n_params:,} weights).", 14, INK2)

    # ---- forward pass -----------------------------------------------------------------------------------
    top, cell = 132, 42
    s.text(32, top - 22, "1 · Choosing a move", 16, ACCENT, 700)
    bx = 32
    for r in range(4):
        for c in range(4):
            e = int(board[r, c])
            X, Y = bx + c * (cell + 4), top + r * (cell + 4)
            if e == 0:
                s.rect(X, Y, cell, cell, OFF, rx=6)
            else:
                fill, ink = tile_color(e)
                s.rect(X, Y, cell, cell, fill, rx=6)
                s.text(X + cell / 2, Y + cell / 2 + 5, str(2 ** e), 14 if e < 7 else 12, ink, 700, "middle")
    bw = 4 * cell + 12

    cols = [bx + bw + 64, 0, 0]
    gw = 16 * 11 - 1
    cols[1] = cols[0] + gw + 96
    cols[2] = cols[1] + gw + 96
    qx = cols[2] + gw + 62
    gy = top + (4 * cell + 12 - gw) / 2

    grid16(s, cols[0], gy, x, on=INK2)
    s.text(cols[0], gy - 7, "value 0 → 15", 11, MUTED)
    s.text(cols[0] + gw, gy - 7, "row = cell", 11, MUTED, 400, "end")
    grid16(s, cols[1], gy, h1)
    grid16(s, cols[2], gy, h2)

    mid = gy + gw / 2
    links = [(bx + bw + 8, cols[0] - 8, "one-hot"), (cols[0] + gw + 8, cols[1] - 8, "W₁ · ReLU"),
             (cols[1] + gw + 8, cols[2] - 8, "W₂ · ReLU"), (cols[2] + gw + 8, qx - 10, "W₃")]
    for a, b, lab in links:
        s.arrow([(a, mid), (b, mid)])
        s.text((a + b) / 2, mid - 9, lab, 13, INK2, 600, "middle")

    cap = gy + gw + 26
    n1, n2 = int((h1 > 0).sum()), int((h2 > 0).sum())
    caps = [
        (bx + bw / 2, ["Board", "log₂ value per cell", "(0 = empty … 11 = 2048)"]),
        (cols[0] + gw / 2, ["256 inputs", "16 cells × 16 values;", f"exactly {int(x.sum())} are 1"]),
        (cols[1] + gw / 2, ["Hidden layer 1 · 256", f"{n1} units fire ({100 * n1 / 256:.0f}%)", "65,792 weights"]),
        (cols[2] + gw / 2, ["Hidden layer 2 · 256", f"only {n2} fire ({100 * n2 / 256:.0f}%)", "65,792 weights"]),
    ]
    for cx, lines in caps:
        for i, line in enumerate(lines):
            s.text(cx, cap + 18 * i, line, 14 if i == 0 else 13, INK if i == 0 else INK2, 650 if i == 0 else 400,
                   "middle")
    s.text(cols[2] + gw / 2, cap + 58, f"{live} of 256 ever fire", 13, ACCENT, 650, "middle")
    s.text(cols[2] + gw / 2, cap + 76, f"in {positions:,} positions", 13, ACCENT, 650, "middle")

    # Q-values
    order = list(np.argsort(-q))
    rowh = 34
    qy = mid - 2 * rowh
    for i, a in enumerate(order):
        Y = qy + i * rowh
        is_c = a == chosen
        s.rect(qx, Y, 140, rowh - 6, ACCENT_SOFT if is_c else "#ffffff", rx=7, stroke=ACCENT if is_c else LINE,
               sw=1.4 if is_c else 1)
        s.text(qx + 14, Y + 20, f"{ARROWS[a]} {ACTIONS[a]}", 14, INK, 650 if is_c else 400)
        s.text(qx + 128, Y + 20, f"{pts[a]:,.1f}", 14, INK, 650 if is_c else 400, "end")
    s.text(qx + 70, cap, "4 Q-values", 14, INK, 650, "middle")
    s.text(qx + 70, cap + 18, "× 100 = expected", 13, INK2, 400, "middle")
    s.text(qx + 70, cap + 36, "future points", 13, INK2, 400, "middle")
    s.text(qx + 70, cap + 58, f"plays {ACTIONS[chosen]}", 13, ACCENT, 650, "middle")
    s.text(qx + 70, cap + 76, "(argmax over legal)", 13, ACCENT, 650, "middle")

    # ---- training loop ----------------------------------------------------------------------------------
    ty = 520
    s.add(f'<line x1="32" y1="{ty - 40}" x2="{W - 32}" y2="{ty - 40}" stroke="{OFF}" stroke-width="1.5"/>')
    s.text(32, ty - 12, "2 · Learning from experience (every env step)", 16, ACCENT, 700)
    r1, r2, bh = ty + 18, ty + 150, 78
    box(s, 32, r1 + 66, 170, bh, "2048 game", ["one move,", "reward = merge points"])
    box(s, 262, r1 + 66, 190, bh, "Replay buffer", ["last 200,000 moves", "(s, a, r/100, s′, legal′)"])
    box(s, 520, r1, 220, bh, "Online network Q", ["the network above;", "learns by gradient descent"], accent=True)
    box(s, 520, r2, 220, bh, "Target network Q_target", ["a frozen copy of Q,", "refreshed every 1k–10k steps"])
    box(s, 800, r2, 220, bh, "TD target", ["y = r + γ · max Q_target(s′, a′)", "over legal a′ · γ = 0.99"])
    box(s, 800, r1, 220, bh, "Huber loss", ["how far Q(s, a)", "is from y"])
    box(s, 1062, r1, 106, bh, "Adam", ["lr 3×10⁻⁴", "step"])

    s.arrow([(202, r1 + 66 + bh / 2), (262, r1 + 66 + bh / 2)])
    s.text(232, r1 + 66 + bh / 2 - 9, "store", 12, INK2, 400, "middle")
    s.arrow([(452, r1 + 90), (520, r1 + bh / 2)])
    s.arrow([(452, r1 + 120), (520, r2 + bh / 2)])
    s.text(486, r1 + 108, "batch", 12, INK2, 400, "middle")
    s.text(486, r1 + 124, "of 64", 12, INK2, 400, "middle")
    s.arrow([(740, r1 + bh / 2), (800, r1 + bh / 2)])
    s.text(770, r1 + bh / 2 - 9, "Q(s, a)", 12, INK2, 400, "middle")
    s.arrow([(740, r2 + bh / 2), (800, r2 + bh / 2)])
    s.text(770, r2 + bh / 2 - 9, "s′", 12, INK2, 400, "middle")
    s.arrow([(910, r2), (910, r1 + bh)])
    s.text(918, r2 - 18, "y", 13, INK2, 600)
    s.arrow([(1020, r1 + bh / 2), (1062, r1 + bh / 2)])
    s.arrow([(1115, r1), (1115, r1 - 18), (630, r1 - 18), (630, r1)])
    s.text(872, r1 - 24, "update the weights of Q", 12, INK2, 400, "middle")
    s.arrow([(600, r1 + bh), (600, r2)], dashed=True)
    s.text(608, r1 + bh + 34, "copy weights", 12, INK2, 400)
    s.arrow([(520, r1 + 22), (117, r1 + 22), (117, r1 + 66)])
    s.text(318, r1 + 14, "plays the next move: best legal Q, or random with prob. ε (1 → 0.05)", 12, INK2, 400,
           "middle")

    s.text(32, H - 22, f"Board: validation game {GAME:,}, move {MOVE + 1} (research_log.md Entry 3 §4.1). Network: "
                       f"{RUN} best checkpoint. Layers: 256 → 256 → 256 → 4, ReLU. Made by "
                       "scripts/make_network_diagram.py.", 12, MUTED)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(s.render())
    print(f"wrote {args.out}: q={np.round(pts, 1).tolist()} chosen={ACTIONS[chosen]} h1 {n1} h2 {n2} "
          f"live {live}/{positions}")


if __name__ == "__main__":
    main()
