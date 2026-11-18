"""Static figures for README.md and research_log.md, built from results/ into docs/media/.

    python scripts/make_figures.py          # rerun after each batch; missing runs are skipped

Figures:
  day1_scores.png          mean eval score with 95% bootstrap CIs, agents vs baselines
  day1_learning_curves.png validation score vs env steps (log x), DQN preview and PPO N1
  cartpole_gate.png        validity gate 2: CartPole return per seed vs the 475 pass line
  action_gap.png           how far apart the DQN's best and second-best legal moves are, in points

Palette and mark specs follow rl2048/plots.py (validated categorical palette, recessive grid, 2px lines).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl2048.evaluation import bootstrap_ci  # noqa: E402
from rl2048.plots import AXIS, GRID, INK, INK_2, MUTED, SEQ_BLUE, SERIES, SURFACE  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "docs" / "media"
DQN_C, PPO_C = SERIES[0], SERIES[1]
BASE_C = {"Greedy": INK_2, "Random": "#a8a69e"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.titlepad": 22,                       # leaves room for the grey subtitle line under each title
})


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def val_rows(run):
    f = RES / run / "metrics.jsonl"
    if not f.exists():
        return []
    rows = []
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "val":
            rows.append(r)
    return rows


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_scores():
    entries = []   # (label, mean, lo, hi, color, per-seed means)
    for name, run in [("Random", "baselines/random"), ("Greedy", "baselines/greedy")]:
        e = load(RES / run / "eval.json")
        if e:
            entries.append((name, e["mean"], *e["ci95"], BASE_C[name], []))
    e = load(RES / "dqn-preview-s0" / "eval.json")
    if e:
        entries.append(("DQN preview\n(1 seed, 500k steps)", e["mean"], *e["ci95"], DQN_C, []))
    ppo = [load(RES / f"ppo-sanity-s{s}" / "eval.json") for s in range(3)]
    ppo = [p for p in ppo if p]
    if ppo:
        pooled = np.concatenate([p["scores"] for p in ppo])
        lo, hi = bootstrap_ci(pooled)
        entries.append((f"PPO, N1\n({len(ppo)} seeds, 20M steps)", float(pooled.mean()), lo, hi, PPO_C,
                        [p["mean"] for p in ppo]))
    entries.sort(key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(8, 0.75 * len(entries) + 1.2))
    for i, (label, mean, lo, hi, c, seeds) in enumerate(entries):
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
        for v in (lo, hi):
            ax.plot([v, v], [i - 0.12, i + 0.12], color=c, lw=2)
        for s in seeds:
            ax.plot(s, i, marker="o", ms=5, mfc=SURFACE, mec=c, mew=1.5, zorder=3)
        ax.plot(mean, i, marker="o", ms=9, color=c, mec=SURFACE, mew=2, zorder=4)
        ax.text(hi + 60, i, f"{mean:,.0f}", va="center", ha="left", color=INK, fontweight="bold")
    ax.set_yticks(range(len(entries)), [e[0] for e in entries])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(e[3] for e in entries) * 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Mean score on the 200 evaluation games (seeds 0–199)")
    ax.set_title("Day 1: where each agent stands")
    sub = "Dot = mean, bar = 95% bootstrap interval."
    if ppo:
        sub += " Hollow dots = PPO's individual seeds."
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=9)
    save(fig, "day1_scores.png")


def fig_curves():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    d = val_rows("dqn-preview-s0")
    if d:
        ax.plot([r["env_steps"] for r in d], [r["val_mean"] for r in d], color=DQN_C, lw=2, marker="o", ms=4)
        ax.annotate("DQN preview", (d[-1]["env_steps"], d[-1]["val_mean"]), xytext=(6, -14),
                    textcoords="offset points", color=INK, fontsize=9, fontweight="bold")
    ppo = [val_rows(f"ppo-sanity-s{s}") for s in range(3)]
    ppo = [p for p in ppo if p]
    for p in ppo:
        ax.plot([r["env_steps"] for r in p], [r["val_mean"] for r in p], color=PPO_C, lw=1, alpha=0.45)
    if ppo:
        n = min(len(p) for p in ppo)
        xs = [ppo[0][i]["env_steps"] for i in range(n)]
        ys = [np.mean([p[i]["val_mean"] for p in ppo]) for i in range(n)]
        ax.plot(xs, ys, color=PPO_C, lw=2, marker="o", ms=4)
        ax.annotate(f"PPO, mean of {len(ppo)} seeds", (xs[-1], ys[-1]), xytext=(-8, 12), textcoords="offset points",
                    color=INK, fontsize=9, fontweight="bold", ha="right")
    for name, run in [("greedy", "baselines/greedy"), ("random", "baselines/random")]:
        e = load(RES / run / "eval.json")
        if e:
            ax.axhline(e["mean"], color=BASE_C[name.title()], lw=1.2, ls=(0, (4, 3)))
            ax.text(1.0, e["mean"], f" {name} {e['mean']:,.0f}", transform=ax.get_yaxis_transform(),
                    va="center", color=INK_2, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(0, 3500)
    ax.set_xlabel("Environment steps (log scale)")
    ax.set_ylabel("Validation mean score (50 games)")
    ax.set_title("Learning curves")
    ax.text(0, 1.02, "Thin lines = individual PPO seeds. Dashed = baselines on the evaluation games.",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    save(fig, "day1_learning_curves.png")


def fig_cartpole():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    shades = [SEQ_BLUE[7], SEQ_BLUE[5], SEQ_BLUE[3]]
    for s in range(3):
        r = val_rows(f"cartpole-gate-s{s}")
        if not r:
            continue
        res = load(RES / f"cartpole-gate-s{s}" / "result.json")
        ax.plot([x["env_steps"] for x in r], [x["val_mean"] for x in r], color=shades[s], lw=2, label=f"seed {s}")
        if res:
            ax.plot(res["best_step"], res["best_val"], marker="o", ms=8, color=shades[s], mec=SURFACE, mew=2, zorder=4)
    ax.axhline(475, color=INK_2, lw=1.2, ls=(0, (4, 3)))
    ax.text(1.0, 475, " pass 475", transform=ax.get_yaxis_transform(), va="center", color=INK_2, fontsize=9)
    ax.set_ylim(0, 540)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:g}k"))
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Validation return (10 episodes)")
    ax.set_title("Validity gate 2: the same DQN code solves CartPole")
    ax.text(0, 1.02, "Large dots = checkpoint kept. Each kept checkpoint then scored 500/500 on 100 fresh episodes.",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "cartpole_gate.png")


def fig_action_gap():
    ck_path = RES / "dqn-preview-s0" / "checkpoints" / "best.pt"
    if not ck_path.exists():
        print("skip action_gap.png: no local DQN checkpoint")
        return
    import torch
    from rl2048 import dqn
    from rl2048.env import Game2048Env
    ck = torch.load(ck_path, map_location="cpu")
    net = dqn.QNetwork(ck["in_dim"], ck["n_actions"], ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    gaps, values = [], []
    for g in range(20):                        # validation seeds 100,000-100,019, as in the research log
        env = Game2048Env()
        board, _ = env.reset(seed=100_000 + g)
        while True:
            legal = env.legal_actions(board)
            with torch.no_grad():
                q = net(torch.as_tensor(dqn.encode_board(board)).unsqueeze(0)).squeeze(0).numpy() * 100
            ql = np.sort(q[legal])[::-1]
            values.append(ql[0])
            if len(ql) >= 2:
                gaps.append(ql[0] - ql[1])
            board, _, term, _, _ = env.step(int(np.array(legal)[np.argmax(q[legal])]))
            if term:
                break
    gaps = np.maximum(np.array(gaps), 0.01)
    med_gap, med_val = np.median(gaps), np.median(values)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.logspace(-2, 3, 41)
    ax.hist(gaps, bins=bins, color=DQN_C, edgecolor=SURFACE, linewidth=1)
    ax.set_xscale("log")
    ax.axvline(med_gap, color=INK, lw=1.2)
    ax.text(med_gap, 0.97, f"  median gap {med_gap:.1f} points", transform=ax.get_xaxis_transform(),
            va="top", color=INK, fontsize=9, fontweight="bold")
    ax.axvline(med_val, color=INK_2, lw=1.2, ls=(0, (4, 3)))
    ax.text(med_val, 0.97, f"typical value\n{med_val:,.0f} points  ", transform=ax.get_xaxis_transform(),
            va="top", ha="right", color=INK_2, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Gap between the best and second-best legal move, in expected future points (log scale)")
    ax.set_ylabel("Positions")
    ax.grid(axis="x", visible=False)
    ax.set_title("The action gap: DQN barely tells its moves apart")
    ax.text(0, 1.02, f"DQN preview, {len(values):,} positions from 20 validation games.",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    save(fig, "action_gap.png")


if __name__ == "__main__":
    fig_scores()
    fig_curves()
    fig_cartpole()
    fig_action_gap()
