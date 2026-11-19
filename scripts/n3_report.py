"""N3 sweep report: rank the 12 DQN configs on validation only and pick the top 2 for N4 (PLAN.md §4).

    python scripts/n3_report.py                      # latest results/batches/n3-sweep-*/
    python scripts/n3_report.py --no-figures         # tables only

Ranking rule (PLAN.md §4, agreed 2026-11-18): a config's score is the mean of its validation means at the
3.9M, 4.55M and 5.2M env-step checks, the last three every config reached inside the 2 h cap. Each check plays the
same 50 validation seeds (100,000-100,049), so for each seed we average the config's 3 scores on it; the config's
score is the mean of those 50 per-seed averages, and its 95% CI is a bootstrap over the 50 seeds.

"Within noise of the leader" uses the same seeds paired: per-seed difference (leader - config), bootstrap CI over
the 50 seeds. If that CI includes 0, the config is reported as tied with the leader.

Greedy is played on the same 50 validation seeds as the reference line (its eval-seed mean, 3,085, is a different
set of games). Eval seeds 0-199 are never touched.

Writes <batch dir>/ranking.json and ranking.md, and docs/media/n3_ranking.png + n3_learning_curves.png.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl2048.evaluation import VAL_N_GAMES, VAL_SEED_START, bootstrap_ci  # noqa: E402

RANK_STEPS = (3_900_000, 4_550_000, 5_200_000)
N_TOP = 2


def metric_rows(run_dir: Path) -> list:
    f = run_dir / "metrics.jsonl"
    rows = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue                       # torn last line of a killed run
    return rows


def parse_name(name: str) -> dict:
    """'dqn-n3-lr3e-4-sync10k-g99' -> {'lr': '3e-4', 'sync': '10k', 'gamma': '0.99'}"""
    m = re.search(r"lr(\de-\d+)-sync(\d+k)-g(\d+)", name)
    if not m:
        raise ValueError(f"not an N3 run name: {name!r}")
    return {"lr": m.group(1), "sync": m.group(2), "gamma": "0." + m.group(3)}


def score_run(run_dir: Path, rank_steps=RANK_STEPS) -> dict:
    """Ranking score for one run, or the reason it can't be ranked."""
    every = metric_rows(run_dir)
    rows = [r for r in every if r.get("kind") == "val"]
    by_step = {r["env_steps"]: r for r in rows}
    out = {
        "run": run_dir.name,
        "steps_reached": max((r.get("env_steps", 0) for r in every), default=0),   # last logged training step
        "last_check": max((r["env_steps"] for r in rows), default=0),
        "n_val": len(rows),
        "best_val_mean": max((r["val_mean"] for r in rows), default=None),
        "best_val_steps": max(rows, key=lambda r: r["val_mean"])["env_steps"] if rows else None,
        "curve": [[r["env_steps"], r["val_mean"]] for r in rows],
    }
    missing = [s for s in rank_steps if s not in by_step or len(by_step[s].get("val_scores") or []) != VAL_N_GAMES]
    if missing:
        out.update(ranked=False, reason=f"no {VAL_N_GAMES}-game validation at {', '.join(f'{s / 1e6:g}M' for s in missing)}")
        return out
    per_seed = np.mean([by_step[s]["val_scores"] for s in rank_steps], axis=0)   # 50 per-seed averages
    lo, hi = bootstrap_ci(per_seed)
    out.update(ranked=True, score=float(per_seed.mean()), ci95=[float(lo), float(hi)],
               check_means=[by_step[s]["val_mean"] for s in rank_steps], per_seed=per_seed.tolist())
    return out


def rank(results: list) -> list:
    """Sort ranked results by score, add rank and the paired comparison with the leader."""
    ranked = sorted((r for r in results if r["ranked"]), key=lambda r: -r["score"])
    if not ranked:
        return ranked
    lead = np.array(ranked[0]["per_seed"])
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
        if i == 0:
            r["gap_to_leader"], r["gap_ci95"], r["tied_with_leader"] = 0.0, [0.0, 0.0], True
            continue
        d = lead - np.array(r["per_seed"])
        lo, hi = bootstrap_ci(d)
        r["gap_to_leader"], r["gap_ci95"] = float(d.mean()), [float(lo), float(hi)]
        r["tied_with_leader"] = bool(lo <= 0)
    return ranked


def greedy_val() -> dict:
    from rl2048.baselines import greedy_agent
    from rl2048.evaluation import evaluate_policy
    s = evaluate_policy(greedy_agent, split="val")
    lo, hi = bootstrap_ci(np.array(s["scores"]))
    return {"mean": float(s["mean"]), "ci95": [float(lo), float(hi)], "scores": s["scores"]}


def label(run: str) -> str:
    p = parse_name(run.removesuffix("-s0"))
    return f"lr {p['lr']} · sync {p['sync']} · γ {p['gamma']}"


def markdown(ranked: list, unranked: list, greedy: dict) -> str:
    steps = ", ".join(f"{s / 1e6:g}M" for s in RANK_STEPS)
    lines = [f"# N3 ranking (validation only, seeds {VAL_SEED_START:,}-{VAL_SEED_START + VAL_N_GAMES - 1:,})", "",
             f"Score = mean of the validation means at {steps} (PLAN.md §4). CI: bootstrap over the 50 seeds. "
             f"Gap: leader minus config, paired by seed. Greedy on the same seeds: **{greedy['mean']:,.0f}** "
             f"[{greedy['ci95'][0]:,.0f}, {greedy['ci95'][1]:,.0f}].", "",
             "| Rank | Config | Score [95% CI] | Checks (3.9M / 4.55M / 5.2M) | Gap to #1 [95% CI] | Best val (step) | Steps reached |",
             "|---:|---|---|---|---|---|---:|"]
    for r in ranked:
        tag = " **(top 2)**" if r["rank"] <= N_TOP else ""
        gap = "—" if r["rank"] == 1 else (f"{r['gap_to_leader']:+,.0f} [{r['gap_ci95'][0]:+,.0f}, {r['gap_ci95'][1]:+,.0f}]"
                                          + (" tie" if r["tied_with_leader"] else ""))
        checks = " / ".join(f"{v:,.0f}" for v in r["check_means"])
        lines.append(f"| {r['rank']} | `{r['run']}`{tag} | {r['score']:,.0f} [{r['ci95'][0]:,.0f}, {r['ci95'][1]:,.0f}] "
                     f"| {checks} | {gap} | {r['best_val_mean']:,.0f} ({r['best_val_steps'] / 1e6:g}M) "
                     f"| {r['steps_reached'] / 1e6:.2f}M |")
    for r in unranked:
        lines.append(f"| — | `{r['run']}` | not ranked: {r['reason']} | | | | {r['steps_reached'] / 1e6:.2f}M |")
    ties = [r["run"] for r in ranked[1:] if r["tied_with_leader"]]
    lines += ["", f"Top {N_TOP} for N4: " + ", ".join(f"`{r['run']}`" for r in ranked[:N_TOP]) + ".",
              f"Within noise of #1 (paired CI includes 0): {', '.join(f'`{t}`' for t in ties) if ties else 'none'}.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures

def figures(ranked: list, everything: list, greedy: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rl2048.plots import AXIS, GRID, INK, INK_2, MUTED, SERIES, SURFACE
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.titlepad": 22})
    LR_C = {"1e-4": SERIES[0], "3e-4": SERIES[1], "1e-3": SERIES[2]}      # colour = learning rate, fixed order
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. ranking: dot + 95% CI per config, best at top
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(ranked) + 1.6))
    ax.grid(axis="y", visible=False)
    ys = np.arange(len(ranked))[::-1]
    ax.axvspan(*greedy["ci95"], color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.axvline(greedy["mean"], color=INK_2, lw=1.2, ls="--", zorder=1)
    for y, r in zip(ys, ranked):
        c = LR_C[parse_name(r["run"].removesuffix("-s0"))["lr"]]
        ax.plot(r["ci95"], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["score"], y, "o", ms=8, color=c, mec=SURFACE, mew=2, zorder=3)
    ax.set_yticks(ys, [f"#{r['rank']}  " + label(r["run"]) for r in ranked])
    for t, r in zip(ax.get_yticklabels(), ranked):
        t.set_color(INK if r["rank"] <= N_TOP else INK_2)
        t.set_fontweight("bold" if r["rank"] <= N_TOP else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("validation score: mean of the 3.9M, 4.55M, 5.2M checks (50 seeds, 95% CI)")
    for lr, c in LR_C.items():
        ax.plot([], [], "o", color=c, ms=7, label=f"lr {lr}")
    ax.plot([], [], color=INK_2, lw=1.2, ls="--", label=f"greedy, same seeds ({greedy['mean']:,.0f}; band = 95% CI)")
    leg = ax.legend(loc="lower right", frameon=True, fontsize=9, framealpha=1)
    leg.get_frame().set(facecolor=SURFACE, edgecolor=GRID)
    ax.set_title("N3: 12 DQN configs ranked on validation")
    ax.text(0, 1.02, "1 training seed each; bold = top 2, going to N4 (3 seeds each). Eval seeds untouched.",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.savefig(out_dir / "n3_ranking.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_dir / "n3_ranking.png")

    # 2. learning curves: one panel per learning rate, colour = (sync, gamma), same in every panel
    combo_c = {("1k", "0.95"): SERIES[3], ("1k", "0.99"): SERIES[4], ("10k", "0.95"): SERIES[5], ("10k", "0.99"): SERIES[6]}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    axes[0].set_xlim(0, 6.6)
    ymax = max((v for r in everything for _, v in r["curve"]), default=4000)
    for ax, lr in zip(axes, LR_C):
        ax.axvspan(RANK_STEPS[0] / 1e6, RANK_STEPS[-1] / 1e6, color=GRID, alpha=0.5, lw=0, zorder=0)
        ax.axhline(greedy["mean"], color=INK_2, lw=1.2, ls="--", zorder=1)
        for r in everything:
            p = parse_name(r["run"].removesuffix("-s0"))
            if p["lr"] != lr or not r["curve"]:
                continue
            x, y = zip(*r["curve"])
            ax.plot(np.array(x) / 1e6, y, color=combo_c[(p["sync"], p["gamma"])], lw=2, marker="o", ms=4,
                    label=f"sync {p['sync']} · γ {p['gamma']}", zorder=2)
        ax.set_title(f"lr {lr}", pad=8)
        ax.set_xlabel("env steps (millions)")
        ax.set_ylim(0, ymax * 1.08)
    axes[0].set_ylabel("validation mean score (50 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    if not h:
        for ax in axes[1:]:
            h, l = ax.get_legend_handles_labels()
            if h:
                break
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("N3 validation curves. Shaded: the 3 checks used for ranking; dashed: greedy on the same seeds",
                 x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out_dir / "n3_learning_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_dir / "n3_learning_curves.png")


def run_names(batch_file: Path) -> list:
    batch = json.loads(batch_file.read_text())
    names = []
    for job in batch["jobs"]:
        name = json.loads((ROOT / job["config"]).read_text())["name"]
        names += [f"{name}-s{s}" for s in job["seeds"]]
    return names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--batch-file", type=Path, default=ROOT / "configs" / "batches" / "n3_sweep.json")
    p.add_argument("--batch-dir", type=Path, help="default: latest results/batches/n3-sweep-*/")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)
    batch_dir = args.batch_dir or max((args.results / "batches").glob("n3-sweep-*/"), default=None)
    if batch_dir is None:
        raise SystemExit("no results/batches/n3-sweep-*/ directory; pass --batch-dir")

    everything = [score_run(args.results / n) for n in run_names(args.batch_file)]
    ranked = rank(everything)
    unranked = [r for r in everything if not r["ranked"]]
    greedy = greedy_val()
    md = markdown(ranked, unranked, greedy)
    doc = {"rule": {"steps": list(RANK_STEPS), "n_top": N_TOP, "plan": "PLAN.md §4 N3 ranking rule"},
           "greedy_val": greedy, "ranked": ranked, "unranked": unranked,
           "top": [r["run"] for r in ranked[:N_TOP]]}
    (batch_dir / "ranking.json").write_text(json.dumps(doc, indent=1) + "\n")
    (batch_dir / "ranking.md").write_text(md)
    print(md)
    print("wrote", batch_dir / "ranking.json", "and ranking.md")
    if not args.no_figures:
        figures(ranked, everything, greedy, ROOT / "docs" / "media")


if __name__ == "__main__":
    main()
