"""Plots and a markdown summary for experiment runs.

Reads run directories straight from disk (format: see the run-directory contract), so it works on runs that are
still going, killed mid-write, or missing eval.json.

    python -m rl2048.plots curves     RUN_DIR... [--out PATH.png]
    python -m rl2048.plots tiles      RUN_DIR... [--out PATH.png]
    python -m rl2048.plots throughput RUN_DIR... [--out PATH.png]
    python -m rl2048.plots report     RUN_DIR... [--out-dir DIR]

A RUN_DIR may also be a parent folder (e.g. `results/`): its sub-folders that hold a config.json are used.
Runs are grouped by config["name"]; seeds of the same config form one group.
Default output: results/plots/<name>/ where <name> comes from --name or the group names.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

try:  # agent 2's eval harness; may not exist yet (or be mid-edit), so never depend on it
    from rl2048 import evaluation as _evaluation
except Exception:  # pragma: no cover - depends on the working tree
    _evaluation = None

GREEDY_MEAN = float(getattr(_evaluation, "GREEDY_MEAN", 3085.0))
RANDOM_MEAN = float(getattr(_evaluation, "RANDOM_MEAN", 1087.0))
TILES = tuple(getattr(_evaluation, "TILES_REPORTED", (128, 256, 512, 1024, 2048)))
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINES = REPO_ROOT / "results" / "baselines"
BASELINE_NAMES = ("greedy", "random")
SUSTAIN_WINDOW_S = 3600.0  # PLAN.md §5: sustained = last hour of wall time

# ---------------------------------------------------------------- palette (dataviz reference palette, light mode)
# Categorical slots in fixed order: assigned by sorted group name, never by rank. Validated with the dataviz
# validator (all adjacent-pair CVD / normal-vision checks pass; aqua/yellow/magenta are < 3:1 on the surface, so
# every chart keeps a legend and summary.md is the table view).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CONTEXT = "#d3d1c9"  # other groups' means drawn behind a small-multiple panel
BASELINE_COLORS = {"greedy": "#52514e", "random": "#a8a69e"}
SEQ_BLUE = ("#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
MAX_SINGLE_PANEL = 4  # more groups/runs than this -> small multiples
MAX_GROUPED_BARS = 6  # more entities than this in the tiles chart -> heatmap

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "text.color": INK,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
})


# ---------------------------------------------------------------- loading


@dataclass
class Run:
    path: Path
    name: str
    group: str
    seed: object
    status: str
    rows: list = field(default_factory=list)
    val: list = field(default_factory=list)
    eval: dict | None = None
    best: dict | None = None  # {"env_steps", "val_mean"}
    bad_lines: int = 0


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def read_metrics(path: Path) -> tuple[list[dict], int]:
    """Rows of a metrics.jsonl, skipping blank and unparseable lines (a killed run can leave a truncated last line)."""
    rows, bad = [], 0
    try:
        text = path.read_text()
    except OSError:
        return rows, bad
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_run(path: Path) -> Run | None:
    path = Path(path)
    cfg = _read_json(path / "config.json")
    if not isinstance(cfg, dict):
        return None
    inner = cfg.get("config") if isinstance(cfg.get("config"), dict) else {}
    name = cfg.get("run_name") or path.name
    group = inner.get("name") or name
    status = (_read_json(path / "status.json") or {}).get("status", "unknown")
    rows, bad = read_metrics(path / "metrics.jsonl")
    val = sorted(
        (r for r in rows if r.get("kind") == "val" and _is_num(r.get("env_steps")) and _is_num(r.get("val_mean"))),
        key=lambda r: r["env_steps"],
    )
    ev = _read_json(path / "eval.json")
    if not isinstance(ev, dict) or not (_is_num(ev.get("mean")) or ev.get("scores")):
        ev = None
    best = _read_json(path / "checkpoints" / "best.json")
    if not (isinstance(best, dict) and _is_num(best.get("env_steps")) and _is_num(best.get("val_mean"))):
        best = None
        flagged = [r for r in val if r.get("is_best")]
        pick = flagged[-1] if flagged else (max(val, key=lambda r: r["val_mean"]) if val else None)
        if pick is not None:
            best = {"env_steps": pick["env_steps"], "val_mean": pick["val_mean"]}
    return Run(path, str(name), str(group), cfg.get("seed"), str(status), rows, val, ev, best, bad)


def collect_runs(paths) -> tuple[list[Run], dict[str, Run]]:
    """(runs, baselines) from the given dirs. Parent dirs are expanded one level; random/greedy count as baselines."""
    runs, baselines, seen = [], {}, set()
    for p in map(Path, paths):
        if (p / "config.json").exists():
            cands = [p]
        elif p.is_dir():
            cands = sorted(c for c in p.iterdir() if (c / "config.json").exists())
            if not cands:
                print(f"warning: {p} has no config.json and no run sub-folders; skipped", file=sys.stderr)
        else:
            print(f"warning: {p} is not a run directory; skipped", file=sys.stderr)
            cands = []
        for c in cands:
            key = c.resolve()
            if key in seen:
                continue
            seen.add(key)
            run = load_run(c)
            if run is None:
                print(f"warning: {c}/config.json unreadable; skipped", file=sys.stderr)
            elif run.group in BASELINE_NAMES:
                baselines[run.group] = run
            else:
                runs.append(run)
    return runs, baselines


def load_baselines(baselines_dir: Path | None, found: dict[str, Run] | None = None) -> dict[str, dict]:
    """{"greedy": eval_dict, "random": eval_dict} for the baselines present (explicit RUN_DIRs win)."""
    out = {}
    found = found or {}
    for name in BASELINE_NAMES:
        if name in found and found[name].eval:
            out[name] = found[name].eval
        elif baselines_dir is not None:
            ev = _read_json(Path(baselines_dir) / name / "eval.json")
            if isinstance(ev, dict) and (_is_num(ev.get("mean")) or ev.get("scores")):
                out[name] = ev
    return out


def group_runs(runs: list[Run]) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = {}
    for r in sorted(runs, key=lambda r: (r.group, str(r.seed), r.name)):
        groups.setdefault(r.group, []).append(r)
    return dict(sorted(groups.items()))


def group_colors(names) -> dict[str, str]:
    """Fixed slot order by sorted group name. Past 8 groups the charts facet instead, so slots never cycle."""
    return {g: SERIES[i] if i < len(SERIES) else SERIES[0] for i, g in enumerate(sorted(names))}


# ---------------------------------------------------------------- stats


def bootstrap_ci(values, n_resamples=10_000, confidence=0.95, rng_seed=0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean. Uses rl2048.evaluation's version when it exists."""
    fn = getattr(_evaluation, "bootstrap_ci", None)
    if fn is not None:
        lo, hi = fn(values, n_resamples=n_resamples, confidence=confidence, rng_seed=rng_seed)
        return float(lo), float(hi)
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(rng_seed)
    means = np.empty(n_resamples)
    chunk = max(1, 2_000_000 // max(1, len(v)))
    for start in range(0, n_resamples, chunk):
        stop = min(n_resamples, start + chunk)
        means[start:stop] = v[rng.integers(0, len(v), size=(stop - start, len(v)))].mean(axis=1)
    a = (1 - confidence) / 2 * 100
    lo, hi = np.percentile(means, [a, 100 - a])
    return float(lo), float(hi)


def pass_rule(per_seed_scores: list, threshold: float = GREEDY_MEAN) -> dict:
    """PLAN.md §2. Delegates to rl2048.evaluation.pass_rule when it exists."""
    fn = getattr(_evaluation, "pass_rule", None)
    if fn is not None:
        return fn(per_seed_scores, threshold=threshold)
    means = [float(np.mean(s)) for s in per_seed_scores]
    pooled = np.concatenate([np.asarray(s, dtype=float) for s in per_seed_scores])
    ci = bootstrap_ci(pooled)
    all_above = all(m > threshold for m in means)
    ci_above = ci[0] > threshold
    return {"passed": bool(all_above and ci_above), "threshold": threshold, "per_seed_means": means,
            "all_seeds_above": bool(all_above), "pooled_mean": float(pooled.mean()), "pooled_ci95": list(ci),
            "ci_above": bool(ci_above)}


def sustained_steps_per_sec(run: Run, window_s: float = SUSTAIN_WINDOW_S) -> tuple[float | None, bool]:
    """(env steps/sec over the last `window_s` of wall time, whether the run is at least that long).

    Uses every metrics row that has env_steps and wall_time (train rows give finer resolution than val rows),
    interpolating env_steps at the window start. Runs shorter than the window use their whole span.
    """
    pts = sorted({(float(r["wall_time"]), float(r["env_steps"])) for r in run.rows
                  if _is_num(r.get("wall_time")) and _is_num(r.get("env_steps"))})
    if len(pts) < 2:
        return None, False
    t = np.array([p[0] for p in pts])
    s = np.array([p[1] for p in pts])
    t_end = t[-1]
    full = (t_end - t[0]) >= window_s
    t_start = t_end - window_s if full else t[0]
    if t_end - t_start <= 0:
        return None, False
    s_start = float(np.interp(t_start, t, s))
    return float((s[-1] - s_start) / (t_end - t_start)), full


def _scores(ev: dict) -> np.ndarray | None:
    sc = ev.get("scores")
    return np.asarray(sc, dtype=float) if isinstance(sc, list) and sc else None


def _pct_reached(evals: list[dict]) -> dict[int, float]:
    """% of games with max tile >= T, pooled over evals (from max_tiles lists, else n_games-weighted pct_reached)."""
    tiles = [ev.get("max_tiles") for ev in evals]
    if evals and all(isinstance(m, list) and m for m in tiles):
        mt = np.concatenate([np.asarray(m) for m in tiles])
        return {T: float((mt >= T).mean() * 100) for T in TILES}
    out = {}
    for T in TILES:
        num = den = 0.0
        for ev in evals:
            pr = ev.get("pct_reached") or {}
            if str(T) in pr and _is_num(pr[str(T)]):
                w = float(ev.get("n_games") or 1)
                num += w * pr[str(T)]
                den += w
        out[T] = num / den if den else float("nan")
    return out


def _max_tile_dist(evals: list[dict]) -> dict[int, float]:
    """Pooled % of games ending with each max tile."""
    tiles = [ev.get("max_tiles") for ev in evals]
    if evals and all(isinstance(m, list) and m for m in tiles):
        mt = np.concatenate([np.asarray(m, dtype=int) for m in tiles])
        vals, counts = np.unique(mt, return_counts=True)
        return {int(v): 100 * c / len(mt) for v, c in zip(vals, counts)}
    total: dict[int, float] = {}
    n = 0
    for ev in evals:
        for k, c in (ev.get("max_tile_counts") or {}).items():
            total[int(k)] = total.get(int(k), 0) + c
            n += c
    return {k: 100 * v / n for k, v in sorted(total.items())} if n else {}


def summarize_entity(evals: list[dict]) -> dict:
    """Pooled stats for one group (or one baseline) from its eval dicts."""
    seed_means = [float(_scores(e).mean()) if _scores(e) is not None else float(e["mean"]) for e in evals]
    scores = [_scores(e) for e in evals]
    have_scores = all(s is not None for s in scores)
    if have_scores:
        pooled = np.concatenate(scores)
        median = float(np.median(pooled))
        ci = tuple(evals[0]["ci95"]) if len(evals) == 1 and evals[0].get("ci95") else bootstrap_ci(pooled)
        n_games = len(pooled)
    else:
        median = float(evals[0].get("median", float("nan"))) if len(evals) == 1 else float("nan")
        ci = tuple(evals[0]["ci95"]) if len(evals) == 1 and evals[0].get("ci95") else None
        n_games = sum(int(e.get("n_games") or 0) for e in evals)
    return {"n": len(evals), "seed_means": seed_means, "mean_of_means": float(np.mean(seed_means)),
            "median": median, "ci95": ci, "n_games": n_games, "pct": _pct_reached(evals),
            "tile_dist": _max_tile_dist(evals), "scores": scores if have_scores else None}


# ---------------------------------------------------------------- chart helpers


def _fmt_int(x, _pos=None) -> str:
    return f"{x:,.0f}"


def _fmt_steps(x, _pos=None) -> str:
    ax = abs(x)
    if ax >= 1e6:
        return f"{x / 1e6:.4g}M"
    if ax >= 1e3:
        return f"{x / 1e3:.4g}K"
    return f"{x:.0f}"


def _style(ax, ygrid=True):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, pad=6, labelsize=9)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def _title(fig, title: str, subtitle: str | None = None):
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.985 - 0.055 * (6 / fig.get_figheight()), subtitle, ha="left", va="top", fontsize=9.5,
                 color=INK_2)


def _empty_figure(out: Path, title: str, message: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    _title(fig, title)
    ax.text(0.5, 0.45, message, ha="center", va="center", color=INK_2, fontsize=11, transform=ax.transAxes)
    return _save(fig, out)


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _ref_lines(ax, x_right_frac=1.0, label=True):
    """Dashed greedy/random references, labelled directly at the right edge (text in ink, not series color)."""
    for name, y in (("greedy", GREEDY_MEAN), ("random", RANDOM_MEAN)):
        ax.axhline(y, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        if label:
                ax.annotate(f"{name} {y:,.0f}", xy=(x_right_frac, y), xycoords=("axes fraction", "data"),
                        xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5,
                        color=INK_2)


def _facet_grid(n: int, panel_w=3.6, panel_h=2.7):
    ncols = min(4, n) if n > 4 else n
    ncols = 3 if n in (5, 6, 9) else ncols
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols + 1.0, panel_h * nrows + 1.0),
                             sharex=True, sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat[:n]


# ---------------------------------------------------------------- curves


def _group_curve(runs: list[Run]):
    """(grid, mean, lo, hi) over seeds, interpolating each seed onto the union of steps, never extrapolating."""
    series = []
    for r in runs:
        xs = np.array([v["env_steps"] for v in r.val], dtype=float)
        ys = np.array([v["val_mean"] for v in r.val], dtype=float)
        if len(xs):
            xs, idx = np.unique(xs, return_index=True)
            series.append((xs, ys[idx]))
    if not series:
        return None
    grid = np.unique(np.concatenate([s[0] for s in series]))
    mat = np.full((len(series), len(grid)), np.nan)
    for i, (xs, ys) in enumerate(series):
        inside = (grid >= xs[0]) & (grid <= xs[-1])
        mat[i, inside] = np.interp(grid[inside], xs, ys)
    count = np.sum(~np.isnan(mat), axis=0)
    need = min(2, len(series))
    keep = count >= need
    if not keep.any():
        return None
    m = mat[:, keep]
    with np.errstate(all="ignore"):
        return grid[keep], np.nanmean(m, axis=0), np.nanmin(m, axis=0), np.nanmax(m, axis=0)


def _draw_group(ax, runs: list[Run], color: str, label: str | None):
    for r in runs:
        if r.val:
            ax.plot([v["env_steps"] for v in r.val], [v["val_mean"] for v in r.val], color=color, linewidth=0.9,
                    alpha=0.45, zorder=2)
    curve = _group_curve(runs)
    line = None
    if curve is not None:
        g, mean, lo, hi = curve
        if len(runs) > 1:
            ax.fill_between(g, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=1)
        (line,) = ax.plot(g, mean, color=color, linewidth=2.0, zorder=3, label=label)
    for r in runs:
        if r.best:
            ax.scatter([r.best["env_steps"]], [r.best["val_mean"]], s=40, color=color, edgecolors=SURFACE,
                       linewidths=1.6, zorder=4)
    return curve, line


def plot_curves(runs: list[Run], out: Path) -> Path:
    groups = {g: rs for g, rs in group_runs(runs).items() if any(r.val for r in rs)}
    title = "Validation mean score vs env steps"
    if not groups:
        return _empty_figure(out, title, "No validation rows yet.")
    colors = group_colors(groups)
    sub = ("Thick line: mean across seeds, band: min–max, thin lines: seeds, dots: best checkpoint per seed. "
           "50 validation games per point.")
    if len(groups) <= MAX_SINGLE_PANEL:
        fig, ax = plt.subplots(figsize=(9.5, 5.6))
        fig.subplots_adjust(left=0.08, right=0.83, top=0.84, bottom=0.11)
        _style(ax)
        ends = []
        for g, rs in groups.items():
            n = len(rs)
            curve, _ = _draw_group(ax, rs, colors[g], f"{g} ({n} seed{'s' if n != 1 else ''})")
            if curve is not None:
                ends.append((curve[1][-1], curve[0][-1], g))
        _ref_lines(ax)
        _finish_curve_axes(ax)
        # direct labels at line ends only if they don't collide; otherwise the legend carries identity
        lo, hi = ax.get_ylim()
        ys = sorted(e[0] for e in ends)
        if len(ends) > 1 and all(b - a > 0.05 * (hi - lo) for a, b in zip(ys, ys[1:])) and all(
                min(abs(e[0] - GREEDY_MEAN), abs(e[0] - RANDOM_MEAN)) > 0.04 * (hi - lo) for e in ends):
            for y, x, g in ends:
                ax.annotate(g, xy=(x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5,
                            color=INK, annotation_clip=False)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=9, handlelength=1.6, labelcolor=INK_2)
        _title(fig, title, sub)
    else:
        fig, axes = _facet_grid(len(groups))
        ncols = axes[0].get_gridspec().ncols
        fig.subplots_adjust(left=0.07, right=0.91, top=0.86, bottom=0.09, wspace=0.12, hspace=0.32)
        curves = {g: _group_curve(rs) for g, rs in groups.items()}
        for i, (ax, (g, rs)) in enumerate(zip(axes, groups.items())):
            _style(ax)
            for other, c in curves.items():
                if other != g and c is not None:
                    ax.plot(c[0], c[1], color=CONTEXT, linewidth=1.0, zorder=0)
            _draw_group(ax, rs, SERIES[0], None)
            n = len(rs)
            best = max((r.best["val_mean"] for r in rs if r.best), default=float("nan"))
            ax.set_title(f"{g}\n{n} seed{'s' if n != 1 else ''} · best val {best:,.0f}", fontsize=9, color=INK,
                         loc="left")
            _ref_lines(ax, label=(i % ncols == ncols - 1 or i == len(groups) - 1))
        for ax in axes:
            _finish_curve_axes(ax, labels=False)
        fig.supxlabel("env steps", fontsize=9.5, color=INK_2)
        fig.supylabel("validation mean score", fontsize=9.5, color=INK_2)
        _title(fig, title, sub + " Gray: other groups' means.")
    return _save(fig, out)


def _finish_curve_axes(ax, labels=True):
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_steps))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_int))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(0, lo), max(hi, GREEDY_MEAN * 1.08))
    ax.set_xlim(left=0)
    if labels:
        ax.set_xlabel("env steps", fontsize=9.5)
        ax.set_ylabel("validation mean score", fontsize=9.5)


# ---------------------------------------------------------------- tiles


def _tile_entities(runs: list[Run], baselines: dict[str, dict]):
    """[(label, color, pct_dict, n_games)] for groups with eval.json, then greedy and random."""
    groups = group_runs(runs)
    colors = group_colors(groups)
    ents = []
    for g, rs in groups.items():
        evals = [r.eval for r in rs if r.eval]
        if evals:
            n = len(evals)
            ents.append((f"{g} ({n} seed{'s' if n != 1 else ''})", colors[g], _pct_reached(evals),
                         sum(int(e.get("n_games") or 0) for e in evals)))
    for b in BASELINE_NAMES:
        if b in baselines:
            ents.append((f"{b} baseline", BASELINE_COLORS[b], _pct_reached([baselines[b]]),
                         int(baselines[b].get("n_games") or 0)))
    return ents


def plot_tiles(runs: list[Run], baselines: dict[str, dict], out: Path) -> Path:
    ents = _tile_entities(runs, baselines)
    title = "Share of eval games reaching each tile"
    if not ents:
        return _empty_figure(out, title, "No eval.json yet (runs still going, or not evaluated).")
    sub = "Eval seeds 0–199, pooled over each group's seeds. A game counts toward every tile up to its max tile."
    if len(ents) <= MAX_GROUPED_BARS:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.11)
        _style(ax)
        k = len(ents)
        slot = 0.8 / k
        width = min(slot * 0.9, 0.16)
        x = np.arange(len(TILES))
        for i, (label, color, pct, _n) in enumerate(ents):
            xs = x - 0.4 + slot * (i + 0.5)
            ys = [pct[T] for T in TILES]
            ax.bar(xs, ys, width=width, color=color, label=label, edgecolor=SURFACE, linewidth=1.0, zorder=2)
            j = TILES.index(512) if 512 in TILES else None  # label only the headline tile
            if j is not None and not math.isnan(ys[j]):
                ax.annotate(f"{ys[j]:.0f}%", xy=(xs[j], ys[j]), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK_2)
        ax.set_xticks(x, [f"≥ {T:,}" for T in TILES])
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}%"))
        ax.set_xlabel("max tile reached", fontsize=9.5)
        ax.set_ylabel("% of games", fontsize=9.5)
        ax.legend(loc="upper right", fontsize=9, labelcolor=INK_2, handlelength=1.0)
        _title(fig, title, sub)
    else:  # too many entities for grouped bars: annotated heatmap, one sequential hue
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
        mat = np.array([[e[2][T] for T in TILES] for e in ents])
        fig, ax = plt.subplots(figsize=(8.5, 1.4 + 0.42 * len(ents)))
        fig.subplots_adjust(left=0.3, right=0.98, top=1 - 1.1 / fig.get_figheight(), bottom=0.2 / fig.get_figheight())
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(j, i, "–" if math.isnan(v) else f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if v >= 55 else INK)
        ax.set_xticks(range(len(TILES)), [f"≥ {T:,}" for T in TILES])
        ax.set_yticks(range(len(ents)), [e[0] for e in ents])
        ax.tick_params(length=0, labelsize=9)
        ax.xaxis.tick_top()
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(TILES)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ents)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        _title(fig, title, "Eval seeds 0–199, pooled over each group's seeds.")
    return _save(fig, out)


# ---------------------------------------------------------------- throughput


def plot_throughput(runs: list[Run], out: Path) -> Path:
    runs = sorted(runs, key=lambda r: r.name)
    title = "Training throughput vs wall-clock time"
    data = []
    for r in runs:
        pts = [(v["wall_time"] / 3600, v["steps_per_sec"]) for v in r.val
               if _is_num(v.get("wall_time")) and _is_num(v.get("steps_per_sec"))]
        sus, full = sustained_steps_per_sec(r)
        if pts:
            data.append((r, sorted(pts), sus, full))
    if not data:
        return _empty_figure(out, title, "No validation rows with steps_per_sec yet.")
    sub = ("Env steps/sec between validation points, per run. A drop after the first minutes is thermal "
           "throttling. Sustained = last 60 min.")

    def label(r, sus, full):
        if sus is None:
            return r.name
        return f"{r.name}  ·  {sus:,.0f}/s{'' if full else ' (<60 min)'}"

    if len(data) <= 8:
        colors = {r.name: SERIES[i] for i, (r, *_rest) in enumerate(data)}
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.11)
        _style(ax)
        for r, pts, sus, full in data:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=colors[r.name], linewidth=2.0, marker="o", markersize=4.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=label(r, sus, full))
        _finish_tp_axes(ax)
        ax.legend(loc="lower left", fontsize=8.5, labelcolor=INK_2, handlelength=1.6,
                  ncols=1 if len(data) <= 4 else 2)
    else:
        fig, axes = _facet_grid(len(data), panel_w=3.2, panel_h=2.3)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.09, wspace=0.1, hspace=0.45)
        for ax, (r, pts, sus, full) in zip(axes, data):
            _style(ax)
            for o, opts, *_ in data:
                if o is not r:
                    ax.plot(*zip(*opts), color=CONTEXT, linewidth=0.8, zorder=0)
            ax.plot(*zip(*pts), color=SERIES[0], linewidth=2.0, marker="o", markersize=3.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.0)
            ax.set_title(label(r, sus, full), fontsize=8.5, color=INK, loc="left")
            _finish_tp_axes(ax, labels=False)
        fig.supxlabel("wall-clock hours since run start", fontsize=9.5, color=INK_2)
        fig.supylabel("env steps / sec", fontsize=9.5, color=INK_2)
        sub += " Gray: the other runs."
    _title(fig, title, sub)
    return _save(fig, out)


def _finish_tp_axes(ax, labels=True):
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_int))
    if labels:
        ax.set_xlabel("wall-clock hours since run start", fontsize=9.5)
        ax.set_ylabel("env steps / sec", fontsize=9.5)


def print_throughput(runs: list[Run], file=None):
    file = file or sys.stdout
    print("sustained env steps/sec over the last 60 min of wall time:", file=file)
    for r in sorted(runs, key=lambda r: r.name):
        sus, full = sustained_steps_per_sec(r)
        msg = "n/a (fewer than 2 timed metrics rows)" if sus is None else (
            f"{sus:,.0f}" + ("" if full else "  (run shorter than 60 min: whole run)"))
        print(f"  {r.name:<40} {msg}   [{r.status}]", file=file)


# ---------------------------------------------------------------- summary


def _f(x, fmt="{:,.0f}") -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def _ci(ci) -> str:
    return "–" if ci is None else f"[{ci[0]:,.0f}, {ci[1]:,.0f}]"


def build_summary(runs: list[Run], baselines: dict[str, dict], name: str = "report") -> str:
    groups = group_runs(runs)
    lines = [f"# Run report: {name}", "",
             f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}. Eval = seeds 0–199, ε = 0, best checkpoint by "
             f"validation mean. Pass rule (PLAN.md §2), needs ≥ 3 seeds: every seed's mean > {GREEDY_MEAN:,.0f} "
             f"**and** the pooled 95% bootstrap CI lower bound > {GREEDY_MEAN:,.0f}.", "",
             "| Group | Seeds with eval | Mean of seed means | Pooled median | Pooled 95% CI | Reach 512 | "
             "Best val mean | Sustained steps/s | Beats greedy |",
             "|---|---|---|---|---|---|---|---|---|"]
    notes, details = [], []
    for g, rs in groups.items():
        evals = [r.eval for r in rs if r.eval]
        sus = [s for s in (sustained_steps_per_sec(r)[0] for r in rs) if s is not None]
        best = max((r.best["val_mean"] for r in rs if r.best), default=None)
        seeds_txt = f"{len(evals)}" + (f" of {len(rs)}" if len(evals) != len(rs) else "")
        for r in rs:
            if not r.eval:
                notes.append(f"- `{r.name}` (status: {r.status}): no eval.json yet; shown in curves/throughput only.")
            if r.bad_lines:
                notes.append(f"- `{r.name}`: skipped {r.bad_lines} unparseable line(s) in metrics.jsonl "
                             "(truncated write?).")
        verdict, pr = "–", None
        if evals:
            st = summarize_entity(evals)
            if len(evals) >= 3 and st["scores"] is not None:
                pr = pass_rule([s.tolist() for s in st["scores"]])
                verdict = "**yes**" if pr["passed"] else "no"
            else:
                verdict = "n/a (< 3 seeds)" if len(evals) < 3 else "n/a (no scores)"
            ci = tuple(pr["pooled_ci95"]) if pr else st["ci95"]
            lines.append(f"| {g} | {seeds_txt} | {_f(st['mean_of_means'])} | {_f(st['median'])} | {_ci(ci)} | "
                         f"{_f(st['pct'].get(512), '{:.1f}%')} | {_f(best)} | "
                         f"{_f(float(np.mean(sus)) if sus else None)} | {verdict} |")
        else:
            st = None
            lines.append(f"| {g} | 0 of {len(rs)} | – | – | – | – | {_f(best)} | "
                         f"{_f(float(np.mean(sus)) if sus else None)} | – |")
        details.append(_group_detail(g, rs, st, pr))
    for b in BASELINE_NAMES:
        if b in baselines:
            st = summarize_entity([baselines[b]])
            lines.append(f"| *{b} baseline* | – | {_f(st['mean_of_means'])} | {_f(st['median'])} | "
                         f"{_ci(st['ci95'])} | {_f(st['pct'].get(512), '{:.1f}%')} | – | – | – |")
    if not baselines:
        notes.append("- No baselines found (run `python -m rl2048.evaluation baselines`).")
    lines += ["", "Best val mean and sustained steps/s cover all seeds in the group, finished or not; sustained "
              "steps/s is the mean over seeds of each run's rate over its last 60 min of wall time.", ""]
    if notes:
        lines += ["**Notes**", ""] + notes + [""]
    lines += details
    return "\n".join(lines).rstrip() + "\n"


def _group_detail(g: str, rs: list[Run], st: dict | None, pr: dict | None) -> str:
    out = [f"## {g}", "", "| Run | Seed | Status | Eval mean | Eval median | Reach 512 | Best val mean (at step) | "
           "Sustained steps/s |", "|---|---|---|---|---|---|---|---|"]
    for r in rs:
        sus, full = sustained_steps_per_sec(r)
        sus_txt = _f(sus) + ("" if sus is None or full else " (<60 min)")
        best = f"{r.best['val_mean']:,.0f} ({_fmt_steps(r.best['env_steps'])})" if r.best else "–"
        if r.eval:
            e = summarize_entity([r.eval])
            out.append(f"| `{r.name}` | {r.seed} | {r.status} | {_f(e['mean_of_means'])} | {_f(e['median'])} | "
                       f"{_f(e['pct'].get(512), '{:.1f}%')} | {best} | {sus_txt} |")
        else:
            out.append(f"| `{r.name}` | {r.seed} | {r.status} | – | – | – | {best} | {sus_txt} |")
    out.append("")
    if st is not None and st["tile_dist"]:
        out.append("Max-tile distribution (pooled, % of games): " + ", ".join(
            f"{t:,}: {p:.1f}%" for t, p in sorted(st["tile_dist"].items())) + ".")
        out.append("")
    if pr is not None:
        means = ", ".join(f"{m:,.0f}" for m in pr["per_seed_means"])
        out.append(f"Pass rule: per-seed means {means} → all > {pr['threshold']:,.0f}: "
                   f"{'yes' if pr['all_seeds_above'] else 'no'}; pooled mean {pr['pooled_mean']:,.0f}, "
                   f"95% CI {_ci(pr['pooled_ci95'])} → lower bound > {pr['threshold']:,.0f}: "
                   f"{'yes' if pr['ci_above'] else 'no'}. **Beats greedy: {'yes' if pr['passed'] else 'no'}.**")
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- CLI


def _default_name(runs: list[Run]) -> str:
    names = sorted({r.group for r in runs}) or ["empty"]
    name = "+".join(names)
    return name if len(name) <= 60 else f"{names[0]}+{len(names) - 1}more"


def _out_dir(args, runs) -> Path:
    return REPO_ROOT / "results" / "plots" / (args.name or _default_name(runs))


def make_report(runs, baselines, out_dir: Path, name: str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"curves": plot_curves(runs, out_dir / "curves.png"),
             "tiles": plot_tiles(runs, baselines, out_dir / "tiles.png"),
             "throughput": plot_throughput(runs, out_dir / "throughput.png")}
    md = out_dir / "summary.md"
    md.write_text(build_summary(runs, baselines, name))
    paths["summary"] = md
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m rl2048.plots", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("curves", "tiles", "throughput", "report"):
        sp = sub.add_parser(cmd)
        sp.add_argument("run_dirs", nargs="+", metavar="RUN_DIR")
        if cmd == "report":
            sp.add_argument("--out-dir", type=Path, help="default: results/plots/<name>/")
        else:
            sp.add_argument("--out", type=Path, help=f"default: results/plots/<name>/{cmd}.png")
        sp.add_argument("--name", help="report name (default: the group names)")
        sp.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES,
                        help="dir holding {random,greedy}/eval.json (default: results/baselines)")
    args = p.parse_args(argv)

    runs, found = collect_runs(args.run_dirs)
    baselines = load_baselines(args.baselines, found)
    if not runs:
        print("warning: no run directories found", file=sys.stderr)
    name = args.name or _default_name(runs)

    if args.cmd == "report":
        paths = make_report(runs, baselines, args.out_dir or _out_dir(args, runs), name)
        print_throughput(runs)
        for k, v in paths.items():
            print(f"{k:>10}: {v}")
        return 0
    out = args.out or _out_dir(args, runs) / f"{args.cmd}.png"
    if args.cmd == "curves":
        path = plot_curves(runs, out)
    elif args.cmd == "tiles":
        skipped = [r.name for r in runs if not r.eval]
        if skipped:
            print(f"note: no eval.json (skipped): {', '.join(skipped)}")
        path = plot_tiles(runs, baselines, out)
    else:
        path = plot_throughput(runs, out)
        print_throughput(runs)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
