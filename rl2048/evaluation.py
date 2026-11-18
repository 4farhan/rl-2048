"""Evaluation harness: play a policy on fixed seeds, summarise, bootstrap CIs, and the PLAN.md §2 pass rule.

CLI:
    python -m rl2048.evaluation baselines                 # score random + greedy, write results/baselines/
    python -m rl2048.evaluation compare RUN_DIR [...]     # per-run table + pass-rule verdict

Seed protocol (PLAN.md §4):
    0-199                    final evaluation only, never used for any choice
    100,000-100,049          validation: learning curves and checkpoint selection
    1,000,000 + 1000*seed    training games for training seed `seed`

A policy has the same signature as the baseline agents: policy(env, board) -> action (0..3).
Everything returned here is plain Python (floats, ints, lists, dicts) so it can go straight into json.dump.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rl2048.env import Game2048Env

EVAL_SEED_START = 0
EVAL_N_GAMES = 200
VAL_SEED_START = 100_000
VAL_N_GAMES = 50
TRAIN_SEED_START = 1_000_000
GREEDY_MEAN = 3085.0
RANDOM_MEAN = 1087.0
TILES_REPORTED = (128, 256, 512, 1024, 2048)
MIN_SEEDS = 3

SPLITS = {
    "eval": (EVAL_SEED_START, EVAL_N_GAMES),
    "val": (VAL_SEED_START, VAL_N_GAMES),
}


def train_seed_base(seed: int) -> int:
    """First game seed of training seed `seed`'s block (games use base ... base + 999, then wrap or extend)."""
    return TRAIN_SEED_START + 1000 * int(seed)


def play(policy, seed_start: int, n_games: int) -> dict:
    """Play `n_games` games, game i reset with seed `seed_start + i`.

    The loop is the same as `baselines.evaluate` (one fresh Game2048Env, reset(seed=...) per game), so the same
    policy on the same seeds gives exactly the same scores. On top of that it counts invalid actions: a step is
    invalid when the board doesn't change (a valid move always changes the board and spawns a tile).
    """
    env = Game2048Env()
    scores, max_tiles = [], []
    invalid, moves = 0, 0
    for i in range(n_games):
        board, info = env.reset(seed=seed_start + i)
        done = False
        while not done:
            prev = board
            board, _, terminated, truncated, info = env.step(policy(env, board))
            moves += 1
            if np.array_equal(prev, board):
                invalid += 1
            done = terminated or truncated
        scores.append(info["score"])
        max_tiles.append(info["max_tile"])
    return {
        "scores": np.array(scores, dtype=np.int64),
        "max_tiles": np.array(max_tiles, dtype=np.int64),
        "invalid_actions": int(invalid),
        "moves": int(moves),
    }


def bootstrap_ci(values, n_resamples=10_000, confidence=0.95, rng_seed=0) -> tuple:
    """Percentile bootstrap confidence interval for the mean of `values`.

    How it works: pretend the games we played are the whole population, draw a new sample of the same size from
    them *with replacement*, and compute its mean; repeat that `n_resamples` times. The spread of those resampled
    means shows how much the mean would wobble if we played a different set of games, and the 2.5th and 97.5th
    percentiles of them are the 95% CI. No normality assumption is needed, which matters because 2048 scores are
    skewed and lumpy (they cluster by max tile reached). This "bootstrap" is a statistics method and has nothing
    to do with "bootstrapping" in TD learning (updating a value estimate from another value estimate).

    Caveat: a CI over pooled games (e.g. 600 games from 3 trained agents) only captures game-to-game noise, not
    training-seed noise: one lucky agent could pull the pooled CI up. That's why `pass_rule` also requires every
    training seed's mean to be above the threshold on its own.

    Deterministic for a given `rng_seed`. Resamples are drawn in chunks so memory stays small (~1M indices at a
    time) even for 10,000 resamples of 600 games.
    """
    x = np.asarray(values, dtype=np.float64).ravel()
    n = len(x)
    if n == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = np.random.default_rng(rng_seed)
    chunk = max(1, 1_000_000 // n)
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = x[idx].mean(axis=1)
    alpha = 1.0 - confidence
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarize(scores, max_tiles) -> dict:
    """Mean, median, std (sample, ddof=1), min, max, 95% bootstrap CI of the mean, and max-tile distribution.

    `max_tile_counts` counts each observed max tile exactly; `pct_reached[T]` is cumulative: the % of games whose
    max tile is >= T.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    t = np.asarray(max_tiles, dtype=np.int64).ravel()
    if len(s) != len(t):
        raise ValueError(f"{len(s)} scores but {len(t)} max tiles")
    if len(s) == 0:
        raise ValueError("summarize needs at least one game")
    values, counts = np.unique(t, return_counts=True)
    return {
        "n_games": int(len(s)),
        "mean": float(s.mean()),
        "median": float(np.median(s)),
        "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        "min": float(s.min()),
        "max": float(s.max()),
        "ci95": list(bootstrap_ci(s)),
        "max_tile_counts": {str(int(v)): int(c) for v, c in zip(values, counts)},
        "pct_reached": {str(T): float(100.0 * np.mean(t >= T)) for T in TILES_REPORTED},
    }


def evaluate_policy(policy, split: str = "eval") -> dict:
    """Play the split's fixed seeds and summarise. split="eval": seeds 0-199; split="val": seeds 100,000-100,049."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}, got {split!r}")
    seed_start, n_games = SPLITS[split]
    out = play(policy, seed_start, n_games)
    summary = summarize(out["scores"], out["max_tiles"])
    summary.update({
        "split": split,
        "seed_start": seed_start,
        "scores": [int(v) for v in out["scores"]],
        "max_tiles": [int(v) for v in out["max_tiles"]],
        "invalid_actions": out["invalid_actions"],
        "moves": out["moves"],
        "invalid_action_rate": out["invalid_actions"] / out["moves"] if out["moves"] else 0.0,
    })
    return summary


def pass_rule(per_seed_scores: list, threshold: float = GREEDY_MEAN) -> dict:
    """PLAN.md §2: does an approach beat `threshold` (default: greedy's mean)?

    `per_seed_scores` is one list/array of eval scores per independently trained agent. Passes only if
      1. every agent's own mean is > threshold (guards against one lucky training seed), and
      2. the 95% bootstrap CI of the pooled mean (all games together) lies entirely above threshold.
    Needs at least 3 training seeds; with fewer it returns passed=False and a "reason" instead of raising.
    """
    seeds = [np.asarray(s, dtype=np.float64).ravel() for s in per_seed_scores]
    result = {
        "passed": False,
        "threshold": float(threshold),
        "n_seeds": len(seeds),
        "per_seed_means": [float(s.mean()) for s in seeds if len(s)],
        "all_seeds_above": None,
        "pooled_mean": None,
        "pooled_ci95": None,
        "ci_above": None,
    }
    if any(len(s) == 0 for s in seeds):
        result["reason"] = "at least one seed has no scores"
        return result
    if seeds:
        pooled = np.concatenate(seeds)
        lo, hi = bootstrap_ci(pooled)
        result["all_seeds_above"] = bool(all(m > threshold for m in result["per_seed_means"]))
        result["pooled_mean"] = float(pooled.mean())
        result["pooled_ci95"] = [lo, hi]
        result["ci_above"] = bool(lo > threshold)
    if len(seeds) < MIN_SEEDS:
        result["reason"] = f"need at least {MIN_SEEDS} training seeds, got {len(seeds)}"
        return result
    result["passed"] = bool(result["all_seeds_above"] and result["ci_above"])
    if not result["passed"]:
        why = []
        if not result["all_seeds_above"]:
            why.append("not every seed's mean is above the threshold")
        if not result["ci_above"]:
            why.append("pooled 95% CI lower bound is not above the threshold")
        result["reason"] = "; ".join(why)
    return result


# ---------------------------------------------------------------- CLI


def _fmt_row(name, s):
    pct = s.get("pct_reached", {})
    lo, hi = s["ci95"]
    return (f"{name:<28} {s['n_games']:>5} {s['mean']:>8.0f} {s['median']:>8.0f}  [{lo:>6.0f}, {hi:>6.0f}]"
            + "".join(f" {pct.get(str(T), 0.0):>6.1f}" for T in TILES_REPORTED))


def _header():
    return (f"{'run':<28} {'games':>5} {'mean':>8} {'median':>8}  {'95% CI of mean':<16}"
            + "".join(f" {'>=' + str(T):>6}" for T in TILES_REPORTED))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def cmd_baselines(results_dir: Path) -> dict:
    from rl2048.baselines import greedy_agent, random_agent

    out = {}
    print(_header())
    for name, agent in [("random", random_agent), ("greedy", greedy_agent)]:
        ev = evaluate_policy(agent, "eval")
        ev["checkpoint_env_steps"] = None
        ev["run_name"] = name
        run_dir = results_dir / "baselines" / name
        _write_json(run_dir / "eval.json", ev)
        _write_json(run_dir / "config.json", {"config": {"name": name}, "seed": 0})
        print(_fmt_row(name, ev))
        out[name] = ev
    print(f"\nwrote {results_dir / 'baselines'}/{{random,greedy}}/{{eval,config}}.json")
    print("columns >=T: % of games whose max tile reached at least T")
    return out


def comparison_problems(evals) -> list:
    """Why a list of (run_dir, eval.json) can't get a formal PLAN.md §2 verdict; empty if it can.

    The pass rule assumes independently trained agents of one config (distinct training seeds), each scored once
    on the full eval set (seeds 0-199). Repeated runs, partial or non-eval splits, or mixed configs break that.
    """
    problems = []
    for d, ev in evals:
        if ev.get("split") != "eval" or ev.get("seed_start") != EVAL_SEED_START or len(ev.get("scores", [])) != EVAL_N_GAMES:
            problems.append(f"{d.name}: not a full eval-split result (split {ev.get('split')!r}, "
                            f"{len(ev.get('scores', []))} games; need {EVAL_N_GAMES} from seed {EVAL_SEED_START})")
    if len({d.resolve() for d, _ in evals}) != len(evals):
        problems.append("the same run directory is listed more than once")
    docs = [(d, json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else None) for d, _ in evals]
    missing = [d.name for d, doc in docs if doc is None]
    if missing:
        problems.append(f"no config.json in {', '.join(missing)}: can't check the agents are independent runs of one config")
    else:
        cfgs = [doc["config"] for _, doc in docs]
        if any(c != cfgs[0] for c in cfgs[1:]):
            problems.append("the runs use different configs; the pass rule compares seeds of ONE config")
        seeds = [doc.get("train_seed", doc.get("seed")) for _, doc in docs]
        if len(set(seeds)) != len(seeds):
            problems.append(f"training seeds repeat ({seeds}); the agents must be trained independently")
    return problems


def cmd_compare(run_dirs, threshold: float) -> dict:
    evals = []
    for d in run_dirs:
        path = Path(d) / "eval.json"
        if not path.exists():
            print(f"missing {path}", file=sys.stderr)
            continue
        evals.append((Path(d), json.loads(path.read_text())))
    if not evals:
        print("no eval.json files found", file=sys.stderr)
        return {}
    print(_header())
    for d, ev in evals:
        print(_fmt_row(ev.get("run_name") or d.name, ev))
    verdict = pass_rule([ev["scores"] for _, ev in evals], threshold=threshold)
    problems = comparison_problems(evals)
    if problems:
        verdict["passed"] = False
        verdict["invalid_comparison"] = problems
        verdict["reason"] = "invalid comparison: " + "; ".join(problems)
    print(f"\npass rule (PLAN.md §2), threshold {verdict['threshold']:.0f}, {verdict['n_seeds']} seed(s):")
    print("  per-seed means: " + ", ".join(f"{m:.0f}" for m in verdict["per_seed_means"])
          + f"  -> all above: {verdict['all_seeds_above']}")
    if verdict["pooled_ci95"] is not None:
        lo, hi = verdict["pooled_ci95"]
        print(f"  pooled mean {verdict['pooled_mean']:.0f}, 95% CI [{lo:.0f}, {hi:.0f}]"
              f"  -> CI above: {verdict['ci_above']}")
    print(f"  PASSED: {verdict['passed']}" + (f"  ({verdict['reason']})" if "reason" in verdict else ""))
    return verdict


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rl2048.evaluation", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_base = sub.add_parser("baselines", help="evaluate random + greedy on the eval seeds")
    p_base.add_argument("--results-dir", default="results", type=Path)
    p_cmp = sub.add_parser("compare", help="summarise run dirs (one per training seed) and apply the pass rule")
    p_cmp.add_argument("run_dirs", nargs="+")
    p_cmp.add_argument("--threshold", type=float, default=GREEDY_MEAN)
    args = parser.parse_args(argv)
    if args.cmd == "baselines":
        return cmd_baselines(args.results_dir)
    return cmd_compare(args.run_dirs, args.threshold)


if __name__ == "__main__":
    main()
