"""Tests for the eval harness (rl2048/evaluation.py): bootstrap CIs, summaries, the pass rule, and play()."""

import json
from pathlib import Path

import numpy as np
import pytest

from rl2048 import evaluation as ev
from rl2048.baselines import evaluate, greedy_agent, random_agent


# ---------- bootstrap_ci ----------

def test_bootstrap_ci_covers_true_mean_most_of_the_time():
    # Skewed distribution (exponential, true mean 1000), like 2048 scores. A 95% CI should contain the true mean
    # in roughly 95% of independent samples (percentile bootstrap undercovers a little on skewed data).
    rng = np.random.default_rng(123)
    hits = 0
    n_trials = 200
    for k in range(n_trials):
        x = rng.exponential(1000.0, size=100)
        lo, hi = ev.bootstrap_ci(x, n_resamples=2000, rng_seed=k)
        hits += lo <= 1000.0 <= hi
    assert 0.88 <= hits / n_trials <= 0.99


def test_bootstrap_ci_contains_sample_mean_and_narrows_with_more_samples():
    rng = np.random.default_rng(0)
    small = rng.exponential(1000.0, size=100)
    big = rng.exponential(1000.0, size=2000)
    lo_s, hi_s = ev.bootstrap_ci(small)
    lo_b, hi_b = ev.bootstrap_ci(big)
    assert lo_s < small.mean() < hi_s
    assert lo_b < big.mean() < hi_b
    assert lo_b < 1000.0 < hi_b
    # Width scales like 1/sqrt(n): 20x the data -> about 4.5x narrower.
    assert (hi_s - lo_s) / (hi_b - lo_b) > 3


def test_bootstrap_ci_is_deterministic_and_plain_floats():
    x = np.random.default_rng(1).integers(500, 5000, size=600)
    a = ev.bootstrap_ci(x, rng_seed=7)
    b = ev.bootstrap_ci(x, rng_seed=7)
    c = ev.bootstrap_ci(x, rng_seed=8)
    assert a == b
    assert a != c
    assert all(type(v) is float for v in a)


def test_bootstrap_ci_constant_values():
    assert ev.bootstrap_ci([5, 5, 5, 5]) == (5.0, 5.0)


# ---------- summarize ----------

def test_summarize_hand_made_example():
    scores = [100, 200, 300, 400, 1000]
    tiles = [64, 128, 256, 256, 512]
    s = ev.summarize(scores, tiles)
    assert s["n_games"] == 5
    assert s["mean"] == 400.0
    assert s["median"] == 300.0
    assert s["min"] == 100.0 and s["max"] == 1000.0
    assert s["std"] == pytest.approx(np.std(scores, ddof=1))
    assert s["max_tile_counts"] == {"64": 1, "128": 1, "256": 2, "512": 1}
    # cumulative: % of games with max tile >= T
    assert s["pct_reached"] == {"128": 80.0, "256": 60.0, "512": 20.0, "1024": 0.0, "2048": 0.0}
    lo, hi = s["ci95"]
    assert lo <= 400.0 <= hi
    json.dumps(s)  # must be JSON-serialisable (no numpy types)


# ---------- pass_rule ----------

def _shifted(rng, mean, std, n=200):
    """Scores with exactly the given sample mean."""
    x = rng.normal(0.0, std, size=n)
    return x - x.mean() + mean


def test_pass_rule_all_pass():
    rng = np.random.default_rng(0)
    seeds = [_shifted(rng, 4000, 1000) for _ in range(3)]
    r = ev.pass_rule(seeds)
    assert r["passed"] is True
    assert r["all_seeds_above"] is True and r["ci_above"] is True
    assert r["threshold"] == ev.GREEDY_MEAN
    assert r["per_seed_means"] == pytest.approx([4000.0] * 3)
    assert r["pooled_mean"] == pytest.approx(4000.0)
    assert r["pooled_ci95"][0] > ev.GREEDY_MEAN
    assert "reason" not in r
    json.dumps(r)


def test_pass_rule_one_seed_below():
    rng = np.random.default_rng(0)
    seeds = [_shifted(rng, 4500, 500), _shifted(rng, 4500, 500), _shifted(rng, 3000, 500)]
    r = ev.pass_rule(seeds)
    assert r["ci_above"] is True          # pooled mean ~4000 is comfortably above...
    assert r["all_seeds_above"] is False  # ...but one trained agent isn't
    assert r["passed"] is False
    assert "seed" in r["reason"]


def test_pass_rule_ci_straddles_threshold():
    rng = np.random.default_rng(0)
    seeds = [_shifted(rng, ev.GREEDY_MEAN + 20, 1500) for _ in range(3)]
    r = ev.pass_rule(seeds)
    assert r["all_seeds_above"] is True
    lo, hi = r["pooled_ci95"]
    assert lo < ev.GREEDY_MEAN < hi
    assert r["ci_above"] is False
    assert r["passed"] is False
    assert "CI" in r["reason"]


def test_pass_rule_needs_three_seeds():
    rng = np.random.default_rng(0)
    seeds = [_shifted(rng, 5000, 500) for _ in range(2)]
    r = ev.pass_rule(seeds)
    assert r["passed"] is False
    assert r["n_seeds"] == 2
    assert "3" in r["reason"]
    assert r["all_seeds_above"] is True  # still computed, just not enough seeds
    assert ev.pass_rule([])["passed"] is False


def test_pass_rule_custom_threshold():
    seeds = [[1200, 1300, 1100, 1250] * 50 for _ in range(3)]
    assert ev.pass_rule(seeds, threshold=ev.RANDOM_MEAN)["passed"] is True
    assert ev.pass_rule(seeds)["passed"] is False


# ---------- play / evaluate_policy ----------

def test_play_matches_baselines_evaluate():
    scores, tiles = evaluate(greedy_agent, n_games=20, seed=0)
    out = ev.play(greedy_agent, seed_start=0, n_games=20)
    assert out["scores"].tolist() == scores.tolist()
    assert out["max_tiles"].tolist() == tiles.tolist()
    assert out["invalid_actions"] == 0  # greedy only plays legal moves
    assert out["moves"] > 0


def test_play_matches_for_random_agent_too():
    # random_agent draws from env.np_random, so this also checks the RNG is reseeded identically.
    scores, tiles = evaluate(random_agent, n_games=10, seed=5)
    out = ev.play(random_agent, seed_start=5, n_games=10)
    assert out["scores"].tolist() == scores.tolist()
    assert out["max_tiles"].tolist() == tiles.tolist()


def _illegal_when_possible(env, board):
    """Plays an illegal move whenever one exists, else the first legal one."""
    legal = env.legal_actions(board)
    illegal = [a for a in range(4) if a not in legal]
    return illegal[0] if illegal else legal[0]


def test_play_counts_invalid_actions():
    n_games = 5
    out = ev.play(_illegal_when_possible, seed_start=0, n_games=n_games)
    # Once an illegal move exists the board never changes again, so each game ends by truncation after exactly
    # max_invalid_streak (20) invalid moves in a row.
    assert out["invalid_actions"] == 20 * n_games
    assert out["moves"] >= out["invalid_actions"]


def test_evaluate_policy_val_split_is_json_ready():
    r = ev.evaluate_policy(_illegal_when_possible, "val")
    assert r["split"] == "val"
    assert r["seed_start"] == ev.VAL_SEED_START
    assert r["n_games"] == ev.VAL_N_GAMES == len(r["scores"]) == len(r["max_tiles"])
    assert r["invalid_action_rate"] == pytest.approx(r["invalid_actions"] / r["moves"])
    assert 0 < r["invalid_action_rate"] <= 1
    json.dumps(r)
    with pytest.raises(ValueError):
        ev.evaluate_policy(greedy_agent, "train")


def test_train_seed_base():
    assert ev.train_seed_base(0) == 1_000_000
    assert ev.train_seed_base(2) == 1_002_000


# ---------- CLI ----------

def _write_fake_runs(tmp_path):
    rng = np.random.default_rng(0)
    dirs = []
    for seed in range(3):
        scores = np.round(_shifted(rng, 4000, 800)).astype(int)
        tiles = np.full(len(scores), 256)
        e = ev.summarize(scores, tiles)
        e.update({"split": "eval", "seed_start": 0, "scores": scores.tolist(), "max_tiles": tiles.tolist(),
                  "invalid_action_rate": 0.0, "checkpoint_env_steps": 1000, "run_name": f"fake-s{seed}"})
        d = tmp_path / f"fake-s{seed}"
        d.mkdir()
        (d / "eval.json").write_text(json.dumps(e))
        (d / "config.json").write_text(json.dumps({"config": {"name": "fake"}, "seed": seed,
                                                   "train_seed": ev.train_seed_base(seed)}))
        dirs.append(str(d))
    return dirs


def test_compare_cli_reads_eval_json(tmp_path, capsys):
    dirs = _write_fake_runs(tmp_path)
    verdict = ev.main(["compare", *dirs])
    out = capsys.readouterr().out
    assert verdict["passed"] is True
    assert "fake-s2" in out and "PASSED: True" in out


def test_compare_refuses_invalid_comparisons(tmp_path, capsys):
    dirs = _write_fake_runs(tmp_path)

    # the same agent three times is not three independent agents
    v = ev.main(["compare", dirs[0], dirs[0], dirs[0]])
    assert v["passed"] is False and "more than once" in v["reason"]

    # a copy of one run under another name: same training seed
    import shutil
    shutil.copytree(dirs[0], tmp_path / "copy")
    v = ev.main(["compare", dirs[0], dirs[1], str(tmp_path / "copy")])
    assert v["passed"] is False and "training seeds repeat" in v["reason"]

    # mixed configs
    cfg = json.loads((Path(dirs[2]) / "config.json").read_text())
    (Path(dirs[2]) / "config.json").write_text(json.dumps({**cfg, "config": {"name": "other"}}))
    v = ev.main(["compare", *dirs])
    assert v["passed"] is False and "different configs" in v["reason"]
    (Path(dirs[2]) / "config.json").write_text(json.dumps(cfg))

    # too few games, or the validation split
    e = json.loads((Path(dirs[1]) / "eval.json").read_text())
    (Path(dirs[1]) / "eval.json").write_text(json.dumps({**e, "scores": e["scores"][:1]}))
    v = ev.main(["compare", *dirs])
    assert v["passed"] is False and "not a full eval-split result" in v["reason"]
    (Path(dirs[1]) / "eval.json").write_text(json.dumps({**e, "split": "val"}))
    assert ev.main(["compare", *dirs])["passed"] is False
    capsys.readouterr()
