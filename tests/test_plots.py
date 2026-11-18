"""Tests for rl2048.plots on synthetic run directories (no training, no env)."""

import json
import re
import zlib

import numpy as np
import pytest

from rl2048 import plots

TILE_VALUES = np.array([64, 128, 256, 512, 1024])


def _eval_json(rng, mean, run_name, n=200):
    scores = np.clip(rng.normal(mean, mean * 0.35, n), 200, None).round()
    max_tiles = TILE_VALUES[np.clip(np.searchsorted([1500, 2500, 4000, 7000], scores), 0, 4)]
    pct = {str(T): float((max_tiles >= T).mean() * 100) for T in (128, 256, 512, 1024, 2048)}
    vals, counts = np.unique(max_tiles, return_counts=True)
    return {"n_games": n, "mean": float(scores.mean()), "median": float(np.median(scores)),
            "std": float(scores.std()), "min": float(scores.min()), "max": float(scores.max()),
            "ci95": [float(scores.mean() - 100), float(scores.mean() + 100)],
            "max_tile_counts": {str(int(v)): int(c) for v, c in zip(vals, counts)},
            "pct_reached": pct, "split": "eval", "seed_start": 0, "scores": scores.tolist(),
            "max_tiles": max_tiles.tolist(), "invalid_action_rate": 0.0, "checkpoint_env_steps": 900_000,
            "run_name": run_name}


def _write_run(root, name, seed, final_val, eval_mean=None, n_val=10, truncate=False, status="done"):
    rng = np.random.default_rng(zlib.crc32(f"{name}-{seed}".encode()))
    d = root / f"{name}-s{seed}"
    (d / "checkpoints").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"config": {"name": name, "total_env_steps": 1_000_000},
                                               "seed": seed, "train_seed": 1_000_000 + 1000 * seed,
                                               "run_name": d.name}))
    (d / "status.json").write_text(json.dumps({"status": status, "updated_at": "2026-11-18T23:00:00"}))
    rows, t, best = [], 0.0, None
    for i in range(1, n_val + 1):
        steps = i * 100_000
        sps = 220 + 180 * np.exp(-i / 2) + rng.normal(0, 5)  # throttles toward ~220 steps/s
        for k in range(1, 5):  # train rows between val rows
            rows.append({"kind": "train", "env_steps": steps - 100_000 + k * 20_000,
                         "wall_time": t + k * 20_000 / sps, "loss": 0.1})
        t += 100_000 / sps
        v = 1000 + (final_val - 1000) * (1 - np.exp(-i / 3)) + rng.normal(0, 120)
        is_best = best is None or v > best["val_mean"]
        if is_best:
            best = {"env_steps": steps, "val_mean": float(v)}
        rows.append({"kind": "val", "env_steps": steps, "wall_time": t, "val_mean": float(v),
                     "val_median": float(v), "val_pct_512": 10.0, "steps_per_sec": float(sps),
                     "is_best": bool(is_best)})
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    if truncate:
        text += json.dumps({"kind": "val", "env_steps": 10**9, "wall_time": 1e9, "val_mean": 1})[:25]
    (d / "metrics.jsonl").write_text(text)
    (d / "checkpoints" / "best.json").write_text(json.dumps(best))
    if eval_mean is not None:
        (d / "eval.json").write_text(json.dumps(_eval_json(rng, eval_mean, d.name)))
    return d


def make_fake_results(root):
    """2 groups x 3 finished seeds, 1 running seed with a truncated metrics line, and baselines."""
    root.mkdir(parents=True, exist_ok=True)
    runs = []
    for s in range(3):
        runs.append(_write_run(root, "dqn-strong", s, final_val=4300 + 150 * s, eval_mean=4300 + 150 * s))
        runs.append(_write_run(root, "dqn-weak", s, final_val=2200 + 100 * s, eval_mean=2200 + 100 * s))
    runs.append(_write_run(root, "dqn-strong", 3, final_val=4000, n_val=5, truncate=True, status="running"))
    rng = np.random.default_rng(7)
    for b, m in (("greedy", 3085), ("random", 1087)):
        bd = root / "baselines" / b
        bd.mkdir(parents=True)
        (bd / "config.json").write_text(json.dumps({"config": {"name": b}, "seed": 0}))
        (bd / "eval.json").write_text(json.dumps(_eval_json(rng, m, b)))
    return runs


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    return root, make_fake_results(root)


def _png_ok(path):
    assert path.exists() and path.stat().st_size > 5_000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_truncated_metrics_line_is_skipped(fake):
    root, _ = fake
    run = plots.load_run(root / "dqn-strong-s3")
    assert run.bad_lines == 1
    assert len(run.val) == 5 and run.eval is None and run.status == "running"


def test_empty_and_missing_metrics_dont_crash(tmp_path):
    d = tmp_path / "empty-s0"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"config": {"name": "empty"}, "seed": 0}))
    (d / "metrics.jsonl").write_text("")
    for cmd in ("curves", "tiles", "throughput"):
        assert plots.main([cmd, str(d), "--out", str(tmp_path / f"{cmd}.png"), "--baselines", str(tmp_path)]) == 0
        _png_ok(tmp_path / f"{cmd}.png")
    assert plots.sustained_steps_per_sec(plots.load_run(d)) == (None, False)


@pytest.mark.parametrize("cmd", ["curves", "tiles", "throughput"])
def test_each_command_writes_png(fake, tmp_path, cmd, capsys):
    root, runs = fake
    out = tmp_path / f"{cmd}.png"
    assert plots.main([cmd, *map(str, runs), "--out", str(out), "--baselines", str(root / "baselines")]) == 0
    _png_ok(out)
    if cmd == "throughput":
        assert "dqn-strong-s3" in capsys.readouterr().out


def test_parent_dir_expands_and_baselines_are_not_groups(fake):
    root, runs = fake
    found, baselines = plots.collect_runs([root, root / "baselines"])
    assert len(found) == len(runs) and set(baselines) == {"greedy", "random"}
    assert {r.group for r in found} == {"dqn-strong", "dqn-weak"}


def test_small_multiples_and_heatmap_paths(tmp_path):
    runs = [_write_run(tmp_path, f"cfg{g}", 0, final_val=1500 + 300 * g, eval_mean=1500 + 300 * g)
            for g in range(9)]
    loaded, _ = plots.collect_runs(runs)
    _png_ok(plots.plot_curves(loaded, tmp_path / "c.png"))
    _png_ok(plots.plot_tiles(loaded, {}, tmp_path / "t.png"))
    _png_ok(plots.plot_throughput(loaded, tmp_path / "p.png"))


def test_sustained_rate_uses_last_hour(tmp_path):
    d = tmp_path / "r-s0"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"config": {"name": "r"}, "seed": 0}))
    # 400 steps/s for the first hour, then 200 steps/s for 1.5 h
    rows = [{"kind": "train", "env_steps": int(400 * t), "wall_time": t} for t in range(0, 3601, 600)]
    rows += [{"kind": "train", "env_steps": 1_440_000 + 200 * t, "wall_time": 3600 + t} for t in range(600, 5401, 600)]
    (d / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    sus, full = plots.sustained_steps_per_sec(plots.load_run(d))
    assert full and sus == pytest.approx(200.0)


def _row(md, label):
    line = next(l for l in md.splitlines() if l.startswith(f"| {label} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_report_numbers_and_verdict(fake, tmp_path):
    root, runs = fake
    out = tmp_path / "report"
    assert plots.main(["report", *map(str, runs), "--out-dir", str(out), "--baselines", str(root / "baselines"),
                       "--name", "test"]) == 0
    for f in ("curves.png", "tiles.png", "throughput.png"):
        _png_ok(out / f)
    md = (out / "summary.md").read_text()

    for group, verdict in (("dqn-strong", "**yes**"), ("dqn-weak", "no")):
        evals = [json.loads((root / f"{group}-s{s}" / "eval.json").read_text()) for s in range(3)]
        pooled = np.concatenate([e["scores"] for e in evals])
        tiles = np.concatenate([e["max_tiles"] for e in evals])
        row = _row(md, group)
        assert row[1] == ("3 of 4" if group == "dqn-strong" else "3")
        assert row[2] == f"{np.mean([np.mean(e['scores']) for e in evals]):,.0f}"
        assert row[3] == f"{np.median(pooled):,.0f}"
        lo, hi = map(lambda s: float(s.replace(",", "")), re.findall(r"[\d,]+", row[4]))
        assert lo < pooled.mean() < hi
        assert row[5] == f"{(tiles >= 512).mean() * 100:.1f}%"
        assert row[8] == verdict
        best = max(json.loads((root / f"{group}-s{s}" / "checkpoints" / "best.json").read_text())["val_mean"]
                   for s in range(4 if group == "dqn-strong" else 3))
        assert row[6] == f"{best:,.0f}"
        assert float(row[7].replace(",", "")) > 0

    assert "Beats greedy: yes" in md and "Beats greedy: no" in md
    assert "*greedy baseline*" in md and "*random baseline*" in md
    assert "`dqn-strong-s3` (status: running): no eval.json yet" in md
    assert "skipped 1 unparseable line" in md


def test_fallback_pass_rule_matches_plan(monkeypatch):
    monkeypatch.setattr(plots, "_evaluation", None)
    above = [np.full(200, 3200.0) + np.arange(200) % 7 for _ in range(3)]
    assert plots.pass_rule(above)["passed"]
    one_low = above[:2] + [np.full(200, 3000.0)]
    r = plots.pass_rule(one_low)
    assert not r["passed"] and not r["all_seeds_above"]
