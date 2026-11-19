"""N3 report: ranking score, paired tie test, and runs that stopped before the ranking checks."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("n3_report", ROOT / "scripts" / "n3_report.py")
n3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n3)


def _fake_run(tmp_path, name, per_check_scores, steps=tuple(650_000 * k for k in range(1, 9))):
    """A run dir whose metrics.jsonl has validation rows; per_check_scores[i] = 50 scores at step i."""
    d = tmp_path / name
    d.mkdir()
    rows = [json.dumps({"kind": "train", "env_steps": 5000})]
    for s, scores in zip(steps, per_check_scores):
        rows.append(json.dumps({"kind": "val", "env_steps": s, "val_mean": float(np.mean(scores)),
                                "val_scores": [int(v) for v in scores]}))
    (d / "metrics.jsonl").write_text("\n".join(rows) + '\n{"kind": "va')   # torn last line is skipped
    return d


def test_rank_steps_are_validation_checks():
    assert all(s % 650_000 == 0 for s in n3.RANK_STEPS)
    assert n3.RANK_STEPS == (3_900_000, 4_550_000, 5_200_000)


def test_score_is_mean_of_the_three_ranking_checks(tmp_path):
    # 8 checks (0.65M .. 5.2M); only checks 6, 7, 8 (3.9M, 4.55M, 5.2M) count, and a huge early check doesn't
    checks = [np.full(50, 9999)] + [np.full(50, 100)] * 4 + [np.full(50, 1000), np.full(50, 2000), np.full(50, 3000)]
    r = n3.score_run(_fake_run(tmp_path, "dqn-n3-lr1e-4-sync1k-g95-s0", checks))
    assert r["ranked"]
    assert r["score"] == pytest.approx(2000)
    assert r["check_means"] == [1000, 2000, 3000]
    assert r["best_val_mean"] == 9999                  # the old "best validation" rule is still reported
    assert r["steps_reached"] == 5_200_000


def test_run_that_stopped_short_is_not_ranked(tmp_path):
    checks = [np.full(50, 1000)] * 7                    # last check 4.55M: no 5.2M
    r = n3.score_run(_fake_run(tmp_path, "dqn-n3-lr3e-4-sync1k-g95-s0", checks))
    assert not r["ranked"]
    assert "5.2M" in r["reason"]


def test_paired_tie_and_clear_gap(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.integers(500, 6000, 50)                  # seed difficulty, shared by every config
    a = _fake_run(tmp_path, "dqn-n3-lr1e-4-sync1k-g95-s0", [base + 400] * 8)
    b = _fake_run(tmp_path, "dqn-n3-lr1e-4-sync1k-g99-s0", [base + 400 + rng.integers(-300, 300, 50)] * 8)
    c = _fake_run(tmp_path, "dqn-n3-lr1e-3-sync10k-g95-s0", [base] * 8)
    ranked = n3.rank([n3.score_run(d) for d in (c, b, a)])
    assert [r["rank"] for r in ranked] == [1, 2, 3]
    by = {r["run"]: r for r in ranked}
    assert by["dqn-n3-lr1e-3-sync10k-g95-s0"]["rank"] == 3
    assert by["dqn-n3-lr1e-3-sync10k-g95-s0"]["gap_to_leader"] == pytest.approx(
        ranked[0]["score"] - by["dqn-n3-lr1e-3-sync10k-g95-s0"]["score"])
    assert not by["dqn-n3-lr1e-3-sync10k-g95-s0"]["tied_with_leader"]   # 400 points on every seed: clear
    assert ranked[1]["tied_with_leader"]                                # noise-only difference: tie


def test_parse_name_and_label():
    assert n3.parse_name("dqn-n3-lr3e-4-sync10k-g99") == {"lr": "3e-4", "sync": "10k", "gamma": "0.99"}
    assert n3.label("dqn-n3-lr1e-3-sync1k-g95-s0") == "lr 1e-3 · sync 1k · γ 0.95"


def test_run_names_cover_the_sweep():
    names = n3.run_names(ROOT / "configs" / "batches" / "n3_sweep.json")
    assert len(names) == 12 and len(set(names)) == 12
    assert all(n.endswith("-s0") for n in names)
    for n in names:
        n3.parse_name(n)


def test_markdown_lists_unranked(tmp_path):
    full = _fake_run(tmp_path, "dqn-n3-lr1e-4-sync1k-g95-s0", [np.full(50, 3000)] * 8)
    short = _fake_run(tmp_path, "dqn-n3-lr1e-4-sync1k-g99-s0", [np.full(50, 3000)] * 5)
    res = [n3.score_run(full), n3.score_run(short)]
    md = n3.markdown(n3.rank(res), [r for r in res if not r["ranked"]], {"mean": 3100.0, "ci95": [2800.0, 3400.0]})
    assert "not ranked" in md and "dqn-n3-lr1e-4-sync1k-g99-s0" in md
    assert "Top 2 for N4: `dqn-n3-lr1e-4-sync1k-g95-s0`." in md
