"""Tests for rl2048/runner.py and scripts/launch_batch.py, using a tiny fake algo module (no real training).

The fake's validation "score" is just a number baked into its policy, and rl2048.evaluation.evaluate_policy is
replaced by a fake that returns it, so a whole run takes milliseconds plus the torch import.
"""

import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import pytest

import rl2048.evaluation as evaluation
from rl2048 import runner

REPO_ROOT = Path(__file__).resolve().parent.parent
FAKE_NAME = "fake_algo_rl2048"

FAKE_SRC = textwrap.dedent('''
    import os, signal, time
    from pathlib import Path

    CHECKPOINT_NAME = "best.txt"

    class FakePolicy:
        def __init__(self, score):
            self.score = float(score)
        def __call__(self, env, board):
            return 0

    def fake_evaluate_policy(policy, split="eval"):
        n = 50 if split == "val" else 200
        m = policy.score
        return {"n_games": n, "mean": m, "median": m - 10, "std": 0.0, "min": m, "max": m, "ci95": [m - 5, m + 5],
                "max_tile_counts": {"256": n},
                "pct_reached": {"128": 100.0, "256": 100.0, "512": 12.5 if split == "eval" else 2.0,
                                "1024": 0.0, "2048": 0.0},
                "split": split, "seed_start": 0 if split == "eval" else 100_000,
                "scores": [int(m)] * n, "max_tiles": [256] * n, "invalid_action_rate": 0.0}

    if os.environ.get("FAKE_ALGO_PATCH_EVAL") == "1":  # subprocess runs: swap in the fake evaluator
        import rl2048.evaluation as _ev
        _ev.evaluate_policy = fake_evaluate_policy

    def train(ctx):
        hp = ctx.config["hparams"]
        assert ctx.train_seed == 1_000_000 + 1000 * ctx.seed
        if hp.get("ignore_sigterm"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(hp.get("sleep_before", 0))
        steps = 0
        for i, v in enumerate(hp["val_means"]):
            steps += 100
            ctx.log(steps, loss=1.0 / (i + 1), episode_score=float(v))
            ctx.validate(FakePolicy(v), steps, lambda p, v=v: Path(p).write_text(str(v)))
            if i == 0:
                time.sleep(hp.get("sleep_after_first_val", 0))
        if hp.get("fail"):
            raise ValueError("boom from fake train")

    def load_policy(path):
        return FakePolicy(float(Path(path).read_text()))
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Writes the fake algo module, puts it on sys.path / PYTHONPATH, points results at tmp_path."""
    mod_dir = tmp_path / "fakemods"
    mod_dir.mkdir()
    (mod_dir / f"{FAKE_NAME}.py").write_text(FAKE_SRC)
    monkeypatch.syspath_prepend(str(mod_dir))
    sys.modules.pop(FAKE_NAME, None)
    mod = importlib.import_module(FAKE_NAME)
    monkeypatch.setattr(evaluation, "evaluate_policy", mod.fake_evaluate_policy)
    results = tmp_path / "results"
    monkeypatch.setenv("RL2048_RESULTS_DIR", str(results))
    monkeypatch.setenv("PYTHONPATH", str(mod_dir))
    monkeypatch.setenv("FAKE_ALGO_PATCH_EVAL", "1")
    monkeypatch.setenv("RL2048_NO_CAFFEINATE", "1")
    yield {"mod": mod, "results": results, "tmp": tmp_path}
    sys.modules.pop(FAKE_NAME, None)


def make_config(name, **hparams):
    return {"name": name, "algo_module": FAKE_NAME, "total_env_steps": 300, "reward_scale": 0.01,
            "hparams": {"val_means": [100, 300, 200], **hparams}, "notes": "test"}


def read_rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


def load_launcher():
    spec = importlib.util.spec_from_file_location("launch_batch", REPO_ROOT / "scripts" / "launch_batch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- runner

def test_run_end_to_end_keeps_best_checkpoint(fake):
    run_dir = runner.run(make_config("fake"), seed=1)
    assert run_dir == fake["results"] / "fake-s1"
    for f in ("config.json", "meta.json", "status.json", "metrics.jsonl", "eval.json", "checkpoints/best.txt",
              "checkpoints/best.json"):
        assert (run_dir / f).exists(), f

    cfg = json.loads((run_dir / "config.json").read_text())
    assert cfg["seed"] == 1 and cfg["train_seed"] == 1_001_000 and cfg["run_name"] == "fake-s1"
    assert cfg["config"]["name"] == "fake"
    meta = json.loads((run_dir / "meta.json").read_text())
    assert {"git_commit", "git_dirty", "started_at", "python", "torch", "threads"} <= meta.keys()
    assert json.loads((run_dir / "status.json").read_text())["status"] == "done"

    rows = read_rows(run_dir)
    assert all({"kind", "env_steps", "wall_time"} <= r.keys() for r in rows)
    val = [r for r in rows if r["kind"] == "val"]
    assert [r["is_best"] for r in val] == [True, True, False]  # 100, 300, 200
    assert [r["val_mean"] for r in val] == [100, 300, 200]
    assert all("steps_per_sec" in r and "val_median" in r and "val_pct_512" in r for r in val)
    assert len([r for r in rows if r["kind"] == "train"]) == 3

    # the checkpoint on disk is the 300 one (2nd validation, 200 env steps), and eval.json scored it
    assert (run_dir / "checkpoints" / "best.txt").read_text() == "300"
    assert json.loads((run_dir / "checkpoints" / "best.json").read_text()) == {"env_steps": 200, "val_mean": 300}
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["mean"] == 300 and ev["split"] == "eval" and ev["n_games"] == 200
    assert ev["checkpoint_env_steps"] == 200 and ev["run_name"] == "fake-s1"


def test_refuses_to_overwrite_unless_forced(fake):
    cfg = make_config("fake")
    runner.run(cfg, seed=0)
    with pytest.raises(runner.RunExistsError):
        runner.run(cfg, seed=0)
    path = fake["tmp"] / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert runner.main(["--config", str(path), "--seed", "0"]) == runner.EXIT_EXISTS
    cfg2 = make_config("fake", val_means=[50])
    run_dir = runner.run(cfg2, seed=0, force=True)
    assert json.loads((run_dir / "eval.json").read_text())["mean"] == 50
    assert len(read_rows(run_dir)) == 2  # old metrics were cleared, not appended to


def test_no_checkpoint_fails_loudly(fake):
    with pytest.raises(runner.NoCheckpointError):
        runner.run(make_config("nockpt", val_means=[]), seed=0)
    st = json.loads((fake["results"] / "nockpt-s0" / "status.json").read_text())
    assert st["status"] == "failed" and "no best checkpoint" in st["error"]
    assert not (fake["results"] / "nockpt-s0" / "eval.json").exists()


def test_exception_sets_failed_with_traceback(fake, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(make_config("bad", fail=True)))
    assert runner.main(["--config", str(path), "--seed", "0", "--run-name", "badrun"]) == runner.EXIT_FAILED
    st = json.loads((fake["results"] / "badrun" / "status.json").read_text())
    assert st["status"] == "failed" and "Traceback" in st["error"] and "boom from fake train" in st["error"]


def test_eval_only(fake):
    run_dir = runner.run(make_config("fake"), seed=2)
    (run_dir / "eval.json").unlink()
    runner.set_status(run_dir, "timeout")
    assert runner.main(["--eval-only", str(run_dir)]) == 0
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["mean"] == 300 and ev["checkpoint_env_steps"] == 200 and ev["run_name"] == "fake-s2"
    st = json.loads((run_dir / "status.json").read_text())
    assert st["status"] == "timeout" and st["evaluated"] is True

    # scored once: a second --eval-only refuses unless --force
    assert runner.main(["--eval-only", str(run_dir)]) == runner.EXIT_EXISTS
    assert runner.main(["--eval-only", str(run_dir), "--force"]) == 0

    import shutil
    shutil.rmtree(run_dir / "checkpoints")
    (run_dir / "eval.json").unlink()
    assert runner.main(["--eval-only", str(run_dir)]) == runner.EXIT_NO_CHECKPOINT


def test_sweep_run_holds_out_the_eval_seeds(fake):
    """final_eval false (N3 sweep): no eval.json, val_only.json marks the run finished (PLAN.md §4)."""
    cfg = {**make_config("sweep"), "final_eval": False}
    run_dir = runner.run(cfg, seed=0)
    assert not (run_dir / "eval.json").exists()
    vo = json.loads((run_dir / runner.VAL_ONLY_NAME).read_text())
    assert vo["held_out"] is True and vo["checkpoint_val_mean"] == 300 and vo["checkpoint_env_steps"] == 200
    assert runner.finished_marker(run_dir).name == runner.VAL_ONLY_NAME
    with pytest.raises(runner.RunExistsError):
        runner.run(cfg, seed=0)

    # after a timeout, --eval-only also holds out ...
    (run_dir / runner.VAL_ONLY_NAME).unlink()
    runner.set_status(run_dir, "timeout")
    assert runner.main(["--eval-only", str(run_dir)]) == 0
    assert (run_dir / runner.VAL_ONLY_NAME).exists() and not (run_dir / "eval.json").exists()
    # ... unless the eval is asked for explicitly; eval.json then records that it was forced
    assert runner.main(["--eval-only", str(run_dir), "--force-eval"]) == 0
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["mean"] == 300 and ev["forced_eval_of_sweep_run"] is True
    # validation rows keep per-game scores, so checkpoints can be compared game by game
    val_rows = [r for r in read_rows(run_dir) if r["kind"] == "val"]
    assert all(len(r["val_scores"]) == 50 for r in val_rows)


def test_launcher_summary_marks_held_out_runs(fake, tmp_path, capsys):
    launcher = load_launcher()
    cfg_path = tmp_path / "sweep.json"
    cfg_path.write_text(json.dumps({**make_config("sweepcfg"), "final_eval": False}))
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps({"name": "sweep-test", "parallel": 2, "timeout_hours": 1.0,
                                 "jobs": [{"config": str(cfg_path), "seeds": [0, 1]}]}))
    assert launcher.main([str(batch)]) == 0
    md = next((fake["results"] / "batches").glob("sweep-test-*/summary.md")).read_text()
    assert md.count("| held out |") == 2 and "| done |" in md
    capsys.readouterr()
    assert launcher.main([str(batch)]) == 0                      # relaunch: both already finished
    assert capsys.readouterr().out.count("SKIP (already finished)") == 2

    # a forced eval replaces "held out" in the summary
    assert runner.main(["--eval-only", str(fake["results"] / "sweepcfg-s0"), "--force-eval"]) == 0
    jobs = launcher.build_jobs(json.loads(batch.read_text()))
    rows = {r["run_name"]: r for r in map(launcher.job_row, jobs)}
    assert rows["sweepcfg-s0"]["eval_held_out"] is False and rows["sweepcfg-s0"]["eval_mean"] == 300
    assert rows["sweepcfg-s1"]["eval_held_out"] is True


def test_launcher_refuses_stale_or_live_run_dirs(fake, tmp_path, capsys):
    launcher = load_launcher()
    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(json.dumps(make_config("stale")))
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps({"name": "stale-test", "parallel": 1, "jobs": [{"config": str(cfg_path), "seeds": [0]}]}))
    assert launcher.main([str(batch)]) == 0

    # the config changed under the same name: the finished run would be silently reused
    cfg_path.write_text(json.dumps(make_config("stale", val_means=[1, 2])))
    assert launcher.main([str(batch), "--dry-run"]) == 2
    assert "different config" in capsys.readouterr().err

    # an unfinished run whose runner is still alive (here: this test process) would be raced
    import os
    cfg_path.write_text(json.dumps(make_config("stale")))
    run_dir = fake["results"] / "stale-s0"
    (run_dir / "eval.json").unlink()
    runner.set_status(run_dir, "running")
    meta = json.loads((run_dir / "meta.json").read_text())
    (run_dir / "meta.json").write_text(json.dumps({**meta, "pid": os.getpid()}))
    assert launcher.main([str(batch), "--dry-run"]) == 2
    assert "still being written" in capsys.readouterr().err


# ---------------------------------------------------------------- launcher

def test_sustained_steps_per_sec():
    lb = load_launcher()
    # 2 h run, a row every 10 min: 100 steps/s for the first hour, then 40 steps/s
    rows = []
    for t in range(0, 7201, 600):
        steps = 100 * t if t <= 3600 else 360_000 + 40 * (t - 3600)
        rows.append({"kind": "train", "env_steps": steps, "wall_time": float(t)})
    out = lb.sustained_steps_per_sec(rows)
    assert out["window"] == "last 60 min" and out["window_s"] == 3600
    assert out["steps_per_sec"] == pytest.approx(40.0)

    # anchor = latest row at or before (end - 1 h): rows at 0 and 4000 s, end at 5000 s -> anchor 0
    out = lb.sustained_steps_per_sec([{"env_steps": 0, "wall_time": 0.0}, {"env_steps": 400, "wall_time": 4000.0},
                                      {"env_steps": 1000, "wall_time": 5000.0}])
    assert out["window"] == "last 60 min" and out["steps_per_sec"] == pytest.approx(1000 / 5000)

    # shorter than an hour: whole run, measured from the run start (0 s, 0 steps)
    out = lb.sustained_steps_per_sec([{"env_steps": 500, "wall_time": 10.0}, {"env_steps": 3000, "wall_time": 30.0}])
    assert out["window"] == "whole run" and out["steps_per_sec"] == pytest.approx(100.0)
    assert lb.sustained_steps_per_sec([])["steps_per_sec"] is None


def test_n1_batch_file():
    batch = json.loads((REPO_ROOT / "configs" / "batches" / "n1_ppo.json").read_text())
    assert batch == {"name": "n1-ppo", "parallel": 4, "timeout_hours": 2.0,
                     "jobs": [{"config": "configs/ppo_sanity.json", "seeds": [0, 1, 2]}]}


def test_launcher_runs_jobs_and_handles_timeouts(fake, tmp_path, capsys):
    lb = load_launcher()
    cfgs = {
        "fast": make_config("fast"),
        "slow": make_config("slow", val_means=[500, 900], sleep_after_first_val=60),
        "nockpt": make_config("nockpt", sleep_before=60),
        "stubborn": make_config("stubborn", val_means=[700, 900], sleep_after_first_val=60, ignore_sigterm=True),
    }
    for name, cfg in cfgs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(cfg))
    cap = 0.001  # 3.6 s
    batch = {"name": "testbatch", "parallel": 2, "timeout_hours": 0.05, "jobs": [
        {"config": str(tmp_path / "fast.json"), "seeds": [0, 1]},
        {"config": str(tmp_path / "slow.json"), "seeds": [0], "timeout_hours": cap},
        {"config": str(tmp_path / "stubborn.json"), "seeds": [0], "timeout_hours": cap},
        {"config": str(tmp_path / "nockpt.json"), "seeds": [0], "timeout_hours": cap},
    ]}
    bpath = tmp_path / "batch.json"
    bpath.write_text(json.dumps(batch))

    assert lb.main([str(bpath), "--dry-run"]) == 0
    assert "fast-s1" in capsys.readouterr().out
    assert not (fake["results"] / "batches").exists()

    # nockpt-s0 fails, so the batch completes but exits 1 (a failed run must not look like success)
    assert lb.main([str(bpath), "--kill-grace-s", "0.5", "--poll-s", "0.05"]) == 1
    out = capsys.readouterr().out
    assert "LID OPEN" in out and "1 run(s) failed: nockpt-s0" in out

    res = fake["results"]
    (batch_dir,) = (res / "batches").iterdir()
    assert batch_dir.name.startswith("testbatch-")
    summary = json.loads((batch_dir / "summary.json").read_text())
    runs = {r["run_name"]: r for r in summary["runs"]}
    assert summary["complete"] is True
    md = (batch_dir / "summary.md").read_text()
    assert "fast-s0" in md and "timeout+evaluated" in md and "**1 failed**" in md

    for n in ("fast-s0", "fast-s1"):
        r = runs[n]
        assert r["outcome"] == "done" and r["status"] == "done"
        assert r["eval_mean"] == 300 and r["eval_median"] == 290 and r["eval_ci95"] == [295, 305]
        assert r["eval_pct_512"] == 12.5 and r["val_best_mean"] == 300 and r["last_env_steps"] == 300
        assert r["sustained_window"] == "whole run" and r["sustained_steps_per_sec"] > 0
        assert "===== launcher: start" in (res / n / "train.log").read_text()

    # SIGTERM -> runner writes "timeout" -> eval-only scores the best checkpoint so far (500 at 100 steps)
    r = runs["slow-s0"]
    assert r["outcome"] == "timeout+evaluated" and r["status"] == "timeout"
    assert r["eval_mean"] == 500 and r["checkpoint_env_steps"] == 100
    assert "SIGTERM" in json.loads((res / "slow-s0" / "status.json").read_text())["error"]

    # ignores SIGTERM -> SIGKILL after the grace period -> launcher marks timeout -> eval-only still works
    r = runs["stubborn-s0"]
    assert r["outcome"] == "timeout+evaluated" and r["status"] == "timeout" and r["eval_mean"] == 700
    assert "SIGKILL" in json.loads((res / "stubborn-s0" / "status.json").read_text())["error"]

    # timed out before the first validation: nothing to evaluate, recorded as such
    r = runs["nockpt-s0"]
    assert r["outcome"] == "timeout-no-checkpoint" and r["eval_mean"] is None
    assert not (res / "nockpt-s0" / "eval.json").exists()

    # relaunch: everything with eval.json is skipped; only the no-checkpoint run is retried
    assert lb.main([str(bpath), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("SKIP (already finished)") == 4
    assert "nockpt-s0" in out and "run, cap" in out


def test_launcher_runs_from_a_launch_time_config_snapshot(fake, tmp_path, capsys):
    """N3 lost a config to an editor mid-batch (emptied to 0 bytes): runs must use the launch-time copy."""
    lb = load_launcher()
    cfg_path = tmp_path / "snap.json"
    cfg_path.write_text(json.dumps(make_config("snap")))
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps({"name": "snap-test", "parallel": 1,
                                 "jobs": [{"config": str(cfg_path), "seeds": [0, 1]}]}))
    jobs = lb.build_jobs(json.loads(batch.read_text()))
    batch_dir = tmp_path / "bdir"
    batch_dir.mkdir()
    lb.snapshot_configs(jobs, batch_dir)
    snap = batch_dir / "configs" / "snap.json"
    assert json.loads(snap.read_text()) == make_config("snap")
    assert all(j.run_config_path == snap for j in jobs)

    assert lb.config_drift(jobs[0]) is None
    cfg_path.write_text("")                                       # what happened in N3
    assert "unreadable" in lb.config_drift(jobs[0])
    cfg_path.write_text(json.dumps(make_config("snap", val_means=[1])))
    assert "changed since launch" in lb.config_drift(jobs[0])

    # end to end: the original is emptied after launch planning, and the run still trains from the copy
    cfg_path.write_text(json.dumps(make_config("snap")))
    real_build = lb.build_jobs

    def build_then_empty(*a, **k):
        out = real_build(*a, **k)
        cfg_path.write_text("")
        return out

    lb.build_jobs = build_then_empty
    assert lb.main([str(batch)]) == 0
    out = capsys.readouterr().out
    assert "using the launch-time copy" in out
    for s in (0, 1):
        run = fake["results"] / f"snap-s{s}"
        assert (run / "eval.json").exists()
        assert json.loads((run / "config.json").read_text())["config"] == make_config("snap")
    assert next((fake["results"] / "batches").glob("snap-test-*/configs/snap.json")).exists()


def test_launcher_require_ac(fake, tmp_path, monkeypatch, capsys):
    lb = load_launcher()
    cfg_path = tmp_path / "ac.json"
    cfg_path.write_text(json.dumps(make_config("ac")))
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps({"name": "ac-test", "parallel": 1, "require_ac": True,
                                 "jobs": [{"config": str(cfg_path), "seeds": [0]}]}))
    monkeypatch.setenv("RL2048_POWER", "BATTERY")
    assert lb.power_source() == "BATTERY"
    assert lb.main([str(batch)]) == 2
    assert "requires AC power" in capsys.readouterr().err
    assert not (fake["results"] / "ac-s0").exists()
    assert lb.main([str(batch), "--dry-run", "--allow-battery"]) == 0
    monkeypatch.setenv("RL2048_POWER", "AC")
    assert lb.main([str(batch)]) == 0
    md = next((fake["results"] / "batches").glob("ac-test-*/summary.md")).read_text()
    assert "power: AC" in md
    monkeypatch.delenv("RL2048_POWER")
    assert lb.power_source() is None                              # RL2048_NO_CAFFEINATE=1: unknown, never blocks


def test_n4_batch_file():
    batch = json.loads((REPO_ROOT / "configs" / "batches" / "n4_dqn.json").read_text())
    assert batch["require_ac"] is True and batch["parallel"] == 3 and batch["timeout_hours"] == 2.0
    runs = [(j["config"], s) for j in batch["jobs"] for s in j["seeds"]]
    assert len(runs) == 6 and len(set(runs)) == 6
    assert {s for _, s in runs} == {10, 11, 12}                   # fresh seeds: N2 used 0-3, N3 used 0
    # alternating configs, so each round of 3 mixes both (N3 confounded lr with round)
    assert [next(p for p in Path(c).stem.split("-") if p.startswith("sync")) for c, _ in runs[:3]] == ["sync10k", "sync1k", "sync10k"]
    for c in {c for c, _ in runs}:
        cfg = json.loads((REPO_ROOT / c).read_text())
        n3 = json.loads((REPO_ROOT / "configs" / "n3" / Path(c).name.replace("n4", "n3")).read_text())
        assert cfg["hparams"] == n3["hparams"] and cfg["total_env_steps"] == n3["total_env_steps"] == 6_500_000
        assert cfg["final_eval"] is True and cfg["algo_module"] == "rl2048.dqn"
