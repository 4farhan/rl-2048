"""Overnight batch launcher: run many (config, seed) jobs, a few at a time, each with a wall-clock cap.

    python scripts/launch_batch.py configs/batches/n1_ppo.json [--parallel N] [--timeout-hours H] [--dry-run]

Each job is `python -m rl2048.runner --config C --seed S --threads 1`, with its stdout+stderr going to
results/<run-name>/train.log. At most `parallel` jobs run at once (PLAN.md §5: 4 on the MacBook Air).

- Resumable: jobs whose run dir already has eval.json (or val_only.json, for sweep runs) are skipped, so relaunching the same batch after a crash or
  Ctrl-C only runs what's missing.
- Wall-clock cap per job (`timeout_hours`): on timeout the job gets SIGTERM (the runner marks it "timeout"), then
  SIGKILL 60 s later if it's still alive. Then `python -m rl2048.runner --eval-only RUN_DIR` scores the best
  checkpoint saved so far (outside the cap). No checkpoint yet -> recorded as "timeout-no-checkpoint".
- Progress: results/batches/<batch-name>-<YYYYmmdd-HHMM>/summary.{json,md}, rewritten whenever a job starts or ends.
- macOS: keeps the machine awake with `caffeinate -i -w <launcher pid>` and warns if not on AC power.
  Set RL2048_NO_CAFFEINATE=1 to skip that (the tests do). The power source is re-checked every minute and
  changes are logged (N3 lost ~20% of its speed on battery, research_log.md Entry 4 §3.5).
- "require_ac": true in the batch file refuses to launch on battery (override: --allow-battery).
- Config snapshot: at launch every job's config is copied to <batch dir>/configs/, and the runs read that copy.
  Editing (or an editor emptying) a config file mid-batch can't change runs that haven't started yet; the
  launcher logs it if the original changed.

Batch JSON:
    {"name": "n1-ppo", "parallel": 4, "timeout_hours": 2.0,
     "jobs": [{"config": "configs/ppo_sanity.json", "seeds": [0, 1, 2]}]}
A job entry may also set its own "timeout_hours". Precedence: --timeout-hours > job entry > batch file.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl2048.runner import (EXIT_NO_CHECKPOINT, EXIT_TIMEOUT, VAL_ONLY_NAME, finished_marker,  # noqa: E402
                           now_iso, read_json, results_root, write_json)

SUSTAINED_WINDOW_S = 3600.0  # PLAN.md §5: throughput = steps/sec over each run's last hour
GREEDY_MEAN = 3085.0


# ---------------------------------------------------------------- reading run dirs

def read_metrics(run_dir: Path) -> list:
    """metrics.jsonl rows; skips a torn last line (a run killed mid-write)."""
    path = Path(run_dir) / "metrics.jsonl"
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def sustained_steps_per_sec(rows, window_s: float = SUSTAINED_WINDOW_S) -> dict:
    """Env-step rate over the last `window_s` seconds of wall time.

    Anchor = the latest row at or before (last wall_time - window_s); rate = steps gained / time elapsed since then.
    If the run is shorter than the window, the anchor is the run start (0 s, 0 steps) and the window is
    "whole run". Uses every row kind (train and val), so validation time counts against throughput, which is what
    matters for fitting a step budget into the cap.
    """
    pts = sorted((float(r["wall_time"]), int(r["env_steps"])) for r in rows
                 if r.get("wall_time") is not None and r.get("env_steps") is not None)
    if not pts:
        return {"steps_per_sec": None, "window": None, "window_s": None}
    t_end, s_end = pts[-1]
    anchor = None
    for t, s in pts:
        if t <= t_end - window_s:
            anchor = (t, s)
        else:
            break
    if anchor is None:
        anchor, label = (0.0, 0), "whole run"
    else:
        label = f"last {window_s / 60:.0f} min"
    dt = t_end - anchor[0]
    rate = (s_end - anchor[1]) / dt if dt > 0 else None
    return {"steps_per_sec": rate, "window": label, "window_s": dt}


def _maybe_json(path: Path):
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------- jobs

@dataclass
class Job:
    run_name: str
    config_path: Path
    seed: int
    timeout_s: float
    run_dir: Path
    config: dict = field(default_factory=dict)   # the config as read at launch
    run_config_path: Path | None = None          # launch-time snapshot the runner reads (None: config_path)
    phase: str = "pending"          # pending | train | eval | finished | skipped
    outcome: str | None = None      # done | failed | timeout+evaluated | timeout-no-checkpoint | ... | skipped
    note: str = ""
    proc: subprocess.Popen | None = None
    log_fh: object = None
    t_start: float | None = None
    t_train_end: float | None = None
    term_sent_at: float | None = None
    killed: bool = False
    returncode: int | None = None
    eval_returncode: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def wall_time_s(self):
        if self.t_start is None:
            return None
        return (self.t_train_end or time.monotonic()) - self.t_start


FAILED_OUTCOMES = ("failed", "timeout-no-checkpoint", "timeout-eval-failed")


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    return True


def check_run_dir(job) -> str | None:
    """Why `job`'s existing run dir can't be reused or overwritten safely, or None if it can.

    - A finished run (eval.json / val_only.json) must have been made with the same config as the file now,
      or relaunching would silently keep stale results under a reused name.
    - An unfinished run whose recorded runner process is still alive (e.g. orphaned by a killed launcher)
      would race the new worker over the same folder.
    """
    saved = _maybe_json(job.run_dir / "config.json")
    if finished_marker(job.run_dir):
        if saved and saved.get("config") != read_json(job.config_path):
            return (f"{job.run_dir} finished with a different config than {job.config_path} has now; "
                    f"rename the config or move the old run away")
        return None
    status = _maybe_json(job.run_dir / "status.json") or {}
    pid = (_maybe_json(job.run_dir / "meta.json") or {}).get("pid")
    if status.get("status") == "running" and pid and _pid_alive(pid):
        return f"{job.run_dir} is still being written by pid {pid}; stop it before relaunching"
    return None


def _resolve_config(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


def build_jobs(batch: dict, timeout_hours_override=None) -> list:
    root = results_root()
    jobs, names = [], set()
    for entry in batch["jobs"]:
        cfg_path = _resolve_config(entry["config"])
        cfg = read_json(cfg_path)
        hours = timeout_hours_override if timeout_hours_override is not None \
            else entry.get("timeout_hours", batch.get("timeout_hours", 2.0))
        for seed in entry["seeds"]:
            name = f"{cfg['name']}-s{seed}"
            if name in names:
                raise SystemExit(f"duplicate run name {name!r} in batch")
            names.add(name)
            jobs.append(Job(name, cfg_path, int(seed), float(hours) * 3600.0, root / name, config=cfg))
    return jobs


def snapshot_configs(jobs: list, batch_dir: Path) -> None:
    """Copy each job's launch-time config into <batch dir>/configs/ and point the job at the copy."""
    snap_dir = batch_dir / "configs"
    snap_dir.mkdir(exist_ok=True)
    for job in jobs:
        path = snap_dir / f"{job.config['name']}.json"
        if not path.exists():
            write_json(path, job.config)
        job.run_config_path = path


def config_drift(job: Job) -> str | None:
    """A note if the original config file no longer matches the launch-time copy (the run uses the copy)."""
    try:
        now = read_json(job.config_path)
    except (OSError, ValueError) as e:
        return f"{job.config_path} is unreadable now ({e.__class__.__name__}); using the launch-time copy"
    if now != job.config:
        return f"{job.config_path} changed since launch; using the launch-time copy"
    return None


def _child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"  # so `tail -f train.log` shows output as it happens
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = "1"
    return env


def _log(msg: str) -> None:
    try:  # the terminal may be gone (SIGHUP); never let a print break shutdown
        print(f"[launch {datetime.now():%H:%M:%S}] {msg}", flush=True)
    except OSError:
        pass


def _signal_group(proc: subprocess.Popen, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass


def start_job(job: Job) -> None:
    job.run_dir.mkdir(parents=True, exist_ok=True)
    job.log_fh = open(job.run_dir / "train.log", "a")
    job.log_fh.write(f"\n===== launcher: start {job.run_name} at {now_iso()} =====\n")
    drift = config_drift(job) if job.run_config_path else None
    if drift:
        job.note = drift
        job.log_fh.write(f"===== launcher: WARNING {drift} =====\n")
        _log(f"WARNING {job.run_name}: {drift}")
    job.log_fh.flush()
    cmd = [sys.executable, "-m", "rl2048.runner", "--config", str(job.run_config_path or job.config_path),
           "--seed", str(job.seed),
           "--threads", "1", "--run-name", job.run_name]
    job.proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=job.log_fh, stderr=subprocess.STDOUT,
                                env=_child_env(), start_new_session=True)
    job.phase, job.t_start, job.started_at = "train", time.monotonic(), now_iso()
    _log(f"start {job.run_name} (pid {job.proc.pid}, cap {job.timeout_s / 3600:.3g} h)")


def start_eval_only(job: Job) -> None:
    job.log_fh.write(f"\n===== launcher: --eval-only after timeout at {now_iso()} =====\n")
    job.log_fh.flush()
    cmd = [sys.executable, "-m", "rl2048.runner", "--eval-only", str(job.run_dir), "--threads", "1"]
    job.proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=job.log_fh, stderr=subprocess.STDOUT,
                                env=_child_env(), start_new_session=True)
    job.phase = "eval"
    _log(f"{job.run_name}: timed out, evaluating best checkpoint (eval-only)")


def finish_job(job: Job, outcome: str, note: str = "") -> None:
    job.phase, job.outcome, job.finished_at = "finished", outcome, now_iso()
    if note:
        job.note = note
    if job.log_fh:
        job.log_fh.write(f"===== launcher: {job.run_name} finished: {outcome}{' (' + note + ')' if note else ''} "
                         f"at {now_iso()} =====\n")
        job.log_fh.close()
        job.log_fh = None
    ev = _maybe_json(job.run_dir / "eval.json") or {}
    mean = f", eval mean {ev['mean']:.0f}" if "mean" in ev else ""
    _log(f"finished {job.run_name}: {outcome}{mean}" + (f" ({note})" if note else ""))


def _mark_timeout_status(job: Job) -> None:
    """If the runner was SIGKILLed it never wrote "timeout"; do it for it."""
    path = job.run_dir / "status.json"
    st = _maybe_json(path) or {}
    if st.get("status") in (None, "running"):
        st.update({"status": "timeout", "updated_at": now_iso(),
                   "error": "killed by launcher (wall-clock cap" + (", SIGKILL" if job.killed else "") + ")"})
        write_json(path, st)


def poll_job(job: Job, kill_grace_s: float) -> bool:
    """Advance one active job; returns True when it changed phase (summary should be rewritten)."""
    rc = job.proc.poll()
    now = time.monotonic()
    if job.phase == "train":
        if rc is None:
            if job.term_sent_at is None and now - job.t_start > job.timeout_s:
                _log(f"{job.run_name}: wall-clock cap reached, sending SIGTERM")
                _signal_group(job.proc, signal.SIGTERM)
                job.term_sent_at = now
            elif job.term_sent_at is not None and not job.killed and now - job.term_sent_at > kill_grace_s:
                _log(f"{job.run_name}: still alive {kill_grace_s:.0f} s after SIGTERM, sending SIGKILL")
                _signal_group(job.proc, signal.SIGKILL)
                job.killed = True
            return False
        job.returncode, job.t_train_end = rc, now
        if rc == 0 and finished_marker(job.run_dir):
            finish_job(job, "done")
        elif job.term_sent_at is not None or rc == EXIT_TIMEOUT:
            _mark_timeout_status(job)
            if (job.run_dir / "checkpoints" / "best.json").exists():
                start_eval_only(job)
            else:
                finish_job(job, "timeout-no-checkpoint", "timed out before the first validation: nothing to evaluate")
        else:
            st = _maybe_json(job.run_dir / "status.json") or {}
            err = (st.get("error") or "").strip().splitlines()
            finish_job(job, "failed", f"exit {rc}: {err[-1] if err else 'see train.log'}")
        return True
    if job.phase == "eval":
        if rc is None:
            return False
        job.eval_returncode = rc
        if rc == 0:
            finish_job(job, "timeout+evaluated")
        elif rc == EXIT_NO_CHECKPOINT:
            finish_job(job, "timeout-no-checkpoint", "eval-only found no checkpoint")
        else:
            finish_job(job, "timeout-eval-failed", f"eval-only exit {rc}, see train.log")
        return True
    return False


# ---------------------------------------------------------------- summary

def job_row(job: Job) -> dict:
    rd = job.run_dir
    status = _maybe_json(rd / "status.json") or {}
    ev = _maybe_json(rd / "eval.json") or {}
    best = _maybe_json(rd / "checkpoints" / "best.json") or {}
    rows = read_metrics(rd)
    sus = sustained_steps_per_sec(rows)
    return {
        "run_name": job.run_name,
        "config": str(job.config_path),
        "seed": job.seed,
        "phase": job.phase,
        "outcome": job.outcome,
        "status": status.get("status"),
        "note": job.note,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "wall_time_s": round(job.wall_time_s, 1) if job.wall_time_s is not None else None,
        "timeout_hours": job.timeout_s / 3600,
        "exit_code": job.returncode,
        "eval_only_exit_code": job.eval_returncode,
        "last_env_steps": rows[-1]["env_steps"] if rows else None,
        "sustained_steps_per_sec": sus["steps_per_sec"],
        "sustained_window": sus["window"],
        "sustained_window_s": sus["window_s"],
        "val_best_mean": best.get("val_mean"),
        "val_best_env_steps": best.get("env_steps"),
        "eval_held_out": (rd / VAL_ONLY_NAME).exists() and not (rd / "eval.json").exists(),
        "eval_mean": ev.get("mean"),
        "eval_median": ev.get("median"),
        "eval_ci95": ev.get("ci95"),
        "eval_pct_512": (ev.get("pct_reached") or {}).get("512"),
        "checkpoint_env_steps": ev.get("checkpoint_env_steps"),
        "run_dir": str(rd),
    }


def _f(v, fmt="{:.0f}"):
    return "-" if v is None else fmt.format(v)


def _hms(s):
    if s is None:
        return "-"
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render_md(meta: dict, rows: list) -> str:
    n_done = sum(r["phase"] in ("finished", "skipped") for r in rows)
    lines = [
        f"# Batch {meta['name']}",
        "",
        f"- started {meta['started_at']}, updated {meta['updated_at']}",
        f"- parallel {meta['parallel']}, default cap {meta['timeout_hours']:g} h per run, "
        f"power: {meta.get('power') or 'unknown'}"
        + (" (changes: " + ", ".join(f"{c['power']} at {c['at'][11:16]}" for c in meta["power_changes"]) + ")"
           if meta.get("power_changes") else ""),
        f"- progress: {n_done}/{len(rows)} finished" + (" (batch complete)" if meta.get("complete") else "")
        + (f", **{n_failed} failed**" if (n_failed := sum(r['outcome'] in FAILED_OUTCOMES for r in rows)) else ""),
        "",
        "| run | outcome | wall | env steps | steps/s (sustained) | val best | eval mean | median | 95% CI | % 512 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        outcome = r["outcome"] or (r["phase"] if r["phase"] != "train" else "running")
        sps = "-" if r["sustained_steps_per_sec"] is None else \
            f"{r['sustained_steps_per_sec']:.0f} ({r['sustained_window']})"
        ci = "-" if not r["eval_ci95"] else f"[{r['eval_ci95'][0]:.0f}, {r['eval_ci95'][1]:.0f}]"
        val = "-" if r["val_best_mean"] is None else \
            f"{r['val_best_mean']:.0f} @ {r['val_best_env_steps']}"
        if r.get("eval_held_out"):
            evcols = "held out | - | - | -"
        else:
            evcols = f"{_f(r['eval_mean'])} | {_f(r['eval_median'])} | {ci} | {_f(r['eval_pct_512'], '{:.1f}')}"
        lines.append(f"| {r['run_name']} | {outcome} | {_hms(r['wall_time_s'])} | {_f(r['last_env_steps'])} | {sps} "
                     f"| {val} | {evcols} |")
    notes = [f"- **{r['run_name']}**: {r['note']}" for r in rows if r["note"]]
    if notes:
        lines += ["", "Notes:", *notes]
    lines += [
        "",
        f"Sustained steps/s = env steps per wall-clock second over the run's last 60 min (or the whole run if it was "
        f"shorter, as labelled). Eval = best-by-validation checkpoint on seeds 0-199; greedy baseline mean is "
        f"{GREEDY_MEAN:.0f}. val best = best validation mean @ env steps. \"held out\" = sweep run (final_eval false): "
        f"the eval seeds were not played, so choices are made on validation only (PLAN.md §4).",
        "",
    ]
    return "\n".join(lines)


def write_summary(batch_dir: Path, meta: dict, jobs: list) -> str:
    meta["updated_at"] = now_iso()
    rows = [job_row(j) for j in jobs]
    write_json(batch_dir / "summary.json", {**meta, "runs": rows})
    md = render_md(meta, rows)
    tmp = batch_dir / "summary.md.tmp"
    tmp.write_text(md)
    os.replace(tmp, batch_dir / "summary.md")
    return md


# ---------------------------------------------------------------- keeping the Mac awake

LID_REMINDER = ("REMINDER: keep the MacBook LID OPEN. caffeinate -i stops idle sleep, but closing the lid still "
                "sleeps the machine and pauses every run.")


def power_source() -> str | None:
    """'AC', 'BATTERY', or None if unknown. RL2048_POWER=AC|BATTERY overrides (for tests)."""
    forced = os.environ.get("RL2048_POWER")
    if forced in ("AC", "BATTERY"):
        return forced
    if os.environ.get("RL2048_NO_CAFFEINATE") == "1" or sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return "AC" if "AC Power" in out else ("BATTERY" if "Battery Power" in out else None)


BATTERY_BANNER = ("!" * 78 + "\n!!  WARNING: NOT ON AC POWER. Plug the charger in before walking away: on battery the\n"
                  "!!  runs will drain it, macOS may sleep, and the laptop throttles harder (N3: 70-84% speed).\n"
                  + "!" * 78)


def keep_awake():
    """Returns (caffeinate Popen or None, power description)."""
    power = power_source()
    if power == "BATTERY":
        print(f"\n{BATTERY_BANNER}\n", flush=True)
    if os.environ.get("RL2048_NO_CAFFEINATE") == "1" or sys.platform != "darwin":
        return None, power
    try:
        caf = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        _log(f"caffeinate -i running (pid {caf.pid}); exits with this launcher")
    except OSError as e:
        caf = None
        _log(f"WARNING: could not start caffeinate ({e}); the Mac may idle-sleep")
    return caf, power


# ---------------------------------------------------------------- main

class _Stop(Exception):
    pass


def _raise_stop(signum, frame):
    raise _Stop(signal.Signals(signum).name)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("batch", type=Path, help="batch JSON, e.g. configs/batches/n1_ppo.json")
    p.add_argument("--parallel", type=int, help="max runs at once (default: batch file, else 4)")
    p.add_argument("--timeout-hours", type=float, help="per-run wall-clock cap (overrides the batch file)")
    p.add_argument("--dry-run", action="store_true", help="print the job list and exit")
    p.add_argument("--kill-grace-s", type=float, default=60.0, help="seconds between SIGTERM and SIGKILL")
    p.add_argument("--poll-s", type=float, default=2.0, help="how often to check on running jobs")
    p.add_argument("--allow-battery", action="store_true",
                   help='launch even on battery when the batch file says "require_ac": true')
    args = p.parse_args(argv)

    batch = read_json(_resolve_config(str(args.batch)))
    parallel = args.parallel or batch.get("parallel", 4)
    jobs = build_jobs(batch, args.timeout_hours)
    problems = [msg for j in jobs if (msg := check_run_dir(j))]
    if problems:
        print("Refusing to launch:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    for j in jobs:
        marker = finished_marker(j.run_dir)
        if marker:
            j.phase, j.outcome, j.note = "skipped", "skipped", f"already has {marker.name} (from an earlier launch)"

    print(f"Batch {batch['name']}: {len(jobs)} jobs, parallel {parallel}")
    for j in jobs:
        what = "SKIP (already finished)" if j.phase == "skipped" else f"run, cap {j.timeout_s / 3600:g} h"
        cfg = j.config_path.relative_to(REPO_ROOT) if j.config_path.is_relative_to(REPO_ROOT) else j.config_path
        print(f"  {j.run_name:<32} {str(cfg):<32} seed {j.seed:<4} {what}")
    print(LID_REMINDER, flush=True)
    if batch.get("require_ac") and not args.allow_battery and power_source() == "BATTERY":
        print("Refusing to launch: this batch requires AC power (\"require_ac\": true) and the laptop is on "
              "battery.\n  Plug the charger in, or pass --allow-battery to run anyway (runs may not reach their "
              "step budget inside the cap).", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0

    root = results_root()
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    batch_dir = root / "batches" / f"{batch['name']}-{stamp}"
    i = 2
    while batch_dir.exists():
        batch_dir = root / "batches" / f"{batch['name']}-{stamp}-{i}"
        i += 1
    batch_dir.mkdir(parents=True)
    write_json(batch_dir / "batch.json", batch)
    snapshot_configs([j for j in jobs if j.phase == "pending"], batch_dir)

    caf, power = keep_awake()
    meta = {"name": batch["name"], "batch_file": str(args.batch), "started_at": now_iso(), "parallel": parallel,
            "timeout_hours": args.timeout_hours if args.timeout_hours is not None else batch.get("timeout_hours", 2.0),
            "power": power, "power_changes": [], "launcher_pid": os.getpid(), "complete": False}
    last_power_check = time.monotonic()
    _log(f"summary: {batch_dir / 'summary.md'}")

    old_handlers = {s: signal.signal(s, _raise_stop) for s in (signal.SIGTERM, signal.SIGHUP)}
    pending = [j for j in jobs if j.phase == "pending"]
    active = []
    exit_code = 0
    try:
        write_summary(batch_dir, meta, jobs)
        while pending or active:
            changed = False
            while pending and len(active) < parallel:
                job = pending.pop(0)
                start_job(job)
                active.append(job)
                changed = True
            for job in list(active):
                if poll_job(job, args.kill_grace_s):
                    changed = True
                    if job.phase == "finished":
                        active.remove(job)
            if time.monotonic() - last_power_check >= 60:
                last_power_check = time.monotonic()
                now_power = power_source()
                if now_power and now_power != meta["power"]:
                    _log(f"power changed: {meta['power']} -> {now_power}")
                    if now_power == "BATTERY":
                        print(f"\n{BATTERY_BANNER}\n", flush=True)
                    meta["power_changes"].append({"at": now_iso(), "power": now_power})
                    meta["power"] = now_power
                    changed = True
            if changed:
                write_summary(batch_dir, meta, jobs)
            if pending or active:
                time.sleep(args.poll_s)
    except (KeyboardInterrupt, _Stop) as e:
        _log(f"interrupted ({e.__class__.__name__} {e}); stopping {len(active)} running job(s)")
        for job in active:
            _signal_group(job.proc, signal.SIGTERM)
        deadline = time.monotonic() + min(args.kill_grace_s, 30)
        for job in active:
            try:
                job.proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                _signal_group(job.proc, signal.SIGKILL)
                job.proc.wait()
            job.t_train_end = job.t_train_end or time.monotonic()
            st = _maybe_json(job.run_dir / "status.json") or {}
            if st.get("status") in (None, "running", "timeout"):
                st.update({"status": "timeout", "updated_at": now_iso(),
                           "error": "stopped because the launcher was interrupted (not the wall-clock cap)"})
                write_json(job.run_dir / "status.json", st)
            finish_job(job, "interrupted", "launcher stopped; relaunch the batch to redo this run")
        exit_code = 130
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
        meta["complete"] = exit_code == 0            # every job ran to an end (not interrupted)
        failed = [j.run_name for j in jobs if j.outcome in FAILED_OUTCOMES]
        if exit_code == 0 and failed:
            exit_code = 1                            # complete, but not all runs succeeded
        md = write_summary(batch_dir, meta, jobs)
        if caf is not None:
            caf.terminate()
    try:
        print("\n" + md)
        print(f"summary: {batch_dir / 'summary.md'}")
        if exit_code == 0:
            print("Batch complete.")
        elif exit_code == 1:
            print(f"Batch complete, but {len(failed)} run(s) failed: {', '.join(failed)}. See their train.log.")
        else:
            print("Batch stopped early; relaunch the same command to resume.")
    except OSError:
        pass
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
