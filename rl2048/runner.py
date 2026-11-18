"""Experiment runner: one training run = one config + one seed -> results/<run-name>/.

CLI:
    python -m rl2048.runner --config configs/ppo_sanity.json --seed 0 [--run-name NAME] [--threads 1] [--force]
    python -m rl2048.runner --eval-only results/<run-name>

What a run does (PLAN.md §4):
  1. Sets torch/BLAS threads (default 1, so 4 runs can share the machine) and seeds random/numpy/torch.
  2. Writes config.json, meta.json (git commit, versions), status.json = "running".
  3. Imports config["algo_module"] and calls its `train(ctx)`. The algo logs rows with `ctx.log(...)` and calls
     `ctx.validate(policy, env_steps, save_fn)` every 10% of its step budget. `validate` scores the policy on the
     validation seeds and saves a checkpoint only when it's the best validation mean so far.
  4. Loads that best checkpoint with the module's `load_policy`, scores it once on the eval seeds (0-199) and
     writes eval.json. status.json = "done".

Sweep runs set `"final_eval": false` in their config: step 4 then writes val_only.json (the kept checkpoint's
validation result) instead of playing the eval seeds, because PLAN.md §4 never uses the eval seeds for choices.
Score a chosen config later with `--eval-only --force-eval RUN_DIR`, or better, retrain it on fresh seeds.

If the process gets SIGTERM (the launcher's wall-clock cap), status becomes "timeout" and it exits with code 143;
the launcher then runs `--eval-only`, which scores whatever best checkpoint exists.

Results go under $RL2048_RESULTS_DIR if set, else <repo>/results.
"""

import argparse
import importlib
import json
import os
import platform
import random
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
EXIT_FAILED = 1
EXIT_EXISTS = 2
EXIT_NO_CHECKPOINT = 3
EXIT_TIMEOUT = 143  # 128 + SIGTERM, the shell convention for "killed by SIGTERM"


VAL_ONLY_NAME = "val_only.json"   # written instead of eval.json when config["final_eval"] is False


class RunExistsError(RuntimeError):
    """The run dir already has eval.json (or val_only.json); pass force=True / --force to redo it."""


class NoCheckpointError(RuntimeError):
    """train() finished (or was cut off) without ever saving a best checkpoint."""


class RunTimeout(BaseException):
    """Raised inside the run when SIGTERM arrives. BaseException so an algo's `except Exception` can't swallow it."""


def finished_marker(run_dir: Path):
    """The file that says this run is complete (eval.json, or val_only.json for sweep runs), or None."""
    for name in ("eval.json", VAL_ONLY_NAME):
        if (Path(run_dir) / name).exists():
            return Path(run_dir) / name
    return None


def results_root() -> Path:
    return Path(os.environ.get("RL2048_RESULTS_DIR", REPO_ROOT / "results"))


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _json_default(o):
    # numpy scalars/arrays, Paths: anything an algo might pass to ctx.log
    if hasattr(o, "item") and getattr(o, "ndim", 1) == 0:
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_json(path: Path, obj) -> None:
    """Write via a temp file + rename so a reader (or a kill) never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def set_status(run_dir: Path, status: str, **extra) -> None:
    path = run_dir / "status.json"
    old = read_json(path) if path.exists() else {}
    old.update({"status": status, "updated_at": now_iso(), **extra})
    write_json(path, old)


def set_threads(threads: int) -> None:
    """Call before numpy/torch do heavy work. Env vars only take effect if set before the libraries load,
    so the CLI calls this before importing them; torch.set_num_threads covers the already-imported case."""
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(threads)
    import torch
    torch.set_num_threads(threads)


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    commit = git("rev-parse", "HEAD") or None
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit, "git_dirty": bool(status) if commit else None}


# ---------------------------------------------------------------- SIGTERM handling

class _TermGuard:
    """Turns SIGTERM into RunTimeout, except while a checkpoint is being written (then it waits until the write
    is done, so a timeout can't leave a half-written best checkpoint)."""

    def __init__(self):
        self.critical = 0
        self.pending = False
        self.received = False
        self._old = None

    def install(self):
        try:
            self._old = signal.signal(signal.SIGTERM, self._handler)
        except ValueError:  # not in the main thread: no graceful timeout, but still works
            self._old = None

    def uninstall(self):
        if self._old is not None:
            signal.signal(signal.SIGTERM, self._old)
            self._old = None

    def _handler(self, signum, frame):
        self.received = True
        if self.critical:
            self.pending = True
        else:
            raise RunTimeout()

    def __enter__(self):
        self.critical += 1

    def __exit__(self, *exc):
        self.critical -= 1
        if self.critical == 0 and self.pending:
            self.pending = False
            raise RunTimeout()


# ---------------------------------------------------------------- RunContext

class RunContext:
    """Handed to the algo's `train(ctx)`. Attributes: run_dir, config, seed, train_seed, checkpoint_path."""

    def __init__(self, run_dir: Path, config: dict, seed: int, train_seed: int, checkpoint_path: Path,
                 guard: _TermGuard | None = None, t0: float | None = None):
        self.run_dir = Path(run_dir)
        self.config = config
        self.seed = seed
        self.train_seed = train_seed
        self.checkpoint_path = Path(checkpoint_path)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.best_json_path = self.checkpoint_path.parent / "best.json"
        self.best_val_mean = None
        self.best_env_steps = None
        self._guard = guard or _TermGuard()
        self._t0 = time.monotonic() if t0 is None else t0  # wall_time 0 = start of runner.run()
        self._last_val = (0, 0.0)  # (env_steps, wall_time) of the previous val row; the run start at first

    def wall_time(self) -> float:
        return time.monotonic() - self._t0

    def _append(self, row: dict) -> None:
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(row, default=_json_default) + "\n")

    def log(self, env_steps: int, **metrics) -> None:
        """Append a kind="train" row to metrics.jsonl."""
        self._append({"kind": "train", "env_steps": int(env_steps), "wall_time": round(self.wall_time(), 3),
                      **metrics})

    def validate(self, policy, env_steps: int, save_fn) -> dict:
        """Score `policy` on the validation seeds; if it's the best val mean so far, save_fn(checkpoint_path)."""
        from rl2048 import evaluation
        res = evaluation.evaluate_policy(policy, "val")
        t = self.wall_time()
        prev_steps, prev_t = self._last_val
        steps_per_sec = (env_steps - prev_steps) / (t - prev_t) if t > prev_t else None
        self._last_val = (int(env_steps), t)

        is_best = self.best_val_mean is None or res["mean"] > self.best_val_mean
        if is_best:
            with self._guard:  # a SIGTERM during the save waits until it's finished
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                save_fn(self.checkpoint_path)
                write_json(self.best_json_path, {"env_steps": int(env_steps), "val_mean": res["mean"]})
            self.best_val_mean, self.best_env_steps = res["mean"], int(env_steps)

        self._append({
            "kind": "val", "env_steps": int(env_steps), "wall_time": round(t, 3),
            "val_mean": res["mean"], "val_median": res["median"], "val_ci95": res["ci95"],
            "val_pct_512": res["pct_reached"]["512"],
            "val_scores": res.get("scores"),   # per game, in seed order: lets two checkpoints be compared paired
            "steps_per_sec": round(steps_per_sec, 2) if steps_per_sec is not None else None,
            "is_best": is_best,
        })
        return {**res, "is_best": is_best}


# ---------------------------------------------------------------- run / eval_only

def _clear_old_outputs(run_dir: Path) -> None:
    """Remove what a previous attempt left (keeps train.log, which the launcher appends to)."""
    import shutil
    for name in ("eval.json", VAL_ONLY_NAME, "metrics.jsonl", "status.json", "meta.json", "config.json"):
        (run_dir / name).unlink(missing_ok=True)
    shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)


def _evaluate_best(run_dir: Path, module, config_doc: dict, force_eval: bool = False) -> dict:
    """Score the best checkpoint on the eval seeds -> eval.json. Sweep runs (final_eval false) -> val_only.json."""
    from rl2048 import evaluation
    ckpt = run_dir / "checkpoints" / module.CHECKPOINT_NAME
    best_json = run_dir / "checkpoints" / "best.json"
    if not best_json.exists() or not ckpt.exists():
        raise NoCheckpointError(
            f"no best checkpoint in {run_dir / 'checkpoints'}: train() never called ctx.validate(), "
            f"or the run was stopped before the first validation")
    best = read_json(best_json)
    if config_doc["config"].get("final_eval", True) is False and not force_eval:
        res = {"held_out": True, "checkpoint_env_steps": best["env_steps"], "checkpoint_val_mean": best["val_mean"],
               "run_name": config_doc.get("run_name", run_dir.name),
               "note": "final_eval is false: eval seeds 0-199 not played (sweep run; PLAN.md §4)"}
        write_json(run_dir / VAL_ONLY_NAME, res)
        return res
    policy = module.load_policy(ckpt)
    res = evaluation.evaluate_policy(policy, "eval")
    if config_doc["config"].get("final_eval", True) is False:
        res["forced_eval_of_sweep_run"] = True   # a held-out sweep run scored on purpose (--force-eval)
    res["checkpoint_env_steps"] = best["env_steps"]
    res["checkpoint_val_mean"] = best["val_mean"]
    res["run_name"] = config_doc.get("run_name", run_dir.name)
    write_json(run_dir / "eval.json", res)
    return res


def run(config: dict, seed: int, run_name: str | None = None, threads: int = 1, force: bool = False,
        results_dir: Path | None = None) -> Path:
    """Train one run, evaluate its best checkpoint, return the run dir. Raises on failure (status.json says why)."""
    run_name = run_name or f"{config['name']}-s{seed}"
    run_dir = Path(results_dir or results_root()) / run_name
    marker = finished_marker(run_dir)
    if marker and not force:
        raise RunExistsError(f"{run_dir} already has {marker.name}; use --force to redo it")
    run_dir.mkdir(parents=True, exist_ok=True)
    _clear_old_outputs(run_dir)

    t0 = time.monotonic()
    guard = _TermGuard()
    guard.install()
    try:
        set_status(run_dir, "running", phase="train", started_at=now_iso())
        write_json(run_dir / "config.json", {"config": config, "seed": seed, "train_seed": None,
                                             "run_name": run_name})
        set_threads(threads)
        seed_everything(seed)
        import torch
        write_json(run_dir / "meta.json", {
            **git_info(), "started_at": now_iso(), "python": platform.python_version(),
            "torch": torch.__version__, "threads": threads, "platform": platform.platform(),
            "hostname": platform.node(), "pid": os.getpid(), "argv": sys.argv,
        })

        module = importlib.import_module(config["algo_module"])  # before evaluation: test fakes may patch it
        from rl2048 import evaluation
        train_seed = evaluation.train_seed_base(seed)
        config_doc = {"config": config, "seed": seed, "train_seed": train_seed, "run_name": run_name}
        write_json(run_dir / "config.json", config_doc)

        ctx = RunContext(run_dir, config, seed, train_seed,
                         run_dir / "checkpoints" / module.CHECKPOINT_NAME, guard, t0)
        module.train(ctx)
        set_status(run_dir, "running", phase="eval", train_finished_at=now_iso())
        _evaluate_best(run_dir, module, config_doc)
        set_status(run_dir, "done", phase="done", finished_at=now_iso())
        return run_dir
    except RunTimeout:
        set_status(run_dir, "timeout", error="SIGTERM (wall-clock cap); run --eval-only to score the best checkpoint")
        raise
    except BaseException as e:
        set_status(run_dir, "failed", error="".join(traceback.format_exception(e)))
        raise
    finally:
        guard.uninstall()


def eval_only(run_dir: Path, force_eval: bool = False, overwrite: bool = False) -> dict:
    """Score the existing best checkpoint of `run_dir` on the eval seeds and write eval.json.

    Sweep runs (final_eval false) write val_only.json instead, unless force_eval is set.
    Refuses (RunExistsError) if eval.json already exists, unless overwrite: each agent is scored once (PLAN.md §2).

    The status stays as it was (e.g. "timeout": training was cut short) and gets "evaluated": true.
    """
    run_dir = Path(run_dir)
    if (run_dir / "eval.json").exists() and not overwrite:
        raise RunExistsError(f"{run_dir} already has eval.json; each agent is scored once (use --force to redo it)")
    config_doc = read_json(run_dir / "config.json")
    module = importlib.import_module(config_doc["config"]["algo_module"])
    try:
        res = _evaluate_best(run_dir, module, config_doc, force_eval=force_eval)
    except NoCheckpointError as e:
        status = read_json(run_dir / "status.json").get("status", "unknown") if (run_dir / "status.json").exists() \
            else "unknown"
        set_status(run_dir, status, evaluated=False, eval_error=str(e))
        raise
    status_path = run_dir / "status.json"
    status = read_json(status_path).get("status", "unknown") if status_path.exists() else "unknown"
    if status == "running":  # killed hard, never got to write "timeout"
        status = "timeout"
    set_status(run_dir, status, evaluated=True, evaluated_at=now_iso())
    return res


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m rl2048.runner", description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, help="config JSON (configs/*.json)")
    p.add_argument("--seed", type=int)
    p.add_argument("--run-name")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--force", action="store_true", help="redo a run (or, with --eval-only, an eval) that already exists")
    p.add_argument("--eval-only", type=Path, metavar="RUN_DIR", help="score RUN_DIR's best checkpoint and exit")
    p.add_argument("--force-eval", action="store_true",
                   help="with --eval-only: play the eval seeds even if the config says final_eval false")
    args = p.parse_args(argv)

    for var in THREAD_ENV_VARS:  # before numpy/torch load
        os.environ[var] = str(args.threads)

    if args.eval_only:
        try:
            set_threads(args.threads)
            seed_everything(0)
            res = eval_only(args.eval_only, force_eval=args.force_eval, overwrite=args.force)
        except RunExistsError as e:
            print(f"[runner] {e}", file=sys.stderr)
            return EXIT_EXISTS
        except NoCheckpointError as e:
            print(f"[runner] NO CHECKPOINT: {e}", file=sys.stderr)
            return EXIT_NO_CHECKPOINT
        except Exception:
            traceback.print_exc()
            return EXIT_FAILED
        print(f"[runner] eval-only {args.eval_only}: {_describe(res)} (checkpoint at {res['checkpoint_env_steps']} steps)")
        return 0

    if args.config is None or args.seed is None:
        p.error("--config and --seed are required (or use --eval-only RUN_DIR)")
    config = read_json(args.config)
    print(f"[runner] {now_iso()} start {config.get('name')} seed {args.seed} (pid {os.getpid()})", flush=True)
    try:
        run_dir = run(config, args.seed, args.run_name, args.threads, args.force)
    except RunExistsError as e:
        print(f"[runner] {e}", file=sys.stderr)
        return EXIT_EXISTS
    except RunTimeout:
        print(f"[runner] {now_iso()} SIGTERM received: status=timeout", file=sys.stderr, flush=True)
        return EXIT_TIMEOUT
    except NoCheckpointError as e:
        print(f"[runner] FAILED, NO CHECKPOINT: {e}", file=sys.stderr)
        return EXIT_FAILED
    except BaseException:
        traceback.print_exc()
        print(f"[runner] {now_iso()} FAILED (see status.json)", file=sys.stderr)
        return EXIT_FAILED
    res = read_json(finished_marker(run_dir))
    print(f"[runner] {now_iso()} done {run_dir}: {_describe(res)}", flush=True)
    return 0


def _describe(res: dict) -> str:
    if res.get("held_out"):
        return f"eval held out (sweep run); best validation mean {res['checkpoint_val_mean']:.0f}"
    return f"eval mean {res['mean']:.0f}, median {res['median']:.0f}, 512 reached {res['pct_reached']['512']:.1f}%"


if __name__ == "__main__":
    sys.exit(main())
