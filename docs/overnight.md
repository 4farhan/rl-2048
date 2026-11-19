# Running a batch overnight

## Before you walk away

- [ ] **Plugged in.** The launcher warns loudly if it sees battery power, and batch files with `"require_ac": true`
      (N4 onwards) refuse to start on battery. N3 ran on battery at 70–84% of N2's speed, and no run reached its
      6.5M-step budget inside the 2 h cap (research_log.md Entry 4 §3.5). Power is re-checked every minute and
      changes show in `summary.md`.
- [ ] **Lid OPEN.** The launcher runs `caffeinate -i`, which only stops *idle* sleep. Closing the lid still puts the
      Mac to sleep and pauses every run. Turning the screen brightness down is fine.
- [ ] **Nothing heavy running alongside.** No other training, builds or big browser sessions. The batch already uses
      4 cores, and anything extra changes the throughput numbers we compare across nights.
- [ ] **Leave the Terminal window open.** Closing it stops the batch cleanly, and a relaunch picks up where it left off.
- [ ] Do a quick `--dry-run` first and check the job list is what you expect.

## Launch

```bash
source .venv/bin/activate
python scripts/launch_batch.py configs/batches/n4_dqn.json --dry-run   # check the job list
python scripts/launch_batch.py configs/batches/n4_dqn.json             # run it (N4: 6 runs, 3 at a time)
```

Options: `--parallel N` (default from the batch file, 4), `--timeout-hours H` (per-run cap, default 2).

Each job is `python -m rl2048.runner --config C --seed S --threads 1`. You can run the same thing by hand to debug a
single run.

## Check progress

- `results/batches/<batch>-<YYYYmmdd-HHMM>/summary.md` is a table of every run (outcome, wall time, env steps,
  sustained steps/s, best validation mean, eval mean/median/CI/% 512). It's rewritten every time a run starts or
  finishes. `summary.json` holds the same data.
- `tail -f results/<run-name>/train.log` shows a run's live stdout/stderr.
- `cat results/<run-name>/status.json` shows `running` / `done` / `failed` (with the traceback) / `timeout`.
- `tail -3 results/<run-name>/metrics.jsonl` shows the latest training and validation rows.

## Resume

Run the same command again. Any run whose directory already has `eval.json` is skipped. Everything else (crashed,
interrupted, or timed out without a checkpoint) starts fresh. To redo a finished run, delete its `eval.json`, or
use `python -m rl2048.runner ... --force` for a single run.

## What a timeout does

Each run gets a wall-clock cap (`timeout_hours`, 2 h by default; PLAN.md §5). When the cap hits:

1. The launcher sends SIGTERM. The runner marks the run `timeout` and exits. If it's in the middle of saving a
   checkpoint, it finishes the save first.
2. If the run is still alive 60 s later, the launcher sends SIGKILL.
3. The launcher runs `python -m rl2048.runner --eval-only results/<run-name>`, with no cap. This scores the **best
   checkpoint saved so far** on the eval seeds and writes `eval.json`. The outcome is `timeout+evaluated`.
4. If the run never got to its first validation, there's no checkpoint. The outcome is `timeout-no-checkpoint`.

A timed-out run trained for fewer env steps than its budget. Check `checkpoint_env_steps` in `eval.json` before
comparing it with runs that finished.

## Why throughput is "sustained 4-parallel" speed

The MacBook Air has no fan. After a few minutes of full load it throttles, so the speed of a single run, or the speed
in its first minutes, is too optimistic. The summary's **steps/s (sustained)** column shows env steps per wall-clock
second over each run's **last 60 minutes** (or the whole run if it was shorter, labelled "whole run"). Validation time
is included. N2 measures this with 4 runs in parallel, and that number sets the step budget: 90% of 2 h at that speed
(PLAN.md §5).

## Sweeps: keep the eval seeds unplayed

A config with `"final_eval": false` (all of `configs/n3/`) skips the final evaluation on seeds 0-199: the run writes
`val_only.json` (its best validation mean and checkpoint step) instead of `eval.json`, the summary shows "held out",
and relaunching skips it like a finished run. This enforces PLAN.md §4: the eval seeds are never used to choose a config.
If a held-out run ever needs scoring, `python -m rl2048.runner --eval-only results/<run> --force-eval` does it, but the
plan's way is to retrain the chosen config on fresh seeds (N4).

```bash
python scripts/launch_batch.py configs/batches/n3_sweep.json   # N3: 12 configs x 1 seed, ~5.5-6 h, 4 at a time
```

## Exit codes and safety checks

- The launcher exits **0** only if every run finished cleanly (a run that hit the cap and was then evaluated counts as
  finished). It exits **1** if the batch completed but some run failed (`summary.md` shows "N failed"), **2** if it
  refused to start, and **130** if it was interrupted.
- It refuses to start (exit 2) if a finished run was made with a different config than the file now has (rename the
  config or move the old run), or if an unfinished run's runner process is still alive (stop it first).
- `python -m rl2048.runner --eval-only RUN_DIR` refuses to overwrite an existing `eval.json` unless `--force`:
  each agent is scored once.
- **Config snapshot.** At launch every job's config is copied to `results/batches/<batch>/configs/`, and runs read
  that copy. If a config file is edited or emptied mid-batch (an editor emptied one during N3), runs that haven't
  started yet are unaffected; the launcher logs a warning in the console and the run's `train.log`.
- `--allow-battery` overrides `"require_ac"` when you accept that runs may not reach their budget.

