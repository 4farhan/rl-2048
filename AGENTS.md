<!-- Generated from CLAUDE.md by scripts/sync_agents.py. Don't edit by hand: edit CLAUDE.md and rerun it. -->
> **For Codex and other agents:** this file mirrors `CLAUDE.md`. Wherever it says "Claude", the rule applies to you too.
> Work in your own git worktree, on tasks that don't overlap with Claude's.

# rl-2048

Personal research project: training reinforcement learning agents to play 2048.
Two goals, equally important: **make real research progress** and **deeply learn RL**.

## Current research question
**Does a vanilla DQN beat the greedy baseline on 2048?** (Greedy: mean 3,085, reaches 512 in 14.5% of games, seeds 0–199.)
If not, what closes the gap, starting with afterstate value learning?

The full plan lives in **`PLAN.md`**: success rule, validity gates, seed protocol, DQN config, compute plan,
schedule, and who writes what. Follow it; change it only with Farhan's agreement.

## Project layout
- `rl2048/env.py`: the game as a Gymnasium env. Observations are log2 tile values on a 4x4 board.
- `rl2048/baselines.py`: random and greedy agents + `evaluate()`.
- `rl2048/dqn.py`: DQN, **co-written by Farhan and Claude** (see rules below). Farhan's `ReplayBuffer` is his.
- `rl2048/afterstate.py` (not written yet): afterstate TD learner, **Farhan's to write by hand**.
- `rl2048/evaluation.py`: seed splits, bootstrap CIs, the PLAN.md pass rule. `rl2048/runner.py`: one run -> `results/<run>/`.
- `rl2048/ppo.py`, `rl2048/wrappers.py`: SB3 PPO pipeline check. `rl2048/plots.py`: curves, tile bars, throughput, reports.
- `scripts/launch_batch.py`: overnight batches (see `docs/overnight.md`). `scripts/cartpole_gate.py`: validity gate 2.
- `configs/`: run configs and `configs/batches/` batch files.
- `tests/`: game-logic, tooling, and DQN interface tests. Run `pytest` after any change.
- `results/`: experiment outputs, one subfolder per run (gitignored).
- `research_log.md`: dated log of experiments and conclusions.
- `docs/visualization.md`: backlog for replays and a 3D viewer (not sprint work).

## Rules for AI agents (Claude, Codex)
- **`rl2048/dqn.py` is co-written with Farhan** (decided 2026-11-18). Claude may write code there, but one piece at a time, explaining each piece in plain language before moving on, and running `pytest tests/test_dqn_interface.py` after each. **Farhan's `ReplayBuffer` stays as he wrote it**; don't rewrite his code without asking. Improvements (Double DQN, n-step, prioritized replay, etc.) are implemented on request.
- **The afterstate learner (`rl2048/afterstate.py`, PLAN.md §7) is Farhan's to write.** Review it, explain bugs, ask guiding questions, but don't write it unless he says otherwise.
- **Claude writes `research_log.md`** (decided 2026-11-18). One entry per day or experiment, in the university lab-report format set out at the top of `research_log.md`: abstract, question and hypotheses, methods, results (tables with 95% CIs), worked examples taken from real runs, discussion, limitations, next steps, questions for Farhan, references. Every number must come from a file under `results/` (cite the path) or a command shown in the entry. Label 1-seed or short-budget results as preliminary. End each entry with a few questions for Farhan, so writing the log still serves the "deeply learn RL" goal.
- Good things to build without asking: experiment scripts, configs, logging, plotting, evaluation tooling, tests, the web demo.
- Don't change game rules in `rl2048/env.py` without asking. Run `pytest` after touching it.
- Every experiment must record its config, seed(s), and results under `results/<run-name>/`.
- Compare against the baselines over the same seeds and report mean score, median score, and max-tile distribution.
- Use at least 3 seeds before claiming one approach beats another.
- When Farhan asks about an RL concept, explain it clearly before (or instead of) changing code.
- Keep every change explainable: after a non-trivial change, summarize what changed and why in plain language.

## Working alongside Codex
- Codex may work on this repo in a **separate git worktree**, on tasks that don't overlap with Claude's. Before starting, check `git worktree list` and recent branches so you don't edit the same files.
- Codex reads **`AGENTS.md`**, not this file. **Keep `AGENTS.md` in sync with `CLAUDE.md`**: edit `CLAUDE.md` only, then run `python scripts/sync_agents.py` and commit both together. `tests/test_agents_sync.py` fails if they drift.

## Commands
- Set up: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Tests: `pytest`
- Baselines: `python -m rl2048.baselines`
