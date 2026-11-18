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
- `rl2048/dqn.py`: **written by Farhan by hand** (see rules below).
- `tests/`: game-logic tests. Run `pytest` after any change.
- `results/`: experiment outputs, one subfolder per run.
- `research_log.md`: dated log of experiments and conclusions.

## Rules for Claude
- **Do not write or rewrite the core DQN in `rl2048/dqn.py`** unless Farhan explicitly asks. Review it, explain bugs, ask guiding questions, but let him write the fix. Once the first version works, improvements (Double DQN, prioritized replay, etc.) can be implemented on request.
- Good things to build without asking: experiment scripts, configs, logging, plotting, evaluation tooling, tests, the web demo.
- Don't change game rules in `rl2048/env.py` without asking. Run `pytest` after touching it.
- Every experiment must record its config, seed(s), and results under `results/<run-name>/`.
- Compare against the baselines over the same seeds and report mean score, median score, and max-tile distribution.
- Use at least 3 seeds before claiming one approach beats another.
- When Farhan asks about an RL concept, explain it clearly before (or instead of) changing code.
- Keep every change explainable: after a non-trivial change, summarize what changed and why in plain language.

## Commands
- Set up: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Tests: `pytest`
- Baselines: `python -m rl2048.baselines`
