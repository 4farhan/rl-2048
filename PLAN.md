# Research plan: sprint week 2026-11-18 → 2026-11-25

Agreed 2026-11-18. Update this file when a decision changes, and say why in `research_log.md`.

## 1. Question

**First question:** Does a vanilla DQN beat the greedy baseline on 2048?

**If it doesn't (or barely does), what closes the gap?** Test single changes against vanilla, starting with
afterstate value learning (learn V of the board after the slide, before the random spawn).

Greedy baseline (seeds 0–199): mean 3,085, median 2,818, 512 reached in 14.5% of games.

## 2. Success rule (fixed before any run)

- **Eval set:** seeds 0–199, same as the baselines. Each final agent plays it **once**.
- **Eval policy:** greedy over the learned values (ε = 0), legal actions only.
- **Pass ("beats greedy"):** all 3 independently trained agents (3 training seeds) have mean score > 3,085,
  **and** the 95% bootstrap CI of the pooled mean (600 games) lies above 3,085.
- **Always reported:** mean, median, max-tile distribution, % of games reaching 512.

## 3. Validity gates (before any 2048 result counts)

1. The interface tests in `tests/test_dqn_interface.py` pass against `rl2048/dqn.py`.
2. The same DQN code solves **CartPole-v1**: mean return ≥ 475 over 100 episodes.
3. On 2048 it clearly beats **random** (mean score well above 1,087).

Passing all three and still missing greedy after the tuning budget = a **real negative result**, logged as one.

## 4. Protocol

| Seeds | Use |
|---|---|
| 0–199 | Final evaluation only; never used for any choice |
| 100,000–100,049 | Validation: learning curves and checkpoint selection |
| 1,000,000 + 1,000 × training seed | Training games (each run's own range; corrected 2026-11-18 to match the code) |

- **Fixed env-step budget per run**, not wall-clock time, so runs are comparable.
- **Validation** every 10% of training (50 games). Keep the best checkpoint by validation mean; that checkpoint is
  the one scored on the eval set.
- Each run records its config, seed, git commit, metrics, and final eval under `results/<run-name>/`.
- **Sweep runs don't touch the eval seeds.** N3 configs set `"final_eval": false`, so each run stops after validation
  and writes `val_only.json` instead of `eval.json`; the batch summary shows "held out". Configs are ranked on
  validation only.
- **N3 ranking rule** (agreed 2026-11-18, before any N3 validation scores were looked at): rank configs by the
  **mean of their last 3 validation means at or before 5.2M env steps**, i.e. the checks at 3.9M, 4.55M and 5.2M.
  Why: the best of ~10 noisy 50-game validations favours lucky, jumpy configs (N2's swung ~1,300 points), and the
  runs hit the 2 h cap short of 6.5M on battery (round 1 at ~6.2M, round 2 at ~5.6M), so 5.2M is the last check every
  config reaches. (First set at 5.85M; moved to 5.2M when round 2 stopped short of it, before any scores were seen.)
  Ties within noise are reported as ties, using the per-game `val_scores`. The top 2 go to N4.

### Vanilla DQN config

| Setting | Value |
|---|---|
| Input | one-hot board: 16 cells × 16 values = 256 |
| Network | MLP, 2 hidden layers × 256 |
| Reward | merge points ÷ 100 (keeps the true objective) |
| Loss | Huber, δ = 1 (`F.smooth_l1_loss`) |
| Invalid moves | masked when acting **and** in the target's max over s′ |
| Replay buffer | 200k transitions |
| Batch | 64 |
| ε schedule | 1.0 → 0.05 over the first 20% of steps |
| Optimizer | Adam |
| Swept on N3 | lr {1e-4, 3e-4, 1e-3} × target sync {1k, 10k steps} × γ {0.95, 0.99} |

## 5. Compute

Compute is the bottleneck, not hours. Every night gets a batch.

- Machine: fanless M4 MacBook Air (4 performance + 6 efficiency cores, 16 GB RAM). Plan for **4 runs in parallel**,
  one torch thread each.
- **Runs are capped at 2 hours each.** The launcher kills any run still going after the cap and evaluates its best checkpoint.
- **Throughput is measured on N2 with 4 runs in parallel**, as *sustained* steps/sec over each run's last hour
  (a fanless machine throttles after a few minutes, so single-run or early numbers are too optimistic).
  The step budget = 90% of 2 h at that speed.
- If 4-parallel per-run speed is < ~60% of single-run speed, try 3-parallel on N3 and keep whichever gives more
  total steps; shrink the sweep to fit.
- Rough estimate before measuring: about 16 runs per night (4 at a time × 4 rounds of 2 h).
- **Measured on N2 (2026-11-18):** ~1,021 sustained steps/s per run with 4 in parallel (63% of single-run), so the
  N3/N4 budget is **6.5M steps** (90% × 7,200 s × 1,021 = 6.6M, rounded down). Details: `research_log.md` Entry 3 §3.2.
- **Overnight: lid open, plugged in.** The launcher uses `caffeinate -i`, which stops idle sleep but **not**
  lid-close sleep.

## 6. Schedule

| Day | Farhan | Claude | Night batch |
|---|---|---|---|
| Wed 11-18 | Start `dqn.py` | Runner + launcher, eval harness, plots, PPO script, DQN interface tests | **N1:** SB3 PPO × 3 seeds, a check that the pipeline works end to end |
| Thu 11-19 | Finish DQN; pass gates 1–2 | Wire DQN (and CartPole) into the runner | **N2:** 2048 DQN smoke runs (1 seed); gate 3; 4-parallel throughput |
| Fri 11-20 | Read curves, fix bugs | Sweep configs | **N3:** 12-config sweep, 1 seed, scored on validation |
| Sat 11-21 | Pick top 2 configs by validation | Comparison report | **N4:** top 2 × 3 seeds → eval → **answers the first question** |
| Sun 11-22 | Write `rl2048/afterstate.py` | Double DQN + n-step flags in `dqn.py` (on request) | **N5:** Double DQN, 3-step, both, log2 reward (× 3 seeds) |
| Mon 11-23 | Afterstate learner | Plots for ablations | **N6:** afterstate TD(0) short sweep |
| Tue 11-24 | Analysis | | **N7:** afterstate TD(0) × 3 seeds |
| Wed 11-25 | Review the write-up; answer its questions | Final write-up in `research_log.md`, final plots | — |

**Slip rule:** if gates 1–3 aren't all passed by Friday night, N3 shrinks to 6 configs and the first question is
answered on N5 at the latest.

**PPO's role:** it only checks that the pipeline works. Landing below greedy is expected and is not a failure.

## 7. Phase 2: one change at a time vs the best vanilla config, 3 seeds each

1. **N5:** Double DQN; 3-step returns; both together; log2(points + 1) reward (this changes the objective, so label it that way).
2. **N6–N7:** afterstate TD(0): learn V(afterstate), act by argmax over a of [points(s, a) + V(afterstate(s, a))].
   Use **the same one-hot MLP** as DQN so the only variable is Q(s, a) → V(afterstate).

## 8. Who writes what

- **Farhan:** the replay buffer in `rl2048/dqn.py` and `rl2048/afterstate.py`.
- **Claude** (changed 2026-11-18, Farhan's call): `research_log.md` entries, in the university lab-report format
  described at the top of that file, each ending with questions for Farhan.
- **Farhan + Claude together** (changed 2026-11-18, Farhan's call): the rest of `rl2048/dqn.py` (Q-network,
  target network, TD loss, masked ε-greedy, training loop), built piece by piece, with Claude explaining each piece.
- **Claude:** experiment runner and overnight launcher, eval harness with bootstrap CIs, plotting, PPO sanity
  script, tests that check Farhan's DQN through its interface (without implementing it).
- **Claude, on request, after vanilla DQN works:** Double DQN and n-step returns as flags in `dqn.py`.

## 9. Out of scope this sprint

- n-tuple networks for the afterstate learner (the planned next step after the sprint)
- the web demo
- an MSE-vs-Huber ablation
