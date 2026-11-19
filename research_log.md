# Research log

Dated record of experiments and conclusions for the rl-2048 project. Plan and decisions: [`PLAN.md`](PLAN.md).

## Entry format

Since 2026-11-18, entries are written by Claude in a university lab-report format (CLAUDE.md, "Rules"):

| Section | What goes in it |
|---|---|
| Header | Date, title, status (preliminary / confirmed), commits, result folders |
| Abstract | The whole entry in 4–6 sentences, numbers included |
| 1. Question and hypotheses | What we tested and what we expected *before* looking |
| 2. Methods | Setup, config, seeds, statistics: enough to rerun it |
| 3. Results | Tables with 95% bootstrap CIs; every number traceable to `results/` |
| 4. Worked examples | Real boards, Q-values and calculations from the runs, worked through by hand |
| 5. Discussion | What the results mean, and what they don't |
| 6. Limitations | Threats to validity: seeds, budgets, noise, confounds |
| 7. Next steps | What runs next and why |
| 8. Questions for Farhan | Questions to think through. Writing the log shouldn't replace the learning |
| References | Papers and books cited |

Results from 1 seed or a short budget are labelled **preliminary**. Claims that one method beats another need at least 3 seeds (PLAN.md §2).

---

## 2026-11-18 · Entry 1: Environment and baselines

*(Farhan's original entry, kept as written.)*

**What:** Built the 2048 Gymnasium env and two baselines, evaluated over 200 games (seeds 0–199).

| Agent  | Mean score | Median | Best  | Reached 256+ | Reached 512 |
|--------|-----------:|-------:|------:|-------------:|------------:|
| Random | 1,087      | 1,070  | 2,916 | 7.5%         | 0%          |
| Greedy | 3,085      | 2,818  | 7,480 | 58%          | 14.5%       |

**Thoughts:** Greedy (maximize immediate merge points) roughly triples random. The bar for a learned agent is beating greedy consistently.

**Next:** Try Stable-Baselines3 PPO as a sanity check, then write DQN by hand.

---

## 2026-11-18 · Entry 2: DQN validity gates and a first look at DQN on 2048

**Status:** preliminary. The DQN result on 2048 is 1 seed and 500k steps. N1 (PPO pipeline check, 3 seeds) completed and is in §3.6.
**Authors:** Claude, with Farhan (ReplayBuffer, research plan).
**Commits:** `29f1eb7` (DQN), `ee3c96b` (tests, N2 batch).
**Results:** `results/baselines/`, `results/cartpole-gate-s{0,1,2}/`, `results/dqn-preview-s0/`, `results/ppo-sanity-s{0,1,2}/`, `results/replays/`.

### Abstract

We fixed the research plan, built the experiment tooling, and finished a vanilla DQN for 2048. The DQN passes the first two validity gates: 42 of 42 interface tests, and CartPole-v1 solved on all 3 seeds (mean return 500 over 100 episodes, against a pass mark of 475). A preliminary 2048 run (1 seed, 500k steps) scored a mean of **2,071** (95% CI 1,950–2,197) on the 200 eval games. That's nearly double random (1,087) but still below greedy (3,085). Two diagnostics shape what comes next. First, the validation score swings far more than measurement noise can explain, so the learned policy itself is unstable. Second, the network barely separates the four moves: the median gap between the best and second-best legal Q-value is 0.12% of the value itself. That weak *action gap* is a plausible cause of the instability, and it's one of the problems afterstate learning is designed to avoid. The overnight pipeline check (N1: PPO, 3 seeds × 20M steps) ran end to end without faults; PPO plateaued at a pooled mean of **2,004** (95% CI 1,934–2,076), level with the much shorter DQN preview.

### 1. Question and hypotheses

The sprint's question (PLAN.md §1) is: **does a vanilla DQN beat the greedy baseline on 2048?** Today's work tested whether the DQN is trustworthy enough to answer it.

| | Hypothesis (stated before the runs) | Test |
|---|---|---|
| H1 | The DQN code is correct, so it solves an easy, well-understood task. | Gate 2: CartPole-v1, mean return ≥ 475 over 100 fresh episodes, 3 seeds |
| H2 | Even a short run learns something on 2048. | Preview: eval mean clearly above random (1,087), with a CI that doesn't overlap random's |
| H3 | *(exploratory)* A short run won't reach greedy yet. | Preview eval mean vs 3,085 |

### 2. Methods

**2.1 Environment.**
- 4×4 board with log2 tile values; actions up, right, down, left.
- The reward is the points scored by merges, the same as the game score, divided by 100 for training.
- An invalid move leaves the board unchanged and spawns no tile.
- Invalid moves are masked out, both when acting and in the TD target's max, so the agent never plays one.

**2.2 Agent: vanilla DQN** (`rl2048/dqn.py`, Mnih et al., 2015).

| Setting | Value | Why |
|---|---|---|
| Input | One-hot, 16 cells × 16 values = 256 | "4" and "8" are different symbols, not the numbers 2 and 3 |
| Network | MLP 256 → 256 → 256 → 4, ReLU | Plain baseline architecture |
| Loss | Huber (δ = 1) on the TD error | A rare big merge nudges the network instead of jolting it |
| Target | $`y = r + \gamma \max_{a' \in \text{legal}(s')} Q_{\text{target}}(s', a')`$, or $`y = r`$ if the game ended | Illegal moves can't win the max; target network copied every 1,000 steps |
| γ, learning rate, batch size | 0.99, 3×10⁻⁴ (Adam), 64 | PLAN.md §4 defaults |
| Replay buffer | 200k transitions, raw boards stored as uint8 | Farhan's design: about 6 MB instead of about 400 MB |
| Exploration | ε from 1.0 to 0.05 over the first 20% of steps, legal moves only | |
| Learning starts | 5,000 transitions | Avoids overfitting the first handful of transitions |

**2.3 Protocol** (PLAN.md §4).

| Seeds | Use |
|---|---|
| 0–199 | Final eval: the best checkpoint plays these **once** |
| 100,000–100,049 | Validation: 50 games every 10% of training; picks the best checkpoint |
| 1,000,000 + 1,000 × training seed | Training games |

**2.4 Statistics.** 95% intervals are percentile bootstrap CIs of the mean: 10,000 resamples of the 200 eval scores (Efron & Tibshirani, 1993).

**2.5 Gate 2 (CartPole).**
- Same `train_loop`, 100k steps; observations cast to float, both actions always legal.
- Hyperparameters: lr 10⁻³, target sync every 500 steps, ε decaying over the first 10% of steps.
- The best checkpoint on 10-episode validation plays 100 fresh episodes.

### 3. Results

**3.1 Baselines, now with uncertainty** (`results/baselines/*/eval.json`)

| Agent | Mean | 95% CI | Median | ≥ 256 | ≥ 512 |
|---|---:|---:|---:|---:|---:|
| Random | 1,087 | 1,016 – 1,160 | 1,070 | 7.5% | 0.0% |
| Greedy | 3,085 | 2,866 – 3,317 | 2,818 | 58.0% | 14.5% |

Greedy's own interval is about ±225 points wide. The pass rule treats 3,085 as a fixed threshold and ignores that uncertainty. *(Corrected 2026-11-18: an earlier version said a pooled mean of 3,100 would pass. It wouldn't: its CI of roughly ±130 would contain 3,085, failing the CI condition.)* A correct example: a pooled DQN mean of 3,250 with CI 3,120–3,380 and every seed above 3,085 passes, even though greedy's own interval (2,866–3,317) overlaps it. Worth remembering when reading N4.

**3.2 Validity gates**

| Gate | Requirement | Result | Evidence |
|---|---|---|---|
| 1. Interface tests | `tests/test_dqn_interface.py` passes | **Passed**: 42 of 42 | Includes target masking, the NaN guard, independent target copies |
| 2. CartPole | Mean return ≥ 475 over 100 episodes | **Passed**: 3 of 3 seeds, each 500.0 (min 500) | `results/cartpole-gate-s*/result.json` |
| 3. Beats random on 2048 | Clearly above 1,087 | **Preliminary pass** (1 seed); confirmed on N2 | §3.3 |

The CartPole curves show real learning, not luck. On seed 0, validation return went 190 → 105 → 253 → 403 → 500, with a dip to 336 at 85k steps. The average Q-value rose toward about 75. For a +1-per-step task with γ = 0.99 the ceiling is $`1/(1-\gamma) = 100`$, so that's the right scale.

<p align="center"><img src="docs/media/cartpole_gate.png" alt="CartPole validation return rising to 500 for three seeds, above the 475 pass line" width="85%"></p>

> **Figure 1.** Validity gate 2. Each seed's validation return over training; large dots mark the checkpoint kept. Every kept checkpoint then scored 500 out of 500 on 100 fresh episodes.

**3.3 DQN preview on 2048** (`results/dqn-preview-s0/`, preliminary: 1 seed, 500k steps)

| Agent | Mean | 95% CI | Median | ≥ 128 | ≥ 256 | ≥ 512 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 1,087 | 1,016 – 1,160 | 1,070 | – | 7.5% | 0.0% |
| **DQN preview** | **2,071** | **1,950 – 2,197** | 2,020 | 89.5% | 45.0% | 2.0% |
| Greedy | 3,085 | 2,866 – 3,317 | 2,818 | – | 58.0% | 14.5% |

Validation curve (50 games each; ★ = new best):

| Steps | 50k | 100k | 150k | 200k | 250k | 300k | 350k | 400k | 450k | 500k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val mean | 1,202★ | 1,207★ | 1,238★ | 1,670★ | 932 | 1,870★ | **2,044★** | 1,724 | 1,213 | 1,768 |

The 350k checkpoint was kept. Its eval mean (2,071) matches its validation mean (2,044), so choosing the best of 10 checkpoints didn't noticeably inflate the score.

**3.4 Diagnostics** (run on the 350k checkpoint, validation seeds only)

| Measurement | Value | How |
|---|---|---|
| Standard error of a 50-game validation mean | ≈ 125 points | eval std 885 / √50 |
| Largest validation swing (350k → 450k) | 831 points ≈ 4.7 SE of the difference | SE of a difference of two independent 50-game means ≈ 125 × √2 ≈ 177. *(Corrected 2026-11-18: was "6.6 SE", which divided by one mean's SE.)* Both validations use the same 50 seeds, so the exact paired figure needs per-game scores; those weren't saved for this run (they are from N3 on). |
| Mean score, ε = 0 vs ε = 0.05 | 2,044 vs 1,814 | 50 validation games each; `checkpoint_val_mean` and `eps05_val_mean` in `diagnostics.json` |
| Typical predicted value, median max legal Q | 19.08 (≈ 1,908 points) | 3,452 positions, 20 validation games; `results/dqn-preview-s0/diagnostics.json` |
| **Action gap**, median best − 2nd-best legal Q | **0.022 (≈ 2.2 points)**, 0.12% of the value | same positions |
| Positions with action gap < 5 points | 71% | same positions |
| Positions where an *illegal* move had the highest Q | 19.7% | same positions |

<p align="center"><img src="docs/media/action_gap.png" alt="Histogram of the DQN's action gap: median 2.2 points against a typical value of 1,908 points" width="85%"></p>

> **Figure 2.** The action gap across 3,452 positions (log scale). The bulk of positions sit between 0.3 and 10 points, about three orders of magnitude below the value being estimated (dashed line).

Training throughput was about 1,500–1,700 env steps/s for a single run, roughly 5× slower than PPO, because DQN takes a gradient step on every env step.

**3.5 Watching the agents play** (`results/replays/`, recorded with `scripts/replay.py`)

Numbers summarize thousands of games; replays show what a single game looks like. Each agent played the same starting board (validation seed 100,000). The games split apart after the first different move, because each new tile lands somewhere else.

<p align="center">
  <img src="docs/media/four_agents_100000.gif" alt="Random, greedy, PPO and DQN playing 2048 side by side from the same starting board, with each agent's view of the four moves under its board" width="100%">
</p>

> **Figure 3.** One game per agent from the same start, every 4th move shown. Under each board is the agent's view of the four moves: points available now (greedy), policy probability (PPO), expected future points (DQN). The chosen move is highlighted in orange; illegal moves are greyed out.

| In this game | Final score | Max tile | Moves | How it decides |
|---|---:|---:|---:|---|
| Random | 644 | 64 | 84 | Any legal move |
| Greedy | 2,532 | 256 | 220 | Most points right now; ties broken by empty cells |
| PPO (N1 seed 1, best checkpoint at 8M steps) | 3,048 | 256 | 248 | Most probable legal move under its policy |
| DQN (preview, 350k-step checkpoint) | 1,740 | 128 | 178 | Highest legal Q-value |

*One game is an anecdote, not evidence: on the 200 evaluation games PPO seed 1 averages 1,947 and the DQN preview 2,071 (§3.3, §3.6). The replays show **how** the agents play, not which is better.*

<p align="center">
  <img src="docs/media/dqn_action_gap.gif" alt="Close-up of the DQN agent's board with its four Q-values, which stay within a few points of each other for most moves" width="45%">
</p>

> **Figure 4.** The action gap, seen move by move (DQN, moves 0–120 of the same game). The four bars are the expected future points for up, right, down and left. For most moves they are nearly the same length: in this game the best and second-best legal moves differ by a median of 2.3 points (83% of moves under 10 points), on values of 1,500–2,700. When one move is clearly better, such as a big merge, the gap opens up (top 10% of moves: over 24 points). Compare §3.4: median 2.2 points over 3,452 positions.

What the replays add to the numbers:

1. **Greedy plays fast and shallow.** It merges whatever scores now, which works until the board clogs. In this game it ran out of moves with its 256 tile on the right edge, not in a corner, walled in by small tiles it couldn't merge.
2. **PPO's policy is confident.** In 41% of its moves it puts more than 90% probability on a single move (median top probability 82%), even though PPO is trained with an entropy bonus that rewards keeping options open. Confidence is not the same as being right: its validation average stays flat at about 1,900–2,100 for the whole run (§3.6).
3. **DQN's choices are near coin-flips between similar values.** Figure 4 makes §5's mechanism concrete: with gaps of a few points, small changes to the network flip the chosen move.

**Interactive viewers.** The same 12 games (4 agents × 3 starting boards) can be played in two browser viewers. Both are built from `results/replays/` by `python scripts/build_viewers.py` into `viewers/build/`, and published as private claude.ai artifacts.

| Viewer | What it shows | Best for |
|---|---|---|
| **2D side by side** (`viewers/replay2d.tmpl.html`) | All four agents on one screen, with a shared move slider, value bars and a note under each board | Comparing decisions at the same move number |
| **3D board** (`viewers/replay3d.tmpl.html`) | One agent at a time on a physical-looking board: heat-map tiles (pale yellow 2 to deep red 2048, big tiles glow), eased slides, a pop on each merge, a slowly orbiting camera you can drag, and arrows around the tray sized by how the agent rated each move | Seeing how a game unfolds, and the action gap: the DQN's four arrows are often almost the same length |

The 3D slides are not reconstructed by the viewer. `scripts/replay.py` records where every tile actually moved, using `rl2048/tile_moves.py`, which `tests/test_tile_moves.py` checks against the game's own rules on 300 random boards in all 4 directions. An optional "height grows with value" mode turns the board into a skyline of tile values.

To re-record and re-render:

```bash
python scripts/replay.py --seed 100000 random greedy results/dqn-preview-s0 results/ppo-sanity-s1
python scripts/render_replays.py results/replays/{random,greedy,ppo-sanity-s1,dqn-preview-s0}_100000.json \
    --every 4 --out docs/media/four_agents_100000.gif
```

**3.6 N1: PPO pipeline check, and Day 1 at a glance** (`results/ppo-sanity-s{0,1,2}/`, `results/batches/n1-ppo-20261118-0217/`)

N1's job was to prove the overnight pipeline works end to end: launcher, keep-awake, 3 parallel runs, validation, checkpointing, evaluation and the batch summary. It did. All 3 runs finished with status *done*, each in about 60 minutes, averaging 5,600 env steps/s per run with 3 in parallel. That's faster than the 4,000 steps/s planned for, so the 20M-step budget fitted the 2-hour cap with room to spare.

| PPO run | Eval mean | 95% CI | Median | ≥ 256 | ≥ 512 | Best checkpoint (val mean) |
|---|---:|---:|---:|---:|---:|---|
| seed 0 | 2,093 | 1,963 – 2,227 | 2,024 | 46.5% | 3.0% | 20.0M steps (2,192) |
| seed 1 | 1,947 | 1,829 – 2,065 | 1,658 | 42.0% | 2.0% | 8.0M steps (2,130) |
| seed 2 | 1,974 | 1,859 – 2,089 | 1,716 | 42.5% | 1.0% | 16.0M steps (2,126) |
| **Pooled (600 games)** | **2,004** | **1,934 – 2,076** | | | 2.0% | |

The pass rule (PLAN.md §2) says **no**, as expected: no seed is above 3,085, and the pooled interval sits well below it.

<p align="center"><img src="docs/media/day1_scores.png" alt="Mean evaluation score with 95% intervals for random, PPO, the DQN preview and greedy" width="85%"></p>

> **Figure 5.** Day 1 at a glance: every agent on the same 200 evaluation games. Dots are means, bars 95% bootstrap intervals; hollow dots are PPO's individual seeds. This is the starting line for the rest of the sprint.

<p align="center"><img src="docs/media/day1_learning_curves.png" alt="Validation score against environment steps on a log scale for the DQN preview and three PPO seeds, with greedy and random lines" width="85%"></p>

> **Figure 6.** Learning curves on a log scale of environment steps. The DQN preview climbs quickly but erratically within 500k steps. PPO is already near its plateau at the first checkpoint (2M steps) and stays between about 1,700 and 2,200 for the whole run.

Two observations:

1. **More training didn't help PPO.** Its validation mean across seeds was about 1,880 at 2M steps and about 2,080 at 20M, a small gain for 10× more training. Whatever limits it, more steps of the same algorithm aren't the fix. Possible causes include no action masking during training (invalid moves cost −1 and waste steps), the hyperparameters (all defaults), and the same small-advantage problem DQN shows. N1 was a pipeline check, so none of these is tested here.
2. **The best validation score overstates the eval score.** For every PPO seed, the best validation mean (2,126–2,192) is higher than the evaluation mean (1,947–2,093), by 100–180 points. Picking the best of 10 noisy checkpoints also picks up favourable noise. The standard error of a 50-game validation mean is about 125 points (§3.4), so this gap is the size you'd expect. The DQN preview showed no gap (2,044 vs 2,071), which is how noise goes: sometimes up, sometimes down. **This is why the plan scores every final agent on separate evaluation games**, and why validation numbers should never be quoted as results.

### 4. Worked examples

**4.1 One-hot encoding of a real row.**
- The top row of the board in 4.2 is `[·, ·, 4, 32]`. In log2 values that's `[0, 0, 2, 5]`.
- Cell $`c`$ with value $`v`$ switches on input $`16c + v`$, so this row turns on inputs **0, 16, 34, 53** and leaves the other 60 for those four cells at 0.
- An empty cell still switches on one input (value 0, "empty"), so every board lights exactly 16 of the 256 inputs.

**4.2 A real decision by the preview agent** (eval game seed 0, move 62, score 528)

> **Erratum (2026-11-18, after a review by Codex).** This position comes from an *eval* game. PLAN.md §4 reserves seeds 0–199 for final scoring only, and examining their positions goes beyond that. No choice was made from it, so no result changes, but later entries take worked examples from validation games only, and `scripts/replay.py` now refuses eval seeds unless `--allow-eval-seeds` is passed.

```
 ·   ·   4  32
 ·   ·   ·  16
 ·   4   2  64
 ·   2  16   8
```

| Move | Legal? | Q (×100 ≈ expected future points) |
|---|---|---:|
| up | yes | 18.33 |
| right | **no** | 18.34 |
| down | yes | **18.34** ← chosen |
| left | yes | 18.27 |

Two things stand out:
1. **The four Q-values span only 0.07, about 7 points**, while each is about 1,830 points. The network has learned how good this *board* is, but barely which *move* is better. That's the action gap in §3.4.
2. **The illegal move "right" ties for the top.** The network never trains Q(s, right) here, because an illegal move is never taken, so its value is whatever the network generalizes. Without masking, the agent would sometimes press an illegal key. That happens in 19.7% of positions.

**4.3 Computing a TD target by hand** (illustrative numbers in the range above)

Suppose the agent moved and scored 8 points, so $`r = 8/100 = 0.08`$. The target network's Q-values for the next board are `[18.31, 18.36, 18.29, 18.25]`, and "right" is illegal there.

- **Correct (mask with −∞):** `[18.31, −∞, 18.29, 18.25]`, max = 18.31, so $`y = 0.08 + 0.99 \times 18.31 = 18.207`$.
- **Without masking:** max = 18.36, from an illegal move, so $`y = 18.256`$. A small error that gets copied into every update that bootstraps from this state.
- **Masking by multiplying (`Q × mask`) instead of −∞:** fine here, but if all legal Q-values were negative, say `[−0.4, ·, −0.2, −0.3]`, the zeroed illegal entry (0) would win the max. The interface tests check this case.
- **Game over (no legal moves):** the masked max is −∞, and $`(1 - d) \cdot \max = 0 \times (-\infty)`$ is **NaN** in floating point. One NaN poisons the whole network. `td_target` therefore sets the future value to 0 *before* multiplying, giving $`y = r`$.

**4.4 Reading a bootstrap CI.**
- The preview's 200 eval scores have mean 2,071.
- Resample 200 scores *with replacement*, take the mean, and repeat 10,000 times. The middle 95% of those means is 1,950 to 2,197.
- Random's interval (1,016–1,160) is far below that and greedy's (2,866–3,317) far above. The preview sits clearly between them, given this seed.
- The interval covers game-to-game luck only. It says nothing about how a *different training seed* would do, which is why the pass rule needs 3 seeds.

### 5. Discussion

**The DQN is trustworthy enough to run experiments with (H1 supported).** Gates 1 and 2 test different things. The interface tests check each piece against its definition. CartPole checks that the pieces learn together. Passing both makes it unlikely that a 2048 failure on N2–N4 comes from a plain bug.

**DQN learns on 2048 quickly, but not yet to greedy (H2 and H3 supported, preliminary).** After 500k steps, about 8% of the N2 budget, the agent sits about halfway between random and greedy. It also reached 512 in 2% of games, against greedy's 14.5%. Whether more steps close the gap is exactly what N2 measures.

**The policy is unstable, and measurement noise doesn't explain it.** The validation mean dropped from 2,044 to 1,213 within 100k steps. That's about 4.7 standard errors of the difference (treating the two 50-game samples as independent; see the §3.4 table), well beyond what 50-game noise produces. Exploration doesn't explain the low training scores either: ε = 0.05 costs about 230 points (2,044 → 1,814), yet training games averaged about 1,100. So most of the time, the *current* network plays much worse than the best checkpoint. Two consequences:
- keeping the best checkpoint by validation (PLAN.md §4) is necessary, not a nicety;
- any single "final" checkpoint would be a noisy measure of what DQN can do.

**A likely mechanism: the action gap is tiny.** Each Q-value has to encode the value of the whole future (about 1,900 points) *and* the small difference between moves (about 2 points). The network spends nearly all its capacity on the shared part. Small weight changes from one update can then flip the argmax between moves, and the policy jumps even when the value estimates barely move. Bellemare et al. (2016) describe this pattern: when action gaps are small relative to approximation error, greedy policies become fragile. Two remedies already sit in PLAN.md's phase 2:
- **Afterstate value learning** (Sutton & Barto, 2018, §6.8; Szubert & Jaśkowski, 2014) compares moves through $`\text{points}(s,a) + V(\text{afterstate}(s,a))`$. Each move leads to a *different* afterstate, so the differences between moves come from the board contents rather than from a small residual inside one shared output.
- **Double DQN** (van Hasselt et al., 2016) reduces the over-estimation that comes from taking a max over noisy estimates. Noisy maxima matter most exactly when gaps are small.

A **dueling architecture** (Wang et al., 2016) targets the same problem from the network side, by learning $`V(s)`$ and the per-move advantages separately. It isn't in the plan; it's a candidate if Double DQN doesn't help.

### 6. Limitations

- **One seed, one short budget.** H2 and H3 are preliminary until N2 (4 seeds, ~6M steps).
- **The diagnostics use the 350k checkpoint only.** The action gap may grow with training. N2 should show whether it does.
- **The action-gap explanation is a hypothesis.** The evidence is correlational: a tiny gap plus an unstable policy. A direct test would log the gap during training and check whether policy flips line up with small gaps.
- **Greedy's threshold is itself uncertain** (±225 points), §3.1.
- **Throughput was measured on single runs.** The 4-parallel speed on the fanless Air is unknown until N2; the N2 budget (6M steps) is a best guess.

### 7. Next steps

1. **N1 (done):** PPO × 3 seeds ran end to end in about 60 minutes per run (§3.6). The pipeline is ready for DQN batches.
2. **N2 (launched 2026-11-18 03:31):** vanilla DQN × 4 seeds, 6M steps each. This confirms gate 3 and measures the sustained 4-parallel speed that sets the N3/N4 budget. In the first minutes each run trained at about 970 env steps/s, so 6M steps should take about 1.7 hours if throttling doesn't slow it further. Results go in Entry 3.
3. **Proposed diagnostic:** log the action gap and the fraction of states where the greedy move changed since the last validation. That's cheap and directly tests the §5 hypothesis. To decide before N3.
4. **N3 (11-20):** the 12-config sweep. Given §5, the target-sync interval (1k vs 10k) is the setting most likely to matter, because slower target updates usually stabilize the policy.

### 8. Questions for Farhan

1. Why is Q(s, a) for an illegal move never trained, and what exactly would go wrong if the TD target took the max over *all* four moves?
2. The preview's typical Q is about 19, which is about 1,900 points of *discounted* future score. With γ = 0.99, the effective horizon is about 100 moves. Is 1,900 plausible for a board partway through a ~2,000-point game? Rough check: what's the average reward per move?
3. Why does a tiny action gap make the greedy policy jumpy even when the Q-values are accurate to within a few points? Sketch what happens to the argmax when each Q has noise of ±3 points.
4. In example 4.2, how would an afterstate learner compare "up" and "down" on that board? What would it need to know that DQN doesn't?
5. Prediction before N2: will 6M steps reach greedy's 3,085 on all 4 seeds? Write your guess down; it's more informative after the results arrive.

### References

- Bellemare, M. G., Ostrovski, G., Guez, A., Thomas, P. S., & Munos, R. (2016). Increasing the action gap: New operators for reinforcement learning. *AAAI*.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), §6.8 "Games, Afterstates, and Other Special Cases". MIT Press.
- Szubert, M., & Jaśkowski, W. (2014). Temporal difference learning of N-tuple networks for the game 2048. *IEEE Conference on Computational Intelligence and Games*.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.
- Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N. (2016). Dueling network architectures for deep reinforcement learning. *ICML*.

<details>
<summary>Reproduce this entry</summary>

```bash
source .venv/bin/activate
python -m rl2048.evaluation baselines                               # §3.1
python scripts/cartpole_gate.py --seeds 0 1 2                       # §3.2, gate 2
pytest tests/test_dqn_interface.py                                  # §3.2, gate 1
python -m rl2048.runner --config configs/dqn_preview.json --seed 0  # §3.3
```
The §3.4 diagnostics: `python scripts/diagnostics.py results/dqn-preview-s0` (loads the local-only `checkpoints/best.pt`, plays validation seeds 100,000–100,019, writes `results/dqn-preview-s0/diagnostics.json`).
</details>

---

## 2026-11-18 · Entry 3: N2, vanilla DQN on 4 seeds: past random, level with greedy

**Status:** preliminary. 4 training seeds, but the **default, untuned** config; the plan's formal answer to the first question is N4 (tuned config, fresh seeds).
**Authors:** Claude, with Farhan (ReplayBuffer, launched the batch).
**Batch:** `results/batches/n2-dqn-20261118-0331/` (`configs/batches/n2_dqn.json`, config `configs/dqn_n2.json`).
**Results:** `results/dqn-n2-s{0,1,2,3}/` (config, metrics, `eval.json`; checkpoints kept locally, not in git).

### Abstract

N2 trained the vanilla DQN from Entry 2 on 4 seeds × 6M steps, 4 runs in parallel on the fanless MacBook Air, overnight. **Gate 3 passes clearly**: every seed scored about 3× random. On the 200 eval games, the four best-by-validation checkpoints scored **3,245, 3,382, 3,972 and 3,009** against greedy's 3,085. Pooled over 800 games the mean is **3,402 (95% CI 3,279–3,529)**, entirely above greedy, and 22% of games reach 512 (greedy: 14.5%). The strict pass rule still **fails**, because seed 3 lands just below greedy. That makes the honest summary "level with greedy, probably slightly better, not yet reliably better." Runs kept a steady **~1,020 env steps/s each** (63% of single-run speed), so the N3/N4 budget is **6.5M steps** per run. Two diagnostics point at what to fix next. First, Q-values were inflated far beyond any real return early in training (seed 0's peak, 50,400 points, is 3× the highest total score of any N2 eval game), and the kept checkpoints still predict 19–40% more than they actually earn. Second, validation scores swing by ~3 standard errors between checkpoints.

### 1. Question and hypotheses

N2 had two planned jobs (PLAN.md §5–6): validity gate 3, and measuring sustained 4-parallel throughput. Entry 2 added the third question: do more steps close the gap to greedy?

| | Hypothesis (stated before the run) | Test | Source |
|---|---|---|---|
| H1 | Gate 3: DQN clearly beats random on 2048. | Every seed's eval CI above random's (1,016–1,160) | PLAN.md §3 |
| H2 | 4 runs in parallel keep ≥ 60% of single-run speed, sustained, and 6M steps fit the 2 h cap. | Steps/s over each run's last 60 min vs the preview's 1,618 | PLAN.md §5 |
| H3 | *(exploratory)* With ~12× the preview's budget, DQN reaches greedy. | Pass rule, PLAN.md §2 | Entry 2 §5 |
| H4 | *(exploratory)* The action gap grows with training. | Same measurement as Entry 2 §3.4 on the N2 checkpoints | Entry 2 §6 |

### 2. Methods

- **Agent and config:** unchanged from Entry 2 §2.2 (lr 3×10⁻⁴, γ 0.99, target sync 1,000, buffer 200k, batch 64, ε 1.0 → 0.05 over the first 1.2M steps). Only the budget changed: **6M env steps** per run.
- **Seeds:** training seeds 0–3 (training games from 1,000,000 + 1,000 × seed). Validation every 600k steps on seeds 100,000–100,049. Each run's best checkpoint by validation then played eval seeds 0–199 once.
- **Compute:** `python scripts/launch_batch.py configs/batches/n2_dqn.json`, 4 runs in parallel, one torch thread each, on AC power, lid open, started 03:31 and finished 05:09.
- **Statistics:** percentile bootstrap, 10,000 resamples (Entry 2 §2.4). The pass rule is `rl2048.evaluation.pass_rule`, run as shown in the reproduce block.
- **Diagnostics (§3.4):** each kept checkpoint plays validation seeds 100,000–100,019 greedily; we record the gap between the two best legal Q-values, how often an illegal move has the top Q, and the real discounted return from each position ($`G_t = \sum_k \gamma^k r_{t+k}`$, γ = 0.99, in points) next to the Q-value of the move taken.

### 3. Results

**3.1 Gate 3 and the comparison with greedy** (`results/dqn-n2-s*/eval.json`, `results/baselines/*/eval.json`)

| Agent | Mean | 95% CI | Median | ≥ 256 | ≥ 512 | ≥ 1024 | Kept checkpoint |
|---|---:|---|---:|---:|---:|---:|---|
| Random | 1,087 | 1,016–1,160 | 1,070 | 7.5% | 0% | 0% | |
| Greedy | 3,085 | 2,866–3,317 | 2,818 | 58.0% | 14.5% | 0% | |
| DQN seed 0 | 3,245 | 3,072–3,424 | 3,246 | 79.0% | 15.0% | 0% | 4.8M steps (val 3,311) |
| DQN seed 1 | 3,382 | 3,128–3,651 | 3,116 | 70.0% | 22.5% | 0.5% | 4.2M (val 3,446) |
| DQN seed 2 | **3,972** | 3,669–4,280 | 3,532 | 75.0% | 34.5% | 1.5% | 5.4M (val 3,570) |
| DQN seed 3 | 3,009 | 2,811–3,215 | 2,768 | 68.5% | 16.0% | 0.5% | 4.2M (val 2,895) |
| **DQN pooled** (800 games) | **3,402** | **3,279–3,529** | | 73.1% | 22.0% | 0.6% | |

![Figure 7: N2 scores against the baselines](docs/media/n2_scores.png)

*Figure 7. Each N2 seed and the pooled mean, with 95% bootstrap intervals, against random and greedy on the same 200 eval games.*

![Figure 8: largest tile reached](docs/media/n2_tiles.png)

*Figure 8. Share of eval games whose largest tile reaches each size. DQN's lead over greedy shows up at 256 and 512; neither gets to 1024 more than a handful of times.*

**Pass rule** (PLAN.md §2), output of `python -m rl2048.evaluation compare results/dqn-n2-s{0,1,2,3}`:

| Condition | Result |
|---|---|
| Every seed's mean > 3,085 | **No**: 3,245, 3,382, 3,972, **3,009** |
| Pooled 95% CI above 3,085 | Yes: 3,279–3,529 |
| **Passed** | **No** |

Seeds 0–2 alone would pass (pooled 3,533, CI 3,387–3,683). That subset is **not** a valid test: N2 was planned with 4 seeds, and dropping the one that failed after seeing it is exactly the selection the rule exists to prevent.

**3.2 Throughput** (`results/batches/n2-dqn-20261118-0331/summary.md`, `results/dqn-preview-s0/metrics.jsonl`)

| | Steps/s per run | Total steps/s |
|---|---:|---:|
| Single run (DQN preview, 500k steps) | 1,618 | 1,618 |
| 4 in parallel, sustained over the last 60 min | 1,021–1,027 | ~4,100 |
| Ratio | **63%** of single-run | 2.5× single-run |

- Speed per million steps stayed flat from start to end (993, 1,025, 1,028, 1,037, 1,020, 1,015 steps/s for seed 0), so the fanless Air did **not** throttle further over 98 minutes on AC power.
- Every run finished 6M steps in about 1 h 38 min, under the 2 h cap.
- **Budget rule** (PLAN.md §5): 90% × 7,200 s × 1,021 steps/s = 6.62M. **Proposed N3/N4 budget: 6.5M steps** (about 1 h 46 min per run). That means 12 configs = 3 rounds of 4 ≈ 5.5 h, which fits one night.
- 63% is above the 60% threshold, so 4-parallel stays; no 3-parallel trial is needed.

**3.3 Learning curves** (`results/dqn-n2-s*/metrics.jsonl`, rows with `"kind": "val"`)

![Figure 9: N2 validation learning curves](docs/media/n2_learning_curves.png)

*Figure 9. Validation mean (50 games) every 600k steps. Large dots mark the checkpoint each seed kept.*

- Every seed starts near random while ε is high, then climbs steadily from about 1.8M to 4M steps.
- After that the curves stop rising cleanly and **jump**: seed 2 went 2,142 → 3,570 → 2,269 across its last three validations. With a per-game standard deviation of about 2,200, a 50-game mean has a standard error of about 316, so a drop of 1,301 is about **2.9 standard errors** of the difference (treating the two validations as independent; they share seeds, and per-game validation scores are only saved from N3 on). That's the same instability as Entry 2, at a higher level.
- The *final* checkpoint was worse than the kept one in all 4 seeds (3,002, 2,590, 2,269, 2,515), so keeping the best checkpoint again mattered.
- Eval minus validation for the kept checkpoints: −67, −64, +402, +114 (mean +96). Unlike PPO in Entry 2 §3.6, no selection optimism is visible here; with 50-game validation, it's within noise either way.

**3.4 Diagnostics on the kept checkpoints** (20 validation games each; `results/dqn-preview-s0/diagnostics.json`, `results/dqn-n2-s*/diagnostics.json`, made by `scripts/diagnostics.py`)

| | Preview (Entry 2) | N2 s0 | N2 s1 | N2 s2 | N2 s3 |
|---|---:|---:|---:|---:|---:|
| Median action gap, points | 2.2 | 8.2 | 5.3 | 4.8 | 7.7 |
| Gap as % of the value | 0.12% | 0.61% | 0.46% | 0.41% | 0.66% |
| Positions where an *illegal* move has the top Q | 19.7% | 24.8% | 26.0% | 26.2% | 24.8% |
| Mean Q of the chosen move, points | 1,930 | 1,262 | 1,106 | 1,142 | 1,098 |
| Real discounted return from those positions, points | 623 | 902 | 923 | 837 | 920 |
| Over-estimate | +210% | +40% | +20% | +36% | +19% |

![Figure 10: Q over-estimation during training](docs/media/n2_q_overestimation.png)

*Figure 10. Mean Q of the replayed actions during training, converted to points, on a log scale. The band is the real discounted return measured for the kept checkpoints only, under greedy play; the curves average over replayed positions from ε-greedy play at every stage of training. So the band is a reference level, not the true value of each point on the curves.*

- **Over-estimation is large and systematic.** Q peaked at 8,200–50,400 points. The one comparison that needs no assumptions: seed 0's peak (50,400) is 3× the highest *total* score of any N2 eval game (16,320), and a discounted future score can never exceed what a whole game scores. So that value was impossible under any policy. For the other seeds (peaks 8,200–14,800), the comparison with the kept checkpoints' ~900 (about 9–16×) is indicative only, since it mixes different policies and positions *(reworded 2026-11-18 after review; an earlier version said "up to ~50×")*. For 3 of 4 seeds the peak came at 1.1–1.2M steps, just as ε reached its floor. It then decayed over the next 2–3M steps.
- **The kept checkpoints still over-estimate**, and the comparison there *is* like-for-like (same checkpoint, same positions): +19% to +40% for N2, and +210% for the Day 1 preview. Longer training shrank the bias without removing it.
- **H4 is supported, but the gap is still small.** The action gap grew about 4× compared with the preview, but remains under 1% of the value. It doesn't explain the differences *between* seeds: seed 2 had the smallest gap and the best score.

**3.5 Watching N2 play**

![Figure 11: greedy and DQN on the same game](docs/media/n2_vs_greedy_100000.gif)

*Figure 11. Greedy (left) and DQN seed 2 (right) on validation game 100,000, the same game used for the Day 1 GIFs. It was picked before seeing the result: **DQN loses this one**, 1,716 to 2,532. Over the 200 eval games DQN seed 2 outscores greedy on the same seed in 63% of games; the other seeds do so in 52–55%.*

![Figure 12: DQN's best validation game](docs/media/n2_best_game_1024.gif)

*Figure 12. The last 60 moves of DQN seed 2's **best** game out of its 50 validation games (seed 100,031, score 9,924, reaches 1024). Chosen for being the best, so it shows what the agent can do, not what it usually does (its validation median is 3,380).*

Replay files: `results/replays/dqn-n2-s2_100000.json`, `results/replays/dqn-n2-s2_100031.json`, `results/replays/greedy_100000.json`. The 2D and 3D viewers from Entry 2 §3.5 play them (`python scripts/build_viewers.py`).

### 4. Worked examples

**4.1 A real decision: DQN has learned "keep the big tiles at the top"** (seed 2, validation game 100,000, move 101, score 832)

```
 16  32  64  32
  8  16  32   8
  2   4   8   8
  2   ·   ·   ·
```

| Move | Points now | Q (expected future points) |
|---|---:|---:|
| up | 20 (2+2, 8+8) | **1,424.1** ← chosen |
| right | 16 | 1,421.8 |
| left | 16 | 1,417.1 |
| down | 20 | 1,324.5 |

- **Up and down score the same 20 points now**, so greedy can't tell them apart. DQN values down **about 100 points lower**: moving down drags the 64 and the top row out of the top edge. Corner/edge discipline is the classic human strategy, and nothing in the reward mentions it, so DQN learned it from consequences.
- **The three sensible moves are within 7 points of each other** out of ~1,420. That's the action gap: the network is confident about avoiding "down", but nearly indifferent among the rest.

**4.2 Is a Q of ~1,100 points plausible?** (Entry 2, question 2)
- Seed 2 averaged 3,972 points over 304 moves per eval game, about **13 points per move**.
- With γ = 0.99, an endless stream of 13 points per move is worth $`13 / (1 - 0.99) = 1{,}300`$ points.
- Games end, though (about 300 moves on average), so the real discounted return is lower: 837 measured.
- The network says 1,142. That's in the right range, but 36% too high: §3.4's over-estimate.

**4.3 Why the max over-estimates.** Suppose all four moves are truly worth 900 points, and the network's estimates carry independent noise of ±50 points. The target takes the max of four noisy numbers. The expected maximum of 4 standard normal draws is about +1.03σ (Thrun & Schwartz, 1993), so on average the target says about **951**, not 900. The network learns from that target, its estimates rise, the next max is taken over the risen values, and the error compounds through bootstrapping. Early in training, when the noise is huge, this feedback loop is what Figure 10 shows. Double DQN (van Hasselt et al., 2016) breaks it by using the online network to *choose* the move and the target network to *score* it.

**4.4 Why seed 3 failing doesn't mean "worse than greedy".** Seed 3's 95% CI is 2,811–3,215, and it contains 3,085. On its own, seed 3 is indistinguishable from greedy. The rule asks every seed to be *above* greedy's mean, which demands that DQN be reliably better on every training run, not just on average. With between-seed spread as large as N2's (3,009 to 3,972, CIs that don't overlap between seeds 2 and 3), a method whose average is only ~300 points above greedy will often fail that test. It passes only with a bigger margin or less seed variance.

### 5. Discussion

**Gate 3 passes; DQN is valid to compare (H1 supported).** All three validity gates are now passed, so a negative result from here on would be a real negative result, not a bug (PLAN.md §3).

**Vanilla DQN, untuned, is level with greedy and probably slightly better (H3 partly supported).** The pooled evidence is clear: 3,402 with a CI wholly above 3,085, a higher median, and more 512 tiles. But the pre-registered rule fails, because one of four agents didn't clear the bar. That rule was written for exactly this case: a method that wins on average but not reliably across training runs. Both statements are true at once, and the rule decides which one we report.

**The bottleneck is reliability, not ceiling.** The curves were still rising at 4–5M steps, and the best checkpoint of every seed came in the second half. But the policy oscillates by ~3 standard errors between validations, and seeds differ by almost 1,000 points. Two things look responsible:
- **Over-estimation** (Figure 10). Values far above reality for the first 2–3M steps mean much of the budget is spent unlearning inflated estimates.
- **A small action gap** (§3.4). Ranking moves depends on differences of under 1% of the value, so small weight changes reshuffle the policy.

The plan already has a remedy for each: Double DQN for over-estimation (N5), and afterstate learning for the action gap (N6–N7). The N3 sweep comes first, and slower target syncs (10k) and lower γ (0.95) both shrink the over-estimation feedback loop. That makes them the most likely winners of the sweep.

**Throughput is better than feared (H2 supported).** 63% of single-run speed with no further throttling over 98 minutes means a full 12-config sweep fits in one night, with a 6.5M budget.

### 6. Limitations

- **Untuned config.** N2 is one config; the formal test of the first question is N4, after the sweep.
- **The eval seeds have now been seen.** N2 played eval seeds 0–199, as every final agent does. To keep them clean, **nothing in N3 may be chosen using `eval.json`**: the sweep ranks configs on validation only (PLAN.md §4). I recommend N4 also uses new training seeds (e.g. 10–12) rather than reusing 0–3.
- **The calibration check is small and not like-for-like.** It uses 20 games per seed. Also, the training-time Q in Figure 10 is averaged over replayed (ε-greedy) positions, while the band is measured under greedy play.
- **Same-seed win rates are only loosely paired.** DQN and greedy start from the same board, but the games diverge after the first different move.
- **Throughput was measured on one night, on AC.** Battery or a warmer room would be slower. The 10% budget margin covers some of that.

### 7. Next steps

1. **N3 budget: 6.5M steps per run, 4 in parallel** (§3.2). That needs a PLAN.md note, since §5 asked for the measured number; to confirm with Farhan.
2. **N3 sweep** (PLAN.md §4): lr {1e-4, 3e-4, 1e-3} × target sync {1k, 10k} × γ {0.95, 0.99}, 1 seed, ranked on validation. N2 says to watch over-estimation and stability, not just the best validation score.
3. **Proposed logging for N3** (from Entry 2): log the action gap and the fraction of states whose greedy move changed since the last validation. Figure 10 suggests adding the over-estimation ratio as well. All three are cheap.
4. **N4:** top 2 configs × 3 fresh training seeds → eval → the formal answer to the first question.

### 8. Questions for Farhan

1. Before reading 4.3: why does taking the **max** of noisy estimates bias the target upward, when the noise itself averages to zero? What happens to that bias with 4 legal moves vs 2?
2. The Q peak lands right where ε reaches 0.05 in 3 of 4 seeds. Give one reason the switch from mostly-random to mostly-greedy play could inflate Q, and one way to test it.
3. Seed 3 is the only failure, and its CI contains 3,085. Was the pass rule too strict, or did it do its job? What would you have concluded from a rule that only checked the pooled CI?
4. In 4.1, why does "down" cost about 100 points of *future* value when it scores the same 20 points now? Point to the tile that matters.
5. Your N2 prediction from Entry 2: how close was it? What do you predict the best N3 config will be, and why?
6. If you had to bet on N5 vs N6–N7: does Double DQN or afterstate learning close more of the reliability gap? Write the guess down.

### References

- Bellemare, M. G., et al. (2016). Increasing the action gap: New operators for reinforcement learning. *AAAI*.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), §6.7 "Maximization Bias and Double Learning", §6.8 "Afterstates", §11.3 "The Deadly Triad". MIT Press.
- Thrun, S., & Schwartz, A. (1993). Issues in using function approximation for reinforcement learning. *Connectionist Models Summer School*.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.

<details>
<summary>Reproduce this entry</summary>

```bash
source .venv/bin/activate
python scripts/launch_batch.py configs/batches/n2_dqn.json                      # the batch (about 1 h 40 min)
python -m rl2048.evaluation compare results/dqn-n2-s{0,1,2,3}                   # §3.1, pass rule
python scripts/make_figures.py                                                  # Figures 7-10
python scripts/replay.py --seed 100000 results/dqn-n2-s2 greedy                 # §3.5 replays
python scripts/replay.py --seed 100031 results/dqn-n2-s2
python scripts/render_replays.py results/replays/greedy_100000.json results/replays/dqn-n2-s2_100000.json \
    --every 2 --title "Greedy vs DQN N2 · validation game 100,000" --out docs/media/n2_vs_greedy_100000.gif
python scripts/render_replays.py results/replays/dqn-n2-s2_100031.json --last 60 \
    --title "DQN N2 · best of 50 games" --out docs/media/n2_best_game_1024.gif
```
The §3.4 diagnostics: `python scripts/diagnostics.py results/dqn-preview-s0 results/dqn-n2-s{0,1,2,3}`. It loads each local-only `checkpoints/best.pt`, plays validation seeds 100,000–100,019 greedily over legal moves, compares the chosen move's Q × 100 with the discounted sum of later points (γ = 0.99), and writes `results/<run>/diagnostics.json`. The best validation game was found by replaying seeds 100,000–100,049; their mean (3,569.52) matches the checkpoint's recorded validation mean exactly.
</details>

---

## 2026-11-18 · Entry 4: N3, a 12-config sweep. γ matters, target sync doesn't (for score), and N2's config was already near the top

**Status:** preliminary. **1 training seed per config**, ranked on validation only; the eval seeds were not played. N4 (top 2 × 3 fresh seeds) is the formal test.
**Authors:** Claude, with Farhan (launched the batch, chose the ranking rule).
**Batch:** `results/batches/n3-sweep-20261118-1443/` (`configs/batches/n3_sweep.json`, configs `configs/n3/*.json`).
**Results:** `results/dqn-n3-*-s0/` (config, metrics with per-game validation scores, `val_only.json`, `diagnostics.json`); ranking in `results/batches/n3-sweep-20261118-1443/ranking.{md,json}`, made by `scripts/n3_report.py`.

### Abstract

N3 trained the vanilla DQN with 12 settings: learning rate {1e-4, 3e-4, 1e-3} × target-network sync {1k, 10k steps} × discount γ {0.95, 0.99}, one training seed each, 4 at a time, mostly on battery. No run reached the planned 6.5M steps inside the 2 h cap, but every run reached the **5.2M** validation check, so configs are ranked on the mean of their **3.9M, 4.55M and 5.2M** checks (PLAN.md §4, fixed before the ranking was computed). The top two are **lr 3e-4 · sync 10k · γ 0.99 (3,244, 95% CI 2,988–3,495)** and **lr 3e-4 · sync 1k · γ 0.99 (3,214, 2,950–3,476)**. They're tied (paired gap +30, CI −356 to +414), and the second is exactly N2's config. Greedy scores 2,773 on the same 50 validation games. The clearest effect is the discount: **γ 0.99 beat γ 0.95 in all 6 matched pairs**, by 141 to 1,349 points (5 of 6 CIs exclude zero). Target sync had no consistent effect on score, but at γ 0.99 the slow 10k sync **cut the early Q blow-up by 1.4–40×** (peak Q 3,006 vs 30,819 points at lr 3e-4). That fits Entry 3's over-estimation story, even though it didn't show up in the score.

### 1. Question and hypotheses

N3's job (PLAN.md §5–6) is to pick 2 configs for N4. Entry 3 §5 predicted which settings would win, before N3 ran:

| | Hypothesis (stated before the run) | Test | Source |
|---|---|---|---|
| H1 | Slower target syncs (10k) and lower γ (0.95) shrink the over-estimation feedback loop, which makes them "the most likely winners of the sweep". | Ranking; paired comparisons within matched pairs | Entry 3 §5 |
| H2 | A 10k sync reduces Q over-estimation. | Peak training Q and kept-checkpoint calibration, sync 10k vs 1k at matched lr and γ | Entry 3 §5 |
| H3 | 12 configs × 6.5M steps fit one night at 4-parallel. | Steps reached within the 2 h cap | Entry 3 §3.2 |

### 2. Methods

- **Agent:** unchanged from N2 (Entry 3 §2): one-hot 256-input MLP, Huber loss, legal-action masking, buffer 200k, batch 64, ε 1.0 → 0.05 over the first 20% of steps (1.3M), reward ÷ 100. Only lr, `target_sync` and γ vary.
- **Seeds:** training seed 0 for every config (training games from 1,000,000). Validation every 650k steps on seeds 100,000–100,049, with the 50 per-game scores saved. `"final_eval": false`, so no run played eval seeds 0–199 (§3.1 confirms none wrote `eval.json`).
- **Compute:** `python scripts/launch_batch.py configs/batches/n3_sweep.json`, 4 in parallel, 2 h cap each, started 14:43, finished 21:45. The laptop was on battery for most of it and slept once for about 23 minutes. The cap clock doesn't count sleep (`time.monotonic` on macOS stops during sleep), so no run lost training time to it.
- **Ranking rule** (PLAN.md §4): a config's score is the mean of its three validation means at 3.9M, 4.55M and 5.2M. Each check plays the same 50 seeds, so each seed gets the average of its 3 scores. The score's 95% CI is a percentile bootstrap over those 50 per-seed averages (10,000 resamples). "Tied with #1" means the bootstrap CI of the per-seed difference (leader − config) includes 0.
- **How the rule was set.** PLAN.md said "best validation". During the run we switched to a 3-check average, to stop one lucky check deciding the ranking (§4.2). The window was first set at ≤ 5.85M. It moved to ≤ 5.2M when round 2 stopped at 5.59M, short of the 5.85M check. Before that move I had seen some round-1 validation numbers (one config's last three checks, and another's kept checkpoint), but no round-2 or round-3 scores and no ranking. The move was forced by step counts, not scores. §3.2 shows the old rule picks the same top 2 within the same window.
- **Diagnostics:** `scripts/diagnostics.py`, unchanged from Entry 3: each kept checkpoint plays validation seeds 100,000–100,019 greedily over legal moves. It records the action gap, how often the top Q is illegal, and the chosen move's Q against the real discounted return (with that config's own γ).

### 3. Results

**3.1 Ranking** (`results/batches/n3-sweep-20261118-1443/ranking.md`)

| # | lr | sync | γ | Score [95% CI] | Checks 3.9M / 4.55M / 5.2M | Gap to #1 [95% CI] |
|---:|---|---|---|---|---|---|
| **1** | 3e-4 | 10k | 0.99 | **3,244** [2,988, 3,495] | 3,324 / 3,272 / 3,134 | |
| **2** | 3e-4 | 1k | 0.99 | **3,214** [2,950, 3,476] | 2,584 / 3,395 / 3,662 | +30 [−356, +414] **tie** |
| 3 | 3e-4 | 10k | 0.95 | 2,584 [2,349, 2,821] | 1,958 / 3,071 / 2,723 | +659 [+328, +982] |
| 4 | 1e-4 | 10k | 0.99 | 2,504 [2,269, 2,738] | 1,509 / 2,765 / 3,236 | +740 [+423, +1,060] |
| 5 | 1e-4 | 1k | 0.99 | 2,353 [2,141, 2,568] | 2,789 / 2,149 / 2,121 | +891 [+587, +1,189] |
| 6 | 1e-3 | 1k | 0.99 | 2,341 [2,144, 2,549] | 2,871 / 2,496 / 1,656 | +902 [+527, +1,258] |
| 7 | 1e-4 | 1k | 0.95 | 2,212 [2,019, 2,415] | 1,890 / 1,530 / 3,217 | +1,031 [+675, +1,363] |
| 8 | 3e-4 | 1k | 0.95 | 1,865 [1,713, 2,021] | 1,725 / 1,843 / 2,027 | +1,379 [+1,076, +1,675] |
| 9 | 1e-4 | 10k | 0.95 | 1,804 [1,651, 1,955] | 1,524 / 1,926 / 1,962 | +1,440 [+1,127, +1,743] |
| 10 | 1e-3 | 10k | 0.99 | 1,723 [1,603, 1,853] | 1,225 / 1,976 / 1,969 | +1,520 [+1,203, +1,830] |
| 11 | 1e-3 | 10k | 0.95 | 1,455 [1,355, 1,556] | 1,600 / 1,220 / 1,543 | +1,789 [+1,558, +2,014] |
| 12 | 1e-3 | 1k | 0.95 | 1,419 [1,292, 1,553] | 634 / 1,575 / 2,048 | +1,824 [+1,564, +2,088] |
| | **Greedy**, same 50 seeds | | | 2,773 [2,423, 3,155] | | |

![Figure 13: N3 ranking](docs/media/n3_ranking.png)

*Figure 13. Each config's score (mean of the 3.9M, 4.55M and 5.2M checks) with a 95% bootstrap CI over the 50 validation seeds. Colour = learning rate. Dashed line and band: greedy on the same seeds. The CIs reflect game-to-game noise only, not training-seed noise (§6).*

- **Top 2 for N4:** lr 3e-4 · sync 10k · γ 0.99, and lr 3e-4 · sync 1k · γ 0.99 (= N2's config).
- **Against greedy on the same seeds** (paired): #1 is +471 points [+14, +920], #2 is +441 [−46, +912]. Only the top 2 sit above greedy's mean; #1's paired CI barely excludes 0. This is validation, one training seed: a hint for N4, not a result.
- **Eval seeds untouched:** no N3 run directory contains `eval.json`; all 12 have `val_only.json` with `"held_out": true`.

**3.2 What each setting did** (from `ranking.json`; paired over the 50 seeds within matched pairs)

| Comparison | Mean of 6 configs each | Matched pairs (paired difference, 95% CI) |
|---|---|---|
| **γ 0.99 − γ 0.95** | 2,563 vs 1,890 | +141 [−174, +452] · +700 [+424, +982] · +1,349 [+1,032, +1,665] · +659 [+328, +982] · +922 [+671, +1,183] · +269 [+88, +458] → **6 of 6 positive, 5 exclude 0** |
| **sync 10k − sync 1k** | 2,219 vs 2,234 | −409 · +150 · +719 · +30 · +35 · −618 → **mixed: 1 clearly up (+719 [+470, +981]), 2 clearly down (−409 [−657, −161], −618 [−835, −414]), 3 within noise** |
| **lr** (mean of 4) | 1e-4: 2,218 · **3e-4: 2,727** · 1e-3: 1,735 | 3e-4 holds the top 3 places; 1e-3 holds 3 of the bottom 4 |

(Pairs for γ are listed lr 1e-4 sync 1k, 1e-4 10k, 3e-4 1k, 3e-4 10k, 1e-3 1k, 1e-3 10k; for sync, lr 1e-4 γ 0.95, 1e-4 0.99, 3e-4 0.95, 3e-4 0.99, 1e-3 0.95, 1e-3 0.99.)

**Would the old rule have picked differently?** Best single validation, any step: #1 is lr 3e-4 · sync 1k · γ 0.99 (3,662), and #2 is lr 1e-4 · sync 1k · γ 0.99 (3,494). But that 3,494 came at the 5.85M check, which only round 1 reached, because round 1 ran on a faster machine state. Restricted to checks ≤ 5.2M, the old rule picks the **same top 2** as the average rule. So the rule change did not change the outcome; it changed how confident we can be in it.

**3.3 Learning curves** (`results/dqn-n3-*-s0/metrics.jsonl`, `"kind": "val"` rows)

![Figure 14: N3 validation curves](docs/media/n3_learning_curves.png)

*Figure 14. Validation mean every 650k steps, one panel per learning rate; colour = sync and γ, the same in every panel. Shaded: the three checks used for ranking. Dashed: greedy on the same seeds.*

- **lr 1e-3** rises early (several configs reach ~2,000 by 1.3–2M steps) and then stalls or falls. It's the only learning rate where **no** config is above greedy at the end of the window.
- **lr 1e-4** learns more slowly. Its best configs only catch up at 5–6M steps, and two of its four configs were still rising at their last check (5.85M), so it might do better with more budget.
- **Swings are large everywhere.** The largest jump between consecutive checks (≤ 5.2M) is 1,700 points, for #2 (1,643 → 3,343 between 1.95M and 2.6M; then 3,197 → 2,584 → 3,395 around the window). #1 is the steadiest of the top 6, with a largest swing of 698.

**3.4 Over-estimation by setting** (`results/dqn-n3-*-s0/metrics.jsonl` `q_mean` × 100 up to 5.2M; `results/dqn-n3-*-s0/diagnostics.json`)

| lr | sync | γ | Peak training Q, points (at step) | Kept checkpoint: Q of chosen move / real return | Over-estimate |
|---|---|---|---|---|---:|
| 3e-4 | **1k** | 0.99 | **30,819** (0.57M) | 1,196 / 911 | +31% |
| 3e-4 | **10k** | 0.99 | 3,006 (1.43M) | 1,205 / 959 | +26% |
| 1e-3 | **1k** | 0.99 | **39,234** (0.88M) | 1,301 / 865 | +50% |
| 1e-3 | **10k** | 0.99 | 993 (1.55M) | 909 / 732 | +24% |
| 1e-4 | **1k** | 0.99 | 2,606 (0.23M) | 1,308 / 1,024 | +28% |
| 1e-4 | **10k** | 0.99 | 1,898 (1.61M) | 1,299 / 939 | +38% |
| all six γ 0.95 configs | | 0.95 | 245–363 | 214–258 / 195–255 | +1% to +25% |

- **H2, supported for the early blow-up, not the residual bias.** At γ 0.99, the 10k sync cut the peak by 10× at lr 3e-4 and 40× at lr 1e-3, the same runaway Entry 3 Figure 10 showed. By the kept checkpoint, though, both syncs over-estimate by similar amounts: +24% to +38% at sync 10k, +28% to +50% at sync 1k. A slow target stops the feedback loop from exploding, but doesn't remove the max bias itself.
- **γ 0.95 barely over-estimates** (peak Q ≤ 363 points, kept checkpoints +1 to +25%). A shorter horizon means smaller targets, and less room for the bias to compound. It still lost every matched pair.
- **Action gaps** at the kept checkpoints are 0.8–6.7 points (0.25–2.3% of the value). Illegal top moves appear in 14–29% of positions. Neither changed meaningfully from N2.

**3.5 Throughput: H3 not met** (`results/batches/n3-sweep-20261118-1443/summary.md`)

| Round | Configs | Sustained steps/s (last 60 min) | Steps reached at the 2 h cap |
|---|---|---:|---:|
| 1 | lr 1e-4 | 850–854 | 6.21–6.24M |
| 2 | lr 3e-4 | 711–715 | 5.57–5.60M |
| 3 | lr 1e-3 | 724–731 | 5.54–5.59M |

N2 sustained 1,021 steps/s on AC power. N3 ran mostly on battery, and round 2 ran while the battery was low: 70–84% of N2's speed. Every run was stopped by the cap, and the launcher scored its best checkpoint up to that point (`timeout+evaluated`). The 6.5M budget only fits on AC.

**3.6 Dead units in the second hidden layer** *(added 2026-11-19, found while drawing the README's network diagram)* (`python scripts/dead_units.py ...`, kept checkpoints, validation seeds 100,000–100,019)

A ReLU unit is "dead" if it outputs 0 on every input. It then passes no gradient, so it usually never recovers. Counting, for each kept checkpoint, how many of the 256 units in each hidden layer fire in at least one position ("ever"), and on an average position ("mean"):

| lr | Runs | Layer 1: ever fire | Layer 2: ever fire | Layer 2: fire per position |
|---|---|---|---|---|
| 1e-4 | 4 N3 configs | 256 | **109–239** | 14.9–35.7 |
| 3e-4 | 4 N3 configs + 4 N2 seeds | 255–256 | **28–103** | 5.3–13.6 |
| 1e-3 | 4 N3 configs | 221–256 | **7–55** | 1.6–3.2 |

- **The first layer is fully alive everywhere; most of the second layer is dead**, except at lr 1e-4. N2 seed 2, the best N2 agent, decides with only 28 live units in layer 2 (6.5 on a typical position). Effectively, the network is 256 → 256 → ~28 → 4.
- **Dead units rise with the learning rate.** lr 1e-4 keeps the most live units in all 4 sync × γ combinations, and lr 1e-3 the fewest in 3 of 4 (the exception: sync 10k, γ 0.95, where lr 3e-4 keeps 30 and lr 1e-3 keeps 55). No lr 1e-4 config keeps fewer than 109. A likely mechanism: large updates (and the Q blow-ups of §3.4, largest at lr 1e-3) push a unit's bias so negative that it never fires again.
- **More live units is not the same as a better agent.** lr 1e-4 keeps the most and ranks mid-table; lr 3e-4 wins with a quarter of layer 2 alive. Dead units may limit lr 1e-3, but this is a correlation over 12 single-seed runs whose checkpoints come from different steps, not a demonstrated cause.
- Worth tracking in N4/N5 (e.g. live units over training), and a candidate fix if capacity turns out to matter: a smaller learning rate later in training, or a leaky ReLU.

### 4. Worked examples

**4.1 Computing #2's score by hand.** Its three checks are 2,584, 3,395 and 3,662, so the mean is (2,584 + 3,395 + 3,662) / 3 = 9,641 / 3 = **3,213.7**, matching `ranking.json` (3,214). The CI comes from the 50 per-seed averages. For example, seed 100,000 contributes the mean of its 3 scores in those checks, so its noise is averaged before the bootstrap. That's why a 3-check score has a tighter CI than one 50-game check: each seed's own luck is partly averaged out. For #2, the SD across seeds is 1,732–1,943 points within one check, and 965 for the 3-check averages (`metrics.jsonl`, `ranking.json`).

**4.2 Why "best of 10 checks" is optimistic: the same maths as Entry 3 §4.3.** A config's validation mean has a standard error of about σ/√50. With a per-seed SD of about 1,800 points within one check (1,426–1,943 for the top two configs' in-window checks), that's about 250 points. Suppose a config's true level stayed flat across its 8 checks up to 5.2M. The expected **maximum** of 8 noisy readings is about 1.42 standard errors above the truth, so roughly **+360 points of pure luck**. That's the same max bias that inflates DQN's Q-targets (Entry 3 §4.3), here applied to config selection. Config #5 shows it. Its best single check is 3,494 at 5.85M, but its three in-window checks are 2,789, 2,149 and 2,121. On "best validation" it would have ranked #2; on the average it's #5.

**4.3 What γ means in moves.** The discount sets a horizon of roughly 1/(1 − γ) moves: **20 moves at γ 0.95, 100 moves at γ 0.99**. A reward 50 moves away is worth 0.95⁵⁰ ≈ **0.077** of its value today at γ 0.95, and 0.99⁵⁰ ≈ **0.61** at γ 0.99. Building a 512 from scratch takes over 100 moves of merging. Entry 3 §4.1's "keep the big tiles at the top" pays off over dozens of moves, not a handful. An agent that sees 20 moves ahead is close to greedy with a little lookahead. That fits γ 0.95 never clearly beating greedy here (its best, #3, is −189 below greedy's validation mean).

**4.4 Is #1 vs #3 a real difference?** The paired gap is +659 [+328, +982] over the 50 games, which is clearly not game noise. But it's one training seed per config. In N2, the same config on 4 training seeds scored 3,009–3,972 on eval, a spread of 963 between the best and worst seed. A 659-point gap between single seeds is within that range. So §3.1's CIs say "these two *runs* differ", not "these two *configs* differ". The γ result is stronger because it holds in 6 of 6 independent pairs: if γ didn't matter, the chance of all 6 having the same sign is 2 × (1/2)⁶ ≈ 3%.

### 5. Discussion

**H1 is refuted for γ and unsupported for sync.** I predicted γ 0.95 and sync 10k would win, because both shrink over-estimation. γ 0.95 did shrink it, and it lost everywhere. 2048 seems to need the long horizon more than it needs calibrated values. The ranking of moves is what matters for play (Entry 3 §4.1). A value that's 30% too high everywhere still ranks moves correctly; a value that can't see past 20 moves can't learn edge discipline.

**The 10k sync fixes the symptom Entry 3 worried about, but the score doesn't care (H2 partly supported).** The early Q blow-up (30,000–39,000 points at sync 1k) is gone at sync 10k. That should save training time, and #1 is the steadiest of the top configs. But at one seed we can't tell whether that steadiness is real or luck. If it is real, N4 should show it as lower *between-seed* spread for sync 10k. That's exactly what failed N2's pass rule, so it's worth watching.

**N2's default was already near the top.** The #2 config is N2's (lr 3e-4, sync 1k, γ 0.99). It isn't the same run: N3's budget is 6.5M, so ε decays over 1.3M steps instead of 1.2M, and validation checks fall at different steps. The sweep says the remaining gap to "reliably better than greedy" won't be closed by tuning these three knobs. That points at the planned algorithmic changes: Double DQN (N5) and afterstates (N6–N7).

**lr 1e-3 is too fast, lr 1e-4 too slow for this budget.** lr 1e-3 learns quickly, then degrades or oscillates, with the largest Q blow-ups. lr 1e-4 was still climbing at 6M steps. 3e-4 is the only rate that is both fast and stable enough within ~5M steps.

### 6. Limitations

- **One training seed per config.** The CIs in §3.1 are over games, not over training runs. N2 showed seed-to-seed spread of ~960 points for one config, larger than most gaps in the ranking. Only the top-2 choice and the γ effect (6 of 6 pairs) are reasonably robust.
- **Budget below plan, and uneven.** Ranking uses checks up to 5.2M for everyone, so the comparison is fair. But round 1 trained to ~6.2M, others ~5.6M, so each config's *kept* checkpoint (in `val_only.json`) comes from a slightly different budget. N4 retrains from scratch, so this doesn't carry over.
- **Learning rate is confounded with round.** Each round was one learning rate, and the rounds ran at different machine speeds. Steps, not seconds, are matched, and the update rule doesn't depend on wall-clock time, so this shouldn't bias results. But a hidden effect (e.g. thermal throttling changing nothing but timing) can't be ruled out.
- **The ranking rule was changed during the run** (§2). The change was forced by step counts, the old rule gives the same top 2 in the same window (§3.2), and N4 re-tests both on fresh seeds anyway.
- **Greedy's validation mean (2,773) differs from its eval mean (3,085).** These 50 games are harder on average. Compare configs with each other and with greedy on validation, never with the eval numbers.
- **Diagnostics use 20 games** and the kept checkpoints come from different steps (1.3M–5.85M).

### 7. Next steps

1. **N4 (the formal test of the first question):** the top 2 configs × 3 **fresh** training seeds (proposed: 10, 11, 12; seeds 0–3 were used by N2 and seed 0 by N3), 6.5M steps, then eval on seeds 0–199 and the pass rule. 6 runs = one round of 4 and one of 2, about 3.5 h on AC. **It must run on AC**: N3 shows battery cuts throughput to 70–84%, and 6.5M then doesn't fit the cap.
2. **Watch between-seed spread in N4**, not just the pooled mean: sync 10k's smaller Q blow-up may or may not mean more consistent seeds.
3. **Double DQN (N5)** is still motivated: the kept checkpoints over-estimate by 24–50% at γ 0.99, and no setting here removed it.
4. Optional, if N4 has spare cores: lr 1e-4 · sync 10k · γ 0.99 at a longer budget, since it was still climbing.

### 8. Questions for Farhan

1. §4.2 says "best of 8 checks" is optimistic for the same reason the max in the DQN target is. Explain the link in your own words. Which one does Double DQN fix, and what's the equivalent fix for config selection?
2. γ 0.95 over-estimated far less and still lost every pair. What does that tell you about whether *calibrated* values matter for *playing well*? Think about what the agent actually uses Q for.
3. Using §4.3: roughly how many moves does it take to build a 256 tile from 2s and 4s? Is a 20-move horizon enough to "see" it?
4. N2's config came second. If you had skipped the sweep and gone straight to N4 with N2's config, what would you have lost? What did the sweep buy?
5. Predict N4: will both configs pass the pass rule? Which will have the smaller between-seed spread? Write it down before N4 runs.
6. lr 1e-3 with sync 1k had the biggest Q blow-up (39,234 points). Why would a larger learning rate make the feedback loop with the target network worse?
7. *(Added with §3.6.)* Why does a ReLU unit that outputs 0 for every input stop learning for good? What would a leaky ReLU change? Given that lr 3e-4 wins with most of layer 2 dead, do you expect a wider network to help?

### References

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. (Target network, §Methods.)
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), §3.3 (discounting and the effective horizon), §6.7 (maximization bias). MIT Press.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.
- Henderson, P., et al. (2018). Deep reinforcement learning that matters. *AAAI*. (Seed variance and why single-seed comparisons mislead.)
- Thrun, S., & Schwartz, A. (1993). Issues in using function approximation for reinforcement learning. *Connectionist Models Summer School*.

<details>
<summary>Reproduce this entry</summary>

```bash
source .venv/bin/activate
python scripts/launch_batch.py configs/batches/n3_sweep.json      # the sweep (3 rounds × 2 h cap)
python scripts/n3_report.py                                       # §3.1-3.3: ranking.md/json, Figures 13-14
python scripts/diagnostics.py results/dqn-n3-*-s0                 # §3.4 kept-checkpoint diagnostics
python scripts/dead_units.py results/dqn-n2-s{0,1,2,3} results/dqn-n3-*-s0   # §3.6 (added 2026-11-19)
```
§3.2's matched-pair differences and §3.4's peak Q were computed from `ranking.json` (`per_seed`) and the `q_mean` field of each run's `metrics.jsonl` (train rows ≤ 5.2M steps, × 100 for points), with the same bootstrap as `rl2048.evaluation.bootstrap_ci`.
</details>
