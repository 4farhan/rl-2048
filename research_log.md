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
| Target | $y = r + \gamma \max_{a' \in \text{legal}(s')} Q_{\text{target}}(s', a')$, or $y = r$ if the game ended | Illegal moves can't win the max; target network copied every 1,000 steps |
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

Greedy's own interval is about ±225 points wide. The pass rule treats 3,085 as a fixed threshold, so a DQN mean of 3,100 on 3 seeds would technically pass while being statistically indistinguishable from greedy. Worth remembering when reading N4.

**3.2 Validity gates**

| Gate | Requirement | Result | Evidence |
|---|---|---|---|
| 1. Interface tests | `tests/test_dqn_interface.py` passes | **Passed**: 42 of 42 | Includes target masking, the NaN guard, independent target copies |
| 2. CartPole | Mean return ≥ 475 over 100 episodes | **Passed**: 3 of 3 seeds, each 500.0 (min 500) | `results/cartpole-gate-s*/result.json` |
| 3. Beats random on 2048 | Clearly above 1,087 | **Preliminary pass** (1 seed); confirmed on N2 | §3.3 |

The CartPole curves show real learning, not luck. On seed 0, validation return went 190 → 105 → 253 → 403 → 500, with a dip to 336 at 85k steps. The average Q-value rose toward about 75. For a +1-per-step task with γ = 0.99 the ceiling is $1/(1-\gamma) = 100$, so that's the right scale.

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
| Largest validation swing (350k → 450k) | 831 points ≈ 6.6 SE | from §3.3 |
| Mean score, ε = 0 vs ε = 0.05 | 2,044 vs 1,814 | 50 validation games each |
| Typical predicted value, median max legal Q | 19.08 (≈ 1,908 points) | 3,452 positions, 20 games |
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

> **Figure 3.** One game per agent from the same start, every 4th move shown. Under each board is the agent's view of the four moves: points available now (greedy), policy probability (PPO), expected future points (DQN). The chosen move is highlighted in blue; illegal moves are greyed out.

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
- Cell $c$ with value $v$ switches on input $16c + v$, so this row turns on inputs **0, 16, 34, 53** and leaves the other 60 for those four cells at 0.
- An empty cell still switches on one input (value 0, "empty"), so every board lights exactly 16 of the 256 inputs.

**4.2 A real decision by the preview agent** (eval game seed 0, move 62, score 528)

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

Suppose the agent moved and scored 8 points, so $r = 8/100 = 0.08$. The target network's Q-values for the next board are `[18.31, 18.36, 18.29, 18.25]`, and "right" is illegal there.

- **Correct (mask with −∞):** `[18.31, −∞, 18.29, 18.25]`, max = 18.31, so $y = 0.08 + 0.99 \times 18.31 = 18.207$.
- **Without masking:** max = 18.36, from an illegal move, so $y = 18.256$. A small error that gets copied into every update that bootstraps from this state.
- **Masking by multiplying (`Q × mask`) instead of −∞:** fine here, but if all legal Q-values were negative, say `[−0.4, ·, −0.2, −0.3]`, the zeroed illegal entry (0) would win the max. The interface tests check this case.
- **Game over (no legal moves):** the masked max is −∞, and $(1 - d) \cdot \max = 0 \times (-\infty)$ is **NaN** in floating point. One NaN poisons the whole network. `td_target` therefore sets the future value to 0 *before* multiplying, giving $y = r$.

**4.4 Reading a bootstrap CI.**
- The preview's 200 eval scores have mean 2,071.
- Resample 200 scores *with replacement*, take the mean, and repeat 10,000 times. The middle 95% of those means is 1,950 to 2,197.
- Random's interval (1,016–1,160) is far below that and greedy's (2,866–3,317) far above. The preview sits clearly between them, given this seed.
- The interval covers game-to-game luck only. It says nothing about how a *different training seed* would do, which is why the pass rule needs 3 seeds.

### 5. Discussion

**The DQN is trustworthy enough to run experiments with (H1 supported).** Gates 1 and 2 test different things. The interface tests check each piece against its definition. CartPole checks that the pieces learn together. Passing both makes it unlikely that a 2048 failure on N2–N4 comes from a plain bug.

**DQN learns on 2048 quickly, but not yet to greedy (H2 and H3 supported, preliminary).** After 500k steps, about 8% of the N2 budget, the agent sits about halfway between random and greedy. It also reached 512 in 2% of games, against greedy's 14.5%. Whether more steps close the gap is exactly what N2 measures.

**The policy is unstable, and measurement noise doesn't explain it.** The validation mean dropped from 2,044 to 1,213 within 100k steps. That's about 6.6 standard errors, far beyond what 50-game noise produces. Exploration doesn't explain the low training scores either: ε = 0.05 costs about 230 points (2,044 → 1,814), yet training games averaged about 1,100. So most of the time, the *current* network plays much worse than the best checkpoint. Two consequences:
- keeping the best checkpoint by validation (PLAN.md §4) is necessary, not a nicety;
- any single "final" checkpoint would be a noisy measure of what DQN can do.

**A likely mechanism: the action gap is tiny.** Each Q-value has to encode the value of the whole future (about 1,900 points) *and* the small difference between moves (about 2 points). The network spends nearly all its capacity on the shared part. Small weight changes from one update can then flip the argmax between moves, and the policy jumps even when the value estimates barely move. Bellemare et al. (2016) describe this pattern: when action gaps are small relative to approximation error, greedy policies become fragile. Two remedies already sit in PLAN.md's phase 2:
- **Afterstate value learning** (Sutton & Barto, 2018, §6.8; Szubert & Jaśkowski, 2014) compares moves through $\text{points}(s,a) + V(\text{afterstate}(s,a))$. Each move leads to a *different* afterstate, so the differences between moves come from the board contents rather than from a small residual inside one shared output.
- **Double DQN** (van Hasselt et al., 2016) reduces the over-estimation that comes from taking a max over noisy estimates. Noisy maxima matter most exactly when gaps are small.

A **dueling architecture** (Wang et al., 2016) targets the same problem from the network side, by learning $V(s)$ and the per-move advantages separately. It isn't in the plan; it's a candidate if Double DQN doesn't help.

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
The §3.4 diagnostics are short scripts that load `results/dqn-preview-s0/checkpoints/best.pt` (kept locally, not in git) and play validation seeds 100,000–100,019.
</details>
