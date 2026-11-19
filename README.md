# rl-2048

**Can a learned agent beat a simple greedy strategy at 2048, and what does it take?**

A one-week reinforcement-learning research sprint (2026-11-18 → 11-25), with a pre-registered success rule,
held-out evaluation, multiple seeds and a dated [research log](research_log.md). It has two goals of equal weight:
make real research progress, and learn RL deeply along the way.

<p align="center">
  <img src="docs/media/four_agents_100000.gif" alt="Random, greedy, PPO and DQN agents playing 2048 side by side from the same starting board" width="100%">
</p>
<p align="center"><em>Four agents, one starting board. Under each board: how the agent rated each move before choosing it.</em></p>

---

## At a glance

<!-- RESULTS:START -->
<p align="center"><img src="docs/media/n2_scores.png" alt="N2 mean evaluation scores with 95% intervals: DQN seeds 3,245, 3,382, 3,972 and 3,009, pooled 3,402, against greedy 3,085 and random 1,087" width="85%"></p>

| Agent | Mean score | 95% CI | Reached 512 | Status |
|---|---:|---:|---:|---|
| Random | 1,087 | 1,016 – 1,160 | 0.0% | baseline |
| **Greedy** (score to beat) | **3,085** | 2,866 – 3,317 | 14.5% | baseline |
| PPO, pipeline check (N1) | 2,004 | 1,934 – 2,076 | 2.0% | 3 seeds, 20M steps each |
| **Vanilla DQN (N2)** | **3,402** | 3,279 – 3,529 | 22.0% | 4 seeds, 6M steps each, untuned |

*As of N2 (2026-11-18). All agents are scored on the same 200 evaluation games; DQN's row pools 800 games (4 seeds).*
**Verdict so far: level with greedy, probably slightly better, not yet reliably better.** The pooled interval is above
greedy, but one of the four seeds (3,009) isn't, so the pre-registered pass rule fails. The formal test is N4, after tuning.
<!-- RESULTS:END -->

---

## The problem: 2048 as a decision process

2048 is a single-player game on a 4×4 grid. Each turn you slide every tile up, right, down or left. Equal tiles that
collide merge into their sum, and the merge's value is added to the score. Then a new tile appears in a random empty
cell: a 2 with probability 0.9, a 4 with probability 0.1. The game ends when no move changes the board [1].

In reinforcement-learning terms it is a **Markov decision process** (MDP) [2]:

| MDP part | In 2048 | In this repo |
|---|---|---|
| State $`s`$ | the board: 16 cells, each empty or a power of two | 4×4 array of log2 values (0 = empty, 11 = 2048) |
| Action $`a`$ | one of 4 slides; only those that change the board are legal | `Game2048Env.legal_actions()` |
| Transition | the slide is **deterministic**; the new tile is **random** | `Game2048Env.move()` + `_spawn_tile()` |
| Reward $`r`$ | points from merges this turn | equal to the game score's increase |
| Goal | maximize the total score over the game | maximize the expected return $`\mathbb{E}\big[\sum_t \gamma^t r_t\big]`$ |

Every move happens in two halves, and that split matters later:

```mermaid
flowchart LR
    S["Board s"] -- "you choose a move a<br/>(deterministic)" --> A["Afterstate<br/>board after the slide"]
    A -- "the game adds a 2 or a 4<br/>(random)" --> S2["Next board s'"]
```

**Why it's hard.** There are up to $`16^{16} \approx 1.8 \times 10^{19}`$ boards, far too many for a table, so the
agent must generalize. Good play means planning for structure (keeping big tiles in a corner, building chains), which
pays off many moves later. And the randomness means the same move can lead to very different futures.

### Why "greedy" is a strong baseline

The greedy agent takes the move that scores the most points *right now*, breaking ties by keeping more empty cells.
In RL terms it acts as if the discount factor were $`\gamma = 0`$: only the immediate reward counts. That is
surprisingly effective, because merging early keeps the board open. It triples random play (3,085 vs 1,087). What it
can't do is plan: it has no reason to keep its biggest tile in a corner, and it can end up walled in by small tiles
it can't merge (Figure 3 in the research log shows a game ending this way). Beating it means a learned agent
has to value the *future*, not just the next merge.

---

## The learners

### Value-based: Q-learning and DQN

The **action value** $`Q^*(s, a)`$ is the expected total future reward from taking move $`a`$ on board $`s`$ and playing
well afterwards. It satisfies the **Bellman optimality equation** [2]:

```math
Q^*(s, a) \;=\; \mathbb{E}\Big[\, r + \gamma \max_{a'} Q^*(s', a') \;\Big|\; s, a \Big]
```

**Q-learning** [3] turns that equation into an update. After each move, nudge $`Q(s,a)`$ toward the *TD target*
$`y = r + \gamma \max_{a'} Q(s', a')`$. **DQN** [4] does this with a neural network and two stabilizers:

- **Experience replay** [5]: store transitions and train on random mini-batches, so updates aren't dominated by the
  last few correlated moves.
- **A target network:** compute $`y`$ with a frozen copy of the network, updated every $`N`$ steps. Without it, every
  update moves the target it is chasing.

Two choices in this repo are specific to 2048:

1. **Legal-move masking.** An illegal move is never taken, so its Q-value is never trained. The max in the target
   must therefore skip illegal moves:
   $`y = r + \gamma \max_{a' \in \text{legal}(s')} Q_{\text{target}}(s', a')`$, and $`y = r`$ when the game is over.
   Illegal moves are set to $`-\infty`$ before the max. Multiplying by 0 instead would let a "0" beat all-negative
   values. A board with no legal moves would give $`0 \times (-\infty) = \text{NaN}`$, so it is handled explicitly.
2. **One-hot input and Huber loss.** Each cell is 16 on/off inputs (256 in total), so the network sees "8" and "16"
   as different symbols rather than as numbers 3 and 4. Huber loss [6] is quadratic for small errors and linear for
   large ones, so a rare big merge nudges the network instead of jolting it.

**The network, with a real decision going through it.** The board is a real position from a validation game, and
every lit square is a real activation of the trained N2 network: 16 inputs switched on, a quarter of the first
hidden layer firing, and only a handful of units in the second. "Up" and "down" score the same 20 points right now,
but the network values "down" about 100 points lower, because it drags the big tiles off the top edge.

<p align="center"><img src="docs/media/dqn_network.svg" width="100%" alt="The DQN network: a 2048 board one-hot encoded into 256 inputs, two hidden layers of 256 ReLU units with their real activations, and four Q-values; below it, the training loop of game, replay buffer, online and target networks, TD target, Huber loss and Adam"></p>

The second hidden layer is mostly unused: over 4,622 positions, only 28 of its 256 units ever switch on in this
network ("dead" ReLUs). That happens in most of these runs, and more units die as the learning rate rises ([Entry 4 §3.6](research_log.md)).

### Policy-based: PPO

Instead of learning values and acting greedily on them, a **policy-gradient** method learns the probabilities
$`\pi(a \mid s)`$ directly, making high-return moves more likely. **PPO** [7] limits how far each update can move the
policy, which makes it a robust default. Here it serves as a pipeline check (via Stable-Baselines3) rather than the
main subject.

### Afterstates: the planned next step

Because the slide is deterministic, an agent can evaluate the **afterstate**, the board after the slide and before
the random tile, instead of the (board, move) pair:

```math
a^* \;=\; \arg\max_{a} \Big[\, r(s,a) + V\big(\text{after}(s,a)\big) \Big]
```

The network then never has to learn the slide mechanics, which the code computes exactly. It only learns how good a
board is before the coin flip. Every move leads to a different afterstate, so moves are compared through the boards
they produce. TD learning of afterstate values was the approach behind strong early 2048 agents [8], and it is
textbook RL for games with this structure [2, §6.8].

---

## Doing the research properly

Deep-RL results are notoriously sensitive to random seeds and evaluation choices [9, 10]. The rules here were fixed
before any agent was trained ([`PLAN.md`](PLAN.md)):

- **Three seed ranges that never mix.** Evaluation games (seeds 0–199) are played once per final agent and never
  used to choose anything. Validation games (100,000+) pick checkpoints. Training uses its own seeds (1,000,000+).
- **A pre-registered pass rule.** "Beats greedy" means 3 independently trained agents *each* average above 3,085, and
  the 95% interval of their pooled mean lies above 3,085.
- **Intervals, not just averages.** Every mean comes with a 95% **bootstrap** interval [11]: resample the games with
  replacement 10,000 times and take the middle 95% of the means. Scores in 2048 are skewed and lumpy (they jump with
  each new max tile), and the bootstrap needs no bell-curve assumption [10].
- **Validity gates before trusting a result.** The DQN must pass interface tests (each piece checked against its
  definition) and solve CartPole, an easy, well-understood task, before any 2048 result counts. A failure on 2048
  then points at the method, not at a bug.

---

## What Day 1 found

**The DQN is trustworthy.** It passed all 42 interface tests and solved CartPole on all 3 seeds: each kept
checkpoint scored the maximum 500 over 100 fresh episodes.

<p align="center"><img src="docs/media/cartpole_gate.png" alt="CartPole validation return rising to 500 for three seeds, above the 475 pass line" width="85%"></p>

**It learns 2048 quickly, but unsteadily.** After 500k steps it reached a mean of 2,071, about halfway from random
to greedy. Its validation score swung between 932 and 2,044; the largest drop between two checks (831 points) is about
4.7 standard errors, so
the policy itself is changing, not the measurement. PPO, trained 40 times longer (20M steps × 3 seeds), climbs fast and then plateaus at about 2,000: below greedy, and level with the 500k-step DQN preview.

<p align="center"><img src="docs/media/day1_learning_curves.png" alt="Validation score vs environment steps for the DQN preview and PPO, with greedy and random reference lines" width="85%"></p>

**A likely reason: the action gap.** The network's estimate for a typical board is about 1,900 points, but the
difference between its best and second-best move is a median of just 2.2 points. When the moves are that close,
tiny changes to the network flip which one it picks, and the policy jumps. Small action gaps make greedy policies
fragile [12]. Two remedies are queued: Double DQN [13] and afterstate learning (above). The dueling architecture [14]
is a fallback.

<p align="center"><img src="docs/media/action_gap.png" alt="Histogram of the gap between the DQN's best and second-best move: median 2.2 points against a typical value of 1,908 points" width="85%"></p>

---

## What N2 found

**Gate 3 passes: DQN clearly beats random, and is now level with greedy.** With 12× the preview's budget (6M steps)
and 4 seeds, the four agents scored 3,245, 3,382, 3,972 and 3,009. Pooled, that's 3,402, with more games reaching
512 than greedy (22% vs 14.5%). One seed sits just below greedy, so under the rule fixed before any run, DQN doesn't
yet *reliably* beat it.

<p align="center"><img src="docs/media/n2_learning_curves.png" alt="Validation score vs environment steps for four DQN seeds, rising past greedy around 4 million steps and then oscillating" width="85%"></p>

**The problem now is reliability.** The curves rise until about 4M steps and then jump by up to ~1,300 points
between checkpoints, and the seeds end up almost 1,000 points apart. One clear cause is **over-estimation** [13]:
taking a max over noisy estimates inflates the training target, and bootstrapping compounds it. Early in training the
Q-values went far beyond any possible return (one seed's peak, 50,400 points, is 3× the best total score of any N2
game), and the kept checkpoints still predict 19–40% more than they actually earn.

<p align="center"><img src="docs/media/n2_q_overestimation.png" alt="Mean Q-value in points over training, on a log scale, peaking between 8,000 and 50,000 near 1.2 million steps and settling slightly above the measured return of about 900" width="85%"></p>

**It has learned real strategy.** In a position where "up" and "down" both score 20 points right now, DQN rates
"down" about 100 points lower, because it would pull the big tiles off the top edge. Greedy can't see that difference.

<p align="center">
  <img src="docs/media/n2_best_game_1024.gif" alt="The last 60 moves of the DQN's best validation game, reaching the 1024 tile" width="60%">
</p>
<p align="center"><em>DQN seed 2's best of 50 validation games (score 9,924, reaches 1024). Chosen as the best, not typical: its median is 3,380.</em></p>

The full write-ups, with worked examples, limitations and open questions, are in the
[research log](research_log.md) (Entry 2: Day 1; Entry 3: N2).

---

## Watch the agents play

<p align="center"><img src="docs/media/board3d_orbit.gif" alt="A 3D 2048 board on a black stage, the camera slowly circling it: cream low tiles, orange 32s and 64s, and a red 1024 tile in the middle of the edge" width="72%"></p>
<p align="center"><em>The final board of the N2 DQN's best validation game (9,924 points, 1024 tile), in the 3D viewer.</em></p>

Numbers summarize thousands of games; replays show what one game looks like. Every game is recorded move by move
(`scripts/replay.py`): the board, the move chosen, how the agent rated each option, and where every tile slid.

- **2D side by side:** five agents (random, greedy, PPO, the Day 1 DQN preview and the best N2 DQN) from the same
  starting board, with a shared move slider and each agent's view of every move. The GIF at the top of this page is
  a recording of the first four.
- **3D board:** one agent at a time on a physical-looking tray, with heat-map tiles (pale yellow 2 to deep red
  2048), eased slides, a pop on each merge, a slowly orbiting camera, and arrows sized by how the agent rated
  each move. Watching the DQN, the four arrows are often nearly the same length: the action gap, made visible.

<p align="center"><img src="docs/media/viewer_2d.png" alt="The 2D replay viewer: five agents' boards side by side with heat-map tiles, each with bars showing how it rated the four moves" width="100%"></p>
<p align="center"><img src="docs/media/viewer_3d.png" alt="The 3D replay viewer: a dark tray on a black stage with cream-to-orange tiles, an orange arrow on the chosen move, and the agent's ratings in a side panel" width="100%"></p>

Both pages share one look: a black stage, ember accents, and heat-map tiles that get hotter as values grow. Build
them locally with `python scripts/build_viewers.py` and open them from `viewers/build/`.

---

## Roadmap

| Night | Batch | Question it answers |
|---|---|---|
| N1 · 11-18 ✅ | PPO × 3 seeds | Does the whole pipeline work end to end? **Yes**; PPO scores 2,004 |
| N2 · 11-18 ✅ | Vanilla DQN × 4 seeds | Does DQN reliably beat random (gate 3)? **Yes**, and it reaches greedy's level: pooled 3,402, but 1 of 4 seeds below 3,085. The laptop sustains ~1,020 steps/s per run with 4 in parallel, so later runs can have 6.5M steps (proposed) |
| N3 · 11-18 ✅ | 12-config sweep, 1 seed each | Which learning rate, target-sync interval and γ work best? **γ 0.99 beats 0.95 in all 6 pairs; lr 3e-4 is best; target sync doesn't change the score** (a 10k sync does stop Q blowing up early). Top 2: lr 3e-4, γ 0.99, sync 10k or 1k. ([Entry 4](research_log.md), [ranking](docs/media/n3_ranking.png)) |
| N4 · 11-21 | Top 2 configs × 3 seeds | **Does vanilla DQN beat greedy?** |
| N5 · 11-22 | Double DQN, 3-step returns, log reward | Which single change helps most? |
| N6–N7 | Afterstate TD(0) | Does learning afterstate values close the gap? |

---

## Repository

| Path | What it is |
|---|---|
| `rl2048/env.py`, `baselines.py` | The game as a Gymnasium environment; random and greedy agents |
| `rl2048/dqn.py`, `ppo.py` | The learners |
| `rl2048/runner.py`, `evaluation.py`, `plots.py` | One run → `results/<run>/`; seed splits, bootstrap CIs, the pass rule; charts |
| `scripts/` | Overnight batches, the CartPole gate, replays, GIFs, figures |
| `results/` | Every run's config, metrics and evaluation (checkpoints stay local) |
| [`PLAN.md`](PLAN.md) · [`research_log.md`](research_log.md) | The plan, and the lab-report log |
| [`docs/`](docs/) | Running overnight batches; replay and 3D-viewer notes |
| [`CLAUDE.md`](CLAUDE.md) · [`AGENTS.md`](AGENTS.md) | Working rules for the AI coding agents on this project |

**How it was built.** The DQN's replay buffer was written by hand. The rest of the DQN was co-written with Claude
Code one piece at a time, each piece explained before moving on. Experiment tooling was delegated. The afterstate
learner will be written by hand.

<details>
<summary><b>Reproduce</b></summary>

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pytest                                                      # ~100 tests: rules, tooling, DQN
python -m rl2048.evaluation baselines                       # random + greedy, with intervals
python scripts/cartpole_gate.py                             # validity gate 2
python -m rl2048.runner --config configs/dqn_preview.json --seed 0
python scripts/launch_batch.py configs/batches/n2_dqn.json  # overnight batch; see docs/overnight.md
python scripts/make_figures.py                              # the figures in this README
```
</details>

---

## References

1. Cirulli, G. (2014). *2048* [game]. The original game on which this environment is based.
2. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. Ch. 3 (MDPs), Ch. 6 (TD learning; §6.8 afterstates).
3. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
4. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
5. Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8, 293–321.
6. Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics*, 35(1), 73–101.
7. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.
8. Szubert, M., & Jaśkowski, W. (2014). Temporal difference learning of N-tuple networks for the game 2048. *IEEE Conference on Computational Intelligence and Games*.
9. Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement learning that matters. *AAAI*.
10. Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS*.
11. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
12. Bellemare, M. G., Ostrovski, G., Guez, A., Thomas, P. S., & Munos, R. (2016). Increasing the action gap: New operators for reinforcement learning. *AAAI*.
13. van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.
14. Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N. (2016). Dueling network architectures for deep reinforcement learning. *ICML*.
