# Research log

One entry per experiment: what you tried, why, what happened, what you think it means, what's next.

---

## 2026-11-18: Environment + baselines

**What:** Built the 2048 Gymnasium env and two baselines, evaluated over 200 games (seeds 0–199).

| Agent  | Mean score | Median | Best  | Reached 256+ | Reached 512 |
|--------|-----------:|-------:|------:|-------------:|------------:|
| Random | 1,087      | 1,070  | 2,916 | 7.5%         | 0%          |
| Greedy | 3,085      | 2,818  | 7,480 | 58%          | 14.5%       |

**Thoughts:** Greedy (maximize immediate merge points) roughly triples random. The bar for a learned agent is beating greedy consistently.

**Next:** Try Stable-Baselines3 PPO as a sanity check, then write DQN by hand.
