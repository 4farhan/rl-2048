# Run report: dqn-preview+ppo-sanity

Generated 2026-11-18 02:44. Eval = seeds 0–199, ε = 0, best checkpoint by validation mean. Pass rule (PLAN.md §2), needs ≥ 3 seeds: every seed's mean > 3,085 **and** the pooled 95% bootstrap CI lower bound > 3,085.

| Group | Seeds with eval | Mean of seed means | Pooled median | Pooled 95% CI | Reach 512 | Best val mean | Sustained steps/s | Beats greedy |
|---|---|---|---|---|---|---|---|---|
| dqn-preview | 1 | 2,071 | 2,020 | [1,950, 2,197] | 2.0% | 2,044 | 1,605 | n/a (< 3 seeds) |
| ppo-sanity | 0 of 3 | – | – | – | – | 2,130 | 5,443 | – |
| *greedy baseline* | – | 3,085 | 2,818 | [2,866, 3,317] | 14.5% | – | – | – |
| *random baseline* | – | 1,087 | 1,070 | [1,016, 1,160] | 0.0% | – | – | – |

Best val mean and sustained steps/s cover all seeds in the group, finished or not; sustained steps/s is the mean over seeds of each run's rate over its last 60 min of wall time.

**Notes**

- `ppo-sanity-s0` (status: running): no eval.json yet; shown in curves/throughput only.
- `ppo-sanity-s1` (status: running): no eval.json yet; shown in curves/throughput only.
- `ppo-sanity-s2` (status: running): no eval.json yet; shown in curves/throughput only.

## dqn-preview

| Run | Seed | Status | Eval mean | Eval median | Reach 512 | Best val mean (at step) | Sustained steps/s |
|---|---|---|---|---|---|---|---|
| `dqn-preview-s0` | 0 | done | 2,071 | 2,020 | 2.0% | 2,044 (350K) | 1,605 (<60 min) |

Max-tile distribution (pooled, % of games): 32: 1.5%, 64: 9.0%, 128: 44.5%, 256: 43.0%, 512: 2.0%.

## ppo-sanity

| Run | Seed | Status | Eval mean | Eval median | Reach 512 | Best val mean (at step) | Sustained steps/s |
|---|---|---|---|---|---|---|---|
| `ppo-sanity-s0` | 0 | running | – | – | – | 2,101 (2.001M) | 5,430 (<60 min) |
| `ppo-sanity-s1` | 1 | running | – | – | – | 2,130 (8.002M) | 5,482 (<60 min) |
| `ppo-sanity-s2` | 2 | running | – | – | – | 2,007 (6.001M) | 5,418 (<60 min) |
