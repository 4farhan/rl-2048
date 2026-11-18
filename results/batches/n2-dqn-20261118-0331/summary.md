# Batch n2-dqn

- started 2026-11-18T03:31:01-05:00, updated 2026-11-18T05:09:30-05:00
- parallel 4, default cap 2 h per run, power: AC
- progress: 4/4 finished (batch complete)

| run | outcome | wall | env steps | steps/s (sustained) | val best | eval mean | median | 95% CI | % 512 |
|---|---|---|---|---|---|---|---|---|---|
| dqn-n2-s0 | done | 1:38:17 | 6000000 | 1023 (last 60 min) | 3311 @ 4800000 | 3245 | 3246 | [3072, 3424] | 15.0 |
| dqn-n2-s1 | done | 1:38:04 | 6000000 | 1027 (last 60 min) | 3446 @ 4200000 | 3382 | 3116 | [3128, 3651] | 22.5 |
| dqn-n2-s2 | done | 1:38:29 | 6000000 | 1021 (last 60 min) | 3570 @ 5400000 | 3972 | 3532 | [3669, 4280] | 34.5 |
| dqn-n2-s3 | done | 1:38:04 | 6000000 | 1026 (last 60 min) | 2895 @ 4200000 | 3009 | 2768 | [2811, 3215] | 16.0 |

Sustained steps/s = env steps per wall-clock second over the run's last 60 min (or the whole run if it was shorter, as labelled). Eval = best-by-validation checkpoint on seeds 0-199; greedy baseline mean is 3085. val best = best validation mean @ env steps.
