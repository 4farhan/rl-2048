# Batch n1-ppo

- started 2026-11-18T02:17:30-05:00, updated 2026-11-18T03:17:13-05:00
- parallel 4, default cap 2 h per run, power: BATTERY
- progress: 3/3 finished (batch complete)

| run | outcome | wall | env steps | steps/s (sustained) | val best | eval mean | median | 95% CI | % 512 |
|---|---|---|---|---|---|---|---|---|---|
| ppo-sanity-s0 | done | 0:59:36 | 20000768 | 5605 (whole run) | 2192 @ 20000768 | 2093 | 2024 | [1963, 2227] | 3.0 |
| ppo-sanity-s1 | done | 0:59:10 | 20000768 | 5649 (whole run) | 2130 @ 8001536 | 1947 | 1658 | [1829, 2065] | 2.0 |
| ppo-sanity-s2 | done | 0:59:42 | 20000768 | 5594 (whole run) | 2126 @ 16001024 | 1974 | 1716 | [1859, 2089] | 1.0 |

Sustained steps/s = env steps per wall-clock second over the run's last 60 min (or the whole run if it was shorter, as labelled). Eval = best-by-validation checkpoint on seeds 0-199; greedy baseline mean is 3085. val best = best validation mean @ env steps.
