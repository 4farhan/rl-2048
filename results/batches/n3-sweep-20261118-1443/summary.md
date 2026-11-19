# Batch n3-sweep

- started 2026-11-18T14:43:40-05:00, updated 2026-11-18T21:45:45-05:00
- parallel 4, default cap 2 h per run, power: BATTERY
- progress: 12/12 finished (batch complete)

| run | outcome | wall | env steps | steps/s (sustained) | val best | eval mean | median | 95% CI | % 512 |
|---|---|---|---|---|---|---|---|---|---|
| dqn-n3-lr1e-4-sync1k-g95-s0 | timeout+evaluated | 2:00:02 | 6210000 | 850 (last 60 min) | 3217 @ 5200000 | held out | - | - | - |
| dqn-n3-lr1e-4-sync1k-g99-s0 | timeout+evaluated | 2:00:02 | 6235000 | 853 (last 60 min) | 3494 @ 5850000 | held out | - | - | - |
| dqn-n3-lr1e-4-sync10k-g95-s0 | timeout+evaluated | 2:00:02 | 6230000 | 854 (last 60 min) | 2495 @ 5850000 | held out | - | - | - |
| dqn-n3-lr1e-4-sync10k-g99-s0 | timeout+evaluated | 2:00:02 | 6210000 | 850 (last 60 min) | 3236 @ 5200000 | held out | - | - | - |
| dqn-n3-lr3e-4-sync1k-g95-s0 | timeout+evaluated | 2:00:02 | 5565000 | 711 (last 60 min) | 2193 @ 2600000 | held out | - | - | - |
| dqn-n3-lr3e-4-sync1k-g99-s0 | timeout+evaluated | 2:00:02 | 5590000 | 713 (last 60 min) | 3662 @ 5200000 | held out | - | - | - |
| dqn-n3-lr3e-4-sync10k-g95-s0 | timeout+evaluated | 2:00:02 | 5590000 | 715 (last 60 min) | 3071 @ 4550000 | held out | - | - | - |
| dqn-n3-lr3e-4-sync10k-g99-s0 | timeout+evaluated | 2:00:02 | 5595000 | 714 (last 60 min) | 3324 @ 3900000 | held out | - | - | - |
| dqn-n3-lr1e-3-sync1k-g95-s0 | timeout+evaluated | 2:00:03 | 5545000 | 724 (last 60 min) | 2048 @ 5200000 | held out | - | - | - |
| dqn-n3-lr1e-3-sync1k-g99-s0 | timeout+evaluated | 2:00:03 | 5575000 | 728 (last 60 min) | 2871 @ 3900000 | held out | - | - | - |
| dqn-n3-lr1e-3-sync10k-g95-s0 | timeout+evaluated | 2:00:03 | 5575000 | 728 (last 60 min) | 2045 @ 1300000 | held out | - | - | - |
| dqn-n3-lr1e-3-sync10k-g99-s0 | timeout+evaluated | 2:00:03 | 5590000 | 731 (last 60 min) | 2273 @ 3250000 | held out | - | - | - |

Sustained steps/s = env steps per wall-clock second over the run's last 60 min (or the whole run if it was shorter, as labelled). Eval = best-by-validation checkpoint on seeds 0-199; greedy baseline mean is 3085. val best = best validation mean @ env steps. "held out" = sweep run (final_eval false): the eval seeds were not played, so choices are made on validation only (PLAN.md §4).
