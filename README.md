# rl-2048

Reinforcement learning agents for 2048.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                      # check the game logic
python -m rl2048.baselines  # random + greedy baseline scores
```

## Baselines (200 games)
| Agent  | Mean score | Reached 512 |
|--------|-----------:|------------:|
| Random | 1,087      | 0%          |
| Greedy | 3,085      | 14.5%       |

See `research_log.md` for experiments.
