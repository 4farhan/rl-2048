"""Count "dead" ReLU units: how many hidden units ever fire while a checkpoint plays validation games.

    python scripts/dead_units.py results/dqn-n2-s{0,1,2,3} results/dqn-n3-*-s0

For each run, loads checkpoints/best.pt and plays validation seeds 100,000-100,019 greedily over legal moves (the
same games as scripts/diagnostics.py; never the eval seeds). For each hidden layer, prints how many of its units
are positive in at least one position ("ever"), and how many fire on an average position ("mean").
A unit that never fires gets no gradient through its ReLU, so once dead it usually stays dead.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl2048 import dqn  # noqa: E402
from rl2048.env import Game2048Env  # noqa: E402
from rl2048.evaluation import VAL_SEED_START  # noqa: E402

N_GAMES = 20


def count(run: Path) -> dict:
    ck = torch.load(run / "checkpoints" / dqn.CHECKPOINT_NAME, map_location="cpu")
    net = dqn.QNetwork(ck["in_dim"], ck["n_actions"], ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    a1, a2 = [], []
    for g in range(N_GAMES):
        env = Game2048Env()
        b, _ = env.reset(seed=VAL_SEED_START + g)
        while True:
            legal = env.legal_actions(b)
            if not legal:
                break
            x = torch.as_tensor(dqn.encode_board(b)).unsqueeze(0)
            with torch.no_grad():
                h1 = torch.relu(net.net[0](x))
                h2 = torch.relu(net.net[2](h1))
                q = net.net[4](h2)[0].numpy()
            a1.append((h1[0] > 0).numpy())
            a2.append((h2[0] > 0).numpy())
            b, _, term, trunc, _ = env.step(int(np.array(legal)[np.argmax(q[legal])]))
            if term or trunc:
                break
    a1, a2 = np.array(a1), np.array(a2)
    hp = json.loads((run / "config.json").read_text())["config"]["hparams"]
    return {"run": run.name, "lr": hp["lr"], "target_sync": hp["target_sync"], "gamma": hp["gamma"],
            "positions": len(a1), "hidden": int(ck["hidden"]),
            "l1_ever": int(a1.any(0).sum()), "l1_mean": round(float(a1.sum(1).mean()), 1),
            "l2_ever": int(a2.any(0).sum()), "l2_mean": round(float(a2.sum(1).mean()), 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    print("| run | lr | sync | γ | positions | layer 1: ever / mean | layer 2: ever / mean |")
    print("|---|---|---:|---|---:|---|---|")
    for run in args.runs:
        r = count(run)
        print(f"| `{r['run']}` | {r['lr']:g} | {r['target_sync']:,} | {r['gamma']} | {r['positions']:,} "
              f"| {r['l1_ever']} / {r['l1_mean']} | {r['l2_ever']} / {r['l2_mean']} |")


if __name__ == "__main__":
    main()
