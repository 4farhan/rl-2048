"""Build the self-contained replay viewer pages (2D and 3D) from results/replays/ JSON.

    python scripts/build_viewers.py            # writes viewers/build/replay2d.html and replay3d.html

The templates in viewers/ hold a __DATA__ placeholder; this fills it with the replays
(random, greedy, PPO, the Day 1 DQN preview and the best N2 DQN seed; 3 validation seeds each). Open the built files in a browser, or publish them as artifacts.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {  # replay file prefix -> (title, subtitle, kind of values)
    "random": ("Random", "Baseline: random legal moves", "none"),
    "greedy": ("Greedy", "Baseline: most points right now", "points"),
    "ppo-sanity-s1": ("PPO", "N1 seed 1, best checkpoint (8M steps)", "prob"),
    "dqn-preview-s0": ("DQN preview", "Day 1 preview: 500k steps, best checkpoint", "q"),
    "dqn-n2-s2": ("DQN N2", "N2 seed 2: 6M steps, best checkpoint (5.4M)", "q"),
}
SEEDS = (100000, 100001, 100002)


CAPTURE_GAME = ("dqn-n2-s2", 100031)   # the 3D board clip: N2 seed 2's best validation game (reaches 1024)


def game_entry(agent, seed, with_tiles):
    title, sub, kind = AGENTS[agent]
    g = json.loads((ROOT / "results" / "replays" / f"{agent}_{seed}.json").read_text())
    digits = 4 if kind == "prob" else 1
    moves = []
    for m in g["moves"]:
        row = {"board": m["board"], "legal": m["legal"], "action": m["action"], "points": m["points"],
               "score": m["score"], "values": None if m["values"] is None
               else [None if v is None else round(v, digits) for v in m["values"]]}
        if with_tiles:
            row.update(tiles=[[s, d] for s, d, _ in m["tiles"]], merges=m["merges"], spawn=m["spawn"])
        moves.append(row)
    return {"title": title, "subtitle": sub, "kind": kind, "value_label": g["value_label"],
            "moves": moves, "final": g["final"]}


def load_games(with_tiles):
    return {str(seed): [game_entry(agent, seed, with_tiles) for agent in AGENTS] for seed in SEEDS}


def build(template, out, with_tiles, data=None):
    blob = json.dumps(data or load_games(with_tiles), separators=(",", ":")).replace("</", "<\\/")
    html = (ROOT / "viewers" / template).read_text().replace("__DATA__", blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"wrote {out} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    build("replay2d.tmpl.html", ROOT / "viewers" / "build" / "replay2d.html", with_tiles=False)
    build("replay3d.tmpl.html", ROOT / "viewers" / "build" / "replay3d.html", with_tiles=True)
    agent, seed = CAPTURE_GAME   # one-game page for scripts/capture_3d.py (open with ?capture=N)
    build("replay3d.tmpl.html", ROOT / "viewers" / "build" / "capture3d.html", with_tiles=True,
          data={str(seed): [game_entry(agent, seed, with_tiles=True)]})
