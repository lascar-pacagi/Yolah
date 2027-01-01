#!/usr/bin/env python3
"""make_configs.py — the players of the tournament before version 1 (nnue/v1_tournament.sh).

The players of the application are read from app/assets/ai_roster.json, with the
settings of its libtorch build, so that they play here as in the application. Each
candidate is the same player with another network, and nothing else changed.
The networks not kept in git are read from /work/nets (nnue/v1_tournament.sh puts
them there). The time per move and the threads of the CPU players are the tournament's.

    python3 config/v1_tournament/make_configs.py      (after a change of the roster)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")

with open(os.path.join(ROOT, "app", "assets", "ai_roster.json"), encoding="utf-8") as f:
    roster = json.loads("".join(line for line in f if not line.lstrip().startswith("//")))
AIS = {a["id"]: a for a in roster["ais"]}


def player(ai, description, **changes):
    a = AIS[ai]
    with open(os.path.join(ROOT, "config", a["config"]), encoding="utf-8") as f:
        cfg = json.load(f)
    return {**cfg, **a.get("overrides", {}), **a.get("torch overrides", {}), "description": description, **changes}


PLAYERS = {
    "resnet_app": player("resnet", "MCTS ResNet, as in the application"),
    "resnet_256": player("resnet", "MCTS ResNet with the resnet_ft 256x30 (LayerNorm, 1.5 billion positions)", weights="/work/nets/resnet_256.ts"),
    "resnet_512": player("resnet", "MCTS ResNet with the resnet_ft 512x30 (LayerNorm, 1.5 billion positions)", weights="/work/nets/resnet_512.ts"),
    "dev_app": player("dev", "Minimax NNUE dev, as in the application"),
    "dev_2048": player("dev", "Minimax NNUE dev with the fine-tuned NNUE 2048", weights="/work/nets/nnue_2048.quantized.txt"),
    "intuitive_app": player("intuitive", "ResNet intuitif, as in the application", weights="/work/nets/intuitive_app.ts"),
    "intuitive_256": player("intuitive", "ResNet intuitif with the resnet_ft 256x30 (LayerNorm, 1.5 billion positions)", weights="/work/nets/resnet_256.ts"),
    "intuitive_512": player("intuitive", "ResNet intuitif with the resnet_ft 512x30 (LayerNorm, 1.5 billion positions)", weights="/work/nets/resnet_512.ts"),
    "minmax": player("minmax", "Minimax, as in the application"),
    "features": player("features", "Minimax Features, as in the application"),
    "mcts_nnue": player("mcts_nnue", "MCTS NNUE, as in the application"),
    "nnue193": player("nnue193", "Minimax NNUE (ancien), as in the application"),
}
GROUPS = {
    "top": ("The strongest AIs: which network for MCTS ResNet, which one for Minimax NNUE dev",
            ["resnet_app", "resnet_256", "resnet_512", "dev_app", "dev_2048"]),
    "intuitive": ("The intuitive player among the AIs of its strength; the two dev link these ratings to those of group top",
                  ["intuitive_app", "intuitive_256", "intuitive_512", "minmax", "features", "mcts_nnue", "nnue193", "dev_app", "dev_2048"]),
}

for name, cfg in PLAYERS.items():
    with open(os.path.join(HERE, name + ".cfg"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False)
        f.write("\n")
for name, (what, players) in GROUPS.items():
    with open(os.path.join(HERE, f"players_{name}.txt"), "w", encoding="utf-8") as f:
        f.write(f"# {what}.\n# Written by make_configs.py, played by nnue/v1_tournament.sh.\n")
        f.writelines(p + ".cfg\n" for p in players)
