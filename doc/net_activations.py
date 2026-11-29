"""
net_activations.py — the REAL activations of the networks on one real position,
for the "_reel" pictures of build_net_visuals.py (doc/figs/net_activations.json).

    ~/env/bin/python doc/net_activations.py [--ft resnet_ft.pt] [--cont resnet_ft_cont.pt]

The position: the first one of data/games with 26 to 32 holes, Black to move,
at least 8 legal moves (its previous move = the opponent's last move, for
resnet_ft_cont). The networks:
    resnet          nnue/cnn_resnet_256x30_value_policy.pt (the app's ResNet; always here)
    resnet_ft       --ft   (default models/resnet_ft.pt: ~/TransformerVP/resnet_ft/transformer.pt on the cluster)
    resnet_ft_cont  --cont (default models/resnet_ft_cont.pt: ~/TransformerVP/ladder/resnet_ft_cont_c256/transformer.pt)
a missing one is skipped (its picture keeps the illustrative values).

Every 8x8 map is written in display order (row 0 = rank 8, column 0 = file a;
the networks' planes have cell c = square 63 − c, i.e. files h..a) and scaled
to [0, 1]; for a stack of channels, the channel shown is the one whose values
vary most over the board. S is the policy over the legal moves (softmax of
the logits), S[from][to] with squares numbered a1 = 0; the other cells are 0.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "nnue"), os.path.join(ROOT, "server")]
from yolah import Yolah, Move, Square                                    # noqa: E402
import cnn_resnet_value_policy_chunked as R                              # noqa: E402

FILES = "abcdefgh"


def sq_name(sq):
    return FILES[sq % 8] + str(sq // 8 + 1)


def pick_position():
    """(the position, the opponent's last move) from the games of data/games."""
    d = os.path.join(ROOT, "data", "games")
    for fn in sorted(os.listdir(d)):
        data = open(os.path.join(d, fn), "rb").read()
        i = 0
        while i + 1 < len(data):
            nb = data[i]
            y, prev = Yolah(), None
            for k in range(nb):
                holes = bin(y.empty).count("1")
                legal = y.moves()
                if (26 <= holes <= 32 and y.current_player() == Yolah.BLACK_PLAYER and prev is not None
                        and prev != Move.none() and len(legal) >= 8 and not y.game_over()):
                    return y, prev, f"{fn} game at byte {i}, ply {k}"
                m = Move(Square(data[i + 2 + 2 * k]), Square(data[i + 3 + 2 * k]))
                y.play(m)
                prev = m
            i += 2 * nb + 4
    raise SystemExit("no position found")


def display(plane):
    """(8, 8) in cell order (cell c = square 63 − c) → display order (rank 8 first, file a first)."""
    return np.asarray(plane)[:, ::-1]


def norm(a):
    a = np.asarray(a, dtype=np.float64)
    lo, hi = a.min(), a.max()
    return ((a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)).tolist()


def best_channel(t):
    """t: (C, 8, 8) → the display map of the channel varying most."""
    t = t.detach().float()
    c = int(t.reshape(t.shape[0], -1).std(1).argmax())
    return norm(display(t[c].numpy()))


def board_rows(y):
    rows = []
    for r in range(7, -1, -1):
        s = ""
        for f in range(8):
            b = 1 << (r * 8 + f)
            s += "B" if y.black & b else "W" if y.white & b else "#" if y.empty & b else "."
        rows.append(s)
    return rows


def policy_of(logits, legal):
    """Softmax over the legal moves → (S 64x64 list, the 3 best moves (from, to, p))."""
    idx = [m.from_sq.value * 64 + m.to_sq.value for m in legal]
    z = logits[idx].double()
    p = torch.softmax(z, 0).numpy()
    S = np.zeros((64, 64))
    for k, i in enumerate(idx):
        S[i // 64, i % 64] = p[k]
    order = np.argsort(-p)[:3]
    top = [(sq_name(idx[k] // 64), sq_name(idx[k] % 64), float(p[k])) for k in order]
    return (S / S.max()).tolist(), top


def trunk_maps(net, x4):
    x0 = net.input_conv(x4)
    b1 = net.res_blocks[0](x0)
    t = torch.relu(net.output_bn(net.res_blocks(x0)))
    return x0[0], b1[0], t


def value_part(net, t):
    vmap = torch.relu(net.value_bn(net.value_conv(t)))
    hidden = torch.relu(net.value_fc1(vmap.flatten(1)))[0]
    top = hidden.topk(9).values          # the 9 most active of the 256 hidden neurons
    return {"value_map": norm(display(vmap[0, 0].numpy())), "value_flat": norm(vmap[0, 0].numpy().reshape(-1)),
            "value_hidden": norm(np.concatenate([top.numpy(), [0.0]]))[:9]}


@torch.no_grad()
def run_resnet(net, y, legal):
    x = R.encode_cnn(y)[None]
    x0, b1, t = trunk_maps(net, x)
    out = {"stem": best_channel(x0), "block1": best_channel(b1[None][0]), "block30": best_channel(t[0])}
    out.update(value_part(net, t))
    v, logits = net(x)
    out["v"] = float(v[0])
    pmap = torch.relu(net.policy_bn(net.policy_conv(t)))[0]
    out["policy_maps"] = [norm(display(pmap[c].numpy())) for c in range(2)]
    out["policy_flat"] = norm(pmap.numpy().reshape(-1))
    out["S"], out["moves"] = policy_of(logits[0], legal)
    lg = logits[0].numpy()
    out["logits_sample"] = norm(np.sort(lg)[::-1][:: max(1, len(lg) // 34)][:34])
    return out


@torch.no_grad()
def run_ft(net, y, legal, last=None):
    x4 = R.encode_cnn(y)[None]
    x0, b1, t = trunk_maps(net, x4)
    out = {"stem": best_channel(x0), "block1": best_channel(b1), "block30": best_channel(t[0])}
    out.update(value_part(net, t))
    if last is None:
        v, logits = net(x4)
        h = t
    else:
        plane = torch.zeros(1, 1, 8, 8)
        plane.view(-1)[63 - last] = 1.0                        # cell 63 − square
        v, logits = net(torch.cat([x4, plane], 1))
        h = net.policy_trunk(t, plane)
        out["head"] = best_channel(h[0])
    out["v"] = float(v[0])
    q, k = net.pol_from(h)[0], net.pol_to(h)[0]                 # (128, 8, 8), cell order
    out["q_map"], out["k_map"] = best_channel(q), best_channel(k)
    out["S"], out["moves"] = policy_of(logits[0], legal)
    fr, to = out["moves"][0][0], out["moves"][0][1]
    sq = lambda n: FILES.index(n[0]) + 8 * (int(n[1]) - 1)
    out["q_vec"] = norm(q.reshape(128, 64)[:, 63 - sq(fr)].numpy())
    out["k_vec"] = norm(k.reshape(128, 64)[:, 63 - sq(to)].numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", default=os.path.join(ROOT, "models", "resnet_ft.pt"))
    ap.add_argument("--cont", default=os.path.join(ROOT, "models", "resnet_ft_cont.pt"))
    args = ap.parse_args()
    y, prev, where = pick_position()
    legal = y.moves()
    res = {"source": where, "board": board_rows(y), "last": sq_name(prev.to_sq.value),
           "holes": bin(y.empty).count("1"), "nb_moves": len(legal),
           "planes": {"black": [[int(c == "B") for c in r] for r in board_rows(y)],
                      "white": [[int(c == "W") for c in r] for r in board_rows(y)],
                      "holes": [[int(c == "#") for c in r] for r in board_rows(y)]}}
    sd = torch.load(os.path.join(ROOT, "nnue", "cnn_resnet_256x30_value_policy.pt"), map_location="cpu")
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    net, _ = R.net_from_state_dict(sd)
    res["resnet"] = run_resnet(net.eval(), y, legal)
    print(f"position: {where}; {res['holes']} holes, {len(legal)} legal moves; last move to {res['last']}")
    print(f"  resnet          v {res['resnet']['v']:+.3f}  best {res['resnet']['moves']}")
    import transformer_value_policy as T
    for key, path in (("resnet_ft", args.ft), ("resnet_ft_cont", args.cont)):
        if not os.path.isfile(path):
            print(f"  {key:15s} skipped: no {path}")
            continue
        n = T.load_net(path).eval()
        res[key] = run_ft(n, y, legal, last=prev.to_sq.value if key == "resnet_ft_cont" else None)
        print(f"  {key:15s} v {res[key]['v']:+.3f}  best {res[key]['moves']}")
    out = os.path.join(HERE, "figs", "net_activations.json")
    with open(out, "w") as f:
        json.dump(res, f)
    print("wrote", out)
    # the position for the NNUE trace (test/nnue_trace_main.cpp)
    print(f"nnue position: {y.black} {y.white} {y.empty}")


if __name__ == "__main__":
    main()
