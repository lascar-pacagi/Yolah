"""
build_resnet_explorer.py — the data of the interactive network explorer of
doc/final_mcts.html (section 3): positions of one real game of data/games through
a real from-to ResNet, every stage recorded, written into the page between the
markers <!-- RX-DATA --> … <!-- /RX-DATA --> (a JSON script block: the page works
from a file, without a server). Every layer's 256 maps are kept, quantised to one
byte per value (base64), for the explorer's "all the maps" view.

    ~/env/bin/python doc/build_resnet_explorer.py [--ft models/resnet_ft.pt]

doc/resnet_explorer_server.py serves the same data for any board (the explorer's
board editor).

The checkpoint: a resnet_ft of nnue/transformer_value_policy.py (the one of the
+114 match: ~/TransformerVP/resnet_ft/transformer.pt on the cluster). Its soft
cap is read from its configuration (0 for the networks trained before the cap);
the explorer applies c = 30 to the raw logits in its soft-cap stage either way.

Every 8x8 map is written in display order (row 0 = rank 8, column 0 = file a);
the networks' planes have cell c = square 63 − c. Squares are numbered a1 = 0.
"""
import argparse
import base64
import json
import math
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "nnue"), os.path.join(ROOT, "server")]
import net_activations as NA                                              # noqa: E402  (the position, display order)
import cnn_resnet_value_policy_chunked as R                               # noqa: E402
import transformer_value_policy as T                                      # noqa: E402

CAP = 30.0
SHOW_BLOCKS = [1, 2, 4, 8, 15, 30]     # depths shown in the trunk stage
NB_CHANNELS = 6                        # channel maps kept per layer


def disp(cell_plane):
    """(8, 8) in cell order → display order, rounded."""
    return np.round(np.asarray(cell_plane, dtype=np.float64)[:, ::-1], 3).tolist()


def channels(t, k=NB_CHANNELS):
    """t: (C, 8, 8) → the k channels varying most over the board, as display maps + their index."""
    t = t.detach().float()
    order = t.reshape(t.shape[0], -1).std(1).argsort(descending=True)[:k]
    return [{"c": int(c), "map": disp(t[c].numpy())} for c in order]


def allmaps(t):
    """t: (C, 8, 8), cell order → every channel in display order, one byte per value
    (scaled between the channel's min and max), as {lo, hi, b64}."""
    a = t.detach().float().numpy()[:, :, ::-1].reshape(t.shape[0], 64).astype(np.float64)
    lo, hi = a.min(1), a.max(1)
    q = np.round((a - lo[:, None]) / np.maximum(hi - lo, 1e-9)[:, None] * 255).astype(np.uint8)
    return {"lo": np.round(lo, 3).tolist(), "hi": np.round(hi, 3).tolist(), "b64": base64.b64encode(q.tobytes()).decode()}


def r3(a):
    return np.round(np.asarray(a, dtype=np.float64), 3).tolist()


@torch.no_grad()
def run(net, y, legal):
    x = R.encode_cnn(y)[None]                                            # (1, 4, 8, 8), cell order
    out = {"planes": [disp(x[0, i].numpy()) for i in range(4)]}
    # stem: the conv, then BN and ReLU; the kernel of the first map shown (4 x 3 x 3, display orientation)
    conv, bn, _ = net.input_conv
    pre = conv(x)
    x0 = net.input_conv(x)[0]
    stem = channels(x0)
    c0 = stem[0]["c"]
    kern = conv.weight[c0].numpy()[:, :, ::-1]                           # columns mirrored like the planes
    out["stem"] = {"maps": stem, "kernel": r3(kern), "kernel_channel": c0, "pre": disp(pre[0, c0].numpy()), "all": allmaps(x0)}
    # trunk: the output of every block (its RMS), maps at a few depths
    h, rms, maps, every = x0[None], [], {}, {}
    for i, blk in enumerate(net.res_blocks):
        h = blk(h)
        rms.append(float(h.pow(2).mean().sqrt()))
        if i + 1 in SHOW_BLOCKS:
            maps[str(i + 1)] = channels(h[0])
            every[str(i + 1)] = allmaps(h[0])
    t = torch.relu(net.output_bn(h))
    out["trunk"] = {"rms": [round(v, 3) for v in rms], "maps": maps, "out": channels(t[0]), "all": every, "all_out": allmaps(t[0])}
    # value head
    vmap = torch.relu(net.value_bn(net.value_conv(t)))
    hid = torch.relu(net.value_fc1(vmap.flatten(1)))[0]
    pre_v = float(net.value_fc2(hid[None])[0, 0])
    out["value"] = {"map": disp(vmap[0, 0].numpy()), "hidden": r3(hid.numpy()), "pre": round(pre_v, 4),
                    "v": round(math.tanh(pre_v), 4)}
    # from-to head: q and k per square (square order, a1 = 0), the raw scores, the network's own logits
    q = net.pol_from(t)[0].reshape(128, 64).T.flip(0)                    # cell c = square 63 − c → square order
    k = net.pol_to(t)[0].reshape(128, 64).T.flip(0)
    raw = (q @ k.T) / math.sqrt(128)                                     # (64 from, 64 to)
    v, logits = net(x)
    own = logits[0].reshape(64, 64)
    assert torch.allclose(net.cap(raw), own, atol=1e-3), "the head's product does not match the network's logits"
    idx = [(m.from_sq.value, m.to_sq.value) for m in legal]
    lg = torch.tensor([float(own[f, t_]) for f, t_ in idx], dtype=torch.float64)
    p = torch.softmax(lg, 0).numpy()
    capped = torch.tensor([CAP * math.tanh(float(raw[f, t_]) / CAP) for f, t_ in idx], dtype=torch.float64)
    r2 = lambda a: np.round(np.asarray(a, dtype=np.float64), 2).tolist()
    out["policy"] = {"q": r2(q.numpy()), "k": r2(k.numpy()), "raw": r2(raw.numpy()),
                     "legal": [[f, t_] for f, t_ in idx], "p": r3(p),
                     "p_capped": r3(torch.softmax(capped, 0).numpy()),
                     "max_abs_raw": round(float(raw.abs().max()), 3)}
    out["v_net"] = round(float(v[0]), 4)
    return out


def game_positions(plies):
    """The first game of data/games (the one of net_activations): its positions at these plies."""
    d = os.path.join(ROOT, "data", "games")
    fn = sorted(os.listdir(d))[0]
    data = open(os.path.join(d, fn), "rb").read()
    nb = data[0]
    y, out = NA.Yolah(), []
    for k in range(nb):
        if k in plies and not y.game_over() and len(y.moves()) >= 2:
            out.append((k, copy_pos(y)))
        y.play(NA.Move(NA.Square(data[2 + 2 * k]), NA.Square(data[3 + 2 * k])))
    return fn, out


def copy_pos(y):
    c = NA.Yolah()
    c.black, c.white, c.empty, c.black_score, c.white_score, c.ply = y.black, y.white, y.empty, y.black_score, y.white_score, y.ply
    return c


def position_data(net, y, label, source):
    legal = y.moves()
    d = {"label": label, "source": source, "board": NA.board_rows(y), "to_move": "black" if y.current_player() == 0 else "white",
         "holes": bin(y.empty).count("1"), "score": [y.black_score, y.white_score]}
    d.update(run(net, y, legal))
    return d


def load(path):
    ck = torch.load(path, map_location="cpu")
    net = T.load_net(path).eval()
    model = {"file": os.path.basename(path), **(ck.get("config") or {}), "step": ck.get("step"),
             "params": sum(p.numel() for p in net.parameters()), "cap_in_net": float(getattr(net, "softcap", 0.0))}
    return net, model


PLIES = [4, 12, 20, 26, 32, 38]          # the positions of the game shown (26: the default one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", default=os.path.join(ROOT, "models", "resnet_ft.pt"))
    ap.add_argument("--page", default=os.path.join(HERE, "final_mcts.html"))
    args = ap.parse_args()
    net, model = load(args.ft)
    fn, positions = game_positions(PLIES)
    data = {"model": model, "cap": CAP, "positions": [], "default": 0}
    for ply, y in positions:
        side = "Black" if y.current_player() == 0 else "White"
        data["positions"].append(position_data(net, y, f"ply {ply}, {side} to move", f"{fn}, game 1, ply {ply}"))
        if ply == 26:
            data["default"] = len(data["positions"]) - 1
        pos = data["positions"][-1]
        pol = pos["policy"]
        b = int(np.argmax(pol["p"]))
        f, t_ = pol["legal"][b]
        print(f"ply {ply:2d}: {pos['holes']} holes, {len(pol['legal'])} legal moves, v {pos['value']['v']:+.3f}, best {NA.sq_name(f)}-{NA.sq_name(t_)} p {pol['p'][b]:.3f}")
    blob = json.dumps(data, separators=(",", ":"))
    page = open(args.page).read()
    new = f'<!-- RX-DATA --><script type="application/json" id="rx-data">{blob}</script><!-- /RX-DATA -->'
    page, n = re.subn(r"<!-- RX-DATA -->.*?<!-- /RX-DATA -->", lambda m: new, page, flags=re.S)
    if n != 1:
        raise SystemExit(f"{args.page}: no <!-- RX-DATA --> … <!-- /RX-DATA --> marker")
    open(args.page, "w").write(page)
    print(f"wrote {len(blob) / 1024:.0f} kB into {args.page}")


if __name__ == "__main__":
    main()
