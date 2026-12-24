#!/usr/bin/env python3
"""
devdata_cache.py — the training cache (ResNets, transformer, NNUE) made of the
games of gen_dev_data.sh, with their 4 symmetries, and of an older cache.

    python3 devdata_cache.py GAMES_DIR OUT_DIR [--old-cache DIR] [--procs 16]
                             [--val 0.05] [--block 4096] [--seed 0]
    python3 devdata_cache.py --check OUT_DIR

Writes OUT_DIR in the layout of preprocess_nnue.py + policies_from_nnue_cache.py:

    inputs.u8     (N, 193) black, white, holes (cell c = square 63 − c), turn
    values.i8     (N,)     the game's result for the side to move
    policies.i16  (N,)     the move played, from·64 + to; 0 a pass; −1 the last
                           position of a game
    meta.json     written last: a cache without it is not finished

The games. GAMES_DIR/task_*.bin may still be growing: the files are read up to
their size at the start. A game is kept if each record follows from the one
before by its move, if its last move ends the game, and if z is the result of
the final score; the others are counted and dropped (an unfinished write). The
final position, which the records leave out, is added, as in the older cache.

The symmetries are the 4 that keep the initial position: identity, half turn,
both diagonals.

The order. Rows [0, n_train) are for training: blocks of about --block rows,
always whole games, of the new games (each symmetry apart) and of the older
cache, shuffled together. Then the validation, never seen in training:
    val_parts.new   --val of the new games, drawn at random, whole, with their
                    4 symmetries (none of them is in the training part)
    val_parts.old   the last 5 % of the older cache, which no network trained
                    on it has seen
The trainers read n_train in meta.json (without it: 95 % of the rows).

At the end, and with --check, random windows of the cache are read again: the
move played is worked out from the consecutive boards by
policies_from_nnue_cache.py, and must be the one stored.
"""
import argparse
import glob
import json
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np

from loop_prepare import RECORD, ROW
from policies_from_nnue_cache import policies_of

U = np.uint64
NOT_A, NOT_H = U(0xFEFEFEFEFEFEFEFE), U(0x7F7F7F7F7F7F7F7F)   # a1 = bit 0, h1 = bit 7

SQ = np.arange(64)
TRANSPOSED = SQ % 8 * 8 + SQ // 8
SYMMETRIES = [SQ, 63 - SQ, TRANSPOSED, 63 - TRANSPOSED]       # square → square, each its own inverse

G = {}   # the arrays shared with the worker processes (fork)


def around(b):
    """The squares next to those of b (8 directions)."""
    row = b | ((b & NOT_H) << U(1)) | ((b & NOT_A) >> U(1))
    return row | (row << U(8)) | (row >> U(8))


# ── The new games ───────────────────────────────────────────────────────────

def read_games(job):
    """(path, size) → the boards of its good games, their final position added, and the counts."""
    path, size = job
    rec = np.fromfile(path, RECORD, count=size // RECORD.itemsize)
    rec = rec[rec["kind"] == 0]
    n = len(rec)
    if n == 0:
        return None, 0, 0
    first = np.r_[True, rec["game"][1:] != rec["game"][:-1]]
    last = np.r_[first[1:], True]
    gid = np.cumsum(first) - 1
    n_games = int(gid[-1]) + 1

    # each record's position after its move
    turn = (rec["ply"] & 1).astype(np.uint8)
    move = rec["move"].astype(np.int64)
    frm, to = move & 63, move >> 6
    moves = frm != to                                           # a1→a1: the pass
    f = np.where(moves, U(1) << frm.astype(U), U(0))
    t = np.where(moves, U(1) << to.astype(U), U(0))
    black, white, holes = rec["black"], rec["white"], rec["empty"]
    mover = np.where(turn == 0, black, white)
    legal = (move < 4096) & ((mover & f) == f) & (((black | white | holes) & t) == 0)
    nb = np.where(turn == 0, (black & ~f) | t, black)
    nw = np.where(turn == 1, (white & ~f) | t, white)
    ne = holes | f
    bs = rec["black_score"].astype(np.int64) + (moves & (turn == 0))
    ws = rec["white_score"].astype(np.int64) + (moves & (turn == 1))

    ok = legal
    i = np.flatnonzero(~last)                                   # the next record is that position
    j = i + 1
    ok[i] &= ((nb[i] == black[j]) & (nw[i] == white[j]) & (ne[i] == holes[j])
              & (rec["ply"][j] == rec["ply"][i] + 1) & (bs[i] == rec["black_score"][j]) & (ws[i] == rec["white_score"][j]))
    e = np.flatnonzero(last)                                    # the end: no piece has a free square next to it
    ok[e] &= (around(nb[e] | nw[e]) & ~(nb[e] | nw[e] | ne[e])) == 0
    black_result = np.sign(bs[e] - ws[e])
    ok &= rec["z"] == np.where(turn == 0, 1, -1) * black_result[gid]
    good = np.bincount(gid[~ok], minlength=n_games) == 0

    # the kept records and, after the last of each game, its final position
    length = np.bincount(gid, minlength=n_games)
    keep = good[gid]
    n_good = int(good.sum())
    if n_good == 0:
        return None, 0, n_games
    m = int(keep.sum()) + n_good
    final = np.zeros(m, bool)
    final[np.cumsum(length[good] + 1) - 1] = True
    out = {}
    e = e[good]
    for name, a, b, dt in (("black", black[keep], nb[e], U), ("white", white[keep], nw[e], U), ("holes", holes[keep], ne[e], U),
                           ("turn", turn[keep], 1 - turn[e], np.uint8), ("z", rec["z"][keep], -rec["z"][e], np.int8),
                           ("policy", (frm * 64 + to)[keep], -1, np.int16)):
        out[name] = np.empty(m, dt)
        out[name][~final] = a
        out[name][final] = b
    return out, n_good, n_games - n_good


def load_new(games_dir, procs):
    files = sorted(glob.glob(os.path.join(games_dir, "*.bin")))
    if not files:
        raise SystemExit(f"no *.bin in {games_dir}")
    jobs = [(f, os.path.getsize(f)) for f in files]
    parts, n_good, n_bad = [], 0, 0
    with Pool(procs) as p:
        for out, g, b in p.imap(read_games, jobs):
            n_good, n_bad = n_good + g, n_bad + b
            if out is not None:
                parts.append(out)
    if not parts:
        raise SystemExit("no complete game")
    new = {}
    for name in list(parts[0]):
        new[name] = np.concatenate([q.pop(name) for q in parts])
    print(f"{games_dir}: {len(files)} files, {n_good:,} games kept, {n_bad:,} dropped, {len(new['z']):,} positions", flush=True)
    return new, n_good, n_bad, len(files)


def validation_last(new, fraction, rng):
    """The games drawn for the validation moved after the others; returns the first of their rows."""
    ends = np.flatnonzero(new["policy"] == -1) + 1
    length = np.diff(np.r_[0, ends])
    val = np.zeros(len(ends), bool)
    val[rng.choice(len(ends), size=max(1, round(fraction * len(ends))), replace=False)] = True
    row_val = np.repeat(val, length)
    for name in new:
        new[name] = np.concatenate([new[name][~row_val], new[name][row_val]])
    return int((~row_val).sum()), int(val.sum())


# ── The blocks and their writing ────────────────────────────────────────────

def cut(ends, lo, hi, block):
    """[lo, hi) in pieces of about `block` rows, cut at the ends of games (lo and hi are ends, or 0)."""
    e = ends[(ends > lo) & (ends <= hi)]
    if len(e) == 0:
        return []
    k = np.searchsorted(e, np.arange(lo + block, hi, block))
    stops = np.unique(np.r_[e[np.minimum(k, len(e) - 1)], hi])
    return list(zip(np.r_[lo, stops[:-1]].tolist(), stops.tolist()))


def rows_of(new, a, b, sym):
    """Rows [a, b) of the new games through a symmetry: inputs, values, policies."""
    x = np.empty((b - a, ROW), np.uint8)
    source = 63 - SYMMETRIES[sym][63 - SQ]                      # the cell each cell comes from
    for k, name in enumerate(("black", "white", "holes")):
        bits = np.unpackbits(new[name][a:b].astype(">u8").view(np.uint8).reshape(-1, 8), axis=1)
        x[:, 64 * k:64 * (k + 1)] = bits[:, source]
    x[:, 192] = new["turn"][a:b]
    p = new["policy"][a:b].astype(np.int64)
    s = SYMMETRIES[sym]
    return x, new["z"][a:b], np.where(p > 0, s[p >> 6] * 64 + s[p & 63], p).astype(np.int16)


def write_blocks(jobs):
    """jobs: (source, a, b, position in the output); source 0-3 a symmetry of the new games, 4 the older cache."""
    done = 0
    for src, a, b, pos in jobs:
        x, z, p = (rows_of(G["new"], a, b, src) if src < 4 else tuple(m[a:b] for m in G["old"]))
        for m, v in zip(G["out"], (x, z, p)):
            m[pos:pos + b - a] = v
        done += b - a
    return done


def open_cache(d, mode="r", n=None):
    n = n or int(json.load(open(os.path.join(d, "meta.json")))["n_positions"])
    return (np.memmap(os.path.join(d, "inputs.u8"), np.uint8, mode, shape=(n, ROW)),
            np.memmap(os.path.join(d, "values.i8"), np.int8, mode, shape=(n,)),
            np.memmap(os.path.join(d, "policies.i16"), np.int16, mode, shape=(n,)))


def check(d, windows=400, size=4096):
    """Random windows, in each part: the moves worked out from the boards are those stored."""
    meta = json.load(open(os.path.join(d, "meta.json")))
    x, z, p = open_cache(d)
    rng = np.random.default_rng(1)
    parts = {"train": [0, meta["n_train"]], **{f"val {k}": v for k, v in meta["val_parts"].items()}}
    wrong = 0
    for name, (lo, hi) in parts.items():
        rows = bad = 0
        for a in rng.integers(lo, max(lo + 1, hi - size), windows):
            b = min(hi, a + size)
            w = np.array(x[a:b])
            pol, _, _ = policies_of(w, None)
            bad += int((pol[:-1] != p[a:b - 1]).sum())           # the window's last row has no next board
            same = pol[:-1] >= 0                                 # in a game the result changes sides at each move
            bad += int((z[a:b][:-1][same] != -z[a:b][1:][same]).sum())
            bad += int((w[:, :64] + w[:, 64:128] + w[:, 128:192] > 1).sum())
            rows += b - a
        print(f"check {name}: rows {lo:,} to {hi:,}, {rows:,} read again, {bad} wrong", flush=True)
        wrong += bad
    if p[meta["n_train"] - 1] != -1:
        print("check: a game lies across the training and the validation parts")
        wrong += 1
    if wrong:
        raise SystemExit("the cache is wrong: not to be used")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games_dir", nargs="?")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--old-cache")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", metavar="OUT_DIR")
    a = ap.parse_args()
    if a.check:
        return check(a.check)
    if not a.out_dir:
        ap.error("GAMES_DIR and OUT_DIR")
    if os.path.exists(os.path.join(a.out_dir, "meta.json")):
        raise SystemExit(f"{a.out_dir} already holds a finished cache")
    rng = np.random.default_rng(a.seed)

    new, n_games, n_bad, n_files = load_new(a.games_dir, a.procs)
    n_new = len(new["z"])
    new_train, val_games = validation_last(new, a.val, rng)
    ends = np.flatnonzero(new["policy"] == -1) + 1
    train = [(s, *c) for c in cut(ends, 0, new_train, a.block) for s in range(4)]
    val = [(s, *c) for s in range(4) for c in cut(ends, new_train, n_new, a.block)]
    n_val_new = 4 * (n_new - new_train)

    n_old = n_val_old = 0
    if a.old_cache:
        G["old"] = open_cache(a.old_cache)
        n_old = len(G["old"][1])
        ends = np.flatnonzero(np.asarray(G["old"][2]) == -1) + 1
        if len(ends) == 0 or ends[-1] != n_old:
            raise SystemExit(f"{a.old_cache}: policies.i16 does not end with the end of a game")
        # the split of the networks trained on it; the game that lies across it is left out
        k = np.searchsorted(ends, int(0.95 * n_old))
        old_train, old_val = int(ends[k - 1]) if k else 0, int(ends[k])
        train += [(4, *c) for c in cut(ends, 0, old_train, a.block)]
        val += [(4, *c) for c in cut(ends, old_val, n_old, a.block)]
        n_val_old = n_old - old_val
        print(f"{a.old_cache}: {n_old:,} positions, {old_train:,} for training, {n_val_old:,} for validation", flush=True)

    blocks = [train[i] for i in rng.permutation(len(train))] + val
    pos = np.r_[0, np.cumsum([b - s for _, s, b in blocks])]
    n = int(pos[-1])
    n_train = n - n_val_new - n_val_old
    need = n * (ROW + 3)
    os.makedirs(a.out_dir, exist_ok=True)
    free = shutil.disk_usage(a.out_dir).free
    print(f"{n:,} positions ({n_train:,} for training), {need / 1e9:.0f} GB; {free / 1e9:.0f} GB free", flush=True)
    if free < 1.05 * need:
        raise SystemExit(f"not enough room in {a.out_dir}")

    G["new"] = new
    G["out"] = open_cache(a.out_dir, "w+", n)
    jobs = [(src, s, b, int(p)) for (src, s, b), p in zip(blocks, pos)]
    jobs = [jobs[i:i + 256] for i in range(0, len(jobs), 256)]
    done, t0, told = 0, time.time(), 0
    with Pool(a.procs) as p:                                    # fork: the workers inherit G
        for d in p.imap_unordered(write_blocks, jobs):
            done += d
            if time.time() - told > 60:
                told = time.time()
                print(f"  {done:,} / {n:,} ({done / (told - t0 + 1e-9) / 1e6:.2f} M positions/s)", flush=True)
    assert done == n, (done, n)
    for m in G["out"]:
        m.flush()
    meta = {"n_positions": n, "n_train": n_train,
            "val_parts": {"new": [n_train, n_train + n_val_new], **({"old": [n - n_val_old, n]} if n_val_old else {})},
            "inputs": {"path": "inputs.u8", "dtype": "uint8", "shape": [n, ROW]},
            "values": {"path": "values.i8", "dtype": "int8", "shape": [n]},
            "input_size": ROW, "value_perspective": "current_player", "value_range": [-1, 0, 1],
            "devdata": {"games_dir": os.path.abspath(a.games_dir), "files": n_files, "games": n_games, "games_dropped": n_bad,
                        "validation_games": val_games, "positions": n_new, "symmetries": 4,
                        "old_cache": a.old_cache, "old_positions": n_old, "block": a.block, "seed": a.seed}}
    tmp = os.path.join(a.out_dir, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, os.path.join(a.out_dir, "meta.json"))
    print(f"wrote {a.out_dir} in {(time.time() - t0) / 60:.0f} min", flush=True)
    check(a.out_dir)


if __name__ == "__main__":
    main()
