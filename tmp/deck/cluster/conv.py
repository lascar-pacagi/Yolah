#!/usr/bin/env python3
"""Phase conv: do the scores of the 24 pairs of hands still move with more search?

    python3 cluster/conv.py

Each number of iterations is compared, opening by opening, with the next one: a mean gap no larger
than the noise (what two equal players would show on these openings) says the scores have settled."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(plan.HERE, "manifests", "conv.tsv"))]
files = {(int(l.split("_")[0][2:]), int(l.split("_")[1])): os.path.join(plan.RES, "conv", i) for i, l, _ in rows}
files.update({(20000, k): os.path.join(plan.RES, "draft", str(k)) for k in range(1, 25)})
S = {}
for key, f in files.items():
    if os.path.exists(f + ".txt") and "# STATUS=OK" in open(f + ".txt").read():
        o = {}
        for l in open(f + ".games"):
            x = l.split("\t")
            o.setdefault(x[0], []).append(float(x[4]))
        S[key] = {k: sum(v) / len(v) for k, v in o.items()}
its = sorted({i for i, _ in files})
mean = lambda x: sum(x) / len(x)
print("| # | " + " | ".join(f"{i}" for i in its) + " |\n|" + "---|" * (len(its) + 1))
for k in range(1, 25):
    print(f"| {k} | " + " | ".join(f"{100 * mean(S[i, k].values()):.1f}" if (i, k) in S else "-" for i in its) + " |")
print("\n| iterations | paires | ecart moyen | ecart attendu du seul hasard |\n|---|---|---|---|")
for a, b in zip(its, its[1:]):
    gap, noise = [], []
    for k in range(1, 25):
        if (a, k) in S and (b, k) in S:
            d = [S[b, k][o] - S[a, k][o] for o in S[a, k] if o in S[b, k]]
            m = mean(d)
            gap.append(abs(m))
            noise.append(math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d) * 2 / math.pi))
    if gap:
        print(f"| {a} -> {b} | {len(gap)} | {100 * mean(gap):.1f} | {100 * mean(noise):.1f} |")
