#!/usr/bin/env python3
"""Phase drafts: what is chosen under each set of rules, and what the real games say of it.

    python3 cluster/drafts.py [cards shown per scenario, 15] [pilot3]

pilot3: the trial of 8 drafts a scenario, and the time a draft takes.

taken: the share of the hands with the card, among those that could have had it (allowed in the draft).
real: the mean score of the hands with the card, in the real games, minus 50. One draft is one
independent observation (its 16 games share the hands), so the interval counts drafts.
A card taken often that wins less than 50 is misjudged by the short games; one taken often that
wins is too cheap. These are estimates, not the truth: the real games are played by mctsgemini2."""
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

show, names, price = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 15, plan.cards(), {}
phase = "pilot3" if "pilot3" in sys.argv else "drafts"
TASKS = 1 if phase == "pilot3" else plan.DRAFTS_TASKS
for l in open(os.path.join(plan.HERE, "draft_prices.tsv" if phase == "pilot3" else "draft_prices3.tsv")):
    c, p = l.split()
    price[int(c)] = int(p)
ids = lambda t: [int(c) for c in t.split(",")] if t else []
missing = []
for k, name in enumerate(plan.SCENARIOS):
    D, S = [], defaultdict(list)
    for t in range(TASKS):
        f = os.path.join(plan.RES, phase, str(k * TASKS + t + 1))
        if not os.path.exists(f + ".txt") or "# STATUS=OK" not in open(f + ".txt").read():
            missing.append(k * TASKS + t + 1)
            continue
        D += [l.rstrip("\n").split("\t") for l in open(f + ".tsv")]
        if os.path.exists(f + ".games"):
            for l in open(f + ".games"):
                x = l.split("\t")
                S[int(x[0]) // 1000].append(float(x[4]))
    if not D:
        continue
    could, taken, first, score = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(list)
    for d in D:
        for c in ids(d[8]):
            could[c] += 2
        s = S.get(int(d[0]))
        for side in (0, 1):
            hand = ids(d[3 + side])
            for c in hand:
                taken[c] += 1
                if s and c not in ids(d[4 - side]):     # a card in both hands says nothing
                    score[c].append((sum(s) / len(s) if side == 0 else 1 - sum(s) / len(s)) - .5)
            if hand:
                first[hand[0]] += 1
    n = 2 * len(D)
    print(f"\n## {name} ({plan.SCENARIOS[name]}): {len(D)} drafts, {len(taken)} cards taken of {len(could)}, "
          f"{sum(v >= .05 * n for v in taken.values())} in at least 5 % of the hands, {len(first)} different first cards\n")
    print("| Carte | prix | prise % | en premier % | score reel - 50 |\n|---|---|---|---|---|")
    for c in sorted(taken, key=lambda c: -taken[c] / could[c])[:show]:
        x = score[c]
        m = sum(x) / len(x) if x else 0
        e = f"{100 * m:+.1f} ± {196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)):.1f} ({len(x)})" if len(x) > 4 else "-"
        print(f"| {names[c]} ({c}) | {price[c]} | {100 * taken[c] / could[c]:.0f} | {100 * first[c] / n:.0f} | {e} |")
if phase == "pilot3":
    os.system(f"grep -h '^# [a-z]\\|a draft' {plan.RES}/pilot3/*.txt | grep -v '^# draft\\|node'")
if missing:
    print(f"\nTaches sans resultat : {missing}")
