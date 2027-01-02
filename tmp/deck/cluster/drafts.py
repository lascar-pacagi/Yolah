#!/usr/bin/env python3
"""Phase drafts: the score of the hands built around each card, and what is chosen.

    python3 cluster/drafts.py [cards shown in the tables of choices, 20] [pilot3]

pilot3: the trial of 8 drafts of each kind, and the time a draft takes.

First cards dealt at random: the mean score, minus 50, of the hands built around each card. Above 0 the card
is too cheap, below 0 too dear. One draft is one independent observation (its 16 games share the hands), so
the intervals count drafts.
Cards chosen: the share of the hands with the card, among the players who could still choose it, and the
score of these hands. Chosen often and losing: misjudged by the games of the draft; chosen often and
winning: too cheap. These are estimates, not the truth: the real games are played by mctsgemini2."""
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

show, names, price = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20, plan.cards(), {}
phase = "pilot3" if "pilot3" in sys.argv else "drafts"
for l in open(os.path.join(plan.HERE, "draft_prices.tsv" if phase == "pilot3" else "draft_prices3.tsv")):
    c, p = l.split()
    price[int(c)] = int(p)
ids = lambda t: [int(c) for c in t.split(",")] if t else []
missing, task = [], 0


def half(x):    # of the 95 % interval of the mean
    m = sum(x) / len(x)
    return 1.96 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else math.inf


def mean(x, least=2):
    return f"{100 * sum(x) / len(x):+.1f} ± {100 * half(x):.1f} ({len(x)})" if len(x) >= least else "-"


for name, (rules, tasks) in plan.DRAFTS.items():
    D, S = [], defaultdict(list)
    for _ in range(1 if phase == "pilot3" else tasks):
        task += 1
        f = os.path.join(plan.RES, phase, str(task))
        if not os.path.exists(f + ".txt") or "# STATUS=OK" not in open(f + ".txt").read():
            missing.append(task)
            continue
        D += [l.rstrip("\n").split("\t") for l in open(f + ".tsv")]
        if os.path.exists(f + ".games"):
            for l in open(f + ".games"):
                x = l.split("\t")
                S[int(x[0]) // 1000].append(float(x[4]))
    if not D:
        continue
    dealt = name == "dealt"
    could, taken, first = defaultdict(int), defaultdict(int), defaultdict(int)
    around, score, by_price = defaultdict(list), defaultdict(list), defaultdict(list)
    for d in D:
        s = S.get(int(d[0]))                            # none when both hands are the same
        for side in (0, 1):
            hand, other = ids(d[3 + side]), ids(d[4 - side])
            gain = (sum(s) / len(s) if side == 0 else 1 - sum(s) / len(s)) - .5 if s else 0
            chosen = hand[1:] if dealt else hand
            for c in ids(d[8]):
                could[c] += not dealt or c != hand[0] and price[c] <= int(d[1]) - price[hand[0]]
            if dealt and hand[0] != other[0]:           # the same card dealt to both says nothing of its price
                around[hand[0]].append(gain)
                by_price[price[hand[0]]].append(gain)
            for c in chosen:
                taken[c] += 1
                if s and c not in other:
                    score[c].append(gain)
            if chosen:
                first[chosen[0]] += 1
    n = 2 * len(D)
    print(f"\n# {name} ({rules}): {len(D)} drafts")
    if dealt:
        sure = sum(len(x) > 4 and abs(sum(x) / len(x)) > half(x) for x in around.values())
        print(f"\n## Le score des mains baties autour de chaque carte\n\n{sure} cartes sur {len(around)} hors de leur intervalle ; "
              f"le hasard seul en donnerait environ {.05 * len(around):.0f}.\n")
        print("| Carte | prix | score reel - 50 (mains) |\n|---|---|---|")
        for c in sorted(around, key=lambda c: -sum(around[c]) / len(around[c])):
            print(f"| {names[c]} ({c}) | {price[c]} | {mean(around[c])} |")
        print("\nPar prix de la premiere carte (au-dessus de 0 : ces cartes sont trop bon marche)\n")
        print("| prix | score reel - 50 (mains) |\n|---|---|")
        for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 8), (9, 12), (13, 17), (18, 30)):
            x = [v for p in by_price for v in by_price[p] if lo <= p <= hi]
            print(f"| {lo}{'' if lo == hi else f' a {hi}'} | {mean(x)} |")
    print(f"\n## Les cartes choisies{' ensuite' if dealt else ''}\n\n{len(taken)} cartes choisies sur {len(could)}, "
          f"{sum(v >= .05 * n for v in taken.values())} dans au moins 5 % des mains, {len(first)} premiers choix differents.\n")
    print("| Carte | prix | prise % | en premier % | score reel - 50 (mains) |\n|---|---|---|---|---|")
    for c in sorted(taken, key=lambda c: -taken[c] / could[c])[:show]:
        print(f"| {names[c]} ({c}) | {price[c]} | {100 * taken[c] / could[c]:.0f} | {100 * first[c] / n:.0f} | {mean(score[c], 5)} |")
if phase == "pilot3":
    os.system(f"grep -h '^# [a-z]\\|a draft' {plan.RES}/pilot3/*.txt | grep -v '^# draft\\|node'")
if missing:
    print(f"\nTaches sans resultat : {missing}")
