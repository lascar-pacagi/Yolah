#!/usr/bin/env python3
"""Phase draft: the real scores of the drafted hands against the predictions of the two value models.

    python3 cluster/draft.py

The unit is the opening, played with both colours: its score is the mean of the two games of the
first hand. Squared errors are compared opening by opening; a negative difference is in favour of
Gemini's model, a positive one of Astra's. The intervals hold for these hands only."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402


def mean_ci(x):
    m = sum(x) / len(x)
    return m, 1.96 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


names = plan.cards()
label = lambda h: " + ".join(names[int(c)] for c in h.split(","))
groups, missing = {}, []
print("| # | Groupe | Main A | Main B | A marque % | Gemini | Astra |\n|---|---|---|---|---|---|---|")
for k, (g, a, b, p, q) in enumerate(plan.draft_hands()):
    f = os.path.join(plan.RES, "draft", str(k + 1))
    if not os.path.exists(f + ".txt") or "# STATUS=OK" not in open(f + ".txt").read():
        missing.append(k + 1)
        continue
    by_opening = {}
    for l in open(f + ".games"):
        seed, ha, hb, _, res = l.split("\t")[:5]
        if (ha, hb) != (a, b):
            sys.exit(f"task {k + 1}: hands {ha} / {hb} instead of {a} / {b}")
        by_opening.setdefault(seed, []).append(float(res))
    if len(by_opening) != plan.DRAFT_N or any(len(v) != 2 for v in by_opening.values()):
        sys.exit(f"task {k + 1}: incomplete or played twice")
    y = [sum(v) / 2 for v in by_opening.values()]
    m, ci = mean_ci(y)
    print(f"| {k + 1} | {g} | {label(a)} | {label(b)} | {100 * m:.1f} ± {100 * ci:.1f} | {100 * p:.0f} | {100 * q:.0f} |")
    groups.setdefault(g, []).append((m, p, q, [(v - p) ** 2 - (v - q) ** 2 for v in y]))
print("\n| Groupe | confrontations | écart moyen au score : Gemini | Astra | plus proche : Gemini / Astra | erreur² Gemini − Astra |\n|---|---|---|---|---|---|")
for g, L in groups.items():
    d, n = [v for *_, e in L for v in e], len(L)
    print(f"| {g} | {n} | {100 * sum(abs(m - p) for m, p, _, _ in L) / n:.1f} | {100 * sum(abs(m - q) for m, _, q, _ in L) / n:.1f} "
          f"| {sum(abs(m - p) < abs(m - q) for m, p, q, _ in L)} / {sum(abs(m - q) < abs(m - p) for m, p, q, _ in L)} "
          f"| {'{:+.4f} ± {:.4f}'.format(*mean_ci(d))} |")
if missing:
    print(f"\nTâches sans résultat : {missing}")
