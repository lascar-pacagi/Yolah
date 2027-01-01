#!/usr/bin/env python3
"""The strength of each card, from the games between random hands (phases decks and decks2).

    python3 cluster/strength.py [phase | files.games ...] [--prices FILE] > cluster/strength.md      (needs numpy; phase: decks2)

--prices: also writes the prices for the drafts, "card price" lines; refused while a task is missing.

The chances of Black: logistic(colour + Σ strengths of its cards − Σ strengths of White's), a draw
counting as half a win. A card is judged with the other cards of both hands taken into account, and
0 is a card that brings nothing. Then the pairs of cards that do better or worse together than the
sum of the two, and a check of the sum on hands of different sizes."""
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

ELO = 400 / math.log(10)
POINT = 20          # Elo a price point
names = plan.cards()
args, prices_file = sys.argv[1:], None
if "--prices" in args:
    k = args.index("--prices")
    prices_file, args = args[k + 1], args[:k] + args[k + 2:]
phase = args[0] if len(args) == 1 and not args[0].endswith(".games") else "decks2"
files = [f for f in args if f.endswith(".games")] or [
    f for f in glob.glob(os.path.join(plan.RES, phase, "*.games")) if os.path.exists(f[:-6] + ".txt") and "# STATUS=OK" in open(f[:-6] + ".txt").read()]
if prices_file:
    want = sum(1 for _ in open(os.path.join(plan.HERE, "manifests", phase + ".tsv")))
    if len(files) != want:
        sys.exit(f"{phase}: {len(files)} tasks of {want} done, no prices yet")
A, B, y, played = [], [], [], {}
for f in files:
    for l in open(f):
        seed, a, b, col, res, diff, end, plies, cards = l.rstrip("\n").split("\t")[:9]
        a, b = ([int(x) for x in h.split(",") if x != "0"] for h in (a, b))
        r = float(res)
        if col == "W":
            a, b, r = b, a, 1 - r
        A.append(a); B.append(b); y.append(r)
        used = {(int(p.split(":")[0]), int(p.split(":")[1].split("@")[0])) for p in cards.split(";") if ":" in p}
        for side, h in ((0, a), (1, b)):
            for c in h:
                k = played.setdefault(c, [0, 0]); k[0] += (side, c) in used; k[1] += 1
n = len(y)
if n < 1000:
    sys.exit(f"{n} games only")
y = np.array(y)
X = np.zeros((n, 117), dtype=np.float32)    # 0: Black's advantage
X[:, 0] = 1
for i, (a, b) in enumerate(zip(A, B)):
    for c in a: X[i, c] += 1
    for c in b: X[i, c] -= 1
use = np.array([j for j in range(117) if np.abs(X[:, j]).any()])
Z = X[:, use].astype(np.float64)


def fit(Z, y, ridge=0.5):
    w = np.zeros(Z.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-Z @ w))
        H = (Z * (p * (1 - p))[:, None]).T @ Z + ridge * np.eye(len(w))
        d = np.linalg.solve(H, Z.T @ (y - p) - ridge * w)
        w += d
        if np.abs(d).max() < 1e-8:
            break
    # the two games of a pair of hands share an opening: errors by pair (lines 2i, 2i + 1)
    e = Z * (y - p)[:, None]
    e = e[0::2] + e[1::2]
    Hi = np.linalg.inv(H)
    return w, np.sqrt(np.diag(Hi @ (e.T @ e) @ Hi)), p


w, se, p = fit(Z, y)
S = {int(j): (ELO * w[i], 1.96 * ELO * se[i]) for i, j in enumerate(use)}
print(f"# Force des cartes\n\n{n} parties, mains visibles de 2 à 5 cartes au hasard. Avantage de Noir : {S[0][0]:+.0f} ± {S[0][1]:.0f} Elo.\n")
print(f"Force en Elo (± IC 95 %) : ce que la carte ajoute à une main. Prix : 1 point pour {POINT} Elo, 1 au moins.\n")
print("| Carte | force | prix | jouée % |\n|---|---|---|---|")
for c in sorted((c for c in S if c), key=lambda c: -S[c][0]):
    print(f"| {c} {names.get(c, '?')} | {S[c][0]:+.0f} ± {S[c][1]:.0f} | {max(1, round(S[c][0] / POINT))} | {100 * played[c][0] / played[c][1]:.0f} |")

if prices_file:
    with open(prices_file, "w") as f:
        for c in sorted(c for c in S if c):
            f.write(f"{c}\t{max(1, round(S[c][0] / POINT))}\n")

print("\n## La somme des forces suffit-elle ?\n\nParties groupées par écart du nombre de cartes : points marqués et prévus par la main qui en a le plus.\n")
print("| Cartes en plus | parties | marqué % | prévu % |\n|---|---|---|---|")
d = np.array([len(a) - len(b) for a, b in zip(A, B)])
for k in range(1, d.max() + 1):
    s = np.abs(d) == k
    if s.sum() > 50:
        f = np.sign(d[s]) > 0
        print(f"| {k} | {s.sum()} | {100 * np.where(f, y[s], 1 - y[s]).mean():.1f} | {100 * np.where(f, p[s], 1 - p[s]).mean():.1f} |")

pair = {}
r, v = y - p, p * (1 - p)
for i, (a, b) in enumerate(zip(A, B)):
    for h, sg in ((sorted(a), 1), (sorted(b), -1)):
        for q in range(len(h)):
            for t in range(q + 1, len(h)):
                k = pair.setdefault((h[q], h[t]), [0.0, 0.0, 0]); k[0] += sg * r[i]; k[1] += v[i]; k[2] += 1
z = sorted(((s / math.sqrt(q), s / q * ELO, m, k) for k, (s, q, m) in pair.items() if m >= 20), reverse=True)
if z:
    lim = math.sqrt(2 * math.log(2 * len(z)))
    print(f"\n## Combos à vérifier\n\n{len(z)} duos ; le hasard seul donnerait un écart maximal d'environ {lim:.1f}. "
          "Les autres ne prouvent rien : à rejouer avec plus de parties.\n")
    print("| Duo | Elo de plus que la somme | écart (sigmas) | mains |\n|---|---|---|---|")
    for s, e, m, (a, b) in z[:12] + z[-12:]:
        print(f"| {a} {names.get(a, '?')} + {b} {names.get(b, '?')} | {e:+.0f} | {s:+.1f} | {m} |")
