#!/usr/bin/env python3
# =============================================================================
#  final_deck_strength.py — de 200 000 résultats à la force d'une carte, commenté.
#
#      python3 doc/final_deck_strength.py exemple              trois cartes inventées
#      python3 doc/final_deck_strength.py a.games b.games …    les tableaux d'une campagne
#
#  Les fichiers .games viennent de doc/final_deck_games.cpp : une ligne par partie, deux
#  lignes qui se suivent par paire de mains. (Il faut numpy.)
#
#  LE PROBLÈME. On sait qui a gagné. On veut un nombre par carte, sa FORCE, en Elo.
#  Compter les victoires des mains qui ont la carte ne suffit pas : une carte faible,
#  tirée par hasard à côté de cartes fortes, paraîtrait forte. Il faut trouver toutes
#  les forces EN MÊME TEMPS.
#
#  LE MODÈLE. La force d'une main est la somme de ses cartes. L'écart entre les deux
#  mains donne la chance de Noir :
#
#      z = avantage de Noir + forces des cartes de Noir − forces des cartes de Blanc
#      p = 1 / (1 + e^−z)          z = 0 → 50 %     z = 1 → 73 %     z = −1 → 27 %
#
#  C'est la formule de l'Elo dans une autre unité : z = 1 vaut 400 / ln 10 = 173,7 Elo.
#
#  LE CALCUL. Dans l'autre sens : on connaît les résultats, on cherche les forces.
#      1. toutes les forces à 0 : chaque partie est prévue à 50 % ;
#      2. on compare : la carte 1 gagne plus que prévu → on monte sa force ;
#      3. les prévisions ont changé, on recommence, jusqu'à ce que rien ne bouge.
#
#  EXEMPLE (`exemple`) : trois cartes inventées, de forces 200, 100 et 0 Elo, et
#  40 000 parties tirées au sort avec ces forces. Le calcul ne voit que les résultats :
#
#      vraies forces       Noir    +0   carte 1  +200   carte 2  +100   carte 3    +0
#      après 1 tour        Noir    -1   carte 1  +175   carte 2   +88   carte 3    +4
#      après 2 tours       Noir    -1   carte 1  +199   carte 2  +103   carte 3    +5
#      après 3 tours       Noir    -1   carte 1  +200   carte 2  +104   carte 3    +5
#      après 4 tours       Noir    -1   carte 1  +200   carte 2  +104   carte 3    +5
#      après 5 tours       Noir    -1   carte 1  +200   carte 2  +104   carte 3    +5
#      intervalle à 95 %   Noir   ± 4   carte 1   ± 6   carte 2   ± 5   carte 3   ± 5
#
#  Il retrouve les trois forces, à l'intervalle près. La carte 3 est à 0 : elle
#  n'apporte rien à une main.
#
#  Vérifié par test/final_deck_measure_check.sh : la même sortie que
#  tmp/deck/cluster/strength.py sur les mêmes fichiers.
#
#  Plan : 1. lire les parties   2. le tableau X   3. le calcul   4. les tableaux affichés
# =============================================================================
import math
import os
import re
import sys

import numpy as np

ELO = 400 / math.log(10)     # 173,7 : pour passer de l'unité de z à l'Elo
POINT = 20                   # le prix : 1 point pour 20 Elo


# =============================================================================
#  1. LIRE LES PARTIES
# =============================================================================
def read(files):
    """Rend, pour chaque partie : les cartes de Noir, celles de Blanc, le résultat de Noir.
    Et pour chaque carte : [combien de fois elle a été jouée, dans combien de mains elle était]."""
    black, white, result, played = [], [], [], {}
    for name in files:
        for line in open(name):
            # Les neuf colonnes sont décrites dans final_deck_games.cpp. Le prototype en ajoute
            # trois (nœuds, prolongations, temps), inutiles ici.
            seed, a, b, colour, res, diff, end, turns, cards = line.rstrip("\n").split("\t")[:9]
            a, b = ([int(x) for x in hand.split(",") if x != "0"] for hand in (a, b))
            r = float(res)
            if colour == "W":              # la ligne est écrite pour la main A : si A est à Blanc, on
                a, b, r = b, a, 1 - r      # échange, pour que tout soit compté pour Noir
            black.append(a)
            white.append(b)
            result.append(r)
            # "0:11@17;1:98@18" → {(0, 11), (1, 98)} : qui a joué quoi (le tour ne sert pas).
            used = {(int(p.split(":")[0]), int(p.split(":")[1].split("@")[0])) for p in cards.split(";") if ":" in p}
            for side, hand in ((0, a), (1, b)):
                for c in hand:
                    k = played.setdefault(c, [0, 0])
                    k[0] += (side, c) in used
                    k[1] += 1
    return black, white, np.array(result), played


# =============================================================================
#  2. LE TABLEAU X
# =============================================================================
#
# Une ligne par partie, une colonne par carte. La colonne 0 vaut toujours 1 : sa
# « force » sera l'avantage de jouer Noir. Noir a les cartes 1 et 3, Blanc a la 2 :
#
#      colonne     0    1    2    3
#                  1   +1   −1   +1        z = f0 + f1 − f2 + f3
#
# La formule de z est donc un produit : z = X @ forces, pour toutes les parties à la
# fois. C'est ce qui rend le calcul court.
def table(black, white):
    X = np.zeros((len(black), 117))        # la colonne de Noir, puis une par numéro de carte (1 à 115, une de réserve)
    X[:, 0] = 1
    for i, (a, b) in enumerate(zip(black, white)):
        for c in a:
            X[i, c] += 1
        for c in b:
            X[i, c] -= 1                   # la même carte des deux côtés : +1 − 1 = 0, elle s'annule
    # Une carte jamais tirée a une colonne de zéros : on ne peut rien en dire, on l'enlève.
    use = np.array([j for j in range(X.shape[1]) if np.abs(X[:, j]).any()])
    return X[:, use], use


# =============================================================================
#  3. LE CALCUL
# =============================================================================
#
# Une régression logistique, résolue par la méthode de Newton.
#
#   y − p              l'erreur de chaque partie : +0,5 pour une victoire prévue à 50 %
#   X.T @ (y − p)      ces erreurs additionnées PAR CARTE, + si Noir l'avait, − si c'était
#                      Blanc. Positif : la carte gagne plus que prévu, il faut la monter.
#                      Au bon réglage, tout est à 0 : chaque carte gagne juste ce qui est prévu.
#   H                  dit de combien la monter. Sa diagonale compte les parties où la carte
#                      apparaît, chacune pour p(1 − p) : une partie jouée d'avance (p = 0,99)
#                      n'apprend presque rien. Hors de la diagonale : les parties où deux
#                      cartes apparaissent ensemble. C'est grâce à elles qu'une victoire est
#                      partagée entre les cartes de la main, au lieu d'être comptée en entier
#                      à chacune.
#   solve(H, …)        la correction de toutes les forces à la fois.
#
# RIDGE. Un léger rappel vers 0. Une carte vue dans 3 parties, 3 fois gagnante, aurait une
# force infinie ; avec lui, elle reste raisonnable. Sur des milliers de parties, 0,5 ne
# pèse rien.
def fit(X, y, ridge=0.5, show=None):
    w = np.zeros(X.shape[1])                                         # 1. toutes les forces à 0
    for _ in range(30):                                              # quelques tours suffisent, voir l'exemple
        p = 1 / (1 + np.exp(-X @ w))                                 # la chance de Noir dans chaque partie
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        d = np.linalg.solve(H, X.T @ (y - p) - ridge * w)            # 2. la correction
        w += d
        if show:
            show(w)
        if np.abs(d).max() < 1e-8:                                   # 3. plus rien ne bouge
            break

    # L'INTERVALLE. Avec d'autres parties, de combien les forces bougeraient-elles ?
    # Les deux parties d'une paire ont la même ouverture et les mêmes mains : ce ne sont pas
    # deux expériences indépendantes. On additionne donc leurs erreurs (lignes 0 et 1, 2 et
    # 3…) et on compte par PAIRE. `spread` mesure la dispersion de ces erreurs, et
    # H⁻¹ la traduit en dispersion des forces. L'écart-type est la racine de la diagonale.
    e = X * (y - p)[:, None]
    e = e[0::2] + e[1::2]
    spread = e.T @ e
    Hi = np.linalg.inv(H)
    return w, np.sqrt(np.diag(Hi @ spread @ Hi)), p


# =============================================================================
#  4. LES TABLEAUX AFFICHÉS
# =============================================================================
def card_names():
    """{numéro: nom}, lu dans CARD_NAME de final_deck_cards.cpp."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_deck_cards.cpp")).read()
    body = src[src.index("CARD_NAME[NB_CARDS] = {"):]
    return dict(enumerate(re.findall(r'"([^"]*)"', body[:body.index("};")])))


def report(files):
    names = card_names()
    black, white, y, played = read(files)
    n = len(y)
    if n < 1000:
        sys.exit(f"{n} parties seulement")
    X, use = table(black, white)
    w, se, p = fit(X, y)

    # ── La force et le prix de chaque carte ──
    # 1,96 écart-type de chaque côté : l'intervalle à 95 %.
    S = {int(j): (ELO * w[i], 1.96 * ELO * se[i]) for i, j in enumerate(use)}
    print(f"# Force des cartes\n\n{n} parties, mains visibles de 2 à 5 cartes au hasard. Avantage de Noir : {S[0][0]:+.0f} ± {S[0][1]:.0f} Elo.\n")
    print(f"Force en Elo (± IC 95 %) : ce que la carte ajoute à une main. Prix : 1 point pour {POINT} Elo, 1 au moins.\n")
    print("| Carte | force | prix | jouée % |\n|---|---|---|---|")
    for c in sorted((c for c in S if c), key=lambda c: -S[c][0]):
        price = max(1, round(S[c][0] / POINT))                       # +371 → 18,55 → 19 points ; −18 → 1
        print(f"| {c} {names.get(c, '?')} | {S[c][0]:+.0f} ± {S[c][1]:.0f} | {price} | {100 * played[c][0] / played[c][1]:.0f} |")

    # ── Première vérification : a-t-on le droit d'ADDITIONNER les forces ? ──
    # Si les cartes d'une grande main se gênaient (une seule par tour, un repos entre deux),
    # elle marquerait moins que prévu. On compare donc, selon le nombre de cartes en plus,
    # ce que la plus grande main marque et ce que la somme prévoyait.
    print("\n## La somme des forces suffit-elle ?\n\nParties groupées par écart du nombre de cartes : points marqués et prévus par la main qui en a le plus.\n")
    print("| Cartes en plus | parties | marqué % | prévu % |\n|---|---|---|---|")
    more = np.array([len(a) - len(b) for a, b in zip(black, white)])         # > 0 : Noir en a plus
    for k in range(1, more.max() + 1):
        s = np.abs(more) == k
        if s.sum() > 50:                                             # 50 parties ou moins : rien à en dire
            f = np.sign(more[s]) > 0                                 # y et p sont pour Noir : les retourner si c'est Blanc
            print(f"| {k} | {s.sum()} | {100 * np.where(f, y[s], 1 - y[s]).mean():.1f} | {100 * np.where(f, p[s], 1 - p[s]).mean():.1f} |")

    # ── Seconde vérification : deux cartes valent-elles plus ensemble ? ──
    # Pour chaque duo d'une même main, on additionne les erreurs y − p des parties où il
    # apparaît. Leur somme reste près de 0 si l'addition des forces dit tout. v = p(1 − p)
    # est la dispersion normale du résultat d'une partie : la racine de leur somme dit
    # de combien le total s'écarte de 0 par le seul hasard.
    pair = {}                              # (carte, carte) → [somme des erreurs, somme des v, nombre de mains]
    r, v = y - p, p * (1 - p)
    for i, (a, b) in enumerate(zip(black, white)):
        for hand, sign in ((sorted(a), 1), (sorted(b), -1)):         # l'erreur de Blanc est l'opposée de celle de Noir
            for q in range(len(hand)):
                for t in range(q + 1, len(hand)):
                    k = pair.setdefault((hand[q], hand[t]), [0.0, 0.0, 0])
                    k[0] += sign * r[i]
                    k[1] += v[i]
                    k[2] += 1
    # Par duo : l'écart en sigmas, l'écart en Elo, le nombre de mains, le duo.
    z = sorted(((s / math.sqrt(q), s / q * ELO, m, k) for k, (s, q, m) in pair.items() if m >= 20), reverse=True)
    if z:
        # LE PIÈGE. Sur 6 000 duos, le plus grand écart est grand même si AUCUN duo ne vaut plus
        # que sa somme : à force de lancer des pièces, on finit par voir dix piles de suite.
        # √(2 ln(2 × 6 000)) ≈ 4,3 sigmas est ce que le hasard seul atteint à peu près.
        lim = math.sqrt(2 * math.log(2 * len(z)))
        print(f"\n## Combos à vérifier\n\n{len(z)} duos ; le hasard seul donnerait un écart maximal d'environ {lim:.1f}. "
              "Les autres ne prouvent rien : à rejouer avec plus de parties.\n")
        print("| Duo | Elo de plus que la somme | écart (sigmas) | mains |\n|---|---|---|---|")
        for s, e, m, (a, b) in z[:12] + z[-12:]:                     # les douze meilleurs, les douze pires
            print(f"| {a} {names.get(a, '?')} + {b} {names.get(b, '?')} | {e:+.0f} | {s:+.1f} | {m} |")


def example():
    """L'exemple de l'en-tête : des résultats tirés avec des forces connues, puis retrouvées."""
    rng = np.random.default_rng(1)
    true = {1: 200, 2: 100, 3: 0}
    black, white, y = [], [], []
    for _ in range(20000):
        a, b = ([c for c in true if rng.random() < 0.5] for _ in range(2))      # chaque carte une fois sur deux
        for one, two in ((a, b), (b, a)):                            # la paire : les mains échangées
            z = (sum(true[c] for c in one) - sum(true[c] for c in two)) / ELO
            black.append(one)
            white.append(two)
            y.append(float(rng.random() < 1 / (1 + math.exp(-z))))   # Noir gagne avec la chance p
    X, _ = table(black, white)
    print("vraies forces       Noir    +0   carte 1  +200   carte 2  +100   carte 3    +0")
    turn = [0]

    def show(w):
        turn[0] += 1
        print(f"après {turn[0]} tour{'s' if turn[0] > 1 else ' '}       Noir {ELO * w[0]:+5.0f}   " + "   ".join(f"carte {c} {ELO * w[c]:+5.0f}" for c in (1, 2, 3)))

    _, se, _ = fit(X, np.array(y), show=show)
    print(f"intervalle à 95 %   Noir   ± {1.96 * ELO * se[0]:.0f}   " + "   ".join(f"carte {c}   ± {1.96 * ELO * se[c]:.0f}" for c in (1, 2, 3)))


if __name__ == "__main__":
    if sys.argv[1:] == ["exemple"]:
        example()
    elif sys.argv[1:]:
        report(sys.argv[1:])
    else:
        sys.exit("python3 doc/final_deck_strength.py exemple | fichiers.games …")
