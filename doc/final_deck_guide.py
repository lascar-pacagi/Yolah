#!/usr/bin/env python3
# =============================================================================
#  final_deck_guide.py — d'où viennent les 40 poids du guide, commenté.
#
#      ./deck imitate --depth 4 --n 160 --seed 5000 --dump imit.txt      (dans tmp/deck)
#      python3 doc/final_deck_guide.py imit.txt
#
#  Affiche le tableau GUIDE de doc/final_deck_mcts.cpp, section 1. Lire cette section
#  d'abord : les 10 nombres f0 à f9 d'une glissade, la note, le softmax. (Il faut numpy.)
#
#  LE BUT. Les parties au hasard ont besoin de glissades plausibles, choisies très vite.
#  L'alpha-bêta avec le réseau joue bien mais lentement. On le fait donc jouer une fois
#  pour toutes, on note ce qu'il choisit, et on cherche les poids qui l'imitent.
#
#  LES DONNÉES. `deck imitate` joue 160 parties sans cartes, un coup sur cinq au hasard
#  pour voir des positions variées. Pour chaque autre coup, il écrit un bloc :
#
#      0 45                              la phase (0 à 3), puis le numéro de la glissade jouée
#      10 9 3 3 1 1 1 0 9 0              la glissade 0 : ses 10 nombres, f0 à f9
#      16 9 6 3 2 1 1 0 12 0             la glissade 1
#      …
#      16 15 8 4 2 0 0 0 17 0            la glissade 45 ← celle qu'il a jouée
#      …                                 puis une ligne vide
#
#  UN PAS À LA MAIN. Trois glissades, et un seul nombre f pour simplifier. La
#  première a été jouée. Le poids w est à 0 :
#
#      glissade      f     note w × f     probabilité
#      jouée         8        0              1/3
#      autre         4        0              1/3
#      autre         3        0              1/3        moyenne de f selon p : 5
#
#      f de la jouée − moyenne = 8 − 5 = +3 : la glissade jouée a un f plus grand que la
#      moyenne, donc w doit monter. Avec w = 0,1 :
#
#      notes 0,8  0,4  0,3 → probabilités 0,44  0,29  0,27 ; moyenne de f : 5,5 ; reste +2,5
#
#  Chaque pas donne ainsi plus de chance à la glissade jouée. On s'arrête quand, en
#  moyenne sur toutes les positions, f de la jouée = moyenne de f : les glissades du
#  guide ressemblent alors, pour ces dix nombres, à celles du bon joueur.
#
#  Vérifié par test/final_deck_measure_check.sh : le même tableau que
#  tmp/deck/cluster/fit_guide.py sur les mêmes données.
# =============================================================================
import sys

import numpy as np

STEPS = 1500                 # les corrections successives des poids
RATE = 0.02                  # la taille d'un pas


def read(name):
    """Les positions du fichier : (phase, glissade jouée, tableau glissades × 10 nombres)."""
    positions = []
    for block in open(name).read().split("\n\n"):
        lines = block.strip().split("\n")
        if len(lines) > 2:                       # une seule glissade possible : rien à apprendre
            phase, played = map(int, lines[0].split())
            if played >= 0:
                positions.append((phase, played, np.array([l.split() for l in lines[1:]], dtype=np.float32)))
    return positions


# LES POSITIONS BOUT À BOUT. Une position a 60 glissades, une autre 7. Plutôt qu'une boucle
# lente sur les positions, on empile toutes les glissades dans un seul tableau X et
# on retient où commence chaque position. Deux positions de 3 et 2 glissades :
#
#      ligne de X     0  1  2 | 3  4        n (combien)          = [3, 2]
#                                           start (où)           = [0, 3]
#      jouées : la 2e, puis la 1re          chosen (la ligne)    = [1, 3]
def stack(positions, scale):
    X = np.concatenate([x for _, x in positions]) / scale
    n = np.array([len(x) for _, x in positions])
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    return X, n, start, start + np.array([played for played, _ in positions])


# LE SOFTMAX, position par position. np.maximum.reduceat(z, start) donne le plus grand z de
# chaque position, np.repeat(…, n) le recopie sur chacune de ses glissades. Retirer
# ce maximum ne change pas les probabilités et évite que e^z déborde.
def probabilities(w, X, n, start):
    z = X @ w                                                    # la note de chaque glissade
    z -= np.repeat(np.maximum.reduceat(z, start), n)
    e = np.exp(z)
    return e / np.repeat(np.add.reduceat(e, start), n)           # divisé par la somme de SA position


def fit(train, scale):
    X, n, start, chosen = stack(train, scale)
    w = np.zeros(X.shape[1])                                     # aucun avis au départ : tout à égalité
    m = v = 0
    for t in range(1, STEPS + 1):
        p = probabilities(w, X, n, start)
        # Le « f de la jouée − moyenne de f selon p » de l'en-tête, en moyenne sur les positions.
        # Le dernier terme tire un peu les poids vers 0 : un poids que les données ne demandent
        # pas vraiment reste petit.
        g = (X[chosen].sum(0) - (X * p[:, None]).sum(0)) / len(n) - 1e-3 * w
        # ADAM : au lieu de w += pas × g, un pas réglé pour chaque poids.
        #   m : la moyenne récente de g, qui efface les à-coups ;
        #   v : la moyenne récente de g², sa taille habituelle ;
        #   m / √v vaut environ ±1 quand g pousse toujours du même côté, 0 quand il hésite.
        # Les divisions par 1 − 0,9^t et 1 − 0,999^t corrigent le début, où m et v partent de 0.
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w += RATE * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-9)
    return w


def main(name):
    positions = read(name)
    print(f"// Fitted by cluster/fit_guide.py on {len(positions)} positions of the alpha-beta with the network.")
    print("const float GUIDE[4][NF] = {")
    for phase in range(4):                                       # quatre calculs séparés, un par ligne du tableau
        sel = [(played, X) for ph, played, X in positions if ph == phase]
        # Une position sur cinq est mise de côté et ne sert pas au calcul : si le guide imite
        # aussi bien celles-là, il a appris quelque chose de général.
        test, train = sel[::5], [x for i, x in enumerate(sel) if i % 5]
        # f8 va jusqu'à 24, f5 est presque toujours petit. On divise chaque nombre par sa
        # dispersion pour que les dix se règlent à la même vitesse. À la fin, w / scale défait
        # la division : les poids affichés s'appliquent aux nombres d'origine.
        scale = np.concatenate([X for _, X in train]).std(0) + 1e-6
        w = fit(train, scale)

        # Sur les positions mises de côté : la probabilité donnée à la glissade jouée (moyenne
        # géométrique), comparée à un tirage sans avis (1 / nombre de glissades) ; et combien de
        # fois elle est la première du guide.
        X, n, start, chosen = stack(test, scale)
        p = probabilities(w, X, n, start)
        top = np.mean([p[c] >= p[a:a + k].max() for a, k, c in zip(start, n, chosen)])
        print("    {" + ", ".join(f"{x:.4f}f" for x in w / scale) + "},"
              f"   // {len(test)} positions apart: the move played has probability {np.exp(np.log(p[chosen]).mean()):.3f} "
              f"(uniform {np.exp(-np.log(n).mean()):.3f}), first {100 * top:.0f} %")
    print("};")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("python3 doc/final_deck_guide.py imit.txt")
    main(sys.argv[1])
