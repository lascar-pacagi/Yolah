#!/usr/bin/env python3
"""The tables of the campaign, in Markdown (partial while tasks are missing).

    python3 cluster/bilan.py > cluster/bilan.md
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

names = plan.cards()
nm = lambda c: f"{c} {names.get(c, '?')}"


def missing(phase):
    m = os.path.join(plan.MAN, phase + ".tsv")
    if not os.path.exists(m):
        return None
    total = sum(1 for _ in open(m))
    return total, total - len(plan.results(phase))


def header(phase, title):
    st = missing(phase)
    if st is None:
        return False
    total, miss = st
    print(f"\n## {title}\n")
    print(f"{total - miss}/{total} tâches terminées.\n")
    return True


if header("a", "a. Cartes seules contre une main vide"):
    r = plan.results("a")
    print("Gain en points (± IC 95 %), V % (demi-point par nul), jouée % : part des parties où la carte sert "
          "(pour un objectif permanent : atteint).\n")
    print("| Carte | gain p3 | V% p3 | jouée p3 | gain p4 | V% p4 | jouée p4 |")
    print("|---|---|---|---|---|---|---|")
    key = lambda c: -(r.get(f"solo_d4_{c}") or r.get(f"solo_d3_{c}") or (-99,))[0]
    for c in sorted(names, key=key):
        cells = []
        for d in (3, 4):
            x = r.get(f"solo_d{d}_{c}")
            cells += [f"{x[0]:+.2f} ± {x[1]:.2f}", f"{x[2]:.1f}", f"{x[3]:.0f}"] if x else ["", "", ""]
        print(f"| {nm(c)} | " + " | ".join(cells) + " |")

if header("ar", "ar. Cartes seules, profondeur 3, selon la valeur d'une carte en main"):
    r, a = plan.results("ar"), plan.results("a")
    print("Réserve : ce que vaut pour l'IA une carte encore en main (0,5 dans les autres phases). "
          "Gain en points, jouée % entre parenthèses.\n")
    print("| Carte | réserve 0 | réserve 0,5 | réserve 1 | écart max |")
    print("|---|---|---|---|---|")
    rows = []
    for c in names:
        xs = [r.get(f"solo_d3_r0_{c}"), a.get(f"solo_d3_{c}"), r.get(f"solo_d3_r1_{c}")]
        if not any(xs):
            continue
        g = [x[0] for x in xs if x]
        rows.append((max(g) - min(g), c, xs))
    for spread, c, xs in sorted(rows, key=lambda t: -t[0]):
        cells = [f"{x[0]:+.2f} ({x[3]:.0f})" if x else "" for x in xs]
        print(f"| {nm(c)} | " + " | ".join(cells) + f" | {spread:.2f} |")

if header("tp", "tp. Cartes jouables dès le premier coup : profils de timing (profondeur 3)"):
    r = plan.results("tp")
    ch = plan.chosen_profiles()
    print("Profil r0:pente : ce que vaut pour l'IA la carte en main, max(0, r0 + pente × (cases libres − 20) / 36) points. "
          "V % (demi-point par nul), gain entre parenthèses ; en gras le profil retenu (le commun 0.5:0 sauf écart apparié significatif).\n")
    print("| Carte | " + " | ".join(f"{a}:{b}" for a, b in plan.PROFILES) + " |")
    print("|---|" + "---|" * len(plan.PROFILES))
    for c in plan.timed_cards():
        cells = []
        for prof in plan.PROFILES:
            x = r.get(plan.tp_label(c, prof))
            cell = f"{x[2]:.1f} ({x[0]:+.2f})" if x else ""
            cells.append(f"**{cell}**" if cell and ch.get(c) == prof else cell)
        if any(cells):
            print(f"| {nm(c)} | " + " | ".join(cells) + " |")

if header("tpb", "tpb. Profil retenu, profondeur 4, autres ouvertures"):
    r, a = plan.results("tpb"), plan.results("a")
    ch = plan.chosen_profiles()
    print("Le gain qui fixe le prix. Pour comparaison, la phase a (profondeur 4, cartes jouables à 28 cases libres ou moins).\n")
    print("| Carte | profil | gain | V% | jouée | phase a |")
    print("|---|---|---|---|---|---|")
    for c in sorted(ch, key=lambda c: -(r.get(f"tpb_{c}") or (-99,))[0]):
        x, y = r.get(f"tpb_{c}"), a.get(f"solo_d4_{c}")
        if x:
            print(f"| {nm(c)} | {ch[c][0]}:{ch[c][1]} | {x[0]:+.2f} ± {x[1]:.2f} | {x[2]:.1f} | {x[3]:.0f} | "
                  + (f"{y[0]:+.2f}" if y else "") + " |")

if header("b", "b. Contres (profondeur 3)"):
    r = plan.results("b")
    print("Gain de la main du contre face à l'attaquant ; entre parenthèses, l'écart à la main vide.\n")
    print("| Contre | " + " | ".join(names[a] for a in plan.ATTACKERS) + " |")
    print("|---|" + "---|" * len(plan.ATTACKERS))
    for c in [0] + plan.COUNTERS:
        cells = []
        for a in plan.ATTACKERS:
            x, e = r.get(f"b_{c}_vs_{a}"), r.get(f"b_0_vs_{a}")
            if not x:
                cells.append("")
            elif c and e:
                cells.append(f"{x[0]:+.2f} ({x[0] - e[0]:+.2f}), joué {x[3]:.0f} %")
            else:
                cells.append(f"{x[0]:+.2f}")
        print(f"| {nm(c) if c else 'main vide'} | " + " | ".join(cells) + " |")

if header("b2", "b2. Contres par catégorie (profondeur 3)"):
    r = plan.results("b2")
    print("Gain face à la carte ; entre parenthèses, l'écart à la main vide. La dernière carte de chaque contre est hors de sa catégorie.\n")
    print("| Contre | Carte adverse | main vide | Annulation | le contre |")
    print("|---|---|---|---|---|")
    for c, targets in plan.TARGETED.items():
        for a in targets + [plan.OUTSIDE[c]]:
            e, an, x = (r.get(f"b2_{k}_vs_{a}") for k in (0, 28, c))
            cell = lambda v: f"{v[0]:+.2f} ({v[0] - e[0]:+.2f})" if v and e else (f"{v[0]:+.2f}" if v else "")
            print(f"| {nm(c)} | {nm(a)} | {f'{e[0]:+.2f}' if e else ''} | {cell(an)} | {cell(x)} |")

if header("b3", "b3. Blindages (profondeur 3, mains cachées)"):
    r = plan.results("b3")
    g = lambda a, b: r.get(plan.b3_label(a, b))
    f = lambda x: f"{x[0]:+.2f}" if x else ""
    print("Gain de la main avec la carte face au contre ; entre parenthèses, l'écart à la carte seule. "
          "Sans contre en face : la carte seule et avec son Blindage.\n")
    print("| Carte | Contre | seule | + son Blindage | + Blindage | sans contre : seule | avec Blindage |")
    print("|---|---|---|---|---|---|---|")
    for a, k in plan.GENERIC_PAIRS:
        bl = next((b for b, p in plan.SHIELDED.items() if p == (a, k)), None)
        base = g([a], [k])
        d = lambda x: f"{x[0]:+.2f} ({x[0] - base[0]:+.2f})" if x and base else f(x)
        own = d(g([a, bl], [k])) if bl else ""
        print(f"| {nm(a)} | {nm(k)} | {f(base)} | {own} | {d(g([a, 103], [k]))} | {f(g([a], []))} | "
              f"{f(g([a, bl or 103], []))} |")

if header("c", "c. Paires et petites cartes contre une grosse (profondeur 3)"):
    r, a = plan.results("c"), plan.results("a")
    g3 = {c: a[f"solo_d3_{c}"] for c in names if f"solo_d3_{c}" in a}
    print("Interaction = gain de la paire − somme des gains seuls (négatif : les deux cartes se gênent).\n")
    print("| Paire | gain paire | somme des seules | interaction |")
    print("|---|---|---|---|")
    rows = []
    for label, x in r.items():
        if label.startswith("pair_"):
            i, j = map(int, label.split("_")[1:])
            if i in g3 and j in g3:
                s = g3[i][0] + g3[j][0]
                ci = (x[1] ** 2 + g3[i][1] ** 2 + g3[j][1] ** 2) ** 0.5
                rows.append((x[0] - s, f"| {nm(i)} + {nm(j)} | {x[0]:+.2f} | {s:+.2f} | {x[0] - s:+.2f} ± {ci:.2f} |"))
    for _, l in sorted(rows):
        print(l)
    print("\n| Petites cartes | contre | gain des petites |")
    print("|---|---|---|")
    for label, x in sorted(r.items()):
        if label.startswith("small_"):
            parts = label.split("_")
            big = int(parts[-1])
            small = [int(v) for v in parts[1:-2]]
            print(f"| {' + '.join(nm(c) for c in small)} | {nm(big)} | {x[0]:+.2f} ± {x[1]:.2f} (V {x[2]:.1f} %) |")

if header("d", "d. Tournois de paquets (profondeur 3)"):
    r = plan.results("d")
    for budget in (4, 8, 12):
        f = os.path.join(plan.MAN, f"decks_{budget}.tsv")
        if not os.path.exists(f):
            continue
        decks = {l.split("\t")[0]: l.rstrip("\n").split("\t")[1:] for l in open(f)}
        pts = {d: [] for d in decks}
        for a, b in itertools.combinations(sorted(decks), 2):
            x = r.get(f"t{budget}_{a}_vs_{b}")
            if x:
                pts[a].append(x[2]); pts[b].append(100 - x[2])
        print(f"\n### Budget {budget}\n")
        print("| Paquet | cartes | prix | V % moyen | duels |")
        print("|---|---|---|---|---|")
        for d in sorted(decks, key=lambda d: -(sum(pts[d]) / len(pts[d]) if pts[d] else 0)):
            hand, price = decks[d]
            v = f"{sum(pts[d]) / len(pts[d]):.1f}" if pts[d] else ""
            print(f"| {d} | {', '.join(nm(int(c)) for c in hand.split(','))} | {price} | {v} | {len(pts[d])} |")
