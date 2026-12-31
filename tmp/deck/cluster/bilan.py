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

if header("pilot", "Pilote des duels (32 ouvertures × 2 couleurs par tâche)"):
    import re as _re
    man = [l.rstrip("\n").split("\t") for l in open(os.path.join(plan.MAN, "pilot.tsv"))]
    G = {lab: plan.games("pilot", lab) for _, lab, _ in man}

    def per_opening(gs, key):
        """{seed: mean over the two colours of key, for hand a}"""
        acc = {}
        for g in gs:
            acc.setdefault(g["seed"], []).append(g[key])
        return {s: sum(v) / len(v) for s, v in acc.items() if len(v) == 2}

    def summary(gs):
        if not gs:
            return None
        n = len(gs)
        v = 100 * sum(g["result"] for g in gs) / n
        gain = sum(g["diff"] for g in gs) / n
        used = 100 * sum(1 for g in gs if any(x.startswith(("0:" if g["colour"] == "B" else "1:")) for x in g["cards"].split(";"))) / n
        return v, gain, used, sum(g["ext"] for g in gs) / n, sum(g["ms"] for g in gs) / n / 1000, sum(g["end"] == 1 for g in gs)

    def diff(gs, base, key):
        x, y = per_opening(gs, key), per_opening(base, key)
        d = plan.paired({s: (v, v) for s, v in x.items()}, {s: (v, v) for s, v in y.items()}, 0)
        return d

    blocks = [("R", "Roi dans l'évaluation (--king-eval ; témoin k0, mains cachées)", r"pR_(.+)_k(\d)_d(\d)", "0"),
              ("S", "Opportunité d'une carte en main (--seek ; témoin w0, contre une main vide)", r"pS_(.+)_w([\d.]+)_d(\d)", "0"),
              ("X", "Extension réactive, mains visibles (--react ; témoin r0)", r"pX_(.+)_r(\d)_d(\d)", "0"),
              ("P", "Mains cachées échantillonnées (--pimc ; témoin k0 = l'IA aveugle actuelle)", r"pP_(.+)_k(\d)_d(\d)", "0")]
    for code, title, rx, base_v in blocks:
        print(f"\n### {code}. {title}\n")
        print("V % et gain pour la main a ; Δ V et Δ gain : écart apparié au témoin, sur les mêmes ouvertures (± IC 95 %). "
              "ext : feuilles prolongées par partie ; s : secondes par partie (8 fils) ; Roi : victoires par enfermement.\n")
        print("| Duel | réglage | p | V % | gain | jouée % | Δ V (pts de %) | Δ gain | ext | s | Roi |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, lab, _ in man:
            m = _re.fullmatch(rx, lab)
            if not m:
                continue
            duel_, v, d = m.groups()
            gs = G[lab]
            st = summary(gs)
            if not st:
                print(f"| {duel_} | {v} | {d} | | | | | | | | |")
                continue
            base = G.get(_re.sub(r"_(k|w|r)[\d.]+_d", lambda mm: f"_{mm.group(1)}{base_v}_d", lab))
            dv = dg = ""
            if base and lab != _re.sub(r"_(k|w|r)[\d.]+_d", lambda mm: f"_{mm.group(1)}{base_v}_d", lab):
                a, b = diff(gs, base, "result"), diff(gs, base, "diff")
                if a:
                    dv = f"{100 * a[0]:+.1f} ± {100 * a[1]:.1f}"
                if b:
                    dg = f"{b[0]:+.2f} ± {b[1]:.2f}"
            print(f"| {duel_} | {v} | {d} | {st[0]:.1f} | {st[1]:+.2f} | {st[2]:.0f} | {dv} | {dg} | {st[3]:.0f} | {st[4]:.1f} | {st[5]} |")
    # the two modes on the same pairs and openings: X r0 (visible) against P k0 (hidden, blind AI)
    print("\n### Visible contre caché (mêmes paires, mêmes ouvertures, IA actuelle)\n")
    print("| Duel | p | V % visible | V % caché | Δ V caché − visible |")
    print("|---|---|---|---|---|")
    for a, b in plan.PILOT_PAIRS:
        for d in (3, 4):
            k = f"{plan.hlabel(a)}_vs_{plan.hlabel(b)}"
            x, y = G.get(f"pX_{k}_r0_d{d}"), G.get(f"pP_{k}_k0_d{d}")
            if x and y:
                dd = diff(y, x, "result")
                print(f"| {k} | {d} | {summary(x)[0]:.1f} | {summary(y)[0]:.1f} | "
                      f"{f'{100 * dd[0]:+.1f} ± {100 * dd[1]:.1f}' if dd else ''} |")

if os.path.exists(os.path.join(plan.MAN, "m.tsv")):
    print("\n## Duels avec le MCTS (une carte chacun, toutes les paires)\n")
    import math as _math
    names = plan.cards()
    names[0] = "(main vide)"
    keys = ["seed", "a", "b", "colour", "result", "diff", "end", "plies", "cards", "nodes", "ext", "ms"]
    G = {"v": [], "h": []}
    files = []
    for ph in ("m", "m2"):
        if not os.path.exists(os.path.join(plan.MAN, ph + ".tsv")):
            continue
        lab = {l.split("\t")[0]: l.split("\t")[1] for l in open(os.path.join(plan.MAN, ph + ".tsv"))}
        done = 0
        for i in lab:
            t = os.path.join(plan.RES, ph, i + ".txt")
            if os.path.exists(t) and "# STATUS=OK" in open(t).read():
                done += 1
                files.append((ph, lab[i][1], os.path.join(plan.RES, ph, i + ".games")))
        print(f"Phase {ph} : {done}/{len(lab)} tâches terminées.\n")
    for ph, mode, f in files:
        for l in open(f):
            g = dict(zip(keys, l.rstrip("\n").split("\t")))
            a = int(g["a"]) if g["a"] != "-" else 0
            b = int(g["b"]) if g["b"] != "-" else 0
            if ph == "m" and plan.M_REDONE & {a, b}:   # these duels are in m2
                continue
            G[mode].append((a, b, float(g["result"]), g["colour"], g["cards"]))

    def bt(games):
        """Bradley-Terry strengths (draws as half wins), by minorisation-maximisation; Elo scale."""
        ids = sorted({x for a, b, *_ in games for x in (a, b)})
        w = {i: 0.0 for i in ids}
        n = {}
        for a, b, r, *_ in games:
            w[a] += r; w[b] += 1 - r
            n[(a, b)] = n.get((a, b), 0) + 1
        p = {i: 1.0 for i in ids}
        for _ in range(300):
            q = {}
            for i in ids:
                den = 0.0
                for (a, b), k in n.items():
                    if a == i: den += k / (p[a] + p[b])
                    elif b == i: den += k / (p[a] + p[b])
                q[i] = (w[i] + 0.5) / (den + 1.0 / (p[i] + 1)) if den else p[i]   # a little prior toward 1
            g = _math.exp(sum(_math.log(x) for x in q.values()) / len(q))
            p = {i: x / g for i, x in q.items()}
        base = p.get(0, 1.0)
        return {i: 400 * _math.log10(p[i] / base) for i in ids}

    def per_card(games):
        s, k, used = {}, {}, {}
        for a, b, r, col, cards in games:
            for c, v, me in ((a, r, "0:" if col == "B" else "1:"), (b, 1 - r, "1:" if col == "B" else "0:")):
                s[c] = s.get(c, 0) + v; k[c] = k.get(c, 0) + 1
                used[c] = used.get(c, 0) + any(x.startswith(me) for x in cards.split(";"))
        return s, k, used

    print(f"\n{len(G['v'])} parties en visible, {len(G['h'])} en caché. Force : Bradley-Terry sur toutes les parties, "
          "en points Elo au-dessus de la main vide (0). Score : points par partie contre toutes les autres cartes.\n")
    R = {m: bt(G[m]) if G[m] else {} for m in "vh"}
    S = {m: per_card(G[m]) for m in "vh"}
    order = sorted(set(R["v"]) | set(R["h"]), key=lambda c: -R["v"].get(c, R["h"].get(c, 0)))
    print("| Carte | Elo visible | score % | jouée % | Elo caché | score % | jouée % | caché − visible |")
    print("|---|---|---|---|---|---|---|---|")
    for c in order:
        row = [f"{c} {names.get(c, '?')}"]
        for m in "vh":
            s, k, u = S[m]
            row += [f"{R[m][c]:+.0f}", f"{100 * s[c] / k[c]:.1f}", f"{100 * u[c] / k[c]:.0f}"] if c in R[m] else ["", "", ""]
        row.append(f"{R['h'][c] - R['v'][c]:+.0f}" if c in R["v"] and c in R["h"] else "")
        print("| " + " | ".join(row) + " |")

if os.path.exists(os.path.join(plan.MAN, "ai.tsv")):
    import math
    print("\n## Quelle IA pour mesurer les cartes ? (même temps par coup, mêmes cartes des deux côtés)\n")
    print("A % : points de A (demi-point par nul), ± IC 95 % (par ouverture, les deux couleurs ensemble). Temps et coups réels par coup joué.\n")
    print("| A | B | parties | A % | Elo de A | sans carte | avec carte | gain (points) | ms A / B |")
    print("|---|---|---|---|---|---|---|---|---|")
    per = {}
    for l in open(os.path.join(plan.MAN, "ai.tsv")):
        i, label, _ = l.rstrip("\n").split("\t")
        t, g = (os.path.join(plan.RES, "ai", i + e) for e in (".txt", ".games"))
        a, b = label.split("_vs_")
        if not os.path.exists(t) or "# STATUS=OK" not in open(t).read():
            print(f"| {a} | {b} | en attente | | | | | | |")
            continue
        op, card, gain, ms = {}, {}, 0, [0, 0, 0, 0]
        rows = [x.rstrip("\n").split("\t") for x in open(g)]
        for hand, seed, _, res, diff, _, _, _, ma, ta, _, _, mb, tb, _, _ in rows:
            op.setdefault((hand, seed), []).append(float(res))
            card.setdefault(hand, []).append(float(res))
            gain += float(diff)
            ms = [x + float(y) for x, y in zip(ms, (ma, ta, mb, tb))]
        x = [sum(v) / len(v) for v in op.values()]
        m = sum(x) / len(x)
        ci = 1.96 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))
        elo = 400 * math.log10(m / (1 - m)) if 0 < m < 1 else math.inf
        w = [v for c, vs in card.items() if c != "0" for v in vs]
        z = card.get("0", [])
        print(f"| {a} | {b} | {len(rows)} | {100 * m:.1f} ± {100 * ci:.1f} | {elo:+.0f} | {100 * sum(z) / max(1, len(z)):.0f} | {100 * sum(w) / max(1, len(w)):.1f} | "
              f"{gain / len(rows):+.2f} | {ms[1] / ms[0]:.0f} / {ms[3] / ms[2]:.0f} |")
        per[f"{a} / {b}"] = {c: 100 * sum(v) / len(v) for c, v in card.items()}
    if per:
        print("\n### A % par main (32 parties chacune : ± 15 environ)\n")
        ks = list(per)
        for n, k in enumerate(ks, 1):
            print(f"{n}. {k}")
        print("\n| Main | " + " | ".join(str(n) for n in range(1, len(ks) + 1)) + " |")
        print("|---" * (len(ks) + 1) + "|")
        for c in dict.fromkeys(plan.ai_hands()):
            print(f"| {' + '.join(nm(int(x)) for x in c.split(',')) if c != '0' else '0 (sans carte)'} | " + " | ".join(f"{per[k][c]:.0f}" if c in per[k] else "" for k in ks) + " |")

for phase, title in (("ai2", "mctsgemini corrigé (mctsgemini2) contre mctsgemini"),
                     ("ai3", "les contres des parties au hasard : chance apprise, contre une fois sur deux (ctr=0)")):
    if not os.path.exists(os.path.join(plan.MAN, phase + ".tsv")):
        continue
    import math
    print(f"\n## {title}, 20 000 itérations par coup\n")
    print("A % : points de A (demi-point par nul), ± IC 95 % (par main, les deux couleurs ensemble). Coup médian : quand A et B jouent leurs cartes. "
          "share : la part minimale de la recherche donnée aux cartes (mctsgemini2 : 0,15 par défaut).\n")
    print("| A | B | parties | A % | Elo de A | 2 cartes | 3 | 4 | 5 | coup médian A / B | ms A / B |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    matches = {}                    # match: the games of its finished parts
    for l in open(os.path.join(plan.MAN, phase + ".tsv")):
        i, label, _ = l.rstrip("\n").split("\t")
        rows = matches.setdefault(label.split("#")[0], [])
        t, g = (os.path.join(plan.RES, phase, i + e) for e in (".txt", ".games"))
        if os.path.exists(t) and "# STATUS=OK" in open(t).read():
            rows += [x.rstrip("\n").split("\t") for x in open(g)]
    for label, rows in matches.items():
        a, b = (x.replace(",it=20000", "") for x in label.split("_vs_"))
        if not rows:
            print(f"| {a} | {b} | en attente | | | | | | | | |")
            continue
        op, size, when, ms = {}, {}, {True: [], False: []}, [0, 0, 0, 0]
        for hand, seed, colour, res, _, _, _, cards, ma, ta, _, _, mb, tb, _, _ in rows:
            op.setdefault((hand, seed), []).append(float(res))
            size.setdefault(hand.count(",") + 1, []).append(float(res))
            for p in cards.split(";"):          # "side:card@ply", side 0 for Black, then "!" if a Blindage stopped it
                if "@" in p:
                    when[(p[0] == "0") == (colour == "B")].append(int(p.split("@")[1].rstrip("!")))
            ms = [x + float(y) for x, y in zip(ms, (ma, ta, mb, tb))]
        x = [sum(v) / len(v) for v in op.values()]
        m = sum(x) / len(x)
        ci = 1.96 * math.sqrt(sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x))
        elo = f"{400 * math.log10(m / (1 - m)):+.0f}" if 0 < m < 1 else ""
        med = [sorted(v)[len(v) // 2] if v else "" for v in (when[True], when[False])]
        print(f"| {a} | {b} | {len(rows)} | {100 * m:.1f} ± {100 * ci:.1f} | {elo} | "
              + " | ".join(f"{100 * sum(size[k]) / len(size[k]):.0f}" if k in size else "" for k in range(2, 6))
              + f" | {med[0]} / {med[1]} | {ms[1] / ms[0]:.0f} / {ms[3] / ms[2]:.0f} |")
