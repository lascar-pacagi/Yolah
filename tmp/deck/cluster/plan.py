#!/usr/bin/env python3
"""The tasks of the campaign, one line each in cluster/manifests/<phase>.tsv:
"id <tab> label <tab> arguments of ./deck".

    python3 cluster/plan.py a        every card alone against an empty hand, depths 3 and 4
    python3 cluster/plan.py ar       the same at depth 3 with a card in hand worth 0 and 1 point
    python3 cluster/plan.py b        the counters against the big cards
    python3 cluster/plan.py b2       the counters by category against their category
    python3 cluster/plan.py b3       the Blindages: a card and its Blindage against a counter (hidden hands)
    python3 cluster/plan.py c        (after a) pairs of cards, and small cards against a big one
    python3 cluster/plan.py d        (after a and b) tournaments of decks at three budgets
    python3 cluster/plan.py prices   (after a and b) the prices, cluster/prices.tsv

All use the network of dev, the cards searched in the whole tree (card plies = depth),
the same openings (seed 1) for the measures that are compared. Phases b3, c and d are
played with hidden hands (each side searches without seeing the opponent's hand).
"""
import itertools
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAN = os.path.join(HERE, "manifests")
RES = os.path.join(HERE, "results")

COMMON = "--eval nnue --threshold 28 --reserve 0.5 --bonus 2"
HIDDEN = "--hidden 1"
N_SOLO, N_DUEL, N_PAIR, N_TOUR = 1000, 1000, 500, 500

COUNTERS = [28, 53, 41, 42, 43, 57, 58, 59, 60, 61,   # Annulation, Réparation, Riposte, Contre-terrain, Sanction, Embargo ×5
            93, 94]                                   # Joker (deck, hand)
ATTACKERS = [11, 10, 14, 1, 50, 44]                   # Cage, Météores, Glissement, Saut libre, Nasse, Tempo
# counters by category (phase b2): their targets, and a card outside the category
TARGETED = {97: [1, 2, 25], 98: [11, 10, 50], 99: [15, 32, 52], 100: [16, 18, 39],
            101: [92, 83, 62, 79], 102: [72, 75, 77, 86]}   # Rappel, Maçon, Éboulement, Ancrage, Libération, Sabotage
OUTSIDE = {97: 11, 98: 1, 99: 11, 100: 11, 101: 11, 102: 11}
# Blindages (phase b3): a card of the category and the counter it stops; the generic Blindage
# (103) against all of them and against Annulation
SHIELDED = {104: (1, 97), 105: (11, 98), 106: (15, 99), 107: (16, 100), 108: (92, 101), 109: (72, 102)}
GENERIC_PAIRS = list(SHIELDED.values()) + [(11, 28)]
# conditional cards: alone they are worth nothing, priced from phases b, b2 and b3
CONDITIONAL = set(COUNTERS) | {26, 27} | set(TARGETED) | set(SHIELDED) | {103}   # + Machine 2 and 4
RANDOM_CARD = set()                                   # random cards, kept out of the decks (none implemented)


def cards():
    """{id: name}, read from CARD_NAME in deck.cpp (no binary needed on the login node)."""
    src = open(os.path.join(ROOT, "deck.cpp")).read()
    body = src[src.index("CARD_NAME[NB_CARDS] = {"):]
    body = body[:body.index("};")]
    names = re.findall(r'"((?:[^"\\]|\\.)*)"', body)
    return {i: n for i, n in enumerate(names) if i > 0}


def write(phase, rows):
    """The tasks already listed keep their ids (some may be submitted); new ones go after."""
    os.makedirs(MAN, exist_ok=True)
    man = os.path.join(MAN, phase + ".tsv")
    if os.path.exists(man):
        old = [tuple(l.rstrip("\n").split("\t")[1:]) for l in open(man)]
        have = {label for label, _ in old}
        rows = old + [r for r in rows if r[0] not in have]
    with open(os.path.join(MAN, phase + ".tsv"), "w") as f:
        for i, (label, args) in enumerate(rows, 1):
            f.write(f"{i}\t{label}\t{args}\n")
    print(f"{phase}: {len(rows)} tasks -> {os.path.join(MAN, phase + '.tsv')}")


def solo(d, c, n=N_SOLO, reserve=None):
    """reserve: the value of a card in hand for the AI, if not that of COMMON."""
    if reserve is None:
        return (f"solo_d{d}_{c}", f"solo --cards {c} --n {n} --depth {d} --card-plies {d} --seed 1 {COMMON}")
    common = COMMON.replace("--reserve 0.5", f"--reserve {reserve}")
    return (f"solo_d{d}_r{reserve}_{c}", f"solo --cards {c} --n {n} --depth {d} --card-plies {d} --seed 1 {common}")


def duel(label, a, b, d, n, seed=1, hidden=False):
    hands = "".join(f" --{k} {','.join(map(str, h))}" for k, h in (("a", a), ("b", b)) if h)
    return (label, f"duel{hands} --n {n} --depth {d} --card-plies {d} --seed {seed} {COMMON}" + (f" {HIDDEN}" if hidden else ""))


def hlabel(h):
    return "_".join(map(str, h)) if h else "0"


def b3_label(a, b):
    return f"b3_{hlabel(a)}_vs_{hlabel(b)}"


# ── results ────────────────────────────────────────────────────────────────
LINE = re.compile(r"gain\s+([+-]?\d+\.\d+)\s+\+-\s+(\d+\.\d+).*?V\s+(\d+\.\d+)%.*?jouees\s+(\d+\.\d+)%")
SOLO = re.compile(r"^\s*(\d+)\s+.*?\s([+-]\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)%\s+\+-\s*(\d+\.\d+)%\s+(\d+\.\d+)%")


def results(phase):
    """{label: (gain, ci, win%, played%)} of the finished tasks of a phase."""
    out = {}
    man = os.path.join(MAN, phase + ".tsv")
    if not os.path.exists(man):
        return out
    for line in open(man):
        i, label, _ = line.rstrip("\n").split("\t")
        f = os.path.join(RES, phase, f"{i}.txt")
        if not os.path.exists(f):
            continue
        txt = open(f).read()
        if "# STATUS=OK" not in txt:
            continue
        for l in txt.splitlines():
            m = SOLO.match(l)
            if m:
                out[label] = (float(m[2]), float(m[3]), float(m[4]), float(m[6]))
                break
            m = LINE.search(l)
            if m:
                out[label] = (float(m[1]), float(m[2]), float(m[3]), float(m[4]))
                break
    return out


def gains():
    """The gain of each card alone: depth 4 if measured, else depth 3. The AI plays a card
    sooner or later depending on the value it gives a card in hand (reserve); a player picks
    the right moment, so the gain at depth 3 with the best reserve (phase ar) replaces the
    one with 0.5 when higher, and the difference is added to the gain at depth 4."""
    r, rr = results("a"), results("ar")
    g = {}
    for c in cards():
        for d in (4, 3):
            if f"solo_d{d}_{c}" in r:
                g[c] = r[f"solo_d{d}_{c}"][0]
                break
        base = r.get(f"solo_d3_{c}")
        best = max((rr[k][0] for k in (f"solo_d3_r{x}_{c}" for x in RESERVES) if k in rr), default=None)
        if c in g and base and best is not None:
            g[c] += max(0.0, best - base[0])
    return g


def counter_values():
    """The mean gain a conditional card brings against the attackers (b, minus the empty hand);
    a counter by category: against the cards of its category (b2)."""
    r = results("b")
    v = {}
    r2 = results("b2")
    for c, targets in TARGETED.items():
        diffs = [r2[f"b2_{c}_vs_{a}"][0] - r2[f"b2_0_vs_{a}"][0] for a in targets
                 if f"b2_{c}_vs_{a}" in r2 and f"b2_0_vs_{a}" in r2]
        if diffs:
            v[c] = sum(diffs) / len(diffs)
    r3 = results("b3")
    for bl, pairs in [(b, [p]) for b, p in SHIELDED.items()] + [(103, GENERIC_PAIRS)]:
        diffs = [r3[b3_label([a, bl], [k])][0] - r3[b3_label([a], [k])][0] for a, k in pairs
                 if b3_label([a, bl], [k]) in r3 and b3_label([a], [k]) in r3]
        if diffs:
            v[bl] = sum(diffs) / len(diffs)
    for c in CONDITIONAL - set(TARGETED) - set(SHIELDED) - {103}:
        diffs = []
        for a in ATTACKERS:
            x, e = r.get(f"b_{c}_vs_{a}"), r.get(f"b_0_vs_{a}")
            if x and e:
                diffs.append(x[0] - e[0])
        if diffs:
            v[c] = sum(diffs) / len(diffs)
    return v


def prices():
    """Price = 2 × gain rounded, at least 1; a conditional card: its gain against the
    attackers, halved (it is only worth something against a deck with big cards)."""
    g, cv = gains(), counter_values()
    p = {}
    for c in cards():
        if c in CONDITIONAL:
            if c in cv:
                # a Blindage only counts against a counter of the right kind: a quarter of its
                # value for the generic one, an eighth for a category (to adjust after phase d)
                k = 0.25 if c == 103 else 0.125 if c in SHIELDED else 1
                p[c] = max(1, round(k * cv[c]))
        elif c in g:
            p[c] = max(1, round(2 * g[c]))
    return p


# ── phases ─────────────────────────────────────────────────────────────────
def phase_a():
    """The cards added later go after the tasks already listed; the Blindages are left out
    (alone they are worth nothing)."""
    write("a", [solo(d, c) for d in (3, 4) for c in sorted(cards()) if c not in set(SHIELDED) | {103}])


RESERVES = (0, 1)


def phase_ar():
    """The cards of phase a, depth 3, with a card in hand worth 0 and 1 point for the AI."""
    write("ar", [solo(3, c, reserve=x) for x in RESERVES for c in sorted(cards())
                 if c not in set(SHIELDED) | {103}])


def phase_b():
    rows = []
    for a in ATTACKERS:
        for c in [0] + COUNTERS:
            rows.append(duel(f"b_{c}_vs_{a}", [c] if c else [], [a], 3, N_DUEL))
    write("b", rows)


def phase_b2():
    """Each counter by category against the cards of its category and one outside it; the
    empty hand and Annulation against the same cards."""
    attackers = sorted({a for t in TARGETED.values() for a in t} | set(OUTSIDE.values()))
    rows = [duel(f"b2_{c}_vs_{a}", [c] if c else [], [a], 3, N_DUEL) for a in attackers for c in (0, 28)]
    for c, targets in TARGETED.items():
        rows += [duel(f"b2_{c}_vs_{a}", [c], [a], 3, N_DUEL) for a in targets + [OUTSIDE[c]]]
    write("b2", rows)


def phase_b3():
    """Hidden hands. For each card and the counter of its category: the card alone and with its
    Blindage, against the counter and against an empty hand; with the generic Blindage against the
    counter (and against Annulation)."""
    rows = {}
    add = lambda a, b: rows.setdefault(b3_label(a, b), duel(b3_label(a, b), a, b, 3, N_DUEL, hidden=True))
    for bl, (a, k) in SHIELDED.items():
        for hand in ([a], [a, bl], [a, 103]):
            add(hand, [k])
        add([a], []); add([a, bl], [])
    a, k = 11, 28
    add([a], [k]); add([a, 103], [k]); add([a, 103], [])
    write("b3", list(rows.values()))


def phase_c():
    g, p = gains(), prices()
    if len(g) < 40:
        sys.exit("phase a not finished enough")
    pool = [c for c in sorted(g, key=g.get) if c not in CONDITIONAL and c in p]
    # pairs: 20 cards spread over the gains, every pair against an empty hand
    step = max(1, len(pool) // 20)
    chosen = pool[::step][:20]
    rows = [duel(f"pair_{a}_{b}", [a, b], [], 3, N_PAIR, hidden=True) for a, b in itertools.combinations(chosen, 2)]
    # small cards against a big one at the same price: the 8 strongest, 5 sets each
    strong = sorted(pool, key=lambda c: -g[c])[:8]
    rng = random.Random(1)
    for s in strong:
        smaller = [c for c in pool if c != s and p[c] < p[s]]
        sets = [x for k in (2, 3) for x in itertools.combinations(smaller, k) if sum(p[c] for c in x) == p[s]]
        rng.shuffle(sets)
        for x in sets[:5]:
            rows.append(duel(f"small_{'_'.join(map(str, x))}_vs_{s}", list(x), [s], 3, N_PAIR, hidden=True))
    write("c", rows)


def phase_d():
    g, p = gains(), prices()
    if len(p) < 40:
        sys.exit("phases a and b not finished enough")
    usable = [c for c in p if c not in RANDOM_CARD]
    rng = random.Random(2)
    rows = []
    for budget in (4, 8, 12):
        decks = {}

        def add(name, hand):
            hand = tuple(sorted(hand))
            if hand and sum(p[c] for c in hand) <= budget and hand not in decks.values():
                decks[name] = hand

        legal = [h for k in (1, 2, 3, 4) for h in itertools.combinations(usable, k)
                 if budget - 1 <= sum(p[c] for c in h) <= budget]
        value = lambda h: sum(g.get(c, 0) for c in h)
        # the best sum of gains alone (what a player reading the table would take)
        for i, h in enumerate(sorted(legal, key=lambda h: -value(h))[:2]):
            add(f"best{i}", h)
        # one big card and small ones
        bigs = sorted([h for h in legal if max(p[c] for c in h) >= budget - 2], key=lambda h: -value(h))
        for i, h in enumerate(bigs[:2]):
            add(f"big{i}", h)
        # only small cards (price at most 2)
        smalls = [h for h in legal if max(p[c] for c in h) <= 2 and len(h) >= 2]
        for i, h in enumerate(rng.sample(smalls, min(2, len(smalls)))):
            add(f"small{i}", h)
        # with counters
        counters = [h for h in legal if any(c in CONDITIONAL for c in h)]
        for i, h in enumerate(rng.sample(counters, min(2, len(counters)))):
            add(f"counter{i}", h)
        # random legal decks up to 12
        for h in rng.sample(legal, min(40, len(legal))):
            if len(decks) >= 12:
                break
            add(f"rand{len(decks)}", h)
        names = sorted(decks)
        with open(os.path.join(MAN, f"decks_{budget}.tsv"), "w") as f:
            for nm in names:
                f.write(f"{nm}\t{','.join(map(str, decks[nm]))}\t{sum(p[c] for c in decks[nm])}\n")
        for a, b in itertools.combinations(names, 2):
            rows.append(duel(f"t{budget}_{a}_vs_{b}", decks[a], decks[b], 3, N_TOUR, seed=1, hidden=True))
    write("d", rows)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "prices":
        p, names = prices(), cards()
        with open(os.path.join(HERE, "prices.tsv"), "w") as f:
            for c in sorted(p):
                f.write(f"{c}\t{names[c]}\t{p[c]}\n")
        print(open(os.path.join(HERE, "prices.tsv")).read())
    elif what in ("a", "ar", "b", "b2", "b3", "c", "d"):
        globals()["phase_" + what]()
    else:
        print(__doc__)
