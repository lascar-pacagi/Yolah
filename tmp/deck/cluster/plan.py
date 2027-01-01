#!/usr/bin/env python3
"""The tasks of the campaign, one line each in cluster/manifests/<phase>.tsv:
"id <tab> label <tab> arguments of ./deck".

    python3 cluster/plan.py a        every card alone against an empty hand, depths 3 and 4
    python3 cluster/plan.py ar       the same at depth 3 with a card in hand worth 0 and 1 point
    python3 cluster/plan.py tp       (cards from the first move) every card alone with six timing profiles, depth 3
    python3 cluster/plan.py tpb      (after tp) the profile chosen for each card, on other openings, depth 4
    python3 cluster/plan.py b        the counters against the big cards
    python3 cluster/plan.py b2       the counters by category against their category
    python3 cluster/plan.py b3       the Blindages: a card and its Blindage against a counter (hidden hands)
    python3 cluster/plan.py c        (after a) pairs of cards, and small cards against a big one
    python3 cluster/plan.py d        (after a and b) tournaments of decks at three budgets
    python3 cluster/plan.py prices   (after a and b) the prices, cluster/prices.tsv
    python3 cluster/plan.py pilot    the pilot of the duels: each change of the AI alone, against the current AI
    python3 cluster/plan.py ai2      mctsgemini corrected (mctsgemini2) against mctsgemini, 20 000 iterations a move
    python3 cluster/plan.py ai3      the counters of the random games: played with a learnt chance, against one time in two
    python3 cluster/plan.py decks    the strength of the cards: 200 000 games between random hands, mctsgemini
    python3 cluster/plan.py decks2   the same games with the corrected AI, without the Rois 78 and 79
    python3 cluster/plan.py draft    hands from simulated drafts on which two value models disagree (draft_hands.tsv)
    python3 cluster/plan.py conv     the 24 pairs of hands of phase draft, 1000 to 100 000 iterations a move
    python3 cluster/plan.py decks3   the first 40 000 games of decks2 again: the rules of today, 100 000 iterations a move
    python3 cluster/plan.py pilot3   8 drafts of each scenario of phase drafts, to know what they cost
    python3 cluster/plan.py drafts   (after decks3) the drafts, under six sets of rules
    python3 cluster/plan.py m        duels with the MCTS: every pair of cards, one card each, visible and hidden hands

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
    """The gain of each card alone. With cards playable from the first move: the gain of
    phase tpb (its timing profile chosen in tp, measured on other openings at depth 4, so
    that the choice does not inflate it). Otherwise the gain of phase a (depth 4 if measured,
    else depth 3; the AI plays cards when at most 28 squares are free)."""
    r, rb = results("a"), results("tpb")
    g = {}
    for c in cards():
        if f"tpb_{c}" in rb:
            g[c] = rb[f"tpb_{c}"][0]
            continue
        for d in (4, 3):
            if f"solo_d{d}_{c}" in r:
                g[c] = r[f"solo_d{d}_{c}"][0]
                break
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
# Timing profiles (phase tp): r0 and slope of the value of the card in hand,
# max(0, r0 + slope × (free squares − 20) / 36) points; (0.5, 0) is the common reserve.
PROFILES = [(0, 0), (0.5, 0), (1, 0), (0.5, 2.5), (0.5, 5), (0.5, 10)]
BASE_PROFILE = (0.5, 0)
TIMED_COMMON = "--eval nnue --reserve 0.5 --bonus 2"   # no --threshold: cards from the first move
N_TP, N_TPB = 200, 500
PERMANENT = {70, 72, 74, 75, 86, 87, 88}               # objectives that never stay in hand


def timed_cards():
    """The cards a player keeps in hand and chooses when to play (not the counters, Jokers
    and Blindages, whose moment is the opponent's card, nor the permanent objectives)."""
    reactive = set(COUNTERS) | set(TARGETED) | set(SHIELDED) | {103}
    return [c for c in sorted(cards()) if c not in reactive | PERMANENT]


def tp_label(c, prof):
    return f"tp_{c}_r{prof[0]}_s{prof[1]}"


def timed_solo(label, c, prof, d, n, seed):
    return (label, f"solo --cards {c} --n {n} --depth {d} --card-plies {d} --seed {seed} {TIMED_COMMON}"
                   f" --profile {c}:{prof[0]}:{prof[1]}")


def openings(phase, label):
    """{seed: (gain, win)} of a task, from its --dump file (results/<phase>/<id>.tsv)."""
    man = os.path.join(MAN, phase + ".tsv")
    for line in open(man):
        i, lab, _ = line.rstrip("\n").split("\t")
        if lab == label:
            f = os.path.join(RES, phase, f"{i}.tsv")
            if not os.path.exists(f):
                return {}
            out = {}
            for l in open(f):
                sd, g, w, _ = l.split("\t")
                out[int(sd)] = (float(g), float(w))
            return out
    return {}


def paired(x, y, k):
    """Mean and 95 % half-width of x − y over the openings of both (k: 0 gain, 1 win)."""
    seeds = sorted(set(x) & set(y))
    if len(seeds) < 2:
        return None
    d = [x[s][k] - y[s][k] for s in seeds]
    m = sum(d) / len(d)
    v = sum((a - m) ** 2 for a in d) / (len(d) - 1)
    return m, 1.96 * (v / len(d)) ** 0.5


def chosen_profiles():
    """{card: profile}. The profile with the best wins (a draw half a win), the gain breaking
    ties; it replaces the common one only if its paired difference with it is significant
    (on the wins, or on the gain when both win nearly always), else the common one stays."""
    out = {}
    for c in timed_cards():
        runs = {prof: openings("tp", tp_label(c, prof)) for prof in PROFILES}
        if any(not r for r in runs.values()):
            continue
        mean = lambda r, k: sum(v[k] for v in r.values()) / len(r)
        best = max(PROFILES, key=lambda p: (round(mean(runs[p], 1), 3), mean(runs[p], 0)))
        base = runs[BASE_PROFILE]
        choice = BASE_PROFILE
        if best != BASE_PROFILE:
            k = 0 if mean(base, 1) > 0.95 and mean(runs[best], 1) > 0.95 else 1
            m, h = paired(runs[best], base, k)
            if m - h > 0:
                choice = best
        out[c] = choice
    return out


def phase_tp():
    """Cards from the first move: every card kept in hand, alone against an empty hand, with
    each timing profile, depth 3, the same openings (seed 101) for all."""
    write("tp", [timed_solo(tp_label(c, prof), c, prof, 3, N_TP, 101) for prof in PROFILES for c in timed_cards()])


def phase_tpb():
    """The profile chosen for each card in tp, at depth 4, on other openings (seed 5001)."""
    ch = chosen_profiles()
    if len(ch) < len(timed_cards()) // 2:
        sys.exit("phase tp not finished enough")
    write("tpb", [timed_solo(f"tpb_{c}", c, ch[c], 4, N_TPB, 5001) for c in sorted(ch)])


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


# ── the pilot of the duels ─────────────────────────────────────────────────
# Each change of the AI measured alone against the current AI, on the same openings, both
# colours, depths 3 and 4, 32 openings a task (one line per game in results/pilot/<id>.games):
#   R  Roi in the evaluation (--king-eval 0 current, 1 none, 2 bounded with the turns left, 3 + escape)
#   S  a card's opportunity in hand (--seek 0, 0.5, 1 point): Refoulement, Aspiration, Fraternité 4,
#      Explosion, and two strong cards that must not lose
#   X  visible hands: one more half-move after an opponent's card for a reactive card (--react 0, 1)
#   P  hidden hands: the opponent's hand sampled K times among PILOT_PRIOR (--pimc 0, 4)
# X and P play the same pairs on the same openings: their baselines compare the two modes.
# The cards in hand are worth 0.5 point (no timing profile), so that only the change differs.
PILOT_COMMON = "--eval nnue --reserve 0.5 --bonus 2 --split-tie 1"
N_PILOT = 32
PILOT_PAIRS = [((11,), (28,)), ((10,), (41,)), ((11,), (26,)), ((92,), (101,)), ((11, 105), (98,))]
PILOT_PRIOR = [1, 10, 11, 17, 26, 28, 41, 92, 98, 101, 105]


def pilot_task(label, a, b, d, seed, extra):
    hands = "".join(f" --{k} {','.join(map(str, h))}" for k, h in (("a", a), ("b", b)) if h)
    return (label, f"duel{hands} --n {N_PILOT} --depth {d} --card-plies {d} --seed {seed} {PILOT_COMMON} {extra}")


def phase_pilot():
    rows = []
    for d in (3, 4):
        for a, b in [((78,), ()), ((80,), ()), ((78,), (101,))]:
            for k in (0, 1, 2, 3):
                rows.append(pilot_task(f"pR_{hlabel(a)}_vs_{hlabel(b)}_k{k}_d{d}", a, b, d, 700001, f"--hidden 1 --king-eval {k}"))
        for c in (17, 18, 88, 115, 1, 11):
            for w in (0, 0.5, 1):
                rows.append(pilot_task(f"pS_{c}_w{w}_d{d}", (c,), (), d, 710001, f"--hidden 1 --seek {w}"))
        for a, b in PILOT_PAIRS:
            for r in (0, 1):
                rows.append(pilot_task(f"pX_{hlabel(a)}_vs_{hlabel(b)}_r{r}_d{d}", a, b, d, 720001, f"--react {r}"))
            for k in (0, 4):
                prior = ",".join(map(str, PILOT_PRIOR))
                rows.append(pilot_task(f"pP_{hlabel(a)}_vs_{hlabel(b)}_k{k}_d{d}", a, b, d, 720001,
                                       f"--hidden 1 --pimc {k} --prior {prior}"))
    write("pilot", rows)


def games(phase, label):
    """The games of a task (results/<phase>/<id>.games): a list of dicts, two per opening."""
    for line in open(os.path.join(MAN, phase + ".tsv")):
        i, lab, _ = line.rstrip("\n").split("\t")
        if lab == label:
            f = os.path.join(RES, phase, f"{i}.games")
            if not os.path.exists(f) or not os.path.exists(os.path.join(RES, phase, f"{i}.txt")):
                return []
            keys = ["seed", "a", "b", "colour", "result", "diff", "end", "plies", "cards", "nodes", "ext", "ms"]
            out = []
            for l in open(f):
                g = dict(zip(keys, l.rstrip("\n").split("\t")))
                for k in ("seed", "diff", "end", "plies", "nodes", "ext"):
                    g[k] = int(g[k])
                g["result"], g["ms"] = float(g["result"]), float(g["ms"])
                out.append(g)
            return out
    return []


# ── duels with the MCTS (phase m) ──────────────────────────────────────────
# Every pair of cards (and each card against an empty hand), one card each, both colours, on the
# same openings for every pair, with visible hands (mv) and hidden ones (mh: the opponent's card
# drawn among M_CARDS). The AI is the MCTS (--mcts, every action in its tree). Left out: the
# Blindages (alone they protect nothing). A task plays M_CHUNK pairs (its games shared by 8 cores).
M_ITER = 100000          # iterations a move
M_N = 8                  # openings a pair (× 2 colours)
M_CHUNK = 100
M_SEED = 800001
M_COMMON = f"--mcts {M_ITER} --split-tie 1 --mcts-mem 128"


def m_cards():
    return [c for c in sorted(cards()) if c < 103 or c > 109]


def m_pairs():
    cs = [0] + m_cards()
    return [(a, b) for i, a in enumerate(cs) for b in cs[i + 1:]]


def phase_m():
    pairs = m_pairs()
    prior = ",".join(map(str, m_cards()))
    rows = []
    for mode, extra in (("v", ""), ("h", f" --hidden 1 --prior {prior}")):
        for c0 in range(0, len(pairs), M_CHUNK):
            chunk = pairs[c0:c0 + M_CHUNK]
            spec = ",".join(f"{c0 + i}:{a}-{b}" for i, (a, b) in enumerate(chunk))
            rows.append((f"m{mode}_{c0 // M_CHUNK:03d}", f"pairs --pairs {spec} --n {M_N} --seed {M_SEED} {M_COMMON}{extra}"))
    write("m", rows)


# Phase m had a fault: without limits (--ke 0), Cibles and the Zones interdites had no action at
# all, so their duels were those of a card that cannot be played. m2 plays these duels again (the
# same openings); bilan.py takes them from m2 instead of m.
M_REDONE = {77, 82, 83, 84, 85}
M2_CHUNK = 50


def phase_m2():
    pairs = [(i, a, b) for i, (a, b) in enumerate(m_pairs()) if M_REDONE & {a, b}]
    prior = ",".join(map(str, m_cards()))
    rows = []
    for mode, extra in (("v", ""), ("h", f" --hidden 1 --prior {prior}")):
        for c0 in range(0, len(pairs), M2_CHUNK):
            spec = ",".join(f"{i}:{a}-{b}" for i, a, b in pairs[c0:c0 + M2_CHUNK])
            rows.append((f"m{mode}2_{c0 // M2_CHUNK:03d}", f"pairs --pairs {spec} --n {M_N} --seed {M_SEED} {M_COMMON}{extra}"))
    write("m2", rows)


# Which AI measures the cards? Matches between two AIs at the same time a move (deck.cpp, Player),
# hands visible, the same on both sides: 2 empty hands and 24 random hands of 3 cards.
AI_N = 16                # openings a hand (× 2 colours)
AI_SEED = 900001
AI_MATCHES = [("mctsguide,ms=500", "mcts,ms=500"),
              ("mctsguide,ms=500", "ab,ms=500"),
              ("mctsnet,ms=500,c=0.3", "ab,ms=500"),
              ("mctsnet,ms=500,puct=0.7", "ab,ms=500"),
              ("mctsnet,ms=500,puct=0.35", "mctsnet,ms=500,puct=0.7"),
              ("mctsnet,ms=500,puct=1.4", "mctsnet,ms=500,puct=0.7"),
              ("mctsmix,ms=500,cards=1,g=1,puct=0.7", "mctsnet,ms=500,puct=0.7"),
              ("mctsnet,ms=2000,puct=0.7", "ab,ms=2000"),
              ("mctsguide,ms=2000", "ab,ms=2000")]


def ai_hands():
    import random
    rng = random.Random(7)
    return ["0", "0"] + [",".join(map(str, sorted(rng.sample(sorted(cards()), 3)))) for _ in range(24)]


def phase_ai():
    write("ai", [(f"{a}_vs_{b}", f"match --ai-a {a} --ai-b {b} --hands {';'.join(ai_hands())} --n {AI_N} --seed {AI_SEED} --mcts-mem 128 --split-tie 1")
                 for a, b in AI_MATCHES])


# mctsgemini plays its cards too early. mctsgemini2 corrects it: is it stronger at the 20 000 iterations
# that measure the cards, and with which least part of its search for them (share)? With share=0.5
# only its other two corrections are left. Matches by parts (label "A_vs_B#part"), each on its own
# random hands of 2 to 5 cards, the same for every match; the Rois 78 and 79 left out (removed from the game).
AI2_OLD, AI2_NEW = "mctsgemini,it=20000", "mctsgemini2,it=20000"
AI2_MATCHES = [(AI2_NEW, AI2_OLD),
               (AI2_NEW + ",share=0.05", AI2_OLD),
               (AI2_NEW + ",share=0.3", AI2_OLD),
               (AI2_NEW + ",share=0.5", AI2_OLD),
               (AI2_NEW + ",share=0.05", AI2_NEW),
               (AI2_NEW + ",share=0.3", AI2_NEW)]
AI2_PARTS, AI2_HANDS = 4, 125        # 4 × 125 hands × 2 colours = 1000 games a match
AI2_SEED = 950001


def phase_ai2():
    rng = random.Random(11)
    pool = [c for c in sorted(cards()) if c not in (78, 79)]
    parts = [";".join(",".join(map(str, sorted(rng.sample(pool, rng.randint(2, 5))))) for _ in range(AI2_HANDS))
             for _ in range(AI2_PARTS)]
    write("ai2", [(f"{a}_vs_{b}#{k}", f"match --ai-a {a} --ai-b {b} --hands {hands} --n 1 --seed {AI2_SEED + 1000 * k} --mcts-mem 128 --split-tie 1")
                  for a, b in AI2_MATCHES for k, hands in enumerate(parts)])


# In the random games that end an iteration, a counter is played one time in two (ctr=0). Is it stronger to learn
# this chance during the search (CounterGames)? No: 44.4 % ± 1.4. Both are in commit 380644b only. The same
# hand on both sides: one or two counters, one target of each, and other cards, 2 to 5 in all.
AI3_NEW, AI3_OLD = "mctsgemini2,it=20000", "mctsgemini2,it=20000,ctr=0"
AI3_PARTS, AI3_HANDS = 16, 125       # 16 × 125 hands × 2 colours = 4000 games, ± 1.5 %
AI3_SEED = 980001
ANSWERS = {**TARGETED, 28: ATTACKERS, 41: ATTACKERS, 42: ATTACKERS, 43: ATTACKERS, 53: [11, 10, 50]}


def phase_ai3():
    rng = random.Random(13)
    pool = [c for c in sorted(cards()) if c not in (78, 79)]

    def hand():
        h = set()
        for c in rng.sample(sorted(ANSWERS), rng.randint(1, 2)):
            h |= {c, rng.choice([t for t in ANSWERS[c] if t not in (78, 79)])}
        while len(h) < 5 and rng.random() < 0.5:
            h.add(rng.choice(pool))
        return ",".join(map(str, sorted(h)))

    write("ai3", [(f"{AI3_NEW}_vs_{AI3_OLD}#{k}", f"match --ai-a {AI3_NEW} --ai-b {AI3_OLD} --hands {';'.join(hand() for _ in range(AI3_HANDS))} "
                                                  f"--n 1 --seed {AI3_SEED + 1000 * k} --mcts-mem 128 --split-tie 1") for k in range(AI3_PARTS)])


# The strength of the cards: random visible hands of 2 to 5 cards, the same MCTS on both sides
# (cluster/strength.py fits the strengths). It plays its simulations to the end, cards included, and
# holds no opinion on the cards: their value shows in the results only. A fixed number of
# iterations: the same play on every node.
DECKS_AI = "mctsgemini,it=20000"
DECKS_TASKS, DECKS_N = 40, 2500      # 40 × 2500 pairs of hands × 2 colours = 200 000 games (more tasks: more games)


def phase_decks():
    write("decks", [(f"decks_{k:03d}", f"decks --ai {DECKS_AI} --n {DECKS_N} --first {k * DECKS_N} --seed 77 --mcts-mem 128 --split-tie 1")
                    for k in range(DECKS_TASKS)])


# The same games with the corrected AI (phase ai2: +121 Elo over mctsgemini, share=0.15 kept), which
# waits for the right moment to play a card. The same openings and hands, but for the Rois 78 and 79,
# replaced by another card: the two campaigns compare card by card.
DECKS2_AI, DECKS2_BAN = AI2_NEW, "78,79"


def phase_decks2():
    write("decks2", [(f"decks2_{k:03d}", f"decks --ai {DECKS2_AI} --ban {DECKS2_BAN} --n {DECKS_N} --first {k * DECKS_N} --seed 77 --mcts-mem 128 --split-tie 1")
                     for k in range(DECKS_TASKS)])



# Real games between hands of simulated drafts (cluster/draft_hands.tsv: group, two hands, and the
# chances of the first one according to two value models, written before any game). The models agree
# on random hands and disagree on these: which one to believe? One pair of hands a task, on openings
# of its own (seed 150, never used before), both colours.
DRAFT_N, DRAFT_SEED = 128, 150


def draft_hands():
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "draft_hands.tsv"))][1:]
    return [(g, a, b, float(p), float(q)) for g, a, b, p, q in rows]


def phase_draft():
    write("draft", [(f"{g}_{k:02d}", f"decks --ai {DECKS2_AI} --hand-a {a} --hand-b {b} --n {DRAFT_N} --first {k * DRAFT_N} --seed {DRAFT_SEED} --mcts-mem 128 --split-tie 1")
                    for k, (g, a, b, _, _) in enumerate(draft_hands())])



# From here on, the AI thinks five times longer in the real games. Does it change anything? The hands
# of phase draft, on the same openings, with the rules of today.
LONG_IT = 100000


def phase_conv():
    write("conv", [(f"it{it}_{k + 1:02d}", f"decks --ai mctsgemini2,it={it} --hand-a {a} --hand-b {b} --n {DRAFT_N} --first {k * DRAFT_N} --seed {DRAFT_SEED} --mcts-mem 512 --split-tie 1")
                   for it in (1000, 5000, 20000, LONG_IT) for k, (_, a, b, _, _) in enumerate(draft_hands())])


# The strength of the cards again (cluster/strength.py decks3), then their prices. The hands are drawn with
# no look at the prices: new prices must not depend on the old ones. The first openings and hands of
# decks2: what changes comes from the rules (counters, Blindages, Zone interdite, Abnégation) and the thinking.
DECKS3_TASKS, DECKS3_N = 80, 250     # 80 × 250 pairs of hands × 2 colours = 40 000 games


def phase_decks3():
    write("decks3", [(f"decks3_{k:03d}", f"decks --ai mctsgemini2,it={LONG_IT} --ban {DECKS2_BAN} --n {DECKS3_N} --first {k * DECKS3_N} --seed 77 --mcts-mem 512 --split-tie 1")
                     for k in range(DECKS3_TASKS)])


# Drafts on simulated games only (draft.inc), then 16 real games between the two hands: what is bought, and
# what wins. Three formats, each with every card for sale or with 20 to 80 removed at random. To choose a
# card, eight times the games × iterations of the default settings.
SCENARIOS = {
    "normal": "--credit 30 --cards 5", "normal_out": "--credit 30 --cards 5 --out 20-80",
    "large": "--credit 50 --cards 8", "large_out": "--credit 50 --cards 8 --out 20-80",
    "varied": "--credit 15-60 --cards 3-8", "varied_out": "--credit 15-60 --cards 3-8 --out 20-80",
}
DRAFTS_TASKS, DRAFTS_N, DRAFTS_SEED = 16, 16, 400     # 16 × 16 = 256 drafts a scenario


def drafts(rules, prices, n, first, seed):
    return (f"draft {rules} --prices @HERE/{prices} --draft-games 4800 --it 200 --levels 4 --rounds 8 --ai mctsgemini2,it={LONG_IT}"
            f" --n {n} --first {first} --seed {seed} --mcts-mem 512 --split-tie 1")


def phase_pilot3():
    write("pilot3", [(name, drafts(rules, "draft_prices.tsv", 8, k * 8, DRAFTS_SEED + 1)) for k, (name, rules) in enumerate(SCENARIOS.items())])


def phase_drafts():
    if not os.path.exists(os.path.join(HERE, "draft_prices3.tsv")):
        sys.exit("drafts: the prices first, python3 cluster/strength.py decks3 --prices cluster/draft_prices3.tsv")
    write("drafts", [(f"{name}_{t}", drafts(rules, "draft_prices3.tsv", DRAFTS_N, (k * DRAFTS_TASKS + t) * DRAFTS_N, DRAFTS_SEED))
                     for k, (name, rules) in enumerate(SCENARIOS.items()) for t in range(DRAFTS_TASKS)])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "prices":
        p, names = prices(), cards()
        with open(os.path.join(HERE, "prices.tsv"), "w") as f:
            for c in sorted(p):
                f.write(f"{c}\t{names[c]}\t{p[c]}\n")
        print(open(os.path.join(HERE, "prices.tsv")).read())
    elif what in ("a", "ar", "tp", "tpb", "b", "b2", "b3", "c", "d", "pilot", "m", "m2", "ai", "ai2", "ai3", "decks", "decks2", "draft", "conv", "decks3", "pilot3", "drafts"):
        globals()["phase_" + what]()
    else:
        print(__doc__)
