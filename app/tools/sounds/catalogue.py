"""
catalogue.py — the candidate sounds, to listen to and choose from (the user's choices then
go into sounds.py, which writes the app's WAV files).

    python3 catalogue.py         writes catalogue/<id>.wav and catalogue/index.html

index.html plays each candidate, lets one pick one per category (or none), mark favourites
and write comments; "Copier mes choix" copies a summary to paste to Claude. The choices are
kept in the browser (localStorage) between visits.
"""
import base64
import html
import json
import os
import wave

import numpy as np

from synth import (RATE, T, bp, bell, tail, room, modal, wood_modes, thunder2, ensemble, brown, brass, bubble, chime, chirp, drum, env, finish, flute, gong, hp, hz, koto, lp, marimba,
                   mixdown, noise, organ, pluck, reverb, saw_sweep, shimmer, snare, square)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "catalogue")


def arp(inst, notes, step, gain=1.0, **kw):
    return [(i * step, inst(hz(n), **kw), gain) for i, n in enumerate(notes)]


# ── round 2 (2026-12-04), after the user's first choices ─────────────────────
# Round 1 kept: the victories of Néon nuit, Généraux and Vitraux. Asked for: moves between
# wood and felt, variants around "bloop" and the glissando, a grander roll-and-fanfare, a
# real rumble of thunder; nothing kept for the common victory, the draw, the armour, the
# puzzle (new tries below). The synthesis now has a convolution room (no metallic ring),
# modal impacts, ensembles of slightly detuned voices.

def th_nuit():
    ev = [(i * 0.11, saw_sweep(hz(n), 0.3, 400, 5000), 0.8) for i, n in enumerate([57, 60, 64, 69, 72, 76])]
    return finish(reverb(mixdown(ev), 0.3, 1.2))


def th_generaux():
    ev = [(i * 0.07, snare(0.12, i), 0.3 + 0.05 * i) for i in range(5)]
    ev += [(0.35, brass(hz(67), 0.14), 0.8), (0.5, brass(hz(67), 0.14), 0.8), (0.65, brass(hz(72), 0.8), 0.9), (0.65, drum(70, 0.5), 0.7)]
    return finish(reverb(mixdown(ev), 0.22))


def th_vitraux():
    ev = [(0, organ(hz(n), 2.0), 0.5) for n in [48, 60, 64, 67]] + [(0.1 + i * 0.3, bell(hz(n), 2.2, 0.8), 0.6) for i, n in enumerate([79, 76, 72])]
    return finish(reverb(mixdown(ev), 0.45, 1.6))


# moves: a small wooden piece on a board, from hard to felted (f0: its first mode,
# damping: how fast it dies, contact: how soft the touch)
def move_variant(f0, damping, contact, thump, noise_amt):
    def make(p):
        x = modal(wood_modes(f0 * p, damping, seed=int(f0)), 0.22, contact, seed=int(f0), noise_amt=noise_amt)
        t = T(0.22)
        x += thump * np.sin(2 * np.pi * 140 * p * t) * env(t, 0.002, 0.03)
        return finish(room(x, 0.25, 0.06, 0.0, seed=1), -6, fade_out=0.05)
    return make


def bloop(f0, f1, d, harm=0.15, vib=0.0, attack=0.012, seed=0):
    t = T(d)
    f = f1 + (f0 - f1) * np.exp(-t / (d / 3))
    f = f * (1 + vib * np.sin(2 * np.pi * 6 * t) * np.clip(t / d, 0, 1))
    ph = 2 * np.pi * np.cumsum(f) / RATE
    return (np.sin(ph) + harm * np.sin(2 * ph)) * env(t, attack, d / 3.5)


def pass_soft():
    return finish(room(bloop(560, 330, 0.3), 0.6, 0.18, seed=2))


def pass_low():
    return finish(room(bloop(380, 210, 0.35, 0.25), 0.6, 0.18, seed=2))


def pass_double():
    return finish(room(mixdown([(0, bloop(560, 400, 0.18), 1), (0.17, bloop(420, 280, 0.26), 0.9)]), 0.6, 0.18, seed=2))


def pass_drop():
    t = T(0.22)
    f = 700 + 900 * (t / 0.22) ** 2
    x = np.sin(2 * np.pi * np.cumsum(f) / RATE) * env(t, 0.004, 0.05)
    return finish(room(x + 0.5 * bloop(520, 300, 0.22), 0.7, 0.22, seed=3))


def pass_round():
    return finish(room(bloop(520, 300, 0.32, 0.05, vib=0.02, attack=0.025), 0.6, 0.2, seed=2))


def glide(f0, semis, d, timbre="sine", trem=0.0, seed=0):
    t = T(d)
    f = f0 * 2 ** (-semis / 12 * np.clip(t / (0.8 * d), 0, 1) ** 1.3)
    ph = 2 * np.pi * np.cumsum(f) / RATE
    if timbre == "sine":
        x = np.sin(ph) + 0.2 * np.sin(2 * ph) + 0.06 * np.sin(3 * ph)
    else:   # a soft sawtooth, darker as it falls
        x = sum(np.sin(k * ph) / k * np.exp(-k * (0.25 + 0.6 * t / d)) for k in range(1, 10))
    x *= 1 + trem * np.sin(2 * np.pi * 5 * t)
    return x * env(t, 0.03, 1e9, 1.0, release_at=d - 0.3, release=0.12)


def lose_glide_soft():
    return finish(room(ensemble(lambda f, **k: glide(f, 7, 1.1), 392, 3, 0.004), 1.4, 0.3, seed=4))


def lose_glide_synth():
    return finish(room(ensemble(lambda f, **k: glide(f, 7, 1.2, "saw"), 392, 3, 0.005), 1.4, 0.3, seed=4))


def lose_glide_steps():
    return finish(room(mixdown([(0, glide(392, 0.01, 0.3), 0.9), (0.28, glide(349, 8, 1.0), 1)]), 1.4, 0.3, seed=4))


def lose_glide_deep():
    return finish(room(ensemble(lambda f, **k: glide(f, 12, 1.6), 330, 3, 0.004), 1.6, 0.3, seed=4))


def lose_glide_veiled():
    return finish(room(lp(ensemble(lambda f, **k: glide(f, 7, 1.3, trem=0.25), 392, 3, 0.004), 1800), 1.6, 0.35, seed=4))


# grand moments: timpani, cymbal, brass ensembles, a big room
def timpani(f, d=1.6, seed=0):
    t = T(d)
    rng = np.random.default_rng(seed)
    x = sum(a * np.sin(2 * np.pi * f * r * t + rng.uniform(0, 6.3)) * env(t, 0.003, dec) for r, a, dec in
            [(1, 1, 0.9), (1.5, 0.6, 0.6), (1.98, 0.4, 0.45), (2.44, 0.25, 0.3), (2.9, 0.15, 0.2)])
    return x + 0.25 * lp(noise(d, seed), 800) * env(t, 0.001, 0.02)


def cymbal(d=3.0, swell=0.0, seed=0):
    t = T(d)
    rng = np.random.default_rng(seed)
    # a bright short wash over a darker long one, and a few metallic partials
    bright = bp(noise(d, seed), 5000, 12000) * np.exp(-t / (d / 9))
    dark = bp(noise(d, seed + 1), 2200, 6000) * np.exp(-t / (d / 4.5))
    metal = sum(0.03 * np.sin(2 * np.pi * rng.uniform(2500, 8000) * t + rng.uniform(0, 6.3)) for _ in range(30)) * np.exp(-t / (d / 4))
    x = 0.35 * bright + 0.3 * dark + metal
    if swell:   # a roll on the cymbal: rises, then rings
        x = (0.3 * bp(noise(d, seed + 2), 2500, 9000) + metal) * np.clip(t / swell, 0, 1) ** 2 * np.exp(-np.maximum(t - swell, 0) / (d / 6))
    return tail(x, 0.1)


def brass_chord(notes, d, bright=1.0, seed=0):
    return mixdown([(0, ensemble(lambda f, **k: brass(f, d, bright), hz(n), 3, 0.004, seed + i), 1) for i, n in enumerate(notes)])


def record_roll_a():
    roll = [(i * 0.055, timpani(hz(43), 0.8, i), 0.25 + 0.75 * (i / 22) ** 2) for i in range(22)]
    ev = roll + [(0.0, cymbal(1.4, 1.2, 1), 0.5), (1.21, cymbal(3.5, 0, 2), 0.7), (1.21, timpani(hz(43), 2.0, 99), 1.2),
                 (1.21, brass_chord([55, 60, 64, 67, 72], 2.2, 1.0), 1.1)]
    return finish(room(mixdown(ev), 2.4, 0.3, seed=5), -2)


def record_roll_b():
    roll = [(i * 0.045, snare(0.12, i), 0.15 + 0.6 * (i / 24) ** 2) for i in range(24)]
    fan = [(1.1, brass_chord([67], 0.2), 1), (1.3, brass_chord([72], 0.2), 1), (1.5, brass_chord([76], 0.2), 1),
           (1.7, brass_chord([60, 67, 72, 79], 2.0), 1.1), (1.7, cymbal(3.5, 0, 3), 0.6), (1.7, timpani(hz(48), 2.0, 5), 1)]
    return finish(room(mixdown(roll + fan), 2.4, 0.3, seed=5), -2)


def record_roll_c():
    roll = [(i * 0.055, timpani(hz(43), 0.8, i), 0.25 + 0.75 * (i / 20) ** 2) for i in range(20)]
    ev = roll + [(1.1, brass_chord([55, 62, 67, 71, 74], 2.4), 1), (1.1, cymbal(4, 0, 4), 0.6),
                 (1.15, bell(hz(86), 3.0), 0.5), (1.35, bell(hz(91), 3.0), 0.4)]
    return finish(room(mixdown(ev), 2.8, 0.32, seed=6), -2)


def thunder_near():
    return finish(room(thunder2(6.5, 0.95, seed=1), 3.0, 0.3, 0.3, seed=7), -1)


def thunder_mid():
    return finish(room(thunder2(7.0, 0.6, seed=2), 3.5, 0.35, 0.2, seed=7), -1)


def thunder_far():
    return finish(room(lp(thunder2(7.5, 0.25, seed=3), 1200), 4.0, 0.4, 0.1, seed=7), -1)


# new tries, in the styles kept (synth, brass, organ and bells)
def win_neon():
    ev = [(i * 0.1, ensemble(lambda f, **k: saw_sweep(f, 0.35, 500, 6000), hz(n), 2, 0.004, i), 0.8) for i, n in enumerate([60, 64, 67, 71, 72])]
    ev.append((0.5, ensemble(lambda f, **k: saw_sweep(f, 1.4, 6000, 900), hz(76), 3, 0.005, 9), 0.8))
    return finish(room(mixdown(ev), 1.8, 0.3, 0.6, seed=8))


def win_brass2():
    ev = [(0, brass_chord([60], 0.18), 1), (0.2, brass_chord([64], 0.18), 1), (0.4, brass_chord([60, 64, 67, 72], 1.4), 1),
          (0.4, timpani(hz(48), 1.5), 0.7), (0.4, cymbal(2.5, 0, 1), 0.3)]
    return finish(room(mixdown(ev), 2.0, 0.28, seed=9))


def win_organ_bells():
    ev = [(0, organ(hz(n), 2.0), 0.4) for n in [48, 60, 64, 67, 72]] + [(0.15 + 0.2 * i, bell(hz(n), 2.5, 0.7), 0.5) for i, n in enumerate([72, 76, 79, 84])]
    return finish(room(mixdown(ev), 2.6, 0.35, seed=10))


def draw_neon():
    ev = [(0, ensemble(lambda f, **k: saw_sweep(f, 1.4, 900, 2500), hz(n), 2, 0.004, n), 0.6) for n in [60, 65, 67]]
    return finish(room(mixdown(ev), 1.8, 0.3, seed=11))


def draw_bells_even():
    ev = [(0, bell(hz(67), 2.4, 0.6), 1), (0.35, bell(hz(67), 2.4, 0.6), 0.8), (0.0, organ(hz(55), 1.6), 0.25)]
    return finish(room(mixdown(ev), 2.2, 0.35, seed=12))


def armour_brass():
    ev = [(0, cymbal(1.0, 0.9, 1), 0.4), (0.9, brass_chord([55, 62, 67, 74], 2.0, 1.0), 1), (0.9, timpani(hz(43), 2.0), 0.9),
          (0.9, cymbal(3.0, 0, 2), 0.5), (1.1, bell(hz(91), 2.5), 0.35)]
    return finish(room(mixdown(ev), 2.6, 0.32, seed=13))


def armour_organ():
    ev = [(0, organ(hz(n), 2.6), 0.4) for n in [43, 55, 62, 67, 71, 74]] + [(0.6, shimmer(1.4, 3000, 9000, 4), 0.35), (0.6, bell(hz(86), 3.0), 0.45)]
    return finish(room(mixdown(ev), 3.0, 0.4, seed=14))


def armour_neon():
    t = T(1.0)
    rise = ensemble(lambda f, **k: saw_sweep(f, 1.0, 300, 8000), hz(48), 3, 0.006)
    ev = [(0, rise, 0.6)] + [(0.95, ensemble(lambda f, **k: saw_sweep(f, 1.6, 7000, 1200), hz(n), 2, 0.004, n), 0.5) for n in [60, 67, 72, 76]]
    return finish(room(mixdown(ev), 2.2, 0.35, 0.6, seed=15))


def puzzle_ok_neon():
    ev = [(0, saw_sweep(hz(76), 0.18, 1500, 7000), 0.8), (0.12, saw_sweep(hz(83), 0.6, 7000, 1500), 0.9)]
    return finish(room(mixdown(ev), 1.2, 0.3, 0.6, seed=16))


def puzzle_ok_bells():
    return finish(room(mixdown([(0, bell(hz(79), 1.8, 0.6), 1), (0.13, bell(hz(84), 2.2, 0.6), 1)]), 1.6, 0.3, seed=17))


def puzzle_fail_soft():
    return finish(room(glide(262, 3, 0.45), 1.0, 0.25, seed=18))


def puzzle_fail_thud():
    t = T(0.4)
    x = timpani(hz(40), 0.4) * 0.8 + modal(wood_modes(180, 2.5, seed=4), 0.4, 0.003)
    return finish(room(x, 0.8, 0.2, seed=19))


PAIR = "pair"   # a move sound: black and white versions
CATEGORIES = [
    ("moves", "Déplacement d'une pièce", "Entre bois et feutre, comme demandé. Chaque son a une version Noir (un peu plus grave) et Blanc.", [
        ("move_felted", "Bois feutré", "un pion de bois, plateau posé sur feutre", PAIR, move_variant(420, 1.6, 0.0012, 0.35, 0.15)),
        ("move_box", "Buis sur feutre", "plus petit et plus clair, très amorti", PAIR, move_variant(620, 2.2, 0.0008, 0.2, 0.1)),
        ("move_matte", "Bois mat", "sourd, un peu de corps", PAIR, move_variant(340, 2.5, 0.0015, 0.5, 0.1)),
        ("move_warm", "Bois chaud", "plus de résonance grave", PAIR, move_variant(300, 1.3, 0.0011, 0.6, 0.12)),
        ("move_ebony", "Ébène", "bois dur et dense, net", PAIR, move_variant(760, 1.8, 0.0006, 0.25, 0.2)),
        ("move_feltwood", "Feutre boisé", "surtout feutre, une pointe de bois", PAIR, move_variant(450, 3.0, 0.0022, 0.45, 0.05)),
    ]),
    ("pass", "Un camp est bloqué (passe)", "Autour de « bloop ».", [
        ("pass_soft", "Bloop doux", "", None, pass_soft),
        ("pass_low", "Bloop grave", "", None, pass_low),
        ("pass_double", "Double bloop", "deux bloops qui descendent", None, pass_double),
        ("pass_drop", "Goutte", "une goutte qui tombe, puis le bloop", None, pass_drop),
        ("pass_round", "Bloop rond", "attaque plus douce, petit vibrato", None, pass_round),
    ]),
    ("lose", "Défaite", "Autour du glissando.", [
        ("lose_glide_soft", "Glissando doux", "trois voix, une quinte vers le bas", None, lose_glide_soft),
        ("lose_glide_synth", "Glissando synthé", "timbre plus riche qui s'assombrit", None, lose_glide_synth),
        ("lose_glide_steps", "En deux temps", "une note, puis la glissade", None, lose_glide_steps),
        ("lose_glide_deep", "Glissando lent", "une octave, plus long", None, lose_glide_deep),
        ("lose_glide_veiled", "Glissando voilé", "feutré, avec un léger tremblement", None, lose_glide_veiled),
    ]),
    ("record", "Record battu", "Plus grandiose, autour du roulement et de la fanfare.", [
        ("record_roll_a", "Timbales et accord", "roulement de timbales qui enfle, cymbale, accord de cuivres", None, record_roll_a),
        ("record_roll_b", "Caisse claire et fanfare", "roulement, trois notes de clairon, accord final", None, record_roll_b),
        ("record_roll_c", "Timbales, cuivres et cloches", "le roulement, l'accord, deux cloches", None, record_roll_c),
    ]),
    ("thunder", "Armure du tonnerre", "Un vrai grondement : craquement, puis le roulement qui s'éloigne.", [
        ("thunder_near", "Tout proche", "craquement violent, roulement", None, thunder_near),
        ("thunder_mid", "Proche", "moins de craquement, plus de roulement", None, thunder_mid),
        ("thunder_far", "Grondement lointain", "presque que du roulement", None, thunder_far),
    ]),
    ("win", "Victoire (son commun)", "Nouveaux essais, dans les styles que tu as gardés.", [
        ("win_neon", "Synthé néon", "arpège qui monte et s'ouvre", None, win_neon),
        ("win_brass2", "Cuivres et timbale", "deux notes, accord", None, win_brass2),
        ("win_organ_bells", "Orgue et cloches", "", None, win_organ_bells),
    ]),
    ("draw", "Match nul", "Nouveaux essais.", [
        ("draw_neon", "Accord synthé suspendu", "", None, draw_neon),
        ("draw_bells_even", "Deux cloches et orgue", "", None, draw_bells_even),
    ]),
    ("armour", "Nouvelle armure (niveau de campagne)", "Nouveaux essais.", [
        ("armour_brass", "Cymbale et cuivres", "une cymbale qui monte, l'accord, une cloche", None, armour_brass),
        ("armour_organ", "Orgue et éclat", "grand accord d'orgue, scintillement", None, armour_organ),
        ("armour_neon", "Synthé qui s'élève", "une montée, puis l'accord", None, armour_neon),
    ]),
    ("puzzle", "Puzzle", "Nouveaux essais (réussi, puis raté).", [
        ("puzzle_ok_neon", "Réussi : synthé", "", None, puzzle_ok_neon),
        ("puzzle_ok_bells", "Réussi : deux cloches", "", None, puzzle_ok_bells),
        ("puzzle_fail_soft", "Raté : petite glissade", "", None, puzzle_fail_soft),
        ("puzzle_fail_thud", "Raté : coup sourd", "", None, puzzle_fail_thud),
    ]),
    ("themes", "Victoires de thème gardées", "Celles que tu as choisies, refaites avec le nouvel écho : compare avec la première version.", [
        ("th_nuit", "Néon nuit (1re version)", "", None, th_nuit),
        ("th_nuit2", "Néon nuit (nouvel écho)", "", None, lambda: finish(room(th_nuit(), 1.6, 0.25, 0.6, seed=20))),
        ("th_generaux", "Généraux (1re version)", "", None, th_generaux),
        ("th_generaux2", "Généraux (nouvel écho)", "", None, lambda: finish(room(th_generaux(), 1.6, 0.25, seed=21))),
        ("th_vitraux", "Vitraux (1re version)", "", None, th_vitraux),
        ("th_vitraux2", "Vitraux (nouvel écho)", "", None, lambda: finish(room(th_vitraux(), 2.8, 0.3, seed=22))),
    ]),
]


def level(x, target_db):
    """The same loudness for every candidate: scaled to an RMS of `target_db` (over the
    part above −40 dB, so a long tail does not count), the peak kept under −1 dBFS."""
    loud = x[np.abs(x) > 0.01 * np.max(np.abs(x))]
    rms = np.sqrt(np.mean(loud ** 2)) if loud.size else 1e-9
    y = x * 10 ** (target_db / 20) / rms
    peak = np.max(np.abs(y))
    return y * min(1.0, 10 ** (-1 / 20) / peak)


def trim(x, floor_db=-60):
    """Drops the silent end (below `floor_db` of the peak), then fades the last 20 ms."""
    k = np.nonzero(np.abs(x) > np.max(np.abs(x)) * 10 ** (floor_db / 20))[0]
    x = x[: (k[-1] + 1 if k.size else x.size)].copy()
    n = min(int(0.02 * RATE), x.size)
    x[-n:] *= np.linspace(1, 0, n) ** 2
    return x


def write_wav(path, x):
    x = trim(x)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def main():
    os.makedirs(OUT, exist_ok=True)
    data = []
    for cid, title, sub, items in CATEGORIES:
        cat = {"id": cid, "title": title, "sub": sub, "multi": cid == "themes", "items": []}
        for sid, label, desc, kind, fn in items:
            files = []
            if kind == PAIR:
                for side, p in [("noir", 0.88), ("blanc", 1.0)]:
                    write_wav(os.path.join(OUT, f"{sid}_{side}.wav"), level(fn(p), -21))
                    files.append([side.capitalize(), f"{sid}_{side}.wav"])
            else:
                x = level(fn(), -22 if cid in ("pass", "puzzle") else -18)
                write_wav(os.path.join(OUT, sid + ".wav"), x)
                files.append(["Écouter", sid + ".wav"])
            cat["items"].append({"id": sid, "label": label, "desc": desc, "files": files})
            print(sid)
        data.append(cat)
    page = open(os.path.join(HERE, "catalogue_template.html"), encoding="utf-8").read()
    page = page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
