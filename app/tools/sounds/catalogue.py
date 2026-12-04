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
import sys
import wave

import numpy as np

from synth import (RATE, T, bp, bell, tail, room, thunder_physical, whoosh, glide_tone, metal_hit, rattle, modal, wood_modes, thunder2, ensemble, brown, choir, tubular, kalimba,
                   strings, echo, stab, brass, bubble, chime, chirp, drum, env, finish, flute, gong, hp, hz, koto, lp, marimba,
                   mixdown, noise, organ, pluck, reverb, saw_sweep, shimmer, snare, square)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "catalogue")


# ── round 3 (2026-12-04), after the user's second choices ─────────────────────
# Asked for: moves around "felted wood", the pass around the low bloop, something else for
# the defeat, the common victory and the draw, the record around snare and fanfare, the
# thunder between "close" and "distant rumble", the armour around the synth, no puzzle
# sound, and three choices for the victory of every theme.

def R(x, seconds=1.6, mix=0.28, bright=0.5, seed=0):
    return finish(room(x, seconds, mix, bright, seed=seed))


# moves: variations on "feutre boisé" (f0 450, damping 3, contact 2.2 ms)
def move_variant(f0, damping, contact, thump, noise_amt, brush=0.0):
    def make(p):
        x = modal(wood_modes(f0 * p, damping, seed=int(f0)), 0.22, contact, seed=int(f0), noise_amt=noise_amt)
        t = T(0.22)
        x += thump * np.sin(2 * np.pi * 140 * p * t) * env(t, 0.002, 0.03)
        if brush:   # the felt rubbing as the piece settles
            x += brush * bp(noise(0.22, int(f0) + 1), 600, 3000) * env(t, 0.004, 0.018)
        return finish(room(x, 0.25, 0.06, 0.0, seed=1), -6, fade_out=0.05)
    return make


# the pass: variations on the low bloop
def bloop(f0, f1, d, harm=0.15, vib=0.0, attack=0.012):
    t = T(d)
    f = f1 + (f0 - f1) * np.exp(-t / (d / 3))
    f = f * (1 + vib * np.sin(2 * np.pi * 6 * t) * np.clip(t / d, 0, 1))
    ph = 2 * np.pi * np.cumsum(f) / RATE
    return (np.sin(ph) + harm * np.sin(2 * ph)) * env(t, attack, d / 3.5)


# grand moments
def timpani(f, d=1.6, seed=0):
    t = T(d)
    rng = np.random.default_rng(seed)
    x = sum(a * np.sin(2 * np.pi * f * r * t + rng.uniform(0, 6.3)) * env(t, 0.003, dec) for r, a, dec in
            [(1, 1, 0.9), (1.5, 0.6, 0.6), (1.98, 0.4, 0.45), (2.44, 0.25, 0.3), (2.9, 0.15, 0.2)])
    return x + 0.25 * lp(noise(d, seed), 800) * env(t, 0.001, 0.02)


def cymbal(d=3.0, swell=0.0, seed=0):
    t = T(d)
    rng = np.random.default_rng(seed)
    bright = bp(noise(d, seed), 5000, 12000) * np.exp(-t / (d / 9))
    dark = bp(noise(d, seed + 1), 2200, 6000) * np.exp(-t / (d / 4.5))
    metal = sum(0.03 * np.sin(2 * np.pi * rng.uniform(2500, 8000) * t + rng.uniform(0, 6.3)) for _ in range(30)) * np.exp(-t / (d / 4))
    x = 0.35 * bright + 0.3 * dark + metal
    if swell:
        x = (0.3 * bp(noise(d, seed + 2), 2500, 9000) + metal) * np.clip(t / swell, 0, 1) ** 2 * np.exp(-np.maximum(t - swell, 0) / (d / 6))
    return tail(x, 0.1)


def brass_chord(notes, d, bright=1.0, seed=0):
    return mixdown([(0, ensemble(lambda f, **k: brass(f, d, bright), hz(n), 3, 0.004, seed + i), 1) for i, n in enumerate(notes)])


def snare_roll(n, step, start=0.15, end=0.75, seed=0):
    return [(i * step, snare(0.12, seed + i), start + (end - start) * (i / max(1, n - 1)) ** 2) for i in range(n)]


def thunder_mix(crack, roll_d, far_lp, seed):
    """The crack of a close strike, then the long roll of a distant one."""
    near = thunder2(1.6, crack, seed=seed)
    far = lp(thunder2(roll_d, 0.25, seed=seed + 10), far_lp)
    t = T(far.size / RATE)
    return mixdown([(0, near, 1.0), (0.25, far * np.clip(t / 0.6, 0, 1), 1.1)])


# ── the common moments ───────────────────────────────────────────────────────


def record_snare(n, step, melody, chord_notes, crash=True, timp=True):
    ev = snare_roll(n, step)
    t0 = n * step + 0.05
    for k, m in enumerate(melody):
        ev.append((t0 + k * 0.18, brass_chord([m], 0.2), 1))
    tc = t0 + len(melody) * 0.18
    ev.append((tc, brass_chord(chord_notes, 2.2), 1.1))
    if crash:
        ev.append((tc, cymbal(3.5, 0, 3), 0.55))
    if timp:
        ev.append((tc, timpani(hz(chord_notes[0] - 12), 2.0, 5), 1))
    return R(mixdown(ev), 2.4, 0.3, seed=5)


def armour_synth_rise():
    rise = ensemble(lambda f, **k: saw_sweep(f, 1.2, 300, 9000), hz(48), 3, 0.006)
    ev = [(0, rise, 0.6), (1.15, stab([60, 67, 72, 76], 1.6, 8000, 1200), 1.1), (1.15, shimmer(1.2, 4000, 10000, 2), 0.35)]
    return R(mixdown(ev), 2.2, 0.32, 0.6)


# ── round 5 (2026-12-04) ─────────────────────────────────────────────────────
# Chosen: the move "grave et plus net" (its black version, for both sides), the pass, the
# record, the new armour (CHOSEN below). Asked for: a defeat that sounds more like one, a
# more flamboyant victory around the concluding cadence, other draws, the thunder as the
# close strike and the long rumble together.


def thunder_combined(strike, rumble_d, near_gain, seed):
    """The close strike (the physical model's crack and first second) and the long
    rumble of the earlier model, which the user liked."""
    near = thunder_physical(strike, 3.0, seed=seed)
    t = T(3.0)
    near *= np.clip(1 - (t - 1.2) / 1.8, 0, 1)   # its own roll fades out under the long rumble
    far = thunder_mix(0.85, rumble_d, 1000, seed + 2)
    x = mixdown([(0, near / (np.max(np.abs(near)) + 1e-9), near_gain), (0.15, far / (np.max(np.abs(far)) + 1e-9), 1.0)])
    return finish(room(x, 4.0, 0.35, 0.15, seed=7), -1)


# ── round 7 (2026-12-04): the victory "arpège puis deux accords" chosen; the draw keeps the
# melody of "bof" and the defeat that of the "game over" (a falling chromatic scale), both
# in another timbre than 8 bits.


# ── round 8 (2026-12-04): "nothing pleases me but the moves": the victory, the defeat
# and the draw again, with many choices: a few typical tunes of each, each played by
# several instruments. A tune is a list of (start, notes, length): a note or a chord.

def voice(timbre, f, d, seed=0):
    """One note of `timbre`, `d` seconds (the instruments that ring keep ringing)."""
    if timbre == "synth":
        return ensemble(lambda ff, **k: saw_sweep(ff, d + 0.1, 3500, 900), f, 2, 0.004, seed)
    if timbre == "brass":
        return ensemble(lambda ff, **k: brass(ff, d + 0.05, 0.8, d > 0.5), f, 3, 0.004, seed)
    if timbre == "strings":
        return strings(f, d + 0.4, seed)
    if timbre == "choir":
        return choir(f, d + 0.5, "a", seed)
    if timbre == "bells":
        return bell(f, max(d, 1.6), 0.6)
    if timbre == "tubular":
        return tubular(f, 2.6)
    if timbre == "marimba":
        return marimba(f, max(d, 0.6) + 0.3)
    if timbre == "harp":
        return pluck(f, max(d, 0.8) + 0.6, 0.5, seed=seed)
    if timbre == "organ":
        return organ(f, d + 0.3)
    if timbre == "kalimba":
        return kalimba(f, 1.0)
    if timbre == "flute":
        return flute(f, d + 0.05, seed)
    raise ValueError(timbre)


def play(tune, timbre, extra=(), seconds=1.8, mix=0.28, bright=0.5):
    ev = []
    for k, (t0, notes, d) in enumerate(tune):
        notes = notes if isinstance(notes, (list, tuple)) else [notes]
        for n in notes:
            ev.append((t0, voice(timbre, hz(n), d, k * 7 + n), 0.9 / max(1, len(notes)) ** 0.5))
    ev += list(extra)
    return R(mixdown(ev), seconds, mix, bright)


def orchestral_end(t_end, root):
    """A timpani stroke and a cymbal on the last chord."""
    return [(t_end, timpani(hz(root - 24), 1.8), 0.8), (t_end, cymbal(3.0, 0, root), 0.35)]


# the tunes (C major for the victories, A minor for the defeats)
WIN = {
    "arp": ("Arpège qui monte", [(0, 60, 0.12), (0.12, 64, 0.12), (0.24, 67, 0.12), (0.36, [60, 64, 67, 72], 1.2)]),
    "fanfare": ("Fanfare", [(0, 67, 0.12), (0.15, 67, 0.12), (0.3, 67, 0.12), (0.45, 72, 0.5), (0.75, 76, 0.2), (0.95, [60, 64, 67, 72, 76], 1.3)]),
    "tada": ("« Ta-da ! »", [(0, [55, 59, 62, 65], 0.14), (0.18, [60, 64, 67, 72], 1.4)]),
    "run": ("Gamme qui monte puis accord", [(0.06 * k, n, 0.07) for k, n in enumerate([60, 62, 64, 65, 67, 69, 71])] + [(0.45, [60, 64, 67, 72, 76], 1.3)]),
    "triplet": ("Triolet et note tenue", [(0, 67, 0.1), (0.11, 67, 0.1), (0.22, 67, 0.1), (0.36, [64, 67, 72], 1.3)]),
    "cadence": ("Cadence", [(0, [65, 69, 72], 0.3), (0.32, [67, 71, 74], 0.3), (0.64, [60, 64, 67, 72], 1.3)]),
}
LOSE = {
    "arp_down": ("Arpège mineur qui descend", [(0, 76, 0.2), (0.22, 72, 0.2), (0.44, 69, 0.2), (0.66, [57, 60, 64], 1.2)]),
    "chromatic": ("Chute par demi-tons", [(0, 67, 0.3), (0.32, 66, 0.3), (0.64, 65, 0.3), (0.96, 64, 1.1)]),
    "womp": ("« Womp womp »", [(0, 64, 0.35), (0.42, 59, 1.0)]),
    "minor_cadence": ("Cadence mineure", [(0, [62, 65, 69], 0.4), (0.45, [57, 60, 64], 1.3)]),
    "scale_down": ("Gamme mineure qui descend", [(0.12 * k, n, 0.12) for k, n in enumerate([69, 67, 65, 64, 62, 60, 59])] + [(0.84, [45, 57], 1.2)]),
}
DRAW = {
    "sus": ("Accord suspendu", [(0, [60, 65, 67], 0.3), (0.35, [60, 65, 67, 72], 1.2)]),
    "updown": ("Aller-retour", [(0, 67, 0.2), (0.22, 72, 0.2), (0.44, 67, 0.9)]),
    "even": ("Deux notes égales", [(0, 67, 0.2), (0.3, 67, 0.9)]),
    "shrug": ("« Bof »", [(0, 64, 0.14), (0.15, 67, 0.14), (0.30, 65, 0.9)]),
    "whole": ("Ton entier, sans conclure", [(0, 60, 0.18), (0.2, 62, 0.18), (0.4, 64, 0.18), (0.6, [60, 64, 66], 1.0)]),
}

# which instruments for which tune (a selection, not every pair)
WIN_PLAN = [("arp", "synth"), ("arp", "harp"), ("arp", "kalimba"), ("arp", "bells"),
            ("fanfare", "brass"), ("fanfare", "synth"), ("tada", "brass"), ("tada", "synth"), ("tada", "organ"),
            ("run", "marimba"), ("run", "harp"), ("run", "strings"), ("triplet", "brass"), ("triplet", "synth"),
            ("cadence", "choir"), ("cadence", "organ"), ("cadence", "strings")]
LOSE_PLAN = [("arp_down", "synth"), ("arp_down", "harp"), ("arp_down", "strings"), ("arp_down", "bells"),
             ("chromatic", "brass"), ("chromatic", "synth"), ("chromatic", "strings"), ("womp", "brass"), ("womp", "synth"),
             ("minor_cadence", "choir"), ("minor_cadence", "organ"), ("minor_cadence", "strings"), ("scale_down", "marimba"), ("scale_down", "harp")]
DRAW_PLAN = [("sus", "synth"), ("sus", "strings"), ("sus", "harp"), ("sus", "organ"), ("updown", "marimba"), ("updown", "kalimba"),
             ("updown", "flute"), ("even", "bells"), ("even", "tubular"), ("even", "synth"), ("shrug", "harp"), ("shrug", "marimba"),
             ("shrug", "flute"), ("whole", "synth"), ("whole", "harp")]
# earlier favourites, rebuilt: the arpeggio then two chords (victory), the 8-bit game over
# (defeat) and "bof" (draw)
def synth_arp(notes, step, d=0.3, f0=500, f1=6000, voices=2, gain=0.8):
    return mixdown([(i * step, ensemble(lambda f, **k: saw_sweep(f, d, f0, f1), hz(n), voices, 0.004, i), gain) for i, n in enumerate(notes)])


def win_rise_double():
    rise = synth_arp([48, 52, 55, 60, 64, 67, 72, 76, 79], 0.045, 0.2, 1500, 9000, 2, 0.6)
    end = mixdown([(0, stab([60, 64, 67, 72], 0.18, 8000, 1500), 1), (0.2, stab([72, 76, 79, 84], 2.0, 9000, 1000), 1.2),
                   (0.2, cymbal(3.0, 0, 4), 0.4), (0.2, timpani(hz(48), 1.6), 0.8)])
    return R(mixdown([(0, rise, 1), (0.42, end, 1)]), 2.2, 0.28, 0.6)


def chip_tune(notes, step, last=0.8, duty=0.5):
    return finish(mixdown([(k * step, square(hz(n), step if k < len(notes) - 1 else last, duty, 0.25 if k < len(notes) - 1 else 0.6), 1)
                           for k, n in enumerate(notes)]), -6)


LOSE["fall"] = ("Gamme du « game over »", [(0.15 * k, 67 - k, 0.15) for k in range(7)] + [(1.05, 60, 1.0)])
LOSE_PLAN += [("fall", "synth"), ("fall", "marimba"), ("fall", "brass"), ("fall", "harp")]

TIMBRE_NAMES = {"synth": "synthé", "brass": "cuivres", "strings": "cordes", "choir": "chœur", "bells": "cloches", "tubular": "cloches tubulaires",
                "marimba": "marimba", "harp": "harpe", "organ": "orgue", "kalimba": "kalimba", "flute": "flûte"}


def candidate(tunes, key, timbre, orchestral=False):
    name, tune = tunes[key]
    t_end = tune[-1][0]
    last = tune[-1][1] if isinstance(tune[-1][1], int) else tune[-1][1][0]
    extra = orchestral_end(t_end, last) if orchestral else ()
    return f"{name} — {TIMBRE_NAMES[timbre]}", lambda: play(tune, timbre, extra)


def role_sections():
    """Every candidate for the end of a game, by tune, for the role page (V, D, N)."""
    secs = []
    for prefix, tunes, plan in [("win", WIN, WIN_PLAN), ("lose", LOSE, LOSE_PLAN), ("draw", DRAW, DRAW_PLAN)]:
        for key, (name, tune) in tunes.items():
            items = [(f"{prefix}_{key}_{t}", TIMBRE_NAMES[t], fn) for (k, t) in plan if k == key
                     for _, fn in [candidate(tunes, key, t, orchestral=prefix == "win" and t in ("brass", "strings", "choir"))]]
            if items:
                secs.append((name, items))
    secs.append(("Anciennes favorites", [("win_rise_double", "arpège puis deux accords (synthé)", win_rise_double),
                                         ("lose_game_over", "game over (8 bits)", lambda: chip_tune([67, 66, 65, 64, 63, 62, 61, 60], 0.14)),
                                         ("draw_chip_shrug", "« bof » (8 bits)", lambda: chip_tune([64, 67, 65], 0.14, 0.6)),
                                         ("win_chip_full", "victoire tout en 8 bits", lambda: chip_tune([60, 64, 67, 72, 76, 79, 84, 88], 0.07, 0.8, 0.25))]))
    return secs


def roles_page():
    import recorded
    out = os.path.join(HERE, "roles")
    os.makedirs(out, exist_ok=True)
    data = []
    for name, items in role_sections():
        its = []
        for sid, label, fn in items:
            write_wav(os.path.join(out, sid + ".wav"), level(fn(), -18))
            its.append({"id": sid, "label": label, "file": sid + ".wav"})
        data.append({"title": name, "sub": "", "roles": ["v", "d", "n"], "items": its})
    recorded.write_page(os.path.join(out, "index.html"), data, "Victoire, défaite, nul", "yolah-roles-v1",
                        "Tous mes sons pour la fin d'une partie, rangés par air. Sous chaque son, clique <b>V</b> (victoire), <b>D</b> (défaite) ou "
                        "<b>N</b> (nul) : un seul son par moment, cliquer ailleurs déplace le choix. Puis « Copier mes choix » et colle le texte à Claude.")
    print(os.path.join(out, "index.html"), sum(len(c["items"]) for c in data), "sounds")


# ── round 9 (2026-12-04): the powers, four proposals each ─────────────────────
def chord(inst, notes, **kw):
    return mixdown([(0, inst(hz(n), **kw), 1 / len(notes)) for n in notes])


def boom(d=1.2, cutoff=180, seed=0):
    t = T(d)
    return lp(noise(d, seed), cutoff, 3) * env(t, 0.004, 0.25) * 3 + drum(48, d, seed) * 0.7


def P(x, seconds=1.4, mix=0.25, bright=0.5):
    return R(x, seconds, mix, bright)


def freeze_wind():
    t = T(1.4)
    wind = bp(noise(1.4, 7), 500, 2500) * np.sin(np.pi * t / 1.4) ** 2 * 0.4
    return P(mixdown([(0, wind, 1), (0.2, shimmer(1.0, 7000, 3000, 9), 0.5), (0.7, chime(hz(91), 1.2), 0.7)]), 2.0, 0.4)


# ── round 10 (2026-12-04): the powers chosen, timed on their animations (yolah_app.cpp,
# @@POWERS): the leap takes off at 0.21 s and lands at 1.07 s; the meteors hit at 0.5 and
# 0.75 s; the swap's morph lasts 1.6 s; the cage's bars fall from 0.3 to about 0.9 s, the
# holes open at 0.9 s. The quake "more pronounced", the prison's lock "more marked": three
# variants of each.
MOVE = move_variant(390, 2.7, 0.002, 0.5, 0.06)


def jump_timed():
    return P(mixdown([(0.21, whoosh(0.86, 500, 3500, seed=1), 1), (1.07, MOVE(0.88), 0.9)]), 1.2, 0.2)


def meteors_timed():
    t = T(0.5)
    fire = lp(noise(0.5, 3), 1500) * np.clip(t / 0.5, 0, 1) ** 2
    ev = [(0, fire, 0.7), (0.25, fire, 0.6), (0.5, boom(1.2, 250, 4), 1), (0.5, rattle(0.6, 60, 1000, 5000, 5), 0.4), (0.75, boom(1.0, 220, 6), 0.9),
          (0.75, rattle(0.5, 50, 1000, 5000, 6), 0.3)]
    return P(mixdown(ev), 1.8, 0.3)


def swap_timed():
    return P(mixdown([(0, whoosh(0.85, 700, 3200, seed=4), 0.8), (0.75, whoosh(0.85, 3200, 700, seed=5), 0.8)]))


# ── round 11: the quake "plus fort et plus grave" more distinct and punchy; the prison anew
def jolt(seed, gain=1.0):
    """One distinct blow of the ground: a deep thump with a short crunch of earth."""
    t = T(0.6)
    thump = np.sin(2 * np.pi * np.cumsum(55 * (1 + 1.2 * np.exp(-t / 0.04))) / RATE) * env(t, 0.002, 0.12)
    crunch = bp(noise(0.6, seed), 150, 900) * env(t, 0.001, 0.05)
    return gain * (1.6 * thump + 0.8 * crunch)


def scrape(d, seed=0):
    """Metal dragged on metal: stick-slip noise through a few resonances."""
    t = T(d)
    rng = np.random.default_rng(seed)
    stick = (1 + np.sign(np.sin(2 * np.pi * np.cumsum(rng.uniform(25, 45, t.size)) / RATE))) / 2
    x = bp(noise(d, seed), 900, 4000) * (0.3 + 0.7 * stick)
    for f in [820, 1530, 2900]:
        x += 0.3 * bp(noise(d, seed + 1), f * 0.97, f * 1.03)
    return x * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 0.7


def prison_slam():
    """A cell door slides along its rail and slams; a key turns (ratchet clicks)."""
    clicks = [(1.0 + 0.045 * k, modal([(2600 + 300 * k, 1, 0.012), (4800, 0.5, 0.008)], 0.06, 0.0002), 0.9) for k in range(4)]
    return R(mixdown([(0.05, scrape(0.55, 3), 0.6), (0.6, metal_hit(110, 2.2, 7), 1.2), (0.6, boom(0.6, 160, 8), 0.7)] + clicks), 2.6, 0.38, 0.3)


def deep_roar(d, drive, cutoff, swells, seed=0):
    """A dull roar that small speakers can still play: a very low rumble (brown noise under
    90 Hz, rolling in slow swells), driven into a soft saturation that adds its harmonics
    (100 to 400 Hz: the ear hears them as the missing low end), then darkened."""
    t = T(d)
    low = lp(brown(t.size, seed), 90, 4)
    low /= np.max(np.abs(low)) + 1e-9
    roll = 0.6 + 0.4 * np.sin(2 * np.pi * swells * t + 1.0) ** 2
    x = np.tanh(drive * low * roll)
    x = lp(x, cutoff, 4) * env(t, 0.05, 1e9, 1.0, release_at=d - 0.5, release=0.18)
    return x


def quake_deep(drive, cutoff, d, swells, rattle_gain=0.0, seed=21):
    ev = [(0, jolt(seed, 1.0), 1), (0.02, deep_roar(d, drive, cutoff, swells, seed) * 1.4, 1)]
    if rattle_gain:   # far away, the windows and the dishes
        ev.append((0.15, rattle(d - 0.4, 40, 1500, 5000, seed + 3, 0.004) * np.linspace(1, 0.2, int((d - 0.4) * RATE)), rattle_gain))
    return R(mixdown(ev), 1.4, 0.18, 0.3)


PAIR = "pair"   # a move sound: black and white versions
CATEGORIES = [
    ("quake", "Tremblement de terre", "Le choc, puis un grondement sourd : très grave, mais saturé doucement pour que ses harmoniques (100 à 400 Hz) s'entendent même sur de petits haut-parleurs, et étouffé au-dessus.", [
        ("quake_d1", "Sourd, court", "", None, lambda: quake_deep(3.0, 350, 1.6, 0.8)),
        ("quake_d2", "Sourd, plus présent", "un peu plus saturé", None, lambda: quake_deep(5.0, 400, 1.8, 0.8)),
        ("quake_d3", "Sourd et long, en vagues", "", None, lambda: quake_deep(4.0, 380, 2.4, 1.2)),
        ("quake_d4", "Sourd, avec des vitres qui vibrent au loin", "", None, lambda: quake_deep(4.0, 380, 1.8, 0.8, 0.25)),
        ("quake_d5", "Sourd et très présent", "saturé plus fort : s'entend le mieux sur un portable", None, lambda: quake_deep(12.0, 480, 1.8, 0.8)),
    ]),
]


# The sounds chosen for the app (written by sounds.py into app/assets/sounds).
CHOSEN = {
    "power_quake": lambda: quake_deep(4.0, 380, 1.8, 0.8, 0.25),   # the shock, a dull roar, windows rattling far away
    "power_leap": jump_timed,
    "power_meteors": meteors_timed,
    "power_swap": swap_timed,
    "power_freeze": freeze_wind,
    "power_prison": prison_slam,   # provisional among the variants
    "win": candidate(WIN, "fanfare", "synth")[1],
    "lose": candidate(LOSE, "fall", "marimba")[1],
    "draw": candidate(DRAW, "updown", "marimba")[1],
    "thunder": lambda: thunder_combined(350, 8.5, 0.9, 1),
    "move": lambda: move_variant(390, 2.7, 0.002, 0.5, 0.06)(0.88),   # "grave et plus net", its black version, for both sides
    "pass": lambda: R(bloop(320, 175, 0.4, 0.25), 0.6, 0.18),
    "record": lambda: record_snare(24, 0.045, [67, 67, 72, 76, 79], [60, 67, 72, 76, 79]),
    "armour": armour_synth_rise,
}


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
    roles_page() if sys.argv[1:] == ["roles"] else main()
