"""
synth.py — the small synthesizer behind sounds.py: instruments as functions of time
(numpy arrays at 44.1 kHz, mono, roughly in [−1, 1]), effects, and a way to place notes
on a time line. Nothing is recorded: every sound of the app is computed from these.
"""
import numpy as np
from scipy.signal import butter, lfilter

RATE = 44100


def T(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def hz(note):
    """A MIDI note number (60: middle C) → its frequency."""
    return 440.0 * 2 ** ((note - 69) / 12)


def env(t, attack, decay, sustain=0.0, release_at=None, release=0.05):
    """Attack (linear), exponential decay towards `sustain`, then an optional release."""
    a = np.clip(t / attack, 0, 1) if attack > 0 else np.ones_like(t)
    e = sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) / decay)
    e = a * e
    if release_at is not None:
        e *= np.where(t < release_at, 1.0, np.exp(-(t - release_at) / release))
    return e


def lp(x, f, order=2):
    b, a = butter(order, min(f / (RATE / 2), 0.99), "low")
    return lfilter(b, a, x)


def hp(x, f, order=2):
    b, a = butter(order, min(f / (RATE / 2), 0.99), "high")
    return lfilter(b, a, x)


def bp(x, lo, hi, order=2):
    b, a = butter(order, [lo / (RATE / 2), min(hi / (RATE / 2), 0.99)], "band")
    return lfilter(b, a, x)


def noise(seconds, seed=0):
    return np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def tail(x, seconds=0.03):
    """A note cut at its length would click: its last `seconds` fade to zero."""
    x = np.array(x, dtype=float)
    n = min(int(seconds * RATE), x.size)
    if n:
        x[-n:] *= np.linspace(1, 0, n) ** 2
    return x


def reverb(x, mix=0.25, size=1.0, damp=0.4):
    """A small Schroeder room: four combs in parallel, two all-passes in series."""
    x = tail(x)
    out = np.zeros(x.size + int(1.2 * size * RATE))
    xx = np.concatenate([x, np.zeros(out.size - x.size)])
    for d_ms, g in [(29.7, 0.805), (37.1, 0.827), (41.1, 0.783), (43.7, 0.764)]:
        d = int(d_ms * size * RATE / 1000)
        a = np.zeros(d + 1)
        a[0], a[d] = 1, -g * (1 - damp * 0.3)
        out += lfilter([1], a, xx)
    for d_ms, g in [(5.0, 0.7), (1.7, 0.7)]:
        d = int(d_ms * RATE / 1000)
        b = np.zeros(d + 1); b[0], b[d] = -g, 1
        a = np.zeros(d + 1); a[0], a[d] = 1, -g
        out = lfilter(b, a, out)
    out = lp(out, 6000 * (1 - damp) + 1500)
    return (1 - mix) * xx + mix * out / 4


def mixdown(events, extra=0.0):
    """events: (start in seconds, array, gain); the sum, as long as the last ends + extra."""
    end = max(int(s * RATE) + x.size for s, x, g in events) + int(extra * RATE)
    out = np.zeros(end)
    for s, x, g in events:
        i = int(s * RATE)
        out[i:i + x.size] += g * tail(x)
    return out


# ── instruments ─────────────────────────────────────────────────────────────

def bell(f, d=1.6, bright=1.0):
    """A struck bell: inharmonic partials, the high ones dying first."""
    t = T(d)
    x = np.zeros_like(t)
    for r, a, dec in [(0.5, 0.35, 1.0), (1.0, 1.0, 0.8), (1.19, 0.45, 0.6), (1.56, 0.35, 0.45), (2.0, 0.5, 0.4),
                      (2.51, 0.25 * bright, 0.25), (2.66, 0.2 * bright, 0.22), (3.01, 0.18 * bright, 0.18), (4.1, 0.12 * bright, 0.12)]:
        x += a * np.sin(2 * np.pi * f * r * t) * env(t, 0.002, dec * d / 1.6)
    return x / 2.5


def chime(f, d=1.2):
    """A small bright chime (glass, ice): fewer partials, higher, a quick shimmer."""
    t = T(d)
    x = sum(a * np.sin(2 * np.pi * f * r * t) * env(t, 0.001, dec) for r, a, dec in
            [(1.0, 1.0, 0.5 * d), (2.76, 0.5, 0.18 * d), (5.4, 0.3, 0.08 * d), (8.93, 0.15, 0.04 * d)])
    return x / 1.6


def marimba(f, d=0.8):
    t = T(d)
    return (np.sin(2 * np.pi * f * t) * env(t, 0.002, 0.25 * d) + 0.35 * np.sin(2 * np.pi * 4 * f * t) * env(t, 0.001, 0.04)
            + 0.1 * np.sin(2 * np.pi * 9.9 * f * t) * env(t, 0.001, 0.015))


def pluck(f, d=1.0, bright=0.5, seed=0):
    """A plucked string (Karplus–Strong): a burst of noise in a delay line that averages itself."""
    n = int(d * RATE)
    p = max(2, int(RATE / f))
    buf = np.random.default_rng(seed).uniform(-1, 1, p)
    buf = lp(buf, 2000 + 8000 * bright)
    out = np.empty(n)
    k = 0.5 + 0.0 * bright
    for i in range(n):
        j = i % p
        out[i] = buf[j]
        buf[j] = 0.996 * (k * buf[j] + (1 - k) * buf[(j + 1) % p])
    return tail(out, 0.15) / (np.max(np.abs(out)) + 1e-9)


def koto(f, d=1.4, seed=0):
    """A koto-like pluck: a string with a small upward bend at the start."""
    t = T(d)
    bend = 1 + 0.03 * np.exp(-t / 0.05)
    ph = 2 * np.pi * np.cumsum(f * bend) / RATE
    x = sum(a * np.sin(k * ph) * env(t, 0.002, dec) for k, a, dec in [(1, 1, 0.6), (2, 0.5, 0.35), (3, 0.3, 0.2), (4, 0.2, 0.12), (5, 0.1, 0.08)])
    return x / 1.8


def brass(f, d=0.6, bright=1.0, vib=True):
    """A soft brass note: a sawtooth whose high harmonics open with the breath."""
    t = T(d)
    e = env(t, 0.05, 0.25, 0.75, release_at=d - 0.08, release=0.04)
    v = 1 + (0.006 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.15) / 0.2, 0, 1) if vib else 0)
    ph = 2 * np.pi * np.cumsum(f * v) / RATE
    x = np.zeros_like(t)
    for k in range(1, 14):
        open_k = np.exp(-k / (1.5 + 6 * bright * e))
        x += np.sin(k * ph) / k * open_k
    return x * e / 1.3


def organ(f, d=1.5):
    t = T(d)
    e = env(t, 0.08, 1e9, 1.0, release_at=d - 0.3, release=0.12)
    x = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in [(0.5, 0.4), (1, 1), (2, 0.6), (3, 0.3), (4, 0.25), (6, 0.12), (8, 0.1)])
    return x * e / 2.4


def flute(f, d=0.5, seed=0):
    t = T(d)
    e = env(t, 0.04, 1e9, 1.0, release_at=d - 0.07, release=0.04)
    v = 1 + 0.008 * np.sin(2 * np.pi * 5 * t) * np.clip((t - 0.12) / 0.2, 0, 1)
    ph = 2 * np.pi * np.cumsum(f * v) / RATE
    breath = bp(noise(d, seed), f * 0.8, f * 3) * 0.08
    return (np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.05 * np.sin(3 * ph) + breath) * e


def square(f, d=0.12, duty=0.5, decay=0.4):
    """A chip-tune note (square wave, a step envelope like an old sound chip)."""
    t = T(d)
    x = np.where((t * f) % 1 < duty, 1.0, -1.0)
    e = np.floor(env(t, 0.001, decay, 0.0) * 15) / 15
    return lp(x, 9000) * e * 0.5


def saw_sweep(f, d=0.5, f0=300, f1=6000):
    """A synth note: a sawtooth through a low-pass whose cutoff sweeps (applied in slices)."""
    t = T(d)
    x = 2 * ((t * f) % 1) - 1 + 2 * ((t * f * 1.006) % 1) - 1
    # the cutoff moves continuously: the signal filtered at 16 cutoffs, each weighted by a
    # triangle around its moment (a crossfade, no step from one cutoff to the next)
    out = np.zeros_like(x)
    n = 16
    pos = np.linspace(0, n - 1, x.size)
    for i in range(n):
        c = f0 * (f1 / f0) ** (i / (n - 1))
        w = np.clip(1 - np.abs(pos - i), 0, 1)
        out += w * lp(x, c)
    return out * env(t, 0.005, 0.35 * d, 0.3, release_at=d - 0.05, release=0.03) / 2.4


def drum(f=60, d=0.5, seed=0):
    """A low drum: a sine falling in pitch, and a bit of noise for the skin."""
    t = T(d)
    ph = 2 * np.pi * np.cumsum(f * (1 + 1.5 * np.exp(-t / 0.03))) / RATE
    return np.sin(ph) * env(t, 0.002, 0.18 * d / 0.5) + 0.3 * lp(noise(d, seed), 1200) * env(t, 0.001, 0.02)


def snare(d=0.2, seed=0):
    t = T(d)
    return 0.7 * hp(noise(d, seed), 1500) * env(t, 0.001, 0.06) + 0.4 * np.sin(2 * np.pi * 190 * t) * env(t, 0.001, 0.04)


def gong(f=110, d=3.0):
    t = T(d)
    x = sum(a * np.sin(2 * np.pi * f * r * t + 3 * np.sin(2 * np.pi * 0.7 * t) * (r > 1)) * env(t, 0.01, dec)
            for r, a, dec in [(1, 1, 1.8), (1.47, 0.6, 1.4), (2.09, 0.5, 1.0), (2.56, 0.35, 0.8), (3.37, 0.25, 0.5), (4.18, 0.15, 0.35)])
    return x / 2.2


def bubble(f, d=0.12):
    """A bubble: a short sine rising in pitch."""
    t = T(d)
    ph = 2 * np.pi * np.cumsum(f * (1 + 2.5 * t / d)) / RATE
    return np.sin(ph) * env(t, 0.003, 0.03)


def chirp(f0, f1, d, seed=0):
    t = T(d)
    ph = 2 * np.pi * np.cumsum(np.linspace(f0, f1, t.size)) / RATE
    return np.sin(ph) * np.sin(np.pi * t / d)


def shimmer(d=1.0, lo=2000, hi=9000, seed=0):
    """Sparkles: many tiny chimes at random times rising in pitch."""
    rng = np.random.default_rng(seed)
    ev = []
    for i in range(int(28 * d)):
        s = rng.uniform(0, d * 0.8)
        f = lo + (hi - lo) * (s / d) * rng.uniform(0.7, 1.0)
        ev.append((s, chime(f, 0.25), rng.uniform(0.2, 0.45)))
    return mixdown(ev)


def finish(x, peak_db=-4.0, fade_in=0.0005, fade_out=0.03):
    """No DC, no click at either end, the peak at `peak_db`."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = max(1, int(fade_in * RATE))
    x[:n] *= np.linspace(0, 1, n)
    n = int(fade_out * RATE)
    if n:
        x[-n:] *= np.linspace(1, 0, n) ** 2
    return x / (np.max(np.abs(x)) + 1e-12) * 10 ** (peak_db / 20)


# ── second generation (2026-12-04): a smoother room, modal impacts, layered thunder ──

def room(x, seconds=1.2, mix=0.25, bright=0.5, pre=0.012, seed=0):
    """A room by convolution with a synthetic impulse response: a few early reflections,
    then a dense tail of noise whose highs die faster than its lows (three bands, each with
    its own decay). Smooth, without the metallic ring of comb filters."""
    rng = np.random.default_rng(seed)
    x = tail_pad(x, 0)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    tail = np.zeros(n)
    # decays such that each band is 60 dB down by `seconds` (lows), sooner for the highs
    for lo, hi, dec in [(40, 500, seconds / 6.9), (500, 3000, seconds / 8.5), (3000, 12000, seconds / (12 - 4 * bright))]:
        band = bp(rng.standard_normal(n), lo, hi)
        tail += band * np.exp(-t / dec)
    tail *= np.clip((t - pre) / 0.02, 0, 1)
    tail *= np.where(t < 0.75 * seconds, 1.0, np.cos(np.pi / 2 * np.clip((t - 0.75 * seconds) / (0.25 * seconds), 0, 1)) ** 2)
    ir = np.zeros(n)
    for d, g in [(0.007, 0.5), (0.011, 0.4), (0.017, 0.32), (0.023, 0.25), (0.031, 0.2)]:
        ir[int(d * RATE)] += g * rng.choice([-1, 1])
    ir += tail / (np.sqrt(np.sum(tail ** 2)) + 1e-12) * 1.2
    from scipy.signal import fftconvolve
    dry = np.concatenate([x, np.zeros(n)])
    wet = np.zeros(dry.size)
    conv = fftconvolve(x, ir)[: dry.size]
    wet[: conv.size] = conv
    wet *= np.sqrt(np.sum(dry ** 2)) / (np.sqrt(np.sum(wet ** 2)) + 1e-12)
    return (1 - mix) * dry + mix * wet


def tail_pad(x, n):
    return tail(np.asarray(x, dtype=float), 0.03)


def modal(modes, d, contact, seed=0, noise_amt=0.0):
    """An object struck once: `modes` (frequency, amplitude, decay in seconds) excited by a
    contact pulse of `contact` seconds (short: hard and bright; long: soft, felt-like, its
    spectrum falling off above ~1/contact)."""
    t = T(d)
    x = np.zeros_like(t)
    rng = np.random.default_rng(seed)
    for f, a, dec in modes:
        # a half-sine pulse of width c lets frequencies above ~1/c through less
        c = contact
        resp = abs(np.sinc(2 * f * c - 0.5)) + 1e-3 if c > 0 else 1.0
        x += a * resp * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * env(t, min(c, 0.004) + 0.0002, dec)
    if noise_amt:
        nl = lp(rng.standard_normal(t.size), 1 / max(contact, 1e-4)) * env(t, 0.0002, max(contact * 2, 0.0015))
        x += noise_amt * nl
    return x


def wood_modes(f0, damping=1.0, n=10, seed=0):
    """The modes of a small wooden piece on a board: roughly the ratios of a free bar
    (1, 2.76, 5.40, 8.93 …), slightly spread, decays shorter for higher modes (wood damps
    its highs) and for more `damping` (felt under the board)."""
    rng = np.random.default_rng(seed)
    ratios = [1, 2.76, 5.40, 8.93, 13.3, 18.6, 1.48, 3.9, 7.1, 11.2][:n]
    out = []
    for i, r in enumerate(ratios):
        f = f0 * r * rng.uniform(0.985, 1.015)
        if f > 16000:
            continue
        out.append((f, (1.0 / (1 + 0.6 * i)) * rng.uniform(0.7, 1.0), 0.045 / damping / (1 + (f / 1500) ** 1.3)))
    return out


def brown(n, seed=0):
    """Brown noise (integrated white noise, high-passed so it does not drift): a rumble."""
    w = np.random.default_rng(seed).standard_normal(n)
    return hp(np.cumsum(w) / np.sqrt(n), 18)


def thunder2(d=6.0, near=0.7, seed=0):
    """Thunder in layers: the crack (bursts of bright noise at random instants over the
    first ~0.3 s, closer = stronger), the roll (low brown noise carried by a slow random
    envelope made of overlapping 'claps', each a little further and duller), and the low
    body of the sound (20–90 Hz), the whole in a large space."""
    rng = np.random.default_rng(seed)
    n = int(d * RATE)
    t = np.arange(n) / RATE
    x = np.zeros(n)
    # crack
    for k in range(int(6 + 10 * near)):
        s = abs(rng.normal(0, 0.08 + 0.15 * (1 - near)))
        if s >= d - 0.1:
            continue
        i = int(s * RATE)
        m = int(0.05 * RATE)
        burst = hp(rng.standard_normal(m), 1500 - 900 * (1 - near)) * np.exp(-np.arange(m) / RATE / rng.uniform(0.004, 0.015))
        x[i:i + m] += near * rng.uniform(0.4, 1.0) * burst[: n - i]
    # roll: overlapping claps, each later one lower and softer
    rumble = brown(n, seed + 1)
    roll_env = np.zeros(n)
    s = 0.05
    while s < d * 0.8:
        a = np.exp(-s / (d * 0.35)) * rng.uniform(0.5, 1.0)
        w = rng.uniform(0.25, 0.7)
        roll_env += a * np.exp(-((t - s - w * 0.4) / (w * 0.5)) ** 2)
        s += rng.uniform(0.15, 0.55)
    x += 2.2 * lp(rumble, 260, 4) * roll_env
    x += 1.4 * bp(brown(n, seed + 2), 25, 90) * np.convolve(roll_env, np.ones(4410) / 4410, "same")
    x *= np.clip(t / 0.003, 0, 1)
    return tail(x, 0.8)


def ensemble(inst, f, voices=3, spread=0.007, seed=0, **kw):
    """The same note played by a few players, slightly out of tune and out of time: wider
    and warmer than a single voice."""
    rng = np.random.default_rng(seed)
    ev = [(rng.uniform(0, 0.012), inst(f * (1 + rng.uniform(-spread, spread)), **kw), 1.0 / voices) for _ in range(voices)]
    return mixdown(ev)


# ── third generation (2026-12-04): voices, tubes, kalimba, strings, echoes ──

def choir(f, d=1.6, vowel="a", seed=0):
    """A sung 'aah' (or 'oh'): a buzzing source (a sawtooth with vibrato) through the
    resonances of the vowel (formants), so it sounds voiced rather than electronic."""
    t = T(d)
    rng = np.random.default_rng(seed)
    v = 1 + 0.005 * np.sin(2 * np.pi * rng.uniform(4.5, 5.5) * t + rng.uniform(0, 6)) * np.clip(t / 0.4, 0, 1)
    ph = np.cumsum(f * v) / RATE
    src = 2 * (ph % 1) - 1
    forms = {"a": [(800, 1.0, 80), (1150, 0.5, 90), (2900, 0.25, 120)], "o": [(450, 1.0, 70), (800, 0.45, 80), (2830, 0.12, 100)]}[vowel]
    x = sum(a * bp(src, fc - bw, fc + bw) for fc, a, bw in forms)
    e = env(t, 0.18, 1e9, 1.0, release_at=d - 0.35, release=0.15)
    return x * e * 2.5


def tubular(f, d=3.0):
    """A tubular bell: the partials of a struck tube (its strike note sits between them)."""
    t = T(d)
    x = sum(a * np.sin(2 * np.pi * f * r * t) * env(t, 0.001, dec * d / 3) for r, a, dec in
            [(1.0, 0.5, 1.6), (2.0, 1.0, 1.4), (3.0, 0.7, 1.0), (4.16, 0.45, 0.7), (5.43, 0.3, 0.45), (6.79, 0.15, 0.3)])
    return x / 2.2


def kalimba(f, d=1.0):
    """A thumb piano: a bright tine (its strong 6th partial dies fast) and a woody body."""
    t = T(d)
    return (np.sin(2 * np.pi * f * t) * env(t, 0.003, 0.35 * d) + 0.4 * np.sin(2 * np.pi * 5.95 * f * t) * env(t, 0.001, 0.03)
            + 0.15 * np.sin(2 * np.pi * 2.01 * f * t) * env(t, 0.002, 0.12))


def strings(f, d=2.0, seed=0):
    """A soft string section: detuned sawtooths, a slow bow attack, darkened."""
    t = T(d)
    rng = np.random.default_rng(seed)
    x = np.zeros_like(t)
    for k in range(5):
        ff = f * (1 + rng.uniform(-0.006, 0.006))
        v = 1 + 0.004 * np.sin(2 * np.pi * rng.uniform(4.5, 6) * t + rng.uniform(0, 6))
        x += 2 * ((np.cumsum(ff * v) / RATE) % 1) - 1
    return lp(x / 5, 2500) * env(t, 0.25, 1e9, 1.0, release_at=d - 0.4, release=0.18)


def echo(x, delay=0.25, feedback=0.45, n=5, damp=3000):
    """Repeats that fade and darken (a tape echo)."""
    out = np.concatenate([x, np.zeros(int(delay * n * RATE))])
    rep = np.array(x, dtype=float)
    for k in range(1, n + 1):
        rep = lp(rep, damp) * feedback
        i = int(k * delay * RATE)
        out[i:i + rep.size] += rep
    return out


def stab(notes, d=0.5, f0=6000, f1=600):
    """A synth chord whose filter closes fast: the 'stab' of dance music."""
    return mixdown([(0, saw_sweep(hz(n), d, f0, f1), 1 / len(notes)) for n in notes])


def thunder_physical(strike=500.0, d=9.0, segments=900, seed=0):
    """Thunder from the physics of a lightning channel (after Few, 1969): the channel is a
    tortuous path from the ground strike, `strike` metres away, up to the cloud (4 km);
    each short segment emits an N-wave (a sharp pressure jump and its ramp back, a few
    milliseconds long), which reaches the listener after distance / 343 s, weaker as 1/r and
    duller with distance (the air absorbs the highs). The many arrivals, clustered where the
    channel turns towards or away from the listener, make the crack of the near part and the
    long rolling rumble of the far ones."""
    rng = np.random.default_rng(seed)
    # a 3-D random walk from the strike point (x = strike, y = 0, z = 0) up to 4 km
    p = np.array([strike, 0.0, 0.0])
    pts = [p.copy()]
    direction = np.array([0.0, 0.0, 1.0])
    seg_len = 4000 / segments * 1.6
    for _ in range(segments):
        direction = direction + rng.normal(0, 0.55, 3)
        direction[2] = abs(direction[2]) * 0.6 + 0.25   # mostly upwards
        direction /= np.linalg.norm(direction)
        p = p + direction * seg_len
        pts.append(p.copy())
        if p[2] > 4000:
            break
    pts = np.array(pts)
    r = np.linalg.norm(pts, axis=1)
    t0 = (r - r.min()) / 343.0
    n = int(d * RATE)
    out = np.zeros(n)
    for ri, ti in zip(r, t0):
        i = int(ti * RATE)
        if i >= n - 10:
            continue
        tau = 0.0015 + 0.004 * rng.uniform(0.5, 1.5) * (ri / 1000) ** 0.25   # the N-wave's length
        m = max(4, int(tau * RATE))
        nw = np.linspace(1, -1, m) * rng.uniform(0.6, 1.4)                   # the N-wave
        fc = 150 + 12000 * np.exp(-ri / 700)                                  # air absorption
        pulse = lp(np.concatenate([nw, np.zeros(int(0.06 * RATE))]), min(fc, 16000), 2)
        pulse *= 300.0 / ri
        k = min(pulse.size, n - i)
        out[i:i + k] += pulse[:k]
    # the ground's echo and the long tail of the landscape
    gd = int(0.012 * RATE)
    out[gd:] += 0.5 * out[:-gd]
    return tail(out, 1.0)


# ── sound effects for the powers (2026-12-04) ──

def whoosh(d, f0, f1, width=0.6, seed=0):
    """Air rushing past: noise through a band whose centre glides from f0 to f1 (a
    crossfade over a few fixed bands, so the glide is smooth), loudest in the middle."""
    t = T(d)
    n = noise(d, seed)
    out = np.zeros_like(t)
    k = 10
    pos = np.linspace(0, k - 1, t.size)
    for i in range(k):
        fc = f0 * (f1 / f0) ** (i / (k - 1))
        w = np.clip(1 - np.abs(pos - i), 0, 1)
        out += w * bp(n, fc * (1 - width / 2), fc * (1 + width / 2))
    return out * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.5


def glide_tone(f0, f1, d, harm=0.2):
    t = T(d)
    f = f0 * (f1 / f0) ** (t / d)
    ph = 2 * np.pi * np.cumsum(f) / RATE
    return (np.sin(ph) + harm * np.sin(2 * ph)) * env(t, 0.01, 1e9, 1.0, release_at=d - 0.08, release=0.03)


def metal_hit(f=420, d=2.0, seed=0):
    """A heavy piece of metal struck (a gate, a bar): inharmonic modes ringing long."""
    rng = np.random.default_rng(seed)
    modes = [(f * r * rng.uniform(0.98, 1.02), a, dec) for r, a, dec in
             [(1, 1, 0.9), (2.32, 0.7, 0.6), (3.9, 0.5, 0.45), (5.2, 0.35, 0.3), (7.1, 0.25, 0.2), (9.6, 0.15, 0.12)]]
    t = T(d)
    x = sum(a * np.sin(2 * np.pi * ff * t + rng.uniform(0, 6)) * env(t, 0.0005, dec * d / 2) for ff, a, dec in modes)
    return x + 0.5 * hp(noise(d, seed), 2000) * env(t, 0.0003, 0.01)


def rattle(d, rate, lo, hi, seed=0, decay=0.006):
    """Many small hard things knocking (pebbles, chain links, ice): short bursts at random times."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(d * RATE))
    for _ in range(int(rate * d)):
        i = int(rng.uniform(0, d - 0.03) * RATE)
        m = int(0.03 * RATE)
        burst = bp(rng.standard_normal(m), lo, hi) * np.exp(-np.arange(m) / RATE / (decay * rng.uniform(0.5, 1.5)))
        out[i:i + m] += burst * rng.uniform(0.3, 1.0)
    return out
