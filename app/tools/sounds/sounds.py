"""
sounds.py — the app's sounds, computed by synthesis (no recording, no sample library):
each sound is a function of time written below, rendered to a 16-bit mono WAV at 44.1 kHz
in app/assets/sounds/.

    python3 sounds.py build [names]     write the WAV files (all, or the names given)
    python3 sounds.py check [names]     peak, length, the first and last samples (no click)
    python3 sounds.py plot [names]      waveform and spectrogram of each, in /tmp/sounds.png

The app plays them through App::audio (@@AUDIO in yolah_app.cpp), at a modest volume,
and only when the sound is on (the speaker button next to Français / English).

The sounds, kept few on purpose (the user's choice, 2026-12-04):
  move_black, move_white   a piece put down on a wooden board: a short "tock", the black
                           side a little lower than the white one
"""
import os
import sys
import wave

import numpy as np

RATE = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "sounds"))


def t_axis(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def envelope(t, attack, decay):
    """A linear attack of `attack` seconds, then an exponential decay of time constant `decay`."""
    a = np.clip(t / attack, 0, 1) if attack > 0 else np.ones_like(t)
    return a * np.exp(-np.maximum(t - attack, 0) / decay)


def lowpass(x, cutoff):
    """A one-pole low-pass filter (cutoff in Hz)."""
    k = 1 - np.exp(-2 * np.pi * cutoff / RATE)
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc += k * (v - acc)
        y[i] = acc
    return y


def finish(x, peak_db=-6.0, fade_out=0.01):
    """Removes the DC offset, fades the last `fade_out` seconds to zero, scales the peak."""
    x = x - np.mean(x)
    n = int(fade_out * RATE)
    if n:
        x[-n:] *= np.linspace(1, 0, n) ** 2
    x[0] = 0.0
    return x / (np.max(np.abs(x)) + 1e-12) * 10 ** (peak_db / 20)


def tock(pitch, seed):
    """A piece put down on wood: the click of the contact (a burst of filtered noise, 3 ms),
    the board's body (a few damped modes, inharmonic like a plank's, 20 to 60 ms) and a low
    thump. `pitch` scales every frequency."""
    rng = np.random.default_rng(seed)
    t = t_axis(0.16)
    click = lowpass(rng.standard_normal(t.size), 5000 * pitch) * envelope(t, 0.0004, 0.003)
    body = np.zeros_like(t)
    for f, amp, dec in [(820, 1.0, 0.030), (1530, 0.55, 0.020), (2610, 0.30, 0.012), (3900, 0.15, 0.007)]:
        body += amp * np.sin(2 * np.pi * f * pitch * t + rng.uniform(0, 2 * np.pi)) * envelope(t, 0.0008, dec)
    thump = np.sin(2 * np.pi * 170 * pitch * t) * envelope(t, 0.002, 0.035)
    return finish(0.9 * click + 0.55 * body + 0.6 * thump, peak_db=-5)


SOUNDS = {
    "move_black": lambda: tock(0.88, 1),
    "move_white": lambda: tock(1.0, 2),
}


def write(name, x):
    os.makedirs(OUT, exist_ok=True)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(os.path.join(OUT, name + ".wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    names = sys.argv[2:] or list(SOUNDS)
    if cmd == "build":
        for n in names:
            write(n, SOUNDS[n]())
            print("wrote", os.path.join(OUT, n + ".wav"))
    elif cmd == "check":
        for n in names:
            x = SOUNDS[n]()
            print(f"{n:14s} {x.size / RATE * 1000:5.0f} ms  peak {20 * np.log10(np.max(np.abs(x))):5.1f} dBFS"
                  f"  first {x[0]:+.4f}  last {x[-1]:+.4f}  rms {20 * np.log10(np.sqrt(np.mean(x ** 2))):5.1f} dBFS")
    elif cmd == "plot":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(names), 2, figsize=(12, 2.6 * len(names)), squeeze=False)
        for i, n in enumerate(names):
            x = SOUNDS[n]()
            ax[i][0].plot(np.arange(x.size) / RATE * 1000, x, lw=0.6)
            ax[i][0].set_title(n + " (ms)")
            ax[i][1].specgram(x, NFFT=512, Fs=RATE, noverlap=448, cmap="magma")
            ax[i][1].set_ylim(0, 8000)
        fig.tight_layout()
        fig.savefig("/tmp/sounds.png", dpi=80)
        print("/tmp/sounds.png")


if __name__ == "__main__":
    main()
