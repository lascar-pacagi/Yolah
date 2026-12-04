"""
sounds.py — the app's sounds, computed by synthesis (no recording, no sample library):
each sound is a function of time (catalogue.py, with the instruments of synth.py), rendered
to a 16-bit mono WAV at 44.1 kHz in app/assets/sounds/.

    python3 sounds.py build [names]     write the WAV files (all, or the names given)
    python3 sounds.py check [names]     peak, length, the first and last samples (no click)
    python3 sounds.py plot [names]      waveform and spectrogram of each, in /tmp/sounds.png

The app plays them through App::audio (@@AUDIO in yolah_app.cpp), at a modest volume,
and only when the sound is on (the speaker button next to Français / English).

The sounds, kept few on purpose (the user's choice, 2026-12-04):
  move                     a piece put down: a small wooden piece on a felted board (one
                           sound for both sides, the user's choice)
  pass                     a side is blocked: a low "bloop"
  record                   a new best Exploit: a snare roll, a fanfare, a brass chord
  armour                   a new level of the campaign (its armour): a synth rise and a chord
  win                      a game won against an AI: a fanfare on the synth
  draw                     a drawn game: a marimba going up and back (no conclusion)
  lose                     a game lost: the falling chromatic scale of a "game over", on marimba
  thunder                  the thunder armour won: a close strike, then a long rumble
  power_quake, power_leap, power_meteors, power_swap, power_freeze, power_prison
                           the six powers (@@POWERS), each timed on its animation
The ones chosen among the candidates come from catalogue.py (CHOSEN), at the levels the
user heard there.
"""
import os
import sys
import wave

import numpy as np

RATE = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "assets", "sounds"))


SOUNDS = {}   # name → a function giving the samples; filled from catalogue.CHOSEN


def write(name, x):
    import catalogue
    x = catalogue.trim(x)
    os.makedirs(OUT, exist_ok=True)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(os.path.join(OUT, name + ".wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def chosen():
    """The sounds chosen in the catalogue, at the loudness they were heard at."""
    import catalogue
    target = {"move": -21, "pass": -22}
    return {name: (lambda f=f, n=name: catalogue.level(f(), target.get(n, -18))) for name, f in catalogue.CHOSEN.items()}


def main():
    SOUNDS.update(chosen())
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
