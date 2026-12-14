"""
fantasy.py — the pictures and drawings of the "Légendes" theme
(assets/themes/8_legendes.json), the board of the orc hordes against the
alliance of elves and dwarves (set "legendes"):

  assets/art/legendes_clair.*          light square: limestone, moss in the joints
  assets/art/legendes_sombre.*         dark square: slate with a rune that glows
  assets/art/legendes_trou.*           hole: a chasm with lava far below (idle, open)
  assets/art/legendes_cadre.*          the frame (9-grid): carved stone, gold, braziers

    cd app/tools/sprites && python3 fantasy.py
"""
import json
import math
import os
import torch
from PIL import Image
from render import DEV, F, srgb, vnoise, fbm, aces, to_srgb, gauss_blur, vec
from space import grid, noise2, save_rgb, to_rgba, write_art, bevel, stars, ASSETS, TAU


# ─── squares ────────────────────────────────────────────────────────────────
def flagstone(x, y, seed):
    """Irregular flagstones: 2 × 2 stones per square, joints, wear."""
    jx = (x * 2 + 0.08 * noise2(y * 4, x * 4, seed, 2))
    jy = (y * 2 + 0.08 * noise2(x * 4, y * 4, seed + 1, 2))
    fx, fy = jx - torch.floor(jx), jy - torch.floor(jy)
    e = torch.minimum(torch.minimum(fx, 1 - fx), torch.minimum(fy, 1 - fy))
    joint = torch.exp(-(e / 0.035) ** 2)
    stone_id = torch.floor(jx) * 3 + torch.floor(jy) * 7
    tint = 0.85 + 0.25 * torch.frac(torch.sin(stone_id * 12.9898) * 43758.5)
    return joint, tint, e


def tile_light(S=128):
    x, y = grid(S, S)
    joint, tint, e = flagstone(x, y, 1.0)
    n = noise2(x * 10, y * 10, 2.0, 5)
    c = srgb("#c9b48e")[:, None, None] * (tint * (0.8 + 0.35 * n))[None]
    moss = joint * (noise2(x * 16, y * 16, 3.0, 3) > 0.45).float()
    c = c * (1 - 0.75 * joint)[None] + srgb("#4f6a2e")[:, None, None] * (moss * 0.6)[None]
    c = c * (1 + 0.25 * (e > 0.04).float() * ((x + y) < 1).float() * 0)[None]
    c = c * (1 + bevel(x, y) * 0.6)
    return to_rgba(c, torch.ones_like(x))


def rune_mask(x, y):
    """A rune made of strokes (original, no real alphabet): a stave and three
    branches, small, in the middle of one of the four flagstones."""
    u, v = (x - 0.25) * 5, (y - 0.27) * 5
    def seg(ax, ay, bx, by, w=0.045):
        px, py = u - ax, v - ay
        dx, dy = bx - ax, by - ay
        h = ((px * dx + py * dy) / (dx * dx + dy * dy)).clamp(0, 1)
        return torch.exp(-((px - h * dx) ** 2 + (py - h * dy) ** 2) / (w * w))
    m = seg(0, -0.5, 0, 0.5) + seg(0, -0.2, 0.3, -0.45) + seg(0, 0.05, -0.3, -0.2) + seg(0, 0.3, 0.3, 0.05)
    return m.clamp(0, 1)


def tile_dark(S=128, frames=12):
    out = []
    x, y = grid(S, S)
    joint, tint, e = flagstone(x, y, 7.0)
    n = noise2(x * 10, y * 10, 9.0, 5)
    rune = rune_mask(x, y)
    for f in range(frames):
        ph = f / frames
        c = srgb("#3a3a44")[:, None, None] * (tint * (0.75 + 0.4 * n))[None]
        c = c * (1 - 0.7 * joint)[None]
        glow_k = 0.15 + 0.25 * (0.5 + 0.5 * math.sin(TAU * ph))
        engraved = rune * 0.45
        c = c * (1 - engraved)[None] + srgb("#ff9a3a")[:, None, None] * (rune * glow_k * 0.5)[None]
        c = c + srgb("#ff7a2a")[:, None, None] * gauss_blur((rune * glow_k)[None], 2.0) * 0.25
        c = c * (1 + bevel(x, y) * 0.6)
        out.append(to_rgba(c, torch.ones_like(x)))
    return out


def chasm(S=128, frames=48, opening=False):
    out = []
    x, y = grid(S, S)
    u, v = (x - 0.5) * 2, (y - 0.5) * 2
    th = torch.atan2(v, u)
    r = torch.sqrt(u * u + v * v)
    jag = 0.72 + 0.08 * noise2(torch.cos(th) * 3 + 5, torch.sin(th) * 3, 2.0, 3)
    n_frames = 10 if opening else frames
    for f in range(n_frames):
        ph = f / frames
        k = 1.0
        if opening:
            k = 1 - (1 - min(1.0, (f + 1) / n_frames)) ** 3
        R = jag * k
        inside = (r < R).float()
        depth = (r / R.clamp_min(1e-3)).clamp(0, 1)
        # The lava turns: the noise read in coordinates rotated by a full turn over the loop
        # (periodic: the last frame leads back to the first; small steps, 7.5° at 48 frames).
        # The opening uses the first frame's pattern, the one the idle loop starts from.
        a = 0.0 if opening else TAU * ph
        ur, vr = u * math.cos(a) + v * math.sin(a), -u * math.sin(a) + v * math.cos(a)
        lava = (noise2(ur * 3, vr * 3, 4.0, 4) * 1.2 - 0.2).clamp(0, 1)
        glow_k = 0.7 + 0.3 * math.sin(TAU * ph)
        c = srgb("#0a0606")[:, None, None] * torch.ones_like(x)[None]
        c = c + srgb("#ff4a10")[:, None, None] * ((1 - depth) ** 2 * lava * glow_k * 2.2)[None]
        c = c + srgb("#ffc040")[:, None, None] * ((1 - depth) ** 6 * lava * glow_k * 1.5)[None]
        # the broken lip: rock edges lit by the glow from below
        lip = torch.exp(-((r - R) / 0.06) ** 2)
        rockc = srgb("#4a3a32")[:, None, None] * (0.6 + 0.5 * noise2(x * 20, y * 20, 6.0, 3))[None]
        rockc = rockc + srgb("#ff6a20")[:, None, None] * (lip * 0.5 * glow_k)[None]
        alpha = (inside + lip * (r > R).float()).clamp(0, 1)
        c = c * inside[None] + rockc * (lip * (r >= R).float())[None]
        if opening:   # dust when the ground gives way
            dust = math.exp(-f * 0.6) * torch.exp(-r * 1.2)
            c = c + srgb("#c8b8a0")[:, None, None] * dust[None] * 1.2
            alpha = (alpha + dust * 0.9).clamp(0, 1)
        out.append(to_rgba(c, alpha))
    return out


def frame_art(S=96, frames=8):
    out = []
    x, y = grid(S, S)
    e = torch.minimum(torch.minimum(x, y), torch.minimum(1 - x, 1 - y))
    band = (e < 1 / 3).float()
    n = noise2(x * 20, y * 20, 8.0, 4)
    for f in range(frames):
        c = srgb("#6a6058")[:, None, None] * (0.65 + 0.5 * n)[None]
        # carving: two grooves and a gold inlay between them
        c = c * (1 - 0.5 * torch.exp(-((e - 0.07) / 0.012) ** 2) - 0.5 * torch.exp(-((e - 0.27) / 0.012) ** 2))[None]
        c = c + srgb("#e0b04a")[:, None, None] * (torch.exp(-((e - 0.17) / 0.01) ** 2) * 0.9)[None]
        # braziers in the corners: a stone bowl and flames that flicker
        for i, (cx, cy) in enumerate(((0.16, 0.16), (0.84, 0.16), (0.84, 0.84), (0.16, 0.84))):
            d = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            c = c * (1 - 0.5 * (d < 0.1).float())[None]
            fl = 0.7 + 0.3 * math.sin(TAU * (f / frames * 2 + i * 0.3)) + 0.2 * math.sin(TAU * (f / frames * 5 + i))
            flame = torch.exp(-(d / (0.07 * fl)) ** 2)
            c = c + srgb("#ffb040")[:, None, None] * (flame * 3.0 * fl)[None] + srgb("#ff5010")[:, None, None] * (torch.exp(-(d / 0.14) ** 2) * fl)[None]
        c = c * (1 + bevel(x, y, 0.04) * 0.6)
        out.append(to_rgba(c, band))
    return out


def theme():
    t = {
        "id": "legendes", "name": "Légendes", "pattern": "stone", "pattern strength": 0.4, "seed": 11,
        "light": "#c9b48e", "dark": "#3a3a44",
        "frame top": "#6a6058", "frame bottom": "#3a342e", "frame line": "#e0b04a",
        "coordinates": "#f2dca8", "hole": "#0a0606", "hole rim": "#4a3a32",
        "background top": "#141a33", "background bottom": "#2a1416",
        "last move": "#ffc04a55", "selection": "#ffd27a8c", "legal move": "#ffb04aaa", "hint": "#a6ff8cdc",
        "accent": "#f2b45a",
        "tile light": "legendes_clair", "tile dark": "legendes_sombre", "hole art": "legendes_trou", "frame art": "legendes_cadre",
        "background image": "legendes.jpg",
        "embers": True, "piece set": "legendes",
    }
    with open(os.path.join(ASSETS, "themes", "8_legendes.json"), "w") as f:
        json.dump(t, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["tiles", "hole", "frame", "theme"]
    if "tiles" in what:
        write_art("legendes_clair", "Légendes : dalle claire", "tile", [("idle", [tile_light()])], 128)
        write_art("legendes_sombre", "Légendes : dalle runique", "tile", [("idle", tile_dark())], 128, fps={"idle": 6})
    if "hole" in what:
        write_art("legendes_trou", "Légendes : gouffre", "hole", [("idle", chasm()), ("open", chasm(opening=True))], 128,
                  fps={"idle": 16, "open": 24}, loops={"idle": True, "open": False})
    if "frame" in what:
        write_art("legendes_cadre", "Légendes : cadre", "frame", [("idle", frame_art())], 96, fps={"idle": 8})
    if "theme" in what:
        theme()
    print("done:", ", ".join(what))
