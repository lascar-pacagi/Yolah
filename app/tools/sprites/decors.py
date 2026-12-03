"""
decors.py — the decorations of the puzzle editor ("Décor" brush), rendered like the
figurines (render.py: the same light, materials and contact shadow), as smooth
drawings: assets/art/decor_<id>.png/.json, kind "decor", one row of frames (the idle
loop: t = 1 is t = 0). The editor draws a decoration centred in a square box of
0.5 to 3 squares: each picture is square, the object centred, the background clear.

    cd app/tools/sprites && python3 decors.py build [id ...]    (all when none)
    python3 decors.py preview [id ...]                          (a contact sheet in /tmp)
    python3 decors.py json [id ...]                             (the .json files only: names, themes)

The decorations (DECORS), by theme:
  Informatique   CRT monitor, 3.5" floppy disk, network cables, server rack
  universal      tree, fir, mossy rock, giant mushroom, flowering bush, fountain, torch,
                 lantern, treasure chest, barrel, statue
  Prairie        windmill, well, scarecrow, beehive
  Légendes       castle tower, ruined column, banner, sword in the stone, brazier
  Généraux       cannon, tent, flag, palisade, sandbags
  Espace         ringed planet, satellite, asteroid, rocket, radar
  Banquise       igloo, penguin, iceberg, ice crystals
  Dinosaures     giant fern, volcano, dinosaur egg, fossil skeleton
  Laboratoire    alembic, microscope, test tubes
  Nuit / Jade    paper lantern, pagoda, bonsai, marble column, glowing crystal
  Vitraux        rose window, paper crane, paper lotus
Rendered at EXPOSURE 1.0 (the figurines: 1.25), the colours chosen darker than they look:
the studio light is strong. A still decoration has one frame.
"""
import json
import math
import os
import random
import sys

import numpy as np
import torch
from PIL import Image

from render import render, Scene, Mat, T, RX, RY, RZ, srgb, sd_box, sd_cylinder, sd_sphere, sd_capsule, sd_ellipsoid, sd_torus, sd_cone, fbm, hash3
from models import TAU, glow, sd_polyline, smoothstep, curls
from computers import rack_front, plastic

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "art")
SIZE = 256                       # pixels of a frame (the editor's largest decorations: 3 squares)
EXPOSURE = 1.0                   # a little below the figurines' 1.25: stone, wood and leaves keep their colours


# ─── Écran cathodique ───────────────────────────────────────────────────────
def crt_screen(t):
    """Green phosphor text scrolling up (20 rows per loop, the text repeating every 20
    rows: the loop joins up), scanlines, a blinking block cursor on the last line."""
    ROWS, PERIOD = 11, 20

    def pat(pl, pw, n):
        u = pl[:, 0] / 0.22 * 0.5 + 0.5                        # 0..1 across
        v = 0.5 - pl[:, 1] / 0.17 * 0.5                        # 0..1 down
        inside = ((u > 0.05) & (u < 0.95) & (v > 0.06) & (v < 0.94)).float()
        y = (v - 0.06) / 0.88 * ROWS + t * PERIOD              # rows scrolled
        row = torch.floor(y)
        frac = y - row
        col = torch.floor((u - 0.05) / 0.9 * 28)
        rid = torch.remainder(row, PERIOD)
        length = 6 + torch.floor(hash3(torch.stack([rid, rid * 1.7, rid * 2.3], 1) * 3.1) * 20)
        glyph = (hash3(torch.stack([rid * 3.7, col * 1.3, rid + col], 1)) > 0.3).float()
        ink = glyph * (col < length).float() * ((frac > 0.18) & (frac < 0.78)).float()
        ink = ink * ((torch.remainder(u * 28 * 0.9 / 0.9, 1.0) > 0.15)).float()
        last = (v > 0.06 + 0.88 * (ROWS - 1) / ROWS)
        cursor = last.float() * (col == 0).float() * (1.0 if (t * 4) % 1 < 0.5 else 0.0)
        scan = 0.78 + 0.22 * torch.sin(v * 520).abs()
        edge = smoothstep(0.0, 0.08, torch.minimum(torch.minimum(u, 1 - u), torch.minimum(v, 1 - v)))
        green = srgb("#3cff7a")
        img = (srgb("#04140a") + green * (0.08 + 1.6 * (ink + cursor).clamp(0, 1))[:, None]) * (scan * edge)[:, None] * inside[:, None]
        return {"albedo": img * 0.15 + srgb("#050805") * (1 - inside)[:, None], "emissive": img * 1.6}
    return Mat("#050805", rough=0.08, clearcoat=1.5, pattern=pat)


def crt(t):
    sc = Scene()
    beige = plastic("#d9cfb4", 0.45)
    # the stand and its swivel foot
    sc.add(sd_cylinder(0.02, 0.17, 0.015), beige, T(0, 0.02, 0.02))
    sc.add(sd_cylinder(0.05, 0.06, 0.02), beige, T(0, 0.08, 0.0))
    # the cabinet: the front case and the tube's tapered back
    sc.add(sd_box(0.3, 0.25, 0.17, 0.045), beige, T(0, 0.38, 0.05))
    sc.add(sd_box(0.24, 0.19, 0.12, 0.05), beige, T(0, 0.37, -0.17))
    sc.add(sd_box(0.17, 0.13, 0.08, 0.04), beige, T(0, 0.36, -0.3))
    for k in range(6):                                        # vents on the back
        sc.add(sd_box(0.12, 0.004, 0.02, 0.002), plastic("#8a8270", 0.6), T(0, 0.47 - k * 0.025, -0.24) * RX(-0.6))
    # the bezel, the bulging glass, the picture
    front = T(0, 0.4, 0.222)
    sc.add(sd_box(0.255, 0.2, 0.012, 0.03), plastic("#2a2824", 0.5), front)
    sc.add(sd_box(0.225, 0.172, 0.006, 0.028), crt_screen(t), front * T(0, 0, 0.012))
    # the control strip below: a power button, its green light, two knobs
    sc.add(sd_box(0.26, 0.022, 0.01, 0.006), plastic("#c9bfa4", 0.5), T(0, 0.165, 0.222))
    sc.add(sd_box(0.02, 0.012, 0.008, 0.004), plastic("#7a7464", 0.4), T(0.19, 0.165, 0.232))
    sc.add(sd_sphere(0.008), glow("#3cff7a", 6.0), T(0.23, 0.165, 0.232))
    for x in (-0.2, -0.16):
        sc.add(sd_cylinder(0.006, 0.011, 0.002), plastic("#5a5448", 0.4), T(x, 0.165, 0.232) * RX(math.pi / 2))
    return sc


# ─── Disquette ──────────────────────────────────────────────────────────────
def floppy(t):
    """A 3.5-inch disk leaning back: the dark plastic shell, the sliding metal shutter
    with its window, the label with ruled lines and a handwritten line, the
    write-protect tab; a glint crosses the shutter once a loop (out of sight at t = 0)."""
    sc = Scene()
    W, H, D = 0.3, 0.31, 0.014                                # half sizes
    disk = T(0, 0.29, 0.0) * RX(-1.05)                        # leaning back, its lower edge on the ground
    shell = Mat("#1e3a7a", rough=0.35, clearcoat=0.6,
                pattern=lambda pl, pw, n: {"albedo": srgb("#1e3a7a") * (0.92 + 0.12 * fbm(pl * 60, 2))[:, None]})
    sc.add(sd_box(W, H, D, 0.018), shell, disk)
    # the shutter (front face, top), its window showing the brown disk inside
    def shutter_pat(pl, pw, n):
        g = pl[:, 0] * 0.8 + pl[:, 1] * 1.2
        c = -0.9 + 1.8 * t                                    # the glint's centre: off the shutter at t = 0 and 1
        band = torch.exp(-((g - c) / 0.03) ** 2)
        brushed = 0.85 + 0.15 * torch.sin(pl[:, 0] * 900).abs()
        return {"albedo": srgb("#c7ccd3") * brushed[:, None], "emissive": srgb("#ffffff") * (band * 2.5)[:, None]}
    sh = disk * T(-0.04, 0.16, D + 0.002)
    sc.add(sd_box(0.16, 0.14, 0.003, 0.006), Mat("#c7ccd3", metal=1.0, rough=0.18, pattern=shutter_pat), sh)
    sc.add(sd_box(0.045, 0.09, 0.004, 0.006), Mat("#3a2616", rough=0.5), sh * T(0.03, 0.01, 0.002))
    # the label: off-white, ruled, a blue handwritten line
    def label_pat(pl, pw, n):
        rule = (torch.remainder(pl[:, 1] + 0.2, 0.035) < 0.003).float()
        hand = ((pl[:, 1] - (0.03 + 0.012 * torch.sin(pl[:, 0] * 60))).abs() < 0.006).float() * (pl[:, 0] < 0.12).float() * (pl[:, 0] > -0.16).float()
        a = srgb("#f1ede2") * (1 - 0.35 * rule)[:, None]
        a = a * (1 - hand)[:, None] + srgb("#2a46c8") * hand[:, None]
        return {"albedo": a}
    sc.add(sd_box(0.24, 0.115, 0.002, 0.01), Mat("#f1ede2", rough=0.7, pattern=label_pat), disk * T(0, -0.15, D + 0.002))
    # the write-protect tab and the index hole
    sc.add(sd_box(0.022, 0.016, 0.004, 0.004), plastic("#111316", 0.4), disk * T(0.25, -0.27, D))
    sc.add(sd_box(0.014, 0.014, 0.005, 0.003), Mat("#08090b", rough=0.6), disk * T(-0.25, -0.27, D))
    return sc


# ─── Câbles réseau ──────────────────────────────────────────────────────────
def cables(t):
    """A coil of three network cables lying on the ground, two plugs hanging out;
    pulses of data run along the cables (two per turn, a whole number per loop)."""
    sc = Scene()
    rng = random.Random(5)
    cols = ("#2a6bff", "#ffc21e", "#ff3a5a")
    for k, col in enumerate(cols):
        pts = []
        R, turns, n = 0.24 - 0.025 * k, 2.0, 90
        for i in range(n + 1):
            a = TAU * turns * i / n + k * 0.9
            r = R + 0.012 * math.sin(a * 3 + k) + 0.008 * rng.random()
            pts.append((r * math.cos(a), 0.03 + 0.022 * k + 0.012 * math.sin(a * 2 + k), r * math.sin(a)))
        # the free end, out of the coil towards the front, its plug
        a = TAU * turns + k * 0.9
        p0 = pts[-1]
        tail = [(p0[0] + 0.08 * (j / 5) * math.cos(a + 1.3) + 0.03 * j / 5, 0.03 + 0.01 * k, p0[2] + 0.18 * j / 5 + 0.02 * k) for j in range(1, 6)]
        pts += tail
        base_c = srgb(col)

        def pat(pl, pw, n, base_c=base_c, k=k):
            ang = torch.atan2(pl[:, 2], pl[:, 0])
            ph = torch.remainder(ang / TAU * 2 - t * 2 + k / 3, 1.0)
            pulse = torch.exp(-((ph - 0.5) / 0.035) ** 2) * (torch.linalg.norm(pl[:, [0, 2]], dim=1) < 0.3).float()
            return {"albedo": base_c * (0.85 + 0.15 * torch.sin(ang * 140).abs())[:, None], "emissive": srgb("#c8f4ff") * (pulse * 3.0)[:, None] + base_c * (pulse * 1.5)[:, None]}
        sc.add(sd_polyline(pts, 0.016, 0.016), Mat(col, rough=0.35, clearcoat=0.7, pattern=pat), T(0, 0, 0))
        # the RJ45 plug: a clear body, its clip, gold contacts
        e = pts[-1]
        dx, dz = e[0] - pts[-2][0], e[2] - pts[-2][2]
        yaw = math.atan2(dx, dz)
        plug = T(e[0] + 0.03 * math.sin(yaw), e[1] + 0.004, e[2] + 0.03 * math.cos(yaw)) * RY(yaw)
        sc.add(sd_box(0.02, 0.016, 0.034, 0.005), Mat("#dfe9f2", rough=0.08, clearcoat=1.5), plug)
        sc.add(sd_box(0.012, 0.003, 0.02, 0.002), plastic("#cfd8e0", 0.3), plug * T(0, 0.018, -0.006) * RX(-0.25))
        for i in range(4):
            sc.add(sd_box(0.0016, 0.003, 0.012, 0.0006), Mat("#e8b84a", metal=1.0, rough=0.2), plug * T(-0.009 + i * 0.006, -0.006, 0.02))
    return sc


# ─── Baie de serveurs ───────────────────────────────────────────────────────
def server(t):
    """A black server rack on four feet: its front full of blinking LEDs (computers.rack_
    front, idle), a perforated door frame, a blue status strip on top."""
    sc = Scene()
    rackm = Mat("#202227", metal=0.2, rough=0.6)
    H = 0.42
    sc.add(sd_box(0.17, H, 0.15, 0.01), rackm, T(0, H + 0.04, 0))
    sc.add(sd_box(0.16, H - 0.03, 0.004, 0.002), rack_front("idle", t, 3), T(0, H + 0.04, 0.152) * RX(math.pi / 2) * RX(-math.pi / 2))
    sc.add(sd_box(0.172, 0.012, 0.152, 0.004), Mat("#1c1e22", metal=0.3, rough=0.6), T(0, 2 * H + 0.05, 0))
    sc.add(sd_box(0.12, 0.004, 0.004, 0.002), glow("#3aa0ff", 3.5), T(0, 2 * H + 0.05, 0.155))
    for x in (-0.15, 0.15):                                   # the door's hinge bars
        sc.add(sd_box(0.008, H - 0.01, 0.006, 0.003), Mat("#3a3e46", metal=0.6, rough=0.3), T(x, H + 0.04, 0.154))
    for x in (-0.14, 0.14):
        for z in (-0.12, 0.12):
            sc.add(sd_cylinder(0.02, 0.014, 0.004), Mat("#15161a", rough=0.6), T(x, 0.02, z))
    return sc


# ─── Universal decorations ──────────────────────────────────────────────────
def bark(c="#6b4a2e"):
    return Mat(c, rough=0.85, pattern=lambda pl, pw, n: {"albedo": srgb(c) * (0.6 + 0.6 * fbm(pl * torch.tensor([30.0, 6.0, 30.0], device=pl.device), 3))[:, None]})


def foliage(c="#0d2a0c", c2="#2a5a18"):
    """Leaves: a dark green with lighter clumps (cell noise: tufts), lighter on top."""
    a, b = srgb(c), srgb(c2)
    def pat(pl, pw, n):
        tuft = curls(pl, 22.0)
        k = (0.55 * fbm(pl * 9, 3) + 0.6 * tuft).clamp(0, 1)
        top = n[:, 1].clamp(0, 1)
        alb = a * (1 - k)[:, None] + b * k[:, None]
        return {"albedo": alb * (0.75 + 0.35 * top)[:, None], "rough": 0.75 - 0.2 * tuft}
    return Mat(c, rough=0.7, sss=0.25, pattern=pat)


def stone(c="#47443f", moss=None):
    a = srgb(c)
    def pat(pl, pw, n):
        k = fbm(pl * 9, 4)
        cracks = smoothstep(0.46, 0.5, fbm(pl * 5 + 3, 4)) * (1 - smoothstep(0.5, 0.54, fbm(pl * 5 + 3, 4)))
        alb = a * (0.6 + 0.55 * k)[:, None] * (1 - 0.5 * cracks)[:, None]
        if moss:
            m = smoothstep(0.35, 0.75, n[:, 1] + 0.4 * (fbm(pl * 14, 3) - 0.5))
            alb = alb * (1 - m)[:, None] + srgb(moss) * (0.7 + 0.5 * k)[:, None] * m[:, None]
        return {"albedo": alb}
    return Mat(c, rough=0.8, pattern=pat)


def bumpy(f, k=0.03, s=6.0):
    return lambda q: f(q) - k * (fbm(q * s, 3) - 0.5)


def tree(t):
    """A leafy tree: a twisting trunk, three masses of leaves that sway a little."""
    sc = Scene()
    sw = 0.012 * math.sin(TAU * t)
    sc.add(sd_capsule((0, 0, 0), (0.02, 0.42, 0.0), 0.07, 0.045), bark(), T(0, 0, 0))
    sc.add(sd_capsule((0.02, 0.32, 0), (0.17, 0.5, 0.03), 0.035, 0.02), bark(), T(0, 0, 0))
    sc.add(sd_capsule((0.0, 0.3, 0), (-0.15, 0.48, -0.02), 0.03, 0.018), bark(), T(0, 0, 0))
    leaves = foliage()
    for (x, y, z, r) in ((0.0, 0.62, 0.0, 0.26), (0.19, 0.52, 0.05, 0.19), (-0.18, 0.5, -0.02, 0.18), (0.03, 0.5, 0.17, 0.17)):
        sc.add(bumpy(sd_sphere(r), 0.05, 7.0), leaves, T(x + sw * (y / 0.6), y, z), blend=0.06)
    for (x, z) in ((-0.1, 0.06), (0.08, -0.05), (0.0, 0.09)):                # roots
        sc.add(sd_capsule((0, 0.04, 0), (x * 1.6, 0.0, z * 1.6), 0.035, 0.012), bark(), T(0, 0, 0), blend=0.03)
    return sc


def fir(t):
    """A fir: a straight trunk, four tiers of dark needles, snow-free; the tip sways."""
    sc = Scene()
    sc.add(sd_cylinder(0.12, 0.035), bark("#5a3a24"), T(0, 0.12, 0))
    needles = foliage("#081f12", "#1a4a26")
    sw = 0.008 * math.sin(TAU * t)
    for k, (y, r) in enumerate(((0.26, 0.24), (0.42, 0.19), (0.56, 0.14), (0.68, 0.09))):
        sc.add(bumpy(sd_cone(0.1, r, 0.01, 0.01), 0.025, 14.0), needles, T(sw * k, y, 0))
    return sc


def rock(t):
    """A mossy boulder and a smaller stone beside it."""
    sc = Scene()
    mat = stone("#47443f", "#24401a")
    sc.add(bumpy(sd_ellipsoid(0.27, 0.2, 0.22), 0.06, 5.0), mat, T(0, 0.14, 0) * RY(0.4))
    sc.add(bumpy(sd_ellipsoid(0.11, 0.08, 0.1), 0.03, 9.0), mat, T(0.27, 0.05, 0.12) * RY(1.1))
    return sc


def mushroom(t):
    """A giant toadstool: a cream stem with its ring, a red cap with white spots; glowing
    spores rise from under the cap (each rises once a loop)."""
    sc = Scene()
    cream = Mat("#efe6d2", rough=0.6, sss=0.3)
    sc.add(sd_cone(0.2, 0.07, 0.05, 0.02), cream, T(0, 0.2, 0))
    sc.add(sd_torus(0.065, 0.015), cream, T(0, 0.3, 0))
    def cap_pat(pl, pw, n):
        spots = smoothstep(0.55, 0.62, curls(pl, 9.0)) * (pl[:, 1] > -0.02).float()
        base_ = srgb("#b0181e") * (0.8 + 0.3 * fbm(pl * 12, 2))[:, None]
        return {"albedo": base_ * (1 - spots)[:, None] + srgb("#f3ecdc") * spots[:, None]}
    cap = lambda q: torch.maximum(sd_ellipsoid(0.27, 0.17, 0.27)(q), -q[:, 1] - 0.02)
    sc.add(cap, Mat("#c8262a", rough=0.35, clearcoat=0.8, pattern=cap_pat), T(0, 0.4, 0))
    sc.add(sd_cylinder(0.01, 0.25), Mat("#e6d8bc", rough=0.8), T(0, 0.385, 0))
    for k in range(6):
        ph = (t + k / 6) % 1.0
        a = k * 2.1
        sc.add(sd_sphere(0.009 * (1 - ph) + 0.003), glow("#c8ffb0", 5.0 * (1 - ph)), T(0.22 * math.cos(a), 0.36 + 0.35 * ph, 0.22 * math.sin(a)))
    return sc


def bush(t):
    """A flowering bush; two butterflies circle over it (one turn a loop)."""
    sc = Scene()
    leaves = foliage("#0d2a0c", "#245016")
    for (x, y, z, r) in ((0, 0.16, 0, 0.2), (0.16, 0.12, 0.05, 0.14), (-0.15, 0.12, -0.03, 0.14)):
        sc.add(bumpy(sd_sphere(r), 0.04, 9.0), leaves, T(x, y, z), blend=0.05)
    rng = random.Random(3)
    for i in range(34):
        a, h = rng.uniform(0, TAU), rng.uniform(0.05, 0.33)
        r = 0.2 if h > 0.2 else 0.26
        col = ("#ff6fa8", "#ffd23c", "#ffffff", "#c86fff")[i % 4]
        sc.add(sd_sphere(0.022), Mat(col, rough=0.5, sss=0.4), T(r * math.cos(a) * 0.9, h, r * math.sin(a) * 0.8))
    for k, col in enumerate(("#ffb02e", "#5ab4ff")):
        a = TAU * (t + k * 0.5)
        flap = abs(math.sin(TAU * t * 6))
        b = T(0.28 * math.cos(a), 0.42 + 0.04 * math.sin(2 * a), 0.2 * math.sin(a)) * RY(-a)
        for s_ in (-1, 1):
            sc.add(sd_ellipsoid(0.03, 0.004, 0.022), Mat(col, rough=0.4), b * RZ(s_ * (0.2 + 1.0 * flap)) * T(s_ * 0.028, 0, 0))
        sc.add(sd_capsule((0, 0, -0.015), (0, 0, 0.015), 0.005), Mat("#2a1a10", rough=0.6), b)
    return sc


def fountain(t):
    """A stone fountain: a round basin, a column, an upper bowl spilling water; rings run
    over the basin's water (two a loop)."""
    sc = Scene()
    st = stone("#6a6458")
    basin = lambda q: torch.maximum(sd_cylinder(0.06, 0.36, 0.02)(q), -sd_cylinder(0.2, 0.32)(q - torch.tensor([0, 0.1, 0], device=q.device)))
    sc.add(basin, st, T(0, 0.06, 0))
    def water_pat(pl, pw, n):
        r = torch.linalg.norm(pl[:, [0, 2]], dim=1)
        rings = torch.exp(-((torch.remainder(r * 6 - t * 2, 1.0) - 0.5) / 0.08) ** 2)
        return {"albedo": srgb("#235a86") * (0.8 + 0.3 * rings)[:, None], "emissive": srgb("#bfe8ff") * (0.2 * rings)[:, None]}
    sc.add(sd_cylinder(0.005, 0.32), Mat("#235a86", rough=0.04, clearcoat=2.0, pattern=water_pat), T(0, 0.095, 0))
    sc.add(sd_cylinder(0.16, 0.045, 0.01), st, T(0, 0.26, 0))
    bowl = lambda q: torch.maximum(sd_ellipsoid(0.16, 0.06, 0.16)(q), q[:, 1] - 0.02)
    sc.add(bowl, st, T(0, 0.44, 0))
    def fall_pat(pl, pw, n):
        k = torch.remainder(pw[:, 1] * 12 + t * 4, 1.0)                     # streaks running down (4 a loop)
        return {"albedo": srgb("#6fb0dc"), "emissive": srgb("#d8f2ff") * (0.5 * (k < 0.25).float())[:, None]}
    water = Mat("#6fb0dc", rough=0.04, clearcoat=2.0, pattern=fall_pat)
    for k in range(8):                                                      # thin streams from the bowl's lip to the basin
        a = TAU * k / 8 + 0.2
        top = (0.16 * math.cos(a), 0.44, 0.16 * math.sin(a))
        bot = (0.26 * math.cos(a), 0.11, 0.26 * math.sin(a))
        mid = (0.215 * math.cos(a), 0.36, 0.215 * math.sin(a))
        sc.add(sd_polyline([top, mid, bot], 0.012, 0.006), water, T(0, 0, 0))
    sc.add(sd_sphere(0.03), Mat("#6fb0dc", rough=0.04, clearcoat=2.0), T(0, 0.48 + 0.01 * math.sin(TAU * 2 * t), 0))
    sc.add(sd_cylinder(0.006, 0.15), Mat("#235a86", rough=0.04, clearcoat=2.0), T(0, 0.455, 0))   # the bowl's water
    return sc


def flame(sc, xf, t, k=1.0):
    """A flickering flame at xf: tongues of fire, tapering, bending and changing height
    (whole numbers of flickers per loop), a white-hot core at their foot."""
    for i, (col, e, w, h) in enumerate((("#d8401a", 3.0, 0.03, 0.15), ("#ff8a1e", 4.5, 0.024, 0.12), ("#ffc23a", 6.0, 0.017, 0.09))):
        for j in range(3):
            a = TAU * j / 3 + i * 0.7
            fl = 1 + 0.25 * math.sin(TAU * (3 + j) * t + i + j) + 0.1 * math.sin(TAU * 7 * t + j)
            bend = 0.02 * math.sin(TAU * (2 + j) * t + a)
            top = (0.012 * math.cos(a) + bend, h * fl, 0.012 * math.sin(a))
            sc.add(sd_capsule((0.01 * math.cos(a), 0.0, 0.01 * math.sin(a)), top, w * k, 0.003 * k), glow(col, e), xf * T(0, 0.01 * k, 0) * T(0, 0, 0))
    sc.add(sd_ellipsoid(0.02 * k, 0.03 * k, 0.02 * k), glow("#fff6d8", 9.0), xf * T(0, 0.025 * k, 0))


def torch_post(t):
    """A standing torch: a wooden pole, an iron cup, a flame."""
    sc = Scene()
    sc.add(sd_cylinder(0.3, 0.022), bark("#4a3020"), T(0, 0.3, 0))
    iron = Mat("#2c2c30", metal=0.8, rough=0.4)
    sc.add(lambda q: torch.maximum(sd_cone(0.04, 0.035, 0.07)(q), -sd_cone(0.05, 0.025, 0.06)(q - torch.tensor([0, 0.02, 0], device=q.device))), iron, T(0, 0.64, 0))
    for k in range(3):
        sc.add(sd_torus(0.026, 0.006), iron, T(0, 0.15 + 0.15 * k, 0))
    flame(sc, T(0, 0.66, 0), t, 1.3)
    return sc


def lantern(t):
    """An iron lantern: a square frame, four glass panes lit from inside, a roof and a
    ring; the light flickers softly."""
    sc = Scene()
    iron = Mat("#26262a", metal=0.85, rough=0.35)
    sc.add(sd_box(0.11, 0.015, 0.11, 0.004), iron, T(0, 0.015, 0))
    for x in (-0.1, 0.1):
        for z in (-0.1, 0.1):
            sc.add(sd_box(0.01, 0.15, 0.01, 0.003), iron, T(x, 0.17, z))
    light = 1 + 0.12 * math.sin(TAU * 3 * t) + 0.06 * math.sin(TAU * 8 * t)
    sc.add(sd_box(0.092, 0.14, 0.092, 0.004), Mat("#ffd890", rough=0.1, emissive="#ffb84a", emit=1.6 * light), T(0, 0.17, 0))
    sc.add(sd_cone(0.05, 0.14, 0.02, 0.005), iron, T(0, 0.37, 0))
    sc.add(sd_torus(0.035, 0.007), iron, T(0, 0.45, 0) * RX(math.pi / 2))
    return sc


def chest(t):
    """An open treasure chest: wood and iron bands, gold coins heaped inside, gems; glints
    flare over the gold one after the other."""
    sc = Scene()
    wood = Mat("#7a4a26", rough=0.6, pattern=lambda pl, pw, n: {"albedo": srgb("#7a4a26") * (0.7 + 0.4 * torch.sin(pl[:, 1] * 120 + 4 * fbm(pl * 8, 2)).abs())[:, None]})
    iron = Mat("#3a3a40", metal=0.8, rough=0.35)
    gold_ = Mat("#f0c048", metal=1.0, rough=0.15)
    body = lambda q: torch.maximum(sd_box(0.22, 0.11, 0.15, 0.01)(q), -sd_box(0.2, 0.12, 0.13)(q - torch.tensor([0, 0.03, 0], device=q.device)))
    sc.add(body, wood, T(0, 0.11, 0))
    for x in (-0.15, 0.15):
        sc.add(sd_box(0.015, 0.112, 0.152, 0.003), iron, T(x, 0.11, 0))
    lid = T(0, 0.215, -0.15) * RX(-1.85)                     # open, leaning back on its hinge
    sc.add(sd_box(0.225, 0.016, 0.15, 0.01), wood, lid * T(0, 0.016, 0.15))
    sc.add(sd_box(0.015, 0.02, 0.152, 0.003), iron, lid * T(-0.15, 0.018, 0.15))
    sc.add(sd_box(0.015, 0.02, 0.152, 0.003), iron, lid * T(0.15, 0.018, 0.15))
    sc.add(sd_ellipsoid(0.19, 0.07, 0.12), gold_, T(0, 0.2, 0))
    rng = random.Random(9)
    for i in range(14):
        sc.add(sd_cylinder(0.004, 0.022), gold_, T(rng.uniform(-0.17, 0.17), 0.24 + rng.uniform(0, 0.03), rng.uniform(-0.09, 0.09)) * RX(rng.uniform(-0.5, 0.5)) * RZ(rng.uniform(-0.5, 0.5)))
    for x, col in ((-0.08, "#ff2a3a"), (0.06, "#2a8bff"), (0.12, "#22d36a")):
        sc.add(sd_sphere(0.022), Mat(col, rough=0.05, clearcoat=2.0, emissive=col, emit=0.6), T(x, 0.27, 0.02))
    for k in range(3):
        ph = (t * 3 + k / 3) % 1.0
        f = max(0.0, math.sin(math.pi * min(1.0, ph / 0.3))) if ph < 0.3 else 0.0
        if f > 0.05:
            c = T(-0.1 + 0.1 * k, 0.29, 0.05 - 0.04 * k)
            g = glow("#fffbe8", 9 * f)
            sc.add(sd_capsule((-0.04 * f, 0, 0), (0.04 * f, 0, 0), 0.004), g, c)
            sc.add(sd_capsule((0, -0.04 * f, 0), (0, 0.04 * f, 0), 0.004), g, c)
    return sc


def barrel(t):
    """An oak barrel: bulging staves, three iron hoops, the lid's planks."""
    sc = Scene()
    def staves(pl, pw, n):
        a = torch.atan2(pl[:, 2], pl[:, 0])
        g = (torch.remainder(a * 16 / TAU, 1.0) < 0.06).float()
        return {"albedo": srgb("#8a5a32") * (0.75 + 0.35 * fbm(pl * torch.tensor([6.0, 40.0, 6.0], device=pl.device), 2))[:, None] * (1 - 0.5 * g)[:, None]}
    body = lambda q: torch.hypot(q[:, 0], q[:, 2]) - (0.15 + 0.03 * (1 - (q[:, 1] / 0.2) ** 2).clamp_min(0))
    sc.add(lambda q: torch.maximum(body(q) * 0.9, q[:, 1].abs() - 0.2), Mat("#8a5a32", rough=0.6, pattern=staves), T(0, 0.2, 0))
    iron = Mat("#3a3a40", metal=0.8, rough=0.35)
    for y, R in ((0.04, 0.155), (0.2, 0.182), (0.36, 0.155)):
        sc.add(sd_torus(R, 0.009), iron, T(0, y, 0))
    return sc


def statue(t):
    """A marble statue of a game piece on a carved pedestal."""
    sc = Scene()
    marble = Mat("#ece8df", rough=0.25, clearcoat=0.8,
                 pattern=lambda pl, pw, n: {"albedo": srgb("#ece8df") * (0.9 + 0.12 * fbm(pl * 7, 4))[:, None] - srgb("#7a7a80") * (0.25 * smoothstep(0.48, 0.5, fbm(pl * 4 + 2, 4)))[:, None]})
    sc.add(sd_box(0.19, 0.06, 0.19, 0.02), marble, T(0, 0.06, 0))
    sc.add(sd_box(0.15, 0.09, 0.15, 0.015), marble, T(0, 0.2, 0))
    sc.add(sd_box(0.18, 0.025, 0.18, 0.01), marble, T(0, 0.31, 0))
    sc.add(sd_cylinder(0.03, 0.13, 0.02), marble, T(0, 0.36, 0))
    sc.add(sd_cone(0.12, 0.1, 0.05, 0.02), marble, T(0, 0.5, 0), blend=0.03)
    sc.add(sd_sphere(0.085), marble, T(0, 0.7, 0), blend=0.03)
    sc.add(sd_torus(0.065, 0.016), marble, T(0, 0.62, 0), blend=0.02)
    return sc


# ─── helpers: cloth, wood, iron ─────────────────────────────────────────────
def cloth(w, h, waves, t, amp=0.025, d=0.004):
    """A flag hanging from x = 0 (the pole) to x = w, height 2h, waving: a wave runs along
    it (whole waves per loop), growing away from the pole."""
    def f(q):
        x = q[:, 0].clamp(0, w)
        off = amp * (x / w) * torch.sin(TAU * (waves * x / w - t)) + 0.4 * amp * (x / w) * torch.sin(TAU * (2 * x / w - 2 * t) + 1.0)
        qq = torch.stack([q[:, 0] - w / 2, q[:, 1] + 0.3 * amp * (x / w) ** 2 * 3, q[:, 2] - off], 1)
        return sd_box(w / 2, h, d, 0.002)(qq) * 0.7
    return f


def plank(c="#5a3820"):
    return Mat(c, rough=0.65, pattern=lambda pl, pw, n: {"albedo": srgb(c) * (0.7 + 0.4 * torch.sin(pl[:, 1] * 90 + pl[:, 0] * 20 + 5 * fbm(pl * 7, 2)).abs())[:, None]})


IRON = Mat("#2a2a2e", metal=0.85, rough=0.4)


def smoke(sc, xf, t, n=5, rise=0.35, r=0.05, col="#9a9aa0"):
    """Puffs of smoke rising and growing (each once a loop)."""
    for k in range(n):
        ph = (t + k / n) % 1.0
        ss = lambda e0, e1, x: (lambda k: k * k * (3 - 2 * k))(min(1.0, max(0.0, (x - e0) / (e1 - e0))))
        a = ss(0.0, 0.15, ph) * (1 - ss(0.6, 1.0, ph))
        if a < 0.05:
            continue
        sc.add(sd_sphere(r * (0.5 + ph)), Mat(col, rough=0.95, pattern=lambda pl, pw, n_, a=a: {"albedo": srgb(col) * (0.7 + 0.4 * fbm(pl * 30, 2))[:, None]}),
               xf * T(0.03 * math.sin(k * 2.1 + ph * 3), rise * ph, 0.03 * math.cos(k * 1.7)))


# ─── Prairie ────────────────────────────────────────────────────────────────
def windmill(t):
    """A stone windmill, a conical roof, four sails turning a quarter turn a loop (the
    sails look the same after a quarter turn: the loop joins up)."""
    sc = Scene()
    sc.add(bumpy(sd_cone(0.25, 0.17, 0.12, 0.01), 0.015, 12.0), stone("#5e5648"), T(0, 0.25, 0))
    sc.add(sd_cone(0.1, 0.15, 0.01, 0.005), Mat("#6a2a1e", rough=0.6, pattern=lambda pl, pw, n: {"albedo": srgb("#6a2a1e") * (0.7 + 0.3 * (torch.remainder(pl[:, 1] * 60, 1.0) > 0.5).float())[:, None]}), T(0, 0.6, 0))
    sc.add(sd_box(0.035, 0.05, 0.01, 0.005), Mat("#2a1a10", rough=0.6), T(0, 0.12, 0.165))
    hub = T(0, 0.48, 0.16)
    sc.add(sd_cylinder(0.03, 0.025), plank(), hub * RX(math.pi / 2))
    rot = TAU / 4 * t
    for k in range(4):
        arm = hub * T(0, 0, 0.03) * RZ(rot + k * math.pi / 2)
        sc.add(sd_box(0.012, 0.2, 0.008, 0.003), plank("#5a3a20"), arm * T(0, 0.2, 0))
        sc.add(sd_box(0.045, 0.16, 0.003, 0.002), Mat("#b0a68c", rough=0.85, sss=0.3), arm * T(0.055, 0.22, 0.006))
    return sc


def well(t):
    """A stone well with a wooden roof and its winch; the bucket swings a little."""
    sc = Scene()
    ring = lambda q: torch.maximum(sd_cylinder(0.1, 0.17, 0.01)(q), -sd_cylinder(0.2, 0.12)(q))
    sc.add(bumpy(ring, 0.01, 18.0), stone("#524d45"), T(0, 0.1, 0))
    sc.add(sd_cylinder(0.004, 0.12), Mat("#0a1a2a", rough=0.05, clearcoat=2.0), T(0, 0.15, 0))
    for x in (-0.15, 0.15):
        sc.add(sd_box(0.012, 0.2, 0.012, 0.003), plank(), T(x, 0.3, 0))
    for sgn in (-1, 1):
        sc.add(sd_box(0.21, 0.008, 0.12, 0.003), plank("#5a3018"), T(0, 0.55, 0) * RX(sgn * 0.6) * T(0, 0, sgn * 0.08))
    sc.add(sd_cylinder(0.15, 0.018), plank(), T(0, 0.42, 0) * RZ(math.pi / 2))
    sw = 0.12 * math.sin(TAU * t)
    b = T(0, 0.42, 0) * RZ(sw)
    sc.add(sd_capsule((0, 0, 0), (0, -0.12, 0), 0.003), Mat("#b8a070", rough=0.8), b)
    sc.add(sd_cone(0.03, 0.03, 0.035, 0.004), plank("#7a5030"), b * T(0, -0.15, 0))
    return sc


def scarecrow(t):
    """A scarecrow: a post and a cross bar, a patched shirt, a burlap head with a
    stitched smile, a straw hat; it sways in the wind."""
    sc = Scene()
    sw = 0.05 * math.sin(TAU * t)
    sc.add(sd_box(0.015, 0.3, 0.015, 0.004), plank(), T(0, 0.3, 0))
    body = T(0, 0.3, 0) * RZ(sw) * T(0, -0.3, 0)
    sc.add(sd_box(0.23, 0.012, 0.012, 0.004), plank(), body * T(0, 0.46, 0))
    shirt = Mat("#3a5a8a", rough=0.85, pattern=lambda pl, pw, n: {"albedo": srgb("#3a5a8a") * (0.7 + 0.3 * ((torch.remainder(pl[:, 0] * 30, 1.0) < 0.5) ^ (torch.remainder(pl[:, 1] * 30, 1.0) < 0.5)).float())[:, None]})
    sc.add(sd_box(0.09, 0.11, 0.05, 0.03), shirt, body * T(0, 0.38, 0))
    sc.add(sd_box(0.2, 0.025, 0.03, 0.02), shirt, body * T(0, 0.46, 0))
    head = Mat("#b49a62", rough=0.9, pattern=lambda pl, pw, n: {"albedo": srgb("#b49a62") * (0.75 + 0.35 * (torch.sin(pl[:, 0] * 200) * torch.sin(pl[:, 1] * 200) > 0).float())[:, None]})
    sc.add(sd_sphere(0.07), head, body * T(0, 0.56, 0))
    for x in (-0.025, 0.025):
        sc.add(sd_sphere(0.009), Mat("#1a1a1a", rough=0.6), body * T(x, 0.575, 0.064))
    sc.add(sd_box(0.03, 0.003, 0.004, 0.002), Mat("#1a1a1a", rough=0.6), body * T(0, 0.535, 0.066))
    straw = Mat("#d8b45a", rough=0.8)
    sc.add(sd_cylinder(0.006, 0.12), straw, body * T(0, 0.62, 0))
    sc.add(sd_cone(0.04, 0.06, 0.03, 0.005), straw, body * T(0, 0.66, 0))
    for x in (-0.24, 0.24):
        for k in range(3):
            sc.add(sd_capsule((x, 0.46, 0), (x * 1.12, 0.43 - 0.02 * k, 0.01 * k), 0.004), straw, body)
    return sc


def beehive(t):
    """A straw skep on a stump; bees circle it (each one turn a loop)."""
    sc = Scene()
    sc.add(sd_cylinder(0.08, 0.13, 0.01), bark("#5a3a22"), T(0, 0.08, 0))
    straw = Mat("#a8803e", rough=0.85)
    for k in range(6):
        y = 0.18 + 0.045 * k
        R = 0.13 * math.cos(k / 6 * 1.3)
        sc.add(sd_torus(R, 0.024), straw, T(0, y, 0), blend=0.01)
    sc.add(sd_sphere(0.04), straw, T(0, 0.43, 0), blend=0.02)
    sc.add(sd_box(0.03, 0.02, 0.01, 0.01), Mat("#1a1206", rough=0.8), T(0, 0.19, 0.13))
    for k in range(5):
        a = TAU * (t + k / 5) * (1 if k % 2 else -1)
        r, y = 0.2 + 0.04 * k, 0.25 + 0.06 * math.sin(a * 2 + k)
        b = T(r * math.cos(a), y, r * math.sin(a))
        sc.add(sd_ellipsoid(0.012, 0.009, 0.009), Mat("#f0b020", rough=0.4, pattern=lambda pl, pw, n: {"albedo": srgb("#f0b020") * (torch.sin(pl[:, 0] * 500) > 0).float()[:, None] + srgb("#1a1206") * (torch.sin(pl[:, 0] * 500) <= 0).float()[:, None]}), b)
        sc.add(sd_ellipsoid(0.01, 0.002, 0.006), Mat("#ffffff", rough=0.2, clearcoat=1.0), b * T(0, 0.01, 0))
    return sc


# ─── Légendes ───────────────────────────────────────────────────────────────
def tower(t):
    """A round castle tower: stone courses, crenellations, a lit window, a slate roof and
    a pennant waving on top."""
    sc = Scene()
    st = stone("#5a5448")
    sc.add(bumpy(sd_cylinder(0.3, 0.15, 0.01), 0.01, 16.0), st, T(0, 0.3, 0))
    sc.add(sd_cylinder(0.03, 0.18, 0.01), st, T(0, 0.62, 0))
    for k in range(8):
        a = TAU * k / 8
        sc.add(sd_box(0.03, 0.03, 0.025, 0.005), st, T(0.165 * math.cos(a), 0.68, 0.165 * math.sin(a)) * RY(-a))
    sc.add(sd_cone(0.15, 0.17, 0.01, 0.005), Mat("#2a3448", rough=0.5), T(0, 0.82, 0))
    sc.add(sd_box(0.025, 0.045, 0.01, 0.02), Mat("#ffd27a", emissive="#ffb84a", emit=1.5 + 0.2 * math.sin(TAU * 2 * t)), T(0, 0.42, 0.148))
    sc.add(sd_box(0.03, 0.06, 0.01, 0.02), Mat("#2a1a10", rough=0.6), T(0, 0.06, 0.148))
    sc.add(sd_cylinder(0.08, 0.004), IRON, T(0, 1.02, 0))
    sc.add(cloth(0.14, 0.022, 1.5, t, 0.02), Mat("#a8202a", rough=0.7, sss=0.2), T(0.004, 1.07, 0))
    return sc


def column(t):
    """A ruined marble column: a fluted shaft broken off, a fallen drum, ivy."""
    sc = Scene()
    marble = Mat("#a09a8e", rough=0.35, pattern=lambda pl, pw, n: {"albedo": srgb("#a09a8e") * (0.75 + 0.3 * fbm(pl * 8, 3))[:, None]})
    sc.add(sd_box(0.15, 0.03, 0.15, 0.01), marble, T(0, 0.03, 0))
    flutes = lambda q: torch.hypot(q[:, 0], q[:, 2]) - 0.1 - 0.006 * torch.cos(torch.atan2(q[:, 2], q[:, 0]) * 16)
    shaft = lambda q: torch.maximum(torch.maximum(flutes(q) * 0.8, -q[:, 1]), q[:, 1] - 0.45 - 0.06 * (fbm(q * 9, 3) - 0.5) - 0.05 * q[:, 0] / 0.1)
    sc.add(shaft, marble, T(0, 0.06, 0))
    sc.add(lambda q: torch.maximum(flutes(q[:, [1, 0, 2]]) * 0.8, q[:, 0].abs() - 0.09), marble, T(0.2, 0.1, 0.18) * RY(0.6) * RZ(math.pi / 2))
    ivy = foliage("#0d2a0c", "#2a5a18")
    for k in range(9):
        a = k * 0.9
        sc.add(sd_sphere(0.03), ivy, T(0.105 * math.cos(a), 0.08 + 0.04 * k, 0.105 * math.sin(a)), blend=0.01)
    return sc


def banner(t):
    """A tall banner: a pole with a gilded finial, a long pennon waving, a gold emblem."""
    sc = Scene()
    gold_ = Mat("#e0b040", metal=1.0, rough=0.2)
    sc.add(sd_cylinder(0.4, 0.012), plank("#4a2c18"), T(0, 0.4, 0))
    sc.add(sd_cone(0.03, 0.02, 0.0, 0.002), gold_, T(0, 0.83, 0))
    sc.add(sd_box(0.12, 0.006, 0.006, 0.002), gold_, T(0.11, 0.79, 0))
    def pat(pl, pw, n):
        e = (torch.linalg.norm(torch.stack([pl[:, 0] - 0.11, pl[:, 1]], 1), dim=1) < 0.035).float()
        return {"albedo": srgb("#2a3e8a") * (1 - e)[:, None] + srgb("#e0b040") * e[:, None]}
    sc.add(cloth(0.22, 0.16, 1.0, t, 0.03), Mat("#2a3e8a", rough=0.7, sss=0.2, pattern=pat), T(0.012, 0.62, 0))
    return sc


def sword_stone(t):
    """A sword planted in a rock: a steel blade, a gold guard, a leather grip, a gem in the
    pommel; a glint runs down the blade once a loop."""
    sc = Scene()
    sc.add(bumpy(sd_ellipsoid(0.22, 0.12, 0.18), 0.04, 6.0), stone("#5a5650", "#2a4a1a"), T(0, 0.08, 0))
    def blade_pat(pl, pw, n):
        band = torch.exp(-((pl[:, 1] - (0.35 - 0.7 * t)) / 0.02) ** 2)   # off the blade (±0.2) at t = 0 and 1: the loop joins up
        return {"albedo": srgb("#d8dde4"), "emissive": srgb("#ffffff") * (2.0 * band)[:, None]}
    sc.add(sd_box(0.022, 0.2, 0.005, 0.003), Mat("#d8dde4", metal=0.6, rough=0.3, clearcoat=1.0, pattern=blade_pat), T(0, 0.33, 0) * RY(0.5))
    sc.add(sd_box(0.075, 0.012, 0.016, 0.006), Mat("#e0b040", metal=1.0, rough=0.2), T(0, 0.535, 0))
    sc.add(sd_capsule((0, 0.55, 0), (0, 0.64, 0), 0.013), Mat("#3a2014", rough=0.7), T(0, 0, 0))
    sc.add(sd_sphere(0.02), Mat("#e0b040", metal=1.0, rough=0.2), T(0, 0.66, 0))
    sc.add(sd_sphere(0.01), Mat("#c8102a", rough=0.05, clearcoat=2.0, emissive="#ff2a3a", emit=0.8), T(0, 0.66, 0.016))
    return sc


def brazier(t):
    """An iron brazier on three legs, coals glowing, a flame, embers rising."""
    sc = Scene()
    for k in range(3):
        a = TAU * k / 3
        sc.add(sd_capsule((0.04 * math.cos(a), 0.3, 0.04 * math.sin(a)), (0.15 * math.cos(a), 0.0, 0.15 * math.sin(a)), 0.012), IRON, T(0, 0, 0))
    bowl = lambda q: torch.maximum(torch.maximum(sd_sphere(0.14)(q), q[:, 1] - 0.03), -sd_sphere(0.125)(q))
    sc.add(bowl, IRON, T(0, 0.38, 0))
    sc.add(sd_cylinder(0.01, 0.115), Mat("#3a1a08", emissive="#ff5a1a", emit=1.2 + 0.3 * math.sin(TAU * 2 * t),
                                          pattern=lambda pl, pw, n: {"emissive": srgb("#ff5a1a") * (0.5 + 1.5 * fbm(pl * 30, 2))[:, None]}), T(0, 0.4, 0))
    flame(sc, T(0, 0.4, 0), t, 1.6)
    for k in range(6):
        ph = (t * 2 + k / 6) % 1.0
        sc.add(sd_sphere(0.006 * (1 - ph) + 0.002), glow("#ffb040", 6 * (1 - ph)), T(0.05 * math.sin(k * 1.9 + ph * 4), 0.5 + 0.35 * ph, 0.05 * math.cos(k * 2.3)))
    return sc


# ─── Généraux ───────────────────────────────────────────────────────────────
def cannon(t):
    """A bronze cannon on its wooden carriage with spoked wheels; a puff of smoke drifts
    from the muzzle."""
    sc = Scene()
    P = RY(1.15)                                              # seen from the side
    bronze = Mat("#9a6a2a", metal=0.9, rough=0.3)
    gun = P * T(0, 0.2, 0) * RX(-0.25)
    sc.add(sd_cone(0.22, 0.07, 0.05, 0.01), bronze, gun * RX(math.pi / 2))
    sc.add(sd_torus(0.055, 0.012), bronze, gun * T(0, 0, 0.21) * RX(math.pi / 2))
    sc.add(sd_sphere(0.03), bronze, gun * T(0, 0, -0.24))
    sc.add(sd_box(0.06, 0.04, 0.2, 0.01), plank("#5a3a20"), P * T(0, 0.12, -0.08) * RX(0.2))
    for x in (-0.12, 0.12):
        w = P * T(x, 0.12, 0.02) * RZ(math.pi / 2)
        sc.add(sd_torus(0.11, 0.014), plank("#4a2c18"), w)
        for k in range(6):
            sc.add(sd_box(0.006, 0.1, 0.006, 0.002), plank("#4a2c18"), w * RY(k * math.pi / 6) * T(0, 0, 0) * RX(math.pi / 2) * T(0, 0, 0))
        sc.add(sd_cylinder(0.025, 0.025), IRON, w)
    smoke(sc, gun * T(0, 0.02, 0.26), t, 4, 0.25, 0.03, "#7a7a80")
    return sc


def tent(t):
    """A canvas tent: a ridge, two sloping sides, the door flaps open, guy ropes and
    pegs; a pennant on the pole."""
    sc = Scene()
    canvas = Mat("#8a7a58", rough=0.85, sss=0.2, pattern=lambda pl, pw, n: {"albedo": srgb("#8a7a58") * (0.8 + 0.25 * fbm(pl * 20, 2))[:, None]})
    for s_ in (-1, 1):
        sc.add(sd_box(0.005, 0.22, 0.26, 0.003), canvas, T(s_ * 0.13, 0.17, 0) * RZ(s_ * 0.62))
    sc.add(lambda q: torch.maximum(torch.maximum(q[:, 0].abs() * 0.85 + q[:, 1] * 0.53 - 0.18, -q[:, 1]), q[:, 2].abs() - 0.255), Mat("#2a2014", rough=0.9), T(0, 0.0, 0))
    sc.add(sd_cylinder(0.25, 0.008), plank(), T(0, 0.25, 0.25))
    sc.add(cloth(0.1, 0.02, 1.5, t, 0.015), Mat("#8a1a1a", rough=0.7), T(0.004, 0.47, 0.25))
    for x in (-0.3, 0.3):
        sc.add(sd_capsule((0, 0.32, 0.25 if x > 0 else -0.25), (x, 0.0, 0.3 if x > 0 else -0.3), 0.003), Mat("#d8c89a", rough=0.9), T(0, 0, 0))
    return sc


def flag(t):
    """A flag on a tall mast: an olive flag with a gold star, waving."""
    sc = Scene()
    sc.add(sd_cylinder(0.45, 0.01), Mat("#b8bcc2", metal=0.8, rough=0.3), T(0, 0.45, 0))
    sc.add(sd_sphere(0.018), Mat("#e0b040", metal=1.0, rough=0.2), T(0, 0.92, 0))
    sc.add(sd_cylinder(0.02, 0.05), stone("#5a5650"), T(0, 0.02, 0))
    def pat(pl, pw, n):
        x, y = pl[:, 0] - 0.12, pl[:, 1]
        a = torch.atan2(y, x)
        r = torch.hypot(x, y)
        star = (r < 0.035 * (0.55 + 0.45 * torch.cos(5 * a).clamp_min(0))).float()
        return {"albedo": srgb("#3d4a2a") * (1 - star)[:, None] + srgb("#e0b040") * star[:, None]}
    sc.add(cloth(0.26, 0.08, 1.5, t, 0.03), Mat("#3d4a2a", rough=0.7, sss=0.2, pattern=pat), T(0.01, 0.8, 0))
    return sc


def palisade(t):
    """A palisade: a row of pointed logs bound by a rope."""
    sc = Scene()
    rng = random.Random(4)
    for k in range(7):
        x = -0.3 + 0.1 * k
        h = 0.3 + rng.uniform(-0.03, 0.03)
        sc.add(sd_cylinder(h / 2, 0.045, 0.005), bark("#5a3a22"), T(x, h / 2, 0))
        sc.add(sd_cone(0.05, 0.045, 0.004, 0.002), bark("#6a4a2a"), T(x, h + 0.05, 0))
    sc.add(sd_box(0.34, 0.006, 0.05, 0.004), Mat("#b89a62", rough=0.9), T(0, 0.2, 0))
    return sc


def sandbags(t):
    """Sandbags stacked in a low wall, three rows."""
    sc = Scene()
    bag = Mat("#6a5c3c", rough=0.95, pattern=lambda pl, pw, n: {"albedo": srgb("#6a5c3c") * (0.75 + 0.3 * (torch.sin(pl[:, 0] * 300) * torch.sin(pl[:, 2] * 300) > 0).float())[:, None]})
    for row in range(3):
        n = 4 - row
        for k in range(n):
            x = (k - (n - 1) / 2) * 0.15
            sc.add(sd_ellipsoid(0.08, 0.04, 0.06), bag, T(x, 0.04 + row * 0.07, 0) * RY(0.08 * (k - 1)), blend=0.005)
    return sc


# ─── Espace ─────────────────────────────────────────────────────────────────
def planet(t):
    """A banded planet with a tilted ring, turning once a loop (its storms move with it)."""
    sc = Scene()
    def pat(pl, pw, n):
        lat = pl[:, 1] / 0.2
        lon = torch.atan2(pl[:, 2], pl[:, 0]) - TAU * t
        bands = torch.sin(lat * 9 + 0.6 * torch.sin(lon * 2 + lat * 4))
        a = srgb("#a86a3a") * (0.6 + 0.4 * bands.abs())[:, None] + srgb("#e0c090") * (0.4 * (bands > 0.5).float())[:, None]
        storm = torch.exp(-(((lon.remainder(TAU) - 2.0) / 0.25) ** 2 + ((lat + 0.3) / 0.12) ** 2))
        return {"albedo": a * (1 - storm)[:, None] + srgb("#c0502a") * storm[:, None]}
    tilt = T(0, 0.3, 0) * RX(0.35) * RZ(0.25)
    sc.add(sd_sphere(0.2), Mat("#a86a3a", rough=0.6, pattern=pat), tilt)
    ring = lambda q: torch.maximum((torch.hypot(q[:, 0], q[:, 2]) - 0.3).abs() - 0.05, q[:, 1].abs() - 0.004)
    sc.add(ring, Mat("#c8b08a", rough=0.5, pattern=lambda pl, pw, n: {"albedo": srgb("#c8b08a") * (0.6 + 0.4 * torch.sin(torch.hypot(pl[:, 0], pl[:, 2]) * 160).abs())[:, None]}), tilt)
    return sc


def satellite(t):
    """A satellite: a gold-foil body, two solar wings, a dish, a blinking light."""
    sc = Scene()
    c = T(0, 0.3, 0) * RY(0.5)
    foil = Mat("#c8962a", metal=1.0, rough=0.35, pattern=lambda pl, pw, n: {"rough": 0.2 + 0.4 * fbm(pl * 40, 2)})
    sc.add(sd_box(0.07, 0.07, 0.07, 0.008), foil, c)
    panel = Mat("#1a2a6a", metal=0.4, rough=0.2, clearcoat=1.5, pattern=lambda pl, pw, n: {"albedo": srgb("#1a2a6a") * (1 - 0.5 * ((torch.remainder(pl[:, 0] * 25, 1.0) < 0.08) | (torch.remainder(pl[:, 2] * 25, 1.0) < 0.08)).float())[:, None]})
    for s_ in (-1, 1):
        sc.add(sd_box(0.01, 0.004, 0.006, 0.002), IRON, c * T(s_ * 0.085, 0, 0))
        sc.add(sd_box(0.13, 0.004, 0.07, 0.002), panel, c * T(s_ * 0.22, 0, 0))
    dish = lambda q: torch.maximum(torch.maximum(sd_sphere(0.09)(q), q[:, 1] + 0.05), -sd_sphere(0.085)(q))
    sc.add(dish, Mat("#d8dce2", metal=0.6, rough=0.3), c * T(0, 0.16, 0))
    sc.add(sd_cylinder(0.05, 0.006), IRON, c * T(0, 0.1, 0))
    blink = 1.0 if (t * 2) % 1 < 0.25 else 0.1
    sc.add(sd_sphere(0.012), glow("#ff3a2a", 7 * blink), c * T(0, -0.08, 0.05))
    return sc


def asteroid(t):
    """A cratered asteroid turning once a loop above the ground."""
    sc = Scene()
    def crater(q):
        c = curls(q, 7.0)
        return -0.03 * smoothstep(0.6, 0.9, c)
    rock_ = lambda q: sd_ellipsoid(0.22, 0.17, 0.19)(q) - 0.05 * (fbm(q * 4, 3) - 0.5) - crater(q)
    sc.add(rock_, stone("#3e3a36"), T(0, 0.3, 0) * RY(TAU * t) * RX(0.4))
    return sc


def rocket(t):
    """A rocket on its pad: a white body, red fins and nose, a porthole; smoke curls at
    its foot."""
    sc = Scene()
    white = Mat("#e8e8ec", metal=0.2, rough=0.3, clearcoat=1.0)
    red = Mat("#c0202a", metal=0.3, rough=0.3, clearcoat=1.0)
    sc.add(sd_cylinder(0.02, 0.2, 0.01), Mat("#4a4a50", metal=0.6, rough=0.5), T(0, 0.02, 0))
    sc.add(sd_cone(0.25, 0.08, 0.085, 0.01), white, T(0, 0.33, 0))
    sc.add(sd_cone(0.12, 0.085, 0.0, 0.005), red, T(0, 0.7, 0))
    for k in range(3):
        a = TAU * k / 3 + 0.3
        sc.add(sd_box(0.004, 0.08, 0.06, 0.003), red, T(0.1 * math.cos(a), 0.14, 0.1 * math.sin(a)) * RY(-a) * RX(0.0))
    sc.add(sd_cylinder(0.006, 0.03), Mat("#8ac8ff", rough=0.05, clearcoat=2.0, emissive="#4aa0ff", emit=0.4), T(0, 0.45, 0.083) * RX(math.pi / 2))
    smoke(sc, T(0, 0.06, 0), t, 5, 0.12, 0.05, "#b8b8bc")
    return sc


def radar(t):
    """A radar: a lattice mast, a dish turning once a loop, a red light on top."""
    sc = Scene()
    for k in range(4):
        a = TAU * k / 4 + 0.4
        sc.add(sd_capsule((0.1 * math.cos(a), 0, 0.1 * math.sin(a)), (0.02 * math.cos(a), 0.4, 0.02 * math.sin(a)), 0.008), IRON, T(0, 0, 0))
    for y in (0.1, 0.2, 0.3):
        sc.add(sd_torus(0.1 - y * 0.2, 0.005), IRON, T(0, y, 0))
    d = T(0, 0.45, 0) * RY(TAU * t) * RX(-0.5)
    dish = lambda q: torch.maximum(torch.maximum(sd_sphere(0.16)(q), q[:, 1] + 0.09), -sd_sphere(0.155)(q))
    sc.add(dish, Mat("#d8dce2", metal=0.5, rough=0.35), d * T(0, 0.15, 0))
    sc.add(sd_capsule((0, 0.07, 0), (0, 0.17, 0), 0.006), IRON, d)
    sc.add(sd_sphere(0.012), glow("#ff3a2a", 6.0 if (t * 2) % 1 < 0.5 else 1.0), T(0, 0.42, 0))
    return sc


# ─── Banquise ───────────────────────────────────────────────────────────────
SNOW = Mat("#d8e4ee", rough=0.6, sss=0.4, pattern=lambda pl, pw, n: {"albedo": srgb("#d8e4ee") * (0.85 + 0.15 * fbm(pl * 30, 2))[:, None]})


def igloo(t):
    """An igloo of snow blocks with its entrance tunnel."""
    sc = Scene()
    def blocks(pl, pw, n):
        el = torch.atan2(pl[:, 1], torch.hypot(pl[:, 0], pl[:, 2]))
        row = torch.floor(el / 0.26)
        az = torch.atan2(pl[:, 2], pl[:, 0]) / TAU * 12 + 0.5 * row
        joint = ((torch.remainder(el / 0.26, 1.0) < 0.06) | (torch.remainder(az, 1.0) < 0.05)).float()
        return {"albedo": srgb("#dce8f2") * (1 - 0.35 * joint)[:, None]}
    dome = lambda q: torch.maximum(sd_sphere(0.26)(q), -q[:, 1])
    sc.add(dome, Mat("#dce8f2", rough=0.55, sss=0.4, pattern=blocks), T(0, 0, 0))
    tun = lambda q: torch.maximum(torch.maximum(torch.hypot(q[:, 0], q[:, 1]) - 0.1, -q[:, 1]), q[:, 2].abs() - 0.08)
    sc.add(tun, SNOW, T(0, 0, 0.25))
    sc.add(lambda q: torch.maximum(torch.maximum(torch.hypot(q[:, 0], q[:, 1]) - 0.065, -q[:, 1]), q[:, 2].abs() - 0.09), Mat("#1a2a3a", rough=0.8), T(0, 0, 0.27))
    return sc


def penguin(t):
    """A penguin waddling on the spot (one step each side a loop)."""
    sc = Scene()
    roll = 0.12 * math.sin(TAU * t)
    b = T(0, 0.0, 0) * RZ(roll)
    black = Mat("#16181e", rough=0.4, clearcoat=0.6)
    belly = Mat("#eceff2", rough=0.45)
    sc.add(sd_ellipsoid(0.11, 0.17, 0.1), black, b * T(0, 0.2, 0))
    sc.add(sd_ellipsoid(0.085, 0.14, 0.06), belly, b * T(0, 0.19, 0.045))
    sc.add(sd_sphere(0.08), black, b * T(0, 0.38, 0.0))
    for x in (-0.03, 0.03):
        sc.add(sd_sphere(0.016), belly, b * T(x, 0.4, 0.065))
        sc.add(sd_sphere(0.008), Mat("#0a0a0a", rough=0.2, clearcoat=1.5), b * T(x, 0.4, 0.078))
    sc.add(sd_cone(0.035, 0.018, 0.004, 0.003), Mat("#f0901a", rough=0.4), b * T(0, 0.36, 0.1) * RX(math.pi / 2))
    for s_ in (-1, 1):
        sc.add(sd_ellipsoid(0.02, 0.1, 0.04), black, b * T(s_ * 0.11, 0.22, 0) * RZ(s_ * 0.3 + 0.2 * math.sin(TAU * t)))
        sc.add(sd_ellipsoid(0.035, 0.012, 0.05), Mat("#f0901a", rough=0.5), T(s_ * 0.05, 0.012, 0.04))
    return sc


def iceberg(t):
    """An iceberg of faceted ice in a pool of dark water; light glints run over it."""
    sc = Scene()
    def ice_pat(pl, pw, n):
        k = hash3(torch.round(n * 4.0))
        g = (0.5 + 0.5 * torch.sin(TAU * (t + k))) ** 8
        return {"albedo": srgb("#8ec4de") * (0.7 + 0.3 * k)[:, None], "emissive": srgb("#e8f8ff") * (0.5 * g)[:, None]}
    ice = Mat("#8ec4de", rough=0.15, sss=0.5, clearcoat=1.0, pattern=ice_pat)
    sc.add(sd_cylinder(0.005, 0.34), Mat("#12304a", rough=0.05, clearcoat=2.0), T(0, 0.005, 0))
    for (x, y, z, r, a) in ((0, 0.14, 0, 0.17, 0.0), (0.12, 0.08, 0.06, 0.1, 0.7), (-0.1, 0.06, 0.08, 0.09, 1.4), (0.02, 0.28, -0.02, 0.09, 0.4)):
        oct_ = lambda q, r=r: (q.abs() * torch.tensor([1.0, 0.6, 1.0], device=q.device)).sum(1) * 0.55 - r * 0.55
        sc.add(oct_, ice, T(x, y, z) * RY(a), blend=0.02)
    return sc


def shard(h, r):
    """A crystal: a square section turned 45° (a diamond), pointed at the top."""
    return lambda q: torch.maximum(torch.maximum((q[:, 0].abs() + q[:, 2].abs()) * 0.7 - r * 0.7, -q[:, 1]),
                                   (q[:, 0].abs() + q[:, 2].abs()) * 0.7 + (q[:, 1] - h) * 0.5)


def crystals(t):
    """A cluster of ice crystals on a snow mound, twinkling in turn."""
    sc = Scene()
    sc.add(sd_ellipsoid(0.17, 0.04, 0.15), SNOW, T(0, 0.0, 0))
    rng = random.Random(6)
    for k in range(7):
        a = TAU * k / 7 + rng.uniform(-0.3, 0.3)
        d = 0.0 if k == 0 else rng.uniform(0.05, 0.1)
        h, r = (0.3, 0.05) if k == 0 else (rng.uniform(0.12, 0.22), rng.uniform(0.025, 0.04))
        g = (0.5 + 0.5 * math.sin(TAU * (t + k / 7))) ** 6
        m = Mat("#7ab8d8", rough=0.06, clearcoat=2.0, sss=0.4, emissive="#c8f0ff", emit=0.15 + 1.2 * g)
        tilt = 0.0 if k == 0 else rng.uniform(0.25, 0.5)
        sc.add(shard(h, r), m, T(d * math.cos(a), 0.02, d * math.sin(a)) * RZ(-tilt * math.cos(a)) * RX(tilt * math.sin(a)))
    return sc


# ─── Dinosaures ─────────────────────────────────────────────────────────────
def fern(t):
    """A prehistoric fern: fronds arching out of a mound, swaying."""
    sc = Scene()
    green = foliage("#0f3a12", "#2a6a1a")
    for k in range(7):
        a = TAU * k / 7
        sw = 0.04 * math.sin(TAU * t + k)
        pts = []
        for i in range(9):
            u = i / 8
            r, y = 0.32 * u, 0.05 + 0.4 * u - 0.32 * u * u
            pts.append((r * math.cos(a) + sw * u, y, r * math.sin(a)))
        sc.add(sd_polyline(pts, 0.012, 0.004), green, T(0, 0, 0))
        for i in range(1, 8):
            x, y, z = pts[i]
            w = 0.045 * (1 - i / 9)
            sc.add(sd_ellipsoid(w, 0.004, 0.012), green, T(x, y, z) * RY(-a) * T(0, 0, 0))
    sc.add(sd_ellipsoid(0.08, 0.05, 0.08), bark("#3a2a18"), T(0, 0.02, 0))
    return sc


def volcano(t):
    """A small volcano: a craggy cone, glowing lava in the crater and down a flank, smoke."""
    sc = Scene()
    cone = lambda q: torch.maximum(sd_cone(0.17, 0.3, 0.08, 0.02)(q) - 0.02 * (fbm(q * 9, 3) - 0.5), -(sd_cone(0.2, 0.0, 0.07)(q - torch.tensor([0, 0.2, 0], device=q.device))))
    sc.add(cone, stone("#3a2e2a"), T(0, 0.17, 0))
    lava = Mat("#4a1a08", pattern=lambda pl, pw, n: {"emissive": srgb("#ff5a10") * (1.5 + 1.5 * fbm(pl * 20 + t * 0.0, 2) * (0.6 + 0.4 * math.sin(TAU * t)))[:, None]})
    sc.add(sd_cylinder(0.01, 0.065), lava, T(0, 0.3, 0))
    flow = [(0.02, 0.31, 0.06), (0.06, 0.24, 0.12), (0.08, 0.15, 0.19), (0.12, 0.05, 0.26)]
    sc.add(sd_polyline(flow, 0.022, 0.03), lava, T(0, 0, 0))
    smoke(sc, T(0, 0.34, 0), t, 5, 0.3, 0.05, "#5a5458")
    return sc


def dino_egg(t):
    """A speckled dinosaur egg in a nest of twigs; it wobbles, about to hatch."""
    sc = Scene()
    w = 0.06 * math.sin(TAU * 2 * t) * (1 if t < 0.5 else 0.5)
    egg_pat = lambda pl, pw, n: {"albedo": srgb("#c8d0a8") * (1 - 0.6 * smoothstep(0.62, 0.7, curls(pl, 16.0)))[:, None]}
    sc.add(sd_ellipsoid(0.12, 0.17, 0.12), Mat("#c8d0a8", rough=0.5, pattern=egg_pat), T(0, 0.1, 0) * RZ(w) * T(0, 0.08, 0))
    rng = random.Random(7)
    for k in range(16):
        a = rng.uniform(0, TAU)
        r = rng.uniform(0.13, 0.2)
        p0 = (r * math.cos(a), 0.03 + rng.uniform(0, 0.04), r * math.sin(a))
        p1 = (r * math.cos(a + 1.0), 0.03 + rng.uniform(0, 0.04), r * math.sin(a + 1.0))
        sc.add(sd_capsule(p0, p1, 0.01), bark("#4a3420"), T(0, 0, 0))
    return sc


def fossil(t):
    """A dinosaur skeleton lying on the ground: a skull, a spine, arched ribs."""
    sc = Scene()
    bone = Mat("#d8cba8", rough=0.6, pattern=lambda pl, pw, n: {"albedo": srgb("#d8cba8") * (0.75 + 0.3 * fbm(pl * 25, 2))[:, None]})
    spine = [(-0.32 + 0.08 * i, 0.04 + 0.02 * math.sin(i * 0.8), 0.0) for i in range(9)]
    sc.add(sd_polyline(spine, 0.018, 0.01), bone, T(0, 0, 0))
    for i in range(2, 7):
        x = spine[i][0]
        for s_ in (-1, 1):
            rib = lambda q: torch.maximum((torch.hypot(q[:, 1], q[:, 2]) - 0.09).abs() - 0.008, torch.maximum(q[:, 0].abs() - 0.01, -q[:, 1]))
            sc.add(rib, bone, T(x, 0.0, 0) * RX(s_ * 0.3))
    skull = T(0.37, 0.07, 0)
    sc.add(sd_ellipsoid(0.08, 0.05, 0.045), bone, skull)
    sc.add(sd_ellipsoid(0.012, 0.012, 0.01), Mat("#2a2418", rough=0.8), skull * T(0.01, 0.015, 0.04))
    for k in range(5):
        sc.add(sd_cone(0.01, 0.006, 0.0, 0.001), bone, skull * T(0.03 + 0.012 * k, -0.04, 0.025) * RX(math.pi))
    return sc


# ─── Laboratoire ────────────────────────────────────────────────────────────
def alembic(t):
    """An alembic: a glass flask of green liquid on a stand, bubbles rising, a burner's
    flame below, a bent tube."""
    sc = Scene()
    for k in range(3):
        a = TAU * k / 3
        sc.add(sd_capsule((0.11 * math.cos(a), 0, 0.11 * math.sin(a)), (0.09 * math.cos(a), 0.14, 0.09 * math.sin(a)), 0.007), IRON, T(0, 0, 0))
    sc.add(sd_torus(0.09, 0.006), IRON, T(0, 0.14, 0))
    flame(sc, T(0, 0.04, 0), t, 0.6)
    liquid = Mat("#2acb5a", rough=0.1, sss=0.6, emissive="#3aff7a", emit=0.5)
    sc.add(lambda q: torch.maximum(sd_sphere(0.103)(q), q[:, 1] - 0.02), liquid, T(0, 0.24, 0))
    pale = Mat("#c8dcd8", rough=0.04, clearcoat=2.0, sss=0.3)
    sc.add(lambda q: torch.maximum(torch.maximum(sd_sphere(0.105)(q), -sd_sphere(0.1)(q)), -(q[:, 1] - 0.02)), pale, T(0, 0.24, 0))   # the glass above the liquid
    sc.add(lambda q: torch.maximum(sd_capsule((0, 0.08, 0), (0, 0.17, 0), 0.03)(q).abs() - 0.004, -(q[:, 1] - 0.08)), pale, T(0, 0.24, 0))
    sc.add(sd_polyline([(0, 0.42, 0), (0.08, 0.47, 0), (0.22, 0.35, 0)], 0.008, 0.008), pale, T(0, 0, 0))
    for k in range(5):
        ph = (t * 2 + k / 5) % 1.0
        sc.add(sd_sphere(0.01 * (1 - 0.5 * ph)), Mat("#c8ffd8", rough=0.05, clearcoat=2.0, emissive="#c8ffd8", emit=0.6), T(0.04 * math.sin(k * 2.3), 0.16 + 0.1 * ph, 0.04 * math.cos(k * 1.7)))
    return sc


def microscope(t):
    """A laboratory microscope: a heavy base, a curved arm, the tube and eyepiece, the
    stage and a lit slide."""
    sc = Scene()
    body = Mat("#b8b8be", metal=0.2, rough=0.3, clearcoat=1.0)
    dark = Mat("#1c1c20", metal=0.6, rough=0.35)
    sc.add(sd_box(0.12, 0.025, 0.16, 0.02), body, T(0, 0.025, 0))
    sc.add(sd_polyline([(0, 0.05, -0.12), (0, 0.22, -0.13), (0, 0.38, -0.06)], 0.035, 0.03), body, T(0, 0, 0))
    sc.add(sd_box(0.09, 0.008, 0.08, 0.004), dark, T(0, 0.17, 0.02))
    sc.add(sd_box(0.03, 0.002, 0.015, 0.001), Mat("#ffffff", emissive="#ffffff", emit=1.2 + 0.4 * math.sin(TAU * t)), T(0, 0.18, 0.02))
    tube = T(0, 0.3, 0.0) * RX(-0.35)
    sc.add(sd_cylinder(0.1, 0.03), dark, tube)
    sc.add(sd_cylinder(0.04, 0.022), dark, tube * T(0, 0.13, 0))
    sc.add(sd_cylinder(0.03, 0.012), Mat("#b8bcc4", metal=0.9, rough=0.2), tube * T(0, -0.12, 0))
    return sc


def test_tubes(t):
    """A wooden rack of test tubes, coloured liquids glowing, bubbles in one."""
    sc = Scene()
    w = plank("#5a3820")
    sc.add(sd_box(0.22, 0.012, 0.06, 0.004), w, T(0, 0.012, 0))
    sc.add(sd_box(0.22, 0.01, 0.06, 0.004), w, T(0, 0.16, 0))
    for x in (-0.21, 0.21):
        sc.add(sd_box(0.01, 0.085, 0.06, 0.003), w, T(x, 0.09, 0))
    for k, col in enumerate(("#ff3a6a", "#3a9aff", "#ffd23a", "#3aff8a")):
        x = -0.15 + 0.1 * k
        sc.add(sd_capsule((x, 0.04, 0), (x, 0.13 + 0.02 * (k % 2), 0), 0.026), Mat(col, rough=0.1, sss=0.6, emissive=col, emit=0.7 + 0.3 * math.sin(TAU * (t + k / 4))), T(0, 0, 0))
        top = 0.13 + 0.02 * (k % 2)
        sc.add(lambda q, x=x, top=top: torch.maximum(sd_capsule((x, top, 0), (x, 0.24, 0), 0.029)(q).abs() - 0.003, -(q[:, 1] - top)), Mat("#7a8c96", rough=0.04, clearcoat=2.0, sss=0.3), T(0, 0, 0))
    return sc


# ─── Nuit / Jade / Marbre ───────────────────────────────────────────────────
def paper_lantern(t):
    """A red paper lantern hanging from a bent post, glowing, swaying a little."""
    sc = Scene()
    sc.add(sd_polyline([(-0.12, 0, 0), (-0.12, 0.62, 0), (0.0, 0.66, 0)], 0.012, 0.01), plank("#3a2414"), T(0, 0, 0))
    sw = 0.08 * math.sin(TAU * t)
    h = T(0, 0.66, 0) * RZ(sw)
    sc.add(sd_capsule((0, 0, 0), (0, -0.06, 0), 0.003), Mat("#1a1a1a", rough=0.6), h)
    ribs = lambda pl, pw, n: {"emissive": srgb("#ff4a2a") * (1.4 + 0.2 * math.sin(TAU * 3 * t) - 0.8 * (torch.sin(pl[:, 1] * 120).abs() > 0.9).float())[:, None]}
    sc.add(sd_ellipsoid(0.11, 0.13, 0.11), Mat("#c8301a", rough=0.6, sss=0.5, pattern=ribs), h * T(0, -0.2, 0))
    for y in (-0.08, -0.32):
        sc.add(sd_cylinder(0.012, 0.05), Mat("#1a1a1a", metal=0.4, rough=0.4), h * T(0, y, 0))
    sc.add(sd_capsule((0, -0.34, 0), (0, -0.42, 0), 0.008, 0.003), Mat("#e0b040", rough=0.6), h)
    return sc


def pagoda(t):
    """A three-tiered pagoda: red walls, dark curved roofs, a golden spire."""
    sc = Scene()
    red = Mat("#8a1e18", rough=0.5)
    roof = Mat("#1e2a26", rough=0.45, clearcoat=0.6)
    sc.add(sd_box(0.17, 0.02, 0.17, 0.005), stone("#5a5448"), T(0, 0.02, 0))
    y = 0.04
    for k, w in enumerate((0.12, 0.095, 0.07)):
        h = 0.08 - 0.012 * k
        sc.add(sd_box(w, h, w, 0.005), red, T(0, y + h, 0))
        y += 2 * h
        curved = lambda q, w=w: torch.maximum(sd_cone(0.035, w + 0.07, w * 0.4, 0.005)(q) - 0.012 * (torch.maximum(q[:, 0].abs(), q[:, 2].abs()) / (w + 0.07)).clamp(max=1.0) ** 3, -(q[:, 1] + 0.035))   # eaves turned up at the corners
        sc.add(curved, roof, T(0, y + 0.03, 0))
        y += 0.06
    sc.add(sd_cylinder(0.06, 0.006), Mat("#e0b040", metal=1.0, rough=0.2), T(0, y + 0.06, 0))
    for k in range(3):
        sc.add(sd_torus(0.014, 0.004), Mat("#e0b040", metal=1.0, rough=0.2), T(0, y + 0.02 + 0.03 * k, 0))
    return sc


def bonsai(t):
    """A bonsai in a glazed pot: a twisted trunk, pads of dark foliage."""
    sc = Scene()
    sc.add(lambda q: torch.maximum(sd_box(0.17, 0.05, 0.11, 0.02)(q), -sd_box(0.15, 0.06, 0.09)(q - torch.tensor([0, 0.03, 0], device=q.device))), Mat("#2a4a6a", rough=0.2, clearcoat=1.2), T(0, 0.05, 0))
    sc.add(sd_box(0.15, 0.005, 0.09, 0.003), Mat("#3a2a1a", rough=0.9), T(0, 0.085, 0))
    trunk = [(0, 0.08, 0), (0.04, 0.16, 0), (-0.03, 0.25, 0.02), (0.05, 0.33, 0)]
    sc.add(sd_polyline(trunk, 0.03, 0.012), bark("#4a3424"), T(0, 0, 0))
    sc.add(sd_polyline([(0.0, 0.22, 0.0), (-0.14, 0.27, 0.03)], 0.012, 0.006), bark("#4a3424"), T(0, 0, 0))
    leaves = foliage("#0d2a12", "#2a5a1a")
    for (x, y, z, r) in ((0.06, 0.37, 0, 0.09), (-0.15, 0.3, 0.03, 0.07), (0.12, 0.27, -0.02, 0.06)):
        sc.add(bumpy(sd_ellipsoid(r, r * 0.45, r * 0.8), 0.015, 18.0), leaves, T(x, y, z))
    return sc


def marble_column(t):
    """An intact marble column: a base, a fluted shaft, an Ionic capital with volutes."""
    sc = Scene()
    marble = Mat("#b4ae a2".replace(" ", ""), rough=0.3, clearcoat=0.6,
                 pattern=lambda pl, pw, n: {"albedo": srgb("#b4aea2") * (0.8 + 0.2 * fbm(pl * 6, 4))[:, None] - srgb("#5a5a60") * (0.3 * smoothstep(0.48, 0.5, fbm(pl * 3 + 2, 4)))[:, None]})
    sc.add(sd_box(0.14, 0.03, 0.14, 0.008), marble, T(0, 0.03, 0))
    sc.add(sd_torus(0.105, 0.02), marble, T(0, 0.075, 0))
    flutes = lambda q: torch.maximum(torch.hypot(q[:, 0], q[:, 2]) - 0.09 - 0.005 * torch.cos(torch.atan2(q[:, 2], q[:, 0]) * 18), q[:, 1].abs() - 0.3) * 0.8
    sc.add(flutes, marble, T(0, 0.38, 0))
    sc.add(sd_box(0.13, 0.025, 0.11, 0.008), marble, T(0, 0.7, 0))
    for x in (-0.12, 0.12):
        sc.add(sd_torus(0.03, 0.012), marble, T(x, 0.67, 0) * RZ(math.pi / 2) * RX(math.pi / 2))
    sc.add(sd_box(0.15, 0.015, 0.13, 0.004), marble, T(0, 0.74, 0))
    return sc


def glow_crystal(t):
    """A great violet crystal cluster on a rock, pulsing with light."""
    sc = Scene()
    sc.add(bumpy(sd_ellipsoid(0.18, 0.06, 0.15), 0.03, 8.0), stone("#3a3640"), T(0, 0.04, 0))
    pulse = 0.6 + 0.4 * math.sin(TAU * t)
    m = Mat("#8a4ae0", rough=0.06, clearcoat=2.0, sss=0.5, emissive="#b07aff", emit=0.5 + 1.2 * pulse)
    for (x, z, h, r, tx, tz) in ((0, 0, 0.34, 0.06, 0, 0), (0.08, 0.04, 0.22, 0.045, 0.35, 0.1), (-0.08, 0.03, 0.2, 0.04, -0.3, 0.2), (0.02, -0.07, 0.16, 0.035, 0.1, -0.35)):
        shard = lambda q, h=h, r=r: torch.maximum(torch.maximum((q[:, 0].abs() + q[:, 2].abs()) * 0.7 - r * 0.7, -q[:, 1]), (q[:, 0].abs() + q[:, 2].abs()) * 0.7 + (q[:, 1] - h) * 0.5)
        sc.add(shard, m, T(x, 0.05, z) * RZ(tx) * RX(tz))
    return sc


# ─── Vitraux / Origami ──────────────────────────────────────────────────────
def rose_window(t):
    """A rose window standing in a stone frame: coloured glass in petals and rings, the
    light pulsing gently."""
    sc = Scene()
    w = T(0, 0.33, 0)
    sc.add(lambda q: torch.maximum((torch.hypot(q[:, 0], q[:, 1]) - 0.27).abs() - 0.03, q[:, 2].abs() - 0.035), stone("#6a6256"), w)
    def glass_pat(pl, pw, n):
        r = torch.hypot(pl[:, 0], pl[:, 1])
        a = torch.atan2(pl[:, 1], pl[:, 0])
        petal = torch.remainder(a / TAU * 12, 1.0)
        lead = ((petal < 0.06) | ((r > 0.09) & (r < 0.1)) | ((r > 0.19) & (r < 0.2))).float()
        idx = torch.floor(a / TAU * 12) + torch.floor(r / 0.1) * 5
        cols = [srgb(c) for c in ("#d82a3a", "#2a5ad8", "#e8b82a", "#2aa85a", "#8a3ad8")]
        k = torch.remainder(idx, 5)
        c = sum(cl * (k == i).float()[:, None] for i, cl in enumerate(cols))
        glow_ = 1.2 + 0.3 * math.sin(TAU * t)
        return {"albedo": c * 0.3 * (1 - lead)[:, None] + srgb("#1a1a1a") * lead[:, None], "emissive": c * (glow_ * (1 - lead))[:, None]}
    sc.add(lambda q: torch.maximum(torch.hypot(q[:, 0], q[:, 1]) - 0.25, q[:, 2].abs() - 0.008), Mat("#808080", rough=0.1, clearcoat=1.5, pattern=glass_pat), w)
    sc.add(sd_box(0.2, 0.03, 0.08, 0.01), stone("#6a6256"), T(0, 0.03, 0))
    return sc


def paper_crane(t):
    """An origami crane: folded paper in flat facets, wings beating slowly."""
    sc = Scene()
    paper = Mat("#e8e2d4", rough=0.75, sss=0.3)
    red = Mat("#c8302a", rough=0.75, sss=0.3)
    beat = 0.25 * math.sin(TAU * t)
    b = T(0, 0.22, 0)
    def tri(a, b_, c, th=0.004):
        """A flat triangle of paper (thickness 2·th): the distance to its plane, cut by its
        three edges (each edge's half plane oriented towards the centroid)."""
        A, B, C = [torch.tensor(v, dtype=torch.float32) for v in (a, b_, c)]
        N = torch.linalg.cross(B - A, C - A)
        N = N / N.norm()
        G = (A + B + C) / 3
        edges = []
        for P0, P1 in ((A, B), (B, C), (C, A)):
            nn = torch.linalg.cross(P1 - P0, N)
            nn = nn / nn.norm()
            if float((G - P0) @ nn) > 0:
                nn = -nn
            edges.append((P0, nn))
        def f(q):
            dev = q.device
            d = ((q - A.to(dev)) @ N.to(dev)).abs() - th
            for P0, nn in edges:
                d = torch.maximum(d, (q - P0.to(dev)) @ nn.to(dev))
            return d
        return f
    sc.add(tri((-0.12, 0, 0), (0.12, 0, 0), (0, 0.08, 0)), paper, b)
    sc.add(tri((-0.12, 0, 0), (0.12, 0, 0), (0, -0.05, 0.02)), paper, b)
    sc.add(tri((0.07, 0, 0), (0.2, 0.18, 0), (0.13, 0.01, 0)), paper, b)           # the neck (its corners well apart: no sliver)
    sc.add(tri((0.2, 0.18, 0), (0.25, 0.15, 0), (0.19, 0.16, 0.01)), red, b)
    sc.add(tri((-0.08, 0, 0), (-0.22, 0.14, 0), (-0.1, 0.03, 0)), paper, b)
    for s_ in (-1, 1):
        sc.add(tri((-0.05, 0.04, 0), (0.05, 0.04, 0), (0.0, 0.04 + 0.03 * s_, s_ * 0.22)), paper, b * RX(s_ * beat))
    return sc


def paper_lotus(t):
    """An origami lotus: two rings of pointed pink petals, a yellow heart; it turns a
    little."""
    sc = Scene()
    pink = Mat("#e88aa8", rough=0.75, sss=0.4)
    pale = Mat("#f4c4d4", rough=0.75, sss=0.4)
    r = RY(0.3 * math.sin(TAU * t))
    for ring_, (n, L, tilt, m) in enumerate(((8, 0.17, 1.0, pink), (8, 0.13, 0.55, pale))):
        for k in range(n):
            a = TAU * k / n + ring_ * math.pi / n
            petal = lambda q, L=L: torch.maximum(torch.maximum(q[:, 0].abs() * 1.4 + q[:, 1] * 0.35 - L * 0.45, -q[:, 1]), q[:, 1] - L) * 0.8 if False else torch.maximum(torch.maximum(q[:, 2].abs() - 0.004, q[:, 0].abs() - 0.055 * (1 - q[:, 1] / L).clamp(0, 1) - 0.002), torch.maximum(-q[:, 1], q[:, 1] - L))
            sc.add(petal, m, r * T(0, 0.02, 0) * RY(-a) * T(0, 0, 0.03) * RX(tilt))
    sc.add(sd_cylinder(0.02, 0.04), Mat("#e8c03a", rough=0.6), r * T(0, 0.04, 0))
    sc.add(sd_cylinder(0.006, 0.2), Mat("#2a5a3a", rough=0.7), T(0, 0.006, 0))
    return sc


# id: (name, model, frames, fps, view, centre height)
DECORS = {
    "crt": ("Écran cathodique", crt, 16, 8, 1.0, 0.33),
    "floppy": ("Disquette", floppy, 16, 8, 0.95, 0.27),
    "cables": ("Câbles réseau", cables, 16, 8, 0.85, 0.08),
    "server": ("Baie de serveurs", server, 16, 8, 1.15, 0.45),
    "tree": ("Arbre", tree, 16, 8, 1.05, 0.42),
    "fir": ("Sapin", fir, 16, 8, 0.95, 0.38),
    "rock": ("Rocher moussu", rock, 1, 1, 0.8, 0.13),
    "mushroom": ("Champignon géant", mushroom, 16, 8, 0.85, 0.33),
    "bush": ("Buisson fleuri", bush, 16, 8, 0.85, 0.25),
    "fountain": ("Fontaine", fountain, 16, 8, 0.95, 0.27),
    "torch": ("Torche", torch_post, 16, 8, 0.85, 0.38),
    "lantern": ("Lanterne", lantern, 16, 8, 0.7, 0.24),
    "chest": ("Coffre au trésor", chest, 16, 8, 0.8, 0.18),
    "barrel": ("Tonneau", barrel, 1, 1, 0.65, 0.2),
    "statue": ("Statue", statue, 1, 1, 0.95, 0.4),
    "windmill": ("Moulin à vent", windmill, 16, 8, 1.1, 0.45),
    "well": ("Puits", well, 16, 8, 0.85, 0.3),
    "scarecrow": ("Épouvantail", scarecrow, 16, 8, 0.85, 0.36),
    "beehive": ("Ruche", beehive, 16, 8, 0.75, 0.25),
    "tower": ("Tour de château", tower, 16, 8, 1.2, 0.55),
    "column": ("Colonne en ruine", column, 1, 1, 0.85, 0.28),
    "banner": ("Bannière", banner, 16, 8, 0.95, 0.45),
    "sword_stone": ("Épée dans la pierre", sword_stone, 16, 8, 0.85, 0.34),
    "brazier": ("Braséro", brazier, 16, 8, 0.85, 0.42),
    "cannon": ("Canon", cannon, 16, 8, 0.85, 0.2),
    "tent": ("Tente", tent, 16, 8, 0.9, 0.22),
    "flag": ("Drapeau", flag, 16, 8, 1.05, 0.48),
    "palisade": ("Palissade", palisade, 1, 1, 0.9, 0.2),
    "sandbags": ("Sacs de sable", sandbags, 1, 1, 0.7, 0.12),
    "planet": ("Planète à anneaux", planet, 16, 8, 0.85, 0.3),
    "satellite": ("Satellite", satellite, 16, 8, 0.85, 0.32),
    "asteroid": ("Astéroïde", asteroid, 16, 8, 0.75, 0.3),
    "rocket": ("Fusée", rocket, 16, 8, 1.0, 0.4),
    "radar": ("Antenne radar", radar, 16, 8, 0.85, 0.36),
    "igloo": ("Igloo", igloo, 1, 1, 0.75, 0.13),
    "penguin": ("Pingouin", penguin, 16, 8, 0.65, 0.23),
    "iceberg": ("Iceberg", iceberg, 16, 8, 0.8, 0.17),
    "crystals": ("Cristaux de glace", crystals, 16, 8, 0.7, 0.25),
    "fern": ("Fougère géante", fern, 16, 8, 0.8, 0.2),
    "volcano": ("Volcan", volcano, 16, 8, 0.9, 0.3),
    "dino_egg": ("Œuf de dinosaure", dino_egg, 16, 8, 0.6, 0.18),
    "fossil": ("Squelette fossile", fossil, 1, 1, 0.9, 0.08),
    "alembic": ("Alambic", alembic, 16, 8, 0.7, 0.26),
    "microscope": ("Microscope", microscope, 1, 1, 0.65, 0.22),
    "test_tubes": ("Tubes à essai", test_tubes, 16, 8, 0.6, 0.14),
    "paper_lantern": ("Lampion", paper_lantern, 16, 8, 0.85, 0.36),
    "pagoda": ("Pagode", pagoda, 1, 1, 0.85, 0.36),
    "bonsai": ("Bonsaï", bonsai, 1, 1, 0.6, 0.2),
    "marble_column": ("Colonne de marbre", marble_column, 1, 1, 0.95, 0.38),
    "glow_crystal": ("Cristal lumineux", glow_crystal, 16, 8, 0.65, 0.18),
    "rose_window": ("Rosace", rose_window, 16, 8, 0.8, 0.32),
    "paper_crane": ("Grue en papier", paper_crane, 16, 8, 0.7, 0.24),
    "paper_lotus": ("Lotus en papier", paper_lotus, 16, 8, 0.55, 0.1),
}


# the theme of each decoration (the editor's decoration window filters by it)
THEMES = {
    "Informatique": "crt floppy cables server",
    "Nature": "tree fir rock mushroom bush",
    "Village": "fountain torch lantern chest barrel statue",
    "Prairie": "windmill well scarecrow beehive",
    "Légendes": "tower column banner sword_stone brazier",
    "Généraux": "cannon tent flag palisade sandbags",
    "Espace": "planet satellite asteroid rocket radar",
    "Banquise": "igloo penguin iceberg crystals",
    "Dinosaures": "fern volcano dino_egg fossil",
    "Laboratoire": "alembic microscope test_tubes",
    "Nuit et jade": "paper_lantern pagoda bonsai marble_column glow_crystal",
    "Vitraux et origami": "rose_window paper_crane paper_lotus",
}
THEME_OF = {d: th for th, ids in THEMES.items() for d in ids.split()}


def write_json(did):
    name, f, n, fps, view, cy = DECORS[did]
    j = {"name": name, "kind": "decor", "theme": THEME_OF.get(did, ""), "size": SIZE, "smooth": True, "on stone": False,
         "animations": [{"name": "idle", "fps": fps, "loop": True, "frames": n}]}
    with open(os.path.join(ART, "decor_" + did + ".json"), "w") as fo:
        json.dump(j, fo, indent=2, ensure_ascii=False)


def frames(did, size=SIZE):
    name, f, n, fps, view, cy = DECORS[did]
    return [render(f(k / n), size=size, view=view, center=(0.0, cy, 0.0), exposure=EXPOSURE) for k in range(n)]


def build(did):
    name, f, n, fps, view, cy = DECORS[did]
    imgs = frames(did)
    sheet = np.concatenate(imgs, axis=1)
    aid = "decor_" + did
    Image.fromarray(sheet).save(os.path.join(ART, aid + ".png"), optimize=True)
    write_json(did)
    # the loop joins up: the frame at t = 1 is the one at t = 0
    a0 = imgs[0].astype(float)
    a1 = render(f(1.0), size=SIZE, view=view, center=(0.0, cy, 0.0), exposure=EXPOSURE).astype(float)
    print(f"{aid}: {n} frames, loop wrap {np.abs(a1 - a0).mean():.3f}", flush=True)


if __name__ == "__main__":
    cmd, ids = (sys.argv[1] if len(sys.argv) > 1 else "build"), sys.argv[2:] or list(DECORS)
    if cmd == "preview":
        tiles = []
        for did in ids:
            name, f, n, fps, view, cy = DECORS[did]
            tiles += [render(f(k / 4), size=SIZE, view=view, center=(0.0, cy, 0.0), exposure=EXPOSURE) for k in range(4)]
        sheet = Image.new("RGBA", (SIZE * 4, SIZE * len(ids)), (40, 44, 52, 255))
        for i, im in enumerate(tiles):
            sheet.alpha_composite(Image.fromarray(im), ((i % 4) * SIZE, (i // 4) * SIZE))
        out = os.environ.get("PREVIEW", "/tmp/decors.png")
        sheet.save(out)
        print(out)
    elif cmd == "json":                               # the .json files only (names, themes), no rendering
        for did in ids:
            write_json(did)
    else:
        for did in ids:
            build(did)
