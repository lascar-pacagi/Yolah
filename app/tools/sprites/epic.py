"""
epic.py — the Légendes set, second version: one character per AI, in adult
proportions (heroic.adult), from a goblin thief to an ancient dragon:

  random        Gobelin chapardeur      a hunched goblin, a rusty knife, a stolen sack
  beginner      Orque éclaireur         a lean orc, a fur mantle, a spear
  monte_carlo   Rôdeuse elfe            a hooded elf ranger drawing her longbow
  basic_minmax  Guerrier orque          black iron, a horned helm, a war axe and shield
  mcts          Troll des collines      a hunched hill troll dragging a tree-trunk club
  minmax        Guerrier nain           short and broad, a braided red beard, an iron helm, a two-headed axe
  features      Chaman orque            hides and a wolf pelt, war paint, a skull staff with green fire
  mcts_nnue     Chevalier elfe          silver plate, a blue cloak, a winged helm, a long sword
  nnue193       Seigneur de guerre orque  spiked black armour, a red cloak, a great axe
  dev           Troll de guerre         a giant troll in bolted plates, a rune maul
  resnet        Archimage elfe          white and gold robes, levitating, a staff of light, runes
  alphazero     Dragon ancien           wings spread, horns, fire in the throat

The human is never part of a set: always the user's own figurine.
"""
import math
import torch
from render import Scene, Mat, T, RX, RY, RZ, srgb, sd_sphere, sd_ellipsoid, sd_box, sd_capsule, sd_cylinder, \
    sd_torus, sd_cone, sd_plane_cut, fbm, vec
from models import base, BASE_TOP, TAU, wave, glow, gold
from legends import leather, cloth, iron, silver, wood, skin, base_pose, held
from heroic import adult, chain, bezier, membrane_wing, scales, HEAD


def fur(c):
    return Mat(c, rough=0.95, pattern=lambda pl, pw, n: {"albedo": srgb(c) * (0.6 + 0.6 * fbm(pl * 140, 2))[:, None]})


def warty(c):
    return Mat(c, rough=0.8, sss=0.15, pattern=lambda pl, pw, n: {
        "albedo": srgb(c) * (0.7 + 0.45 * fbm(pl * 35, 4))[:, None] * (1 - 0.25 * (fbm(pl * 90, 2) > 0.62).float())[:, None]})


def rust(c="#5a4a40"):
    return Mat(c, metal=0.7, rough=0.6, pattern=lambda pl, pw, n: {
        "albedo": torch.where((fbm(pl * 30, 3) > 0.64)[:, None], srgb("#5a3424").expand_as(pl), srgb(c).expand_as(pl)),
        "rough": 0.5 + 0.4 * fbm(pl * 50, 2)})


# ─── faces ──────────────────────────────────────────────────────────────────
def orc_face(sc, x, r, sk, anim, eye="#ff5a1a", tusk=1.0):
    """An orc's head: a low skull, a heavy brow ridge over deep sockets with glowing
    eyes, a wide flat nose, a jutting jaw with tusks pointing up, long ears."""
    roar = anim in ("win", "blocked")
    r = r * 1.15                                                      # a bigger head: the face reads on the board
    sc.add(sd_ellipsoid(r * 0.95, r * 0.88, r * 1.0), sk, x * T(0, r * 0.05, -r * 0.05))                       # the skull
    sc.add(sd_ellipsoid(r * 1.0, r * 0.55, r * 0.78), sk, x * T(0, -r * 0.5, r * 0.28), blend=r * 0.25)        # the jaw, jutting
    sc.add(sd_capsule((-r * 0.6, 0, 0), (r * 0.6, 0, 0), r * 0.17), sk, x * T(0, r * 0.22, r * 0.78), blend=r * 0.12)   # brow ridge
    for sgn in (-1, 1):
        sc.add(sd_sphere(r * 0.17), sk, x * T(r * 0.32 * sgn, r * 0.03, r * 0.92), op="sub", blend=r * 0.05)   # the socket
        sc.add(sd_sphere(r * 0.095), glow(eye, 5.0 if roar else 3.5), x * T(r * 0.32 * sgn, r * 0.04, r * 0.8))
        # tusks from the lower jaw, pointing up past the upper lip
        sc.add(sd_cone(r * 0.38 * tusk, r * 0.095 * tusk, r * 0.014, 0.003), Mat("#e8dcc0", rough=0.4),
               x * T(r * 0.36 * sgn, -r * 0.62, r * 0.9) * RZ(0.12 * sgn) * RX(-0.2) * T(0, r * 0.16 * tusk, 0))
        # long pointed ears, swept back
        sc.add(sd_cone(r * 0.42, r * 0.15, r * 0.015, 0.006), sk, x * T(r * 0.92 * sgn, r * 0.08, -r * 0.05) * RZ(-1.35 * sgn) * RX(0.45) * T(0, r * 0.36, 0))
        sc.add(sd_sphere(r * 0.05), Mat("#1a1210", rough=0.6), x * T(r * 0.09 * sgn, -r * 0.2, r * 1.12), op="sub", blend=r * 0.02)   # nostrils
    sc.add(sd_ellipsoid(r * 0.28, r * 0.2, r * 0.2), sk, x * T(0, -r * 0.12, r * 1.0), blend=r * 0.08)          # a wide flat nose
    if roar:
        sc.add(sd_ellipsoid(r * 0.45, r * 0.18, r * 0.3), Mat("#2a0808", rough=0.6), x * T(0, -r * 0.5, r * 0.85))
    else:     # the mouth: a hard line, its corners down
        sc.add(sd_capsule((-r * 0.42, -r * 0.5, r * 1.02), (0, -r * 0.46, r * 1.06), r * 0.025), Mat("#1e1410", rough=0.7), x)
        sc.add(sd_capsule((0, -r * 0.46, r * 1.06), (r * 0.42, -r * 0.5, r * 1.02), r * 0.025), Mat("#1e1410", rough=0.7), x)


def elf_face(sc, x, r, sk, hair_c, eye="#6ad8a8", hair="long", anim="idle"):
    sc.add(sd_ellipsoid(r * 0.86, r * 1.05, r * 0.95), sk, x)
    sc.add(sd_ellipsoid(r * 0.55, r * 0.5, r * 0.6), sk, x * T(0, -r * 0.48, r * 0.26), blend=r * 0.25)    # a narrow chin
    sc.add(sd_capsule((0, r * 0.12, 0), (0, -r * 0.15, r * 0.08), r * 0.08, r * 0.1), sk, x * T(0, -r * 0.05, r * 0.9), blend=r * 0.05)
    hm = Mat(hair_c, rough=0.35, clearcoat=0.5)
    for sgn in (-1, 1):
        sc.add(sd_ellipsoid(r * 0.17, r * 0.065, r * 0.05), Mat("#16141c", rough=0.3), x * T(r * 0.32 * sgn, r * 0.08, r * 0.83) * RZ(0.15 * sgn))
        sc.add(sd_sphere(r * 0.055), glow(eye, 2.0), x * T(r * 0.32 * sgn, r * 0.08, r * 0.87))
        sc.add(sd_capsule((-r * 0.15, 0, 0), (r * 0.15, 0, 0), r * 0.03), hm, x * T(r * 0.32 * sgn, r * 0.24, r * 0.82) * RZ(-0.25 * sgn))
        sc.add(sd_cone(r * 0.6, r * 0.13, r * 0.01, 0.005), sk, x * T(r * 0.82 * sgn, r * 0.1, -r * 0.05) * RZ(-1.15 * sgn) * RX(0.55) * T(0, r * 0.5, 0))
    if hair:
        sc.add(sd_plane_cut(sd_ellipsoid(r * 0.95, r * 1.12, r * 1.04), (0, -0.35, 1), r * 0.3), hm, x * T(0, r * 0.08, -r * 0.04))
        if hair == "long":
            sc.add(sd_ellipsoid(r * 0.85, r * 1.7, r * 0.42), hm, x * T(0, -r * 1.0, -r * 0.6) * RX(0.15))


def troll_face(sc, x, r, sk, anim, eye="#ffb02a"):
    sc.add(sd_ellipsoid(r * 1.05, r * 0.85, r * 1.0), sk, x)
    sc.add(sd_ellipsoid(r * 1.15, r * 0.7, r * 1.0), sk, x * T(0, -r * 0.62, r * 0.25), blend=r * 0.35)    # an underbite
    sc.add(sd_ellipsoid(r * 1.0, r * 0.25, r * 0.4), sk, x * T(0, r * 0.25, r * 0.7), blend=r * 0.2)
    sc.add(sd_capsule((0, 0, 0), (0, -r * 0.45, r * 0.25), r * 0.2, r * 0.26), sk, x * T(0, r * 0.05, r * 0.95), blend=r * 0.1)   # a long nose
    for sgn in (-1, 1):
        sc.add(sd_sphere(r * 0.09), glow(eye, 2.5), x * T(r * 0.33 * sgn, r * 0.08, r * 0.86))
        sc.add(sd_cone(r * 0.32, r * 0.12, r * 0.02, 0.005), Mat("#d8ccaa", rough=0.5), x * T(r * 0.55 * sgn, -r * 0.62, r * 0.95) * RZ(-0.3 * sgn) * T(0, r * 0.25, 0))
        sc.add(sd_ellipsoid(r * 0.15, r * 0.3, r * 0.08), sk, x * T(r * 1.05 * sgn, -r * 0.05, -r * 0.05) * RZ(0.5 * sgn))
    for k, (px, py, pz) in enumerate(((0.5, 0.5, 0.6), (-0.6, 0.35, 0.65), (0.2, -0.3, 1.05), (-0.7, -0.45, 0.8))):
        sc.add(sd_sphere(r * 0.08), sk, x * T(r * px, r * py, r * pz), blend=r * 0.04)
    if anim in ("win", "blocked"):
        sc.add(sd_ellipsoid(r * 0.6, r * 0.25, r * 0.3), Mat("#2a0e0a", rough=0.6), x * T(0, -r * 0.62, r * 0.98))


def goblin_face(sc, x, r, sk, anim):
    sc.add(sd_ellipsoid(r, r * 0.92, r * 0.95), sk, x)
    sc.add(sd_ellipsoid(r * 0.7, r * 0.45, r * 0.7), sk, x * T(0, -r * 0.48, r * 0.3), blend=r * 0.3)
    sc.add(sd_capsule((0, 0, 0), (0, -r * 0.35, r * 0.45), r * 0.16, r * 0.07), sk, x * T(0, r * 0.05, r * 0.9), blend=r * 0.06)   # a hooked nose
    for sgn in (-1, 1):
        sc.add(sd_ellipsoid(r * 0.15, r * 0.1, r * 0.06), glow("#ffd42a", 3.0), x * T(r * 0.36 * sgn, r * 0.12, r * 0.84) * RZ(-0.35 * sgn))
        sc.add(sd_capsule((-r * 0.2, 0, 0), (r * 0.2, 0, 0), r * 0.05), sk, x * T(r * 0.36 * sgn, r * 0.28, r * 0.8) * RZ(-0.5 * sgn), blend=r * 0.05)
        sc.add(sd_cone(r * 1.0, r * 0.3, r * 0.02, 0.01), sk, x * T(r * 0.9 * sgn, r * 0.15, -r * 0.05) * RZ(-1.35 * sgn) * RX(0.2) * T(0, r * 0.85, 0))
    grin = r * (0.2 if anim == "win" else 0.1)
    sc.add(sd_ellipsoid(r * 0.45, grin, r * 0.2), Mat("#2a0e0a", rough=0.6), x * T(0, -r * 0.5, r * 0.88))
    sc.add(sd_box(r * 0.38, r * 0.035, r * 0.05, r * 0.01), Mat("#e0d8b0", rough=0.5), x * T(0, -r * 0.5 + grin * 0.6, r * 0.95))


# ─── 1 · the goblin ─────────────────────────────────────────────────────────
def goblin(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.r = [0.9, 0.3, 0.9]
    p.l = [0.3, 0.35, 1.4]
    if anim == "win":
        p.r = [2.5, 0.3, 0.2]
        p.jump = 0.05 * abs(math.sin(TAU * t * 2))
    sk = warty("#7a8a46")
    rag = cloth("#5a4a36")
    m = {"skin": sk, "top": leather("#4a3a2a"), "legs": rag, "boots": sk, "belly": rag}
    rig = adult(sc, p, m, H=0.74, bulk=0.82, head=1.5, hunch=0.35, arm=1.15)
    goblin_face(sc, rig["head"], rig["hr"], sk, anim)
    # the stolen sack on the back, a rope across the chest
    sc.add(sd_ellipsoid(0.09, 0.1, 0.07), cloth("#8a7450"), rig["back"] * T(0.03, -0.12, -0.05))
    sc.add(sd_torus(0.1, 0.008), Mat("#6a5a3a", rough=0.9), rig["torso"] * T(0, 0.17, 0.0) * RZ(0.6))
    for k in range(3):
        sc.add(sd_sphere(0.012), gold(), rig["back"] * T(0.05 - 0.03 * k, -0.02 + 0.01 * k, -0.03))
    kn = held(rig["r"], -math.pi if anim == "win" else -1.2)
    sc.add(sd_capsule((0, -0.04, 0), (0, 0.03, 0), 0.012), wood("#3a2a1a"), kn)
    sc.add(sd_cone(0.08, 0.022, 0.003, 0.002), rust("#6a6a6a"), kn * T(0, 0.11, 0) * RZ(0.15))
    return sc


# ─── 2 · the orc scout ──────────────────────────────────────────────────────
ORC = "#5d7038"


def orc_scout(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.r = [0.55, 0.25, 0.9]
    p.l = [0.35, 0.35, 0.7]
    if anim == "win":
        p.r = [2.6, 0.2, 0.1]
    sk = skin(ORC, 0.3)
    m = {"skin": sk, "top": leather("#4a3424"), "legs": leather("#3a2a1e"), "boots": leather("#24180f"), "arms": sk}
    rig = adult(sc, p, m, H=0.98, bulk=1.05, head=1.05)
    for sgn in (-1, 1):   # a fur mantle on the shoulders
        sc.add(sd_ellipsoid(0.1, 0.06, 0.1), fur("#6a5a48"), rig["torso"] * T(0.09 * sgn, 0.29, -0.01), blend=0.03)
    for k in range(5):    # a necklace of teeth
        a = -0.6 + 0.3 * k
        sc.add(sd_cone(0.02, 0.008, 0.001, 0.001), Mat("#e8dcc0", rough=0.5), rig["torso"] * T(0.08 * math.sin(a), 0.23, 0.09 * math.cos(a)) * RX(math.pi))
    x, r = rig["head"], rig["hr"]
    orc_face(sc, x, r, sk, anim)
    sc.add(sd_capsule((0, r * 0.9, -r * 0.2), (0, r * 1.3, -r * 0.6), r * 0.18, r * 0.08), Mat("#1a1612", rough=0.6), x)   # a topknot
    sp = held(rig["r"], -math.pi if anim == "win" else -1.45)
    sc.add(sd_capsule((0, -0.3, 0), (0, 0.5, 0), 0.011), wood("#4a3420"), sp)
    sc.add(sd_cone(0.1, 0.03, 0.002, 0.002), rust("#7a7a7a"), sp * T(0, 0.58, 0))
    sc.add(sd_box(0.02, 0.01, 0.004, 0.002), Mat("#8a1f1a", rough=0.7), sp * T(0.02, 0.48, 0) * RZ(-0.4))
    return sc


# ─── 3 · the elf ranger ─────────────────────────────────────────────────────
ELF = "#efd2bc"


def elf_ranger(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    draw_k = 0.5 + 0.5 * wave(t) if anim == "idle" else (1.0 if anim == "win" else 0.3)
    p.l = [1.45, 0.12, 0.05]
    p.r = [1.35, -0.25, 1.45 + 0.45 * draw_k]
    if anim == "win":
        p.l = [2.75, 0.2, 0.1]
    green = cloth("#355a32")
    sk = skin(ELF, 0.5)
    m = {"skin": sk, "top": leather("#5a4128"), "legs": cloth("#3e3326"), "boots": leather("#2e2216"), "arms": green, "hands": leather("#4a3424")}
    rig = adult(sc, p, m, H=1.05, bulk=0.85, head=0.95)
    sc.add(sd_box(0.12, 0.28, 0.014, 0.012), green, rig["back"] * T(0, -0.17, -0.025) * RX(0.12 + 0.1 * p.lean))      # the cloak
    sc.add(sd_torus(0.085, 0.008), leather("#2e2216"), rig["waist"])
    x, r = rig["head"], rig["hr"]
    elf_face(sc, x, r, sk, "#e2c070", anim=anim)
    sc.add(sd_plane_cut(sd_ellipsoid(r * 1.25, r * 1.25, r * 1.2), (0, -0.2, 1), r * 0.45), green, x * T(0, r * 0.12, -r * 0.12))   # the hood
    bw = rig["l"] * RX(-1.5)
    for k in range(10):
        a0, a1 = -1.25 + 0.25 * k, -1.25 + 0.25 * (k + 1)
        q0 = (0.0, 0.36 * math.sin(a0), 0.09 * math.cos(a0) - 0.09)
        q1 = (0.0, 0.36 * math.sin(a1), 0.09 * math.cos(a1) - 0.09)
        sc.add(sd_capsule(q0, q1, 0.009), Mat("#d8c8a0", rough=0.35, clearcoat=0.6), bw)
    sc.add(sd_capsule((0, -0.34, -0.035), (0, 0.34, -0.035), 0.0025), Mat("#f0ece0", rough=0.5), bw * T(0, 0, -0.07 * draw_k))
    sc.add(sd_capsule((0, 0, -0.07 * draw_k - 0.04), (0, 0, 0.26), 0.004), wood("#8a6a40"), bw)
    sc.add(sd_cone(0.022, 0.011, 0.001, 0.001), silver(), bw * T(0, 0, 0.27) * RX(math.pi / 2))
    sc.add(sd_box(0.04, 0.13, 0.035, 0.025), leather("#5a4128"), rig["back"] * T(0.04, 0, -0.03) * RZ(-0.35))
    for k in range(4):
        sc.add(sd_capsule((0, 0, 0), (0, 0.07, 0), 0.005), Mat("#f2f0ea", rough=0.6), rig["back"] * T(0.04, 0, -0.03) * RZ(-0.35) * T(-0.024 + 0.016 * k, 0.13, 0))
    return sc


# ─── 4 · the orc warrior ────────────────────────────────────────────────────
def orc_warrior(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.l = [0.65, 0.35, 1.25]
    p.r = [0.45, 0.3, 0.7]
    if anim == "win":
        p.r = [2.55, 0.25, 0.15]
    sk = skin(ORC, 0.3)
    blk = iron("#2e3034", 0.4)
    m = {"skin": sk, "top": blk, "legs": leather("#2a1d14"), "boots": blk, "arms": sk, "fore": blk}
    rig = adult(sc, p, m, H=1.02, bulk=1.3, head=1.1)
    for sgn in (-1, 1):
        pad = rig["torso"] * T(0.17 * sgn, 0.3, 0)
        sc.add(sd_plane_cut(sd_ellipsoid(0.09, 0.07, 0.09), (0, -1, 0), 0.0), blk, pad)
        for k in range(2):
            sc.add(sd_cone(0.045, 0.016, 0.002, 0.002), iron("#9a9a9a", 0.3), pad * T(0.03 * sgn, 0.04, 0.035 * (k - 0.5) * 2) * RZ(-0.5 * sgn) * T(0, 0.03, 0))
    sc.add(sd_box(0.11, 0.06, 0.03, 0.01), Mat("#6a1410", rough=0.6), rig["waist"] * T(0, -0.1, 0.06))                 # a war skirt
    x, r = rig["head"], rig["hr"]
    orc_face(sc, x, r, sk, anim)
    sc.add(sd_plane_cut(sd_ellipsoid(r * 1.1, r * 1.0, r * 1.1), (0, -1, 0), -r * 0.05), blk, x * T(0, r * 0.15, -r * 0.03))
    for sgn in (-1, 1):   # horns
        hp = bezier((0, 0, 0), (r * 0.6 * sgn, r * 0.1, 0), (r * 1.1 * sgn, r * 0.6, 0), (r * 1.0 * sgn, r * 1.3, -r * 0.2), 5)
        chain(sc, hp, [r * 0.2, r * 0.17, r * 0.12, r * 0.08, r * 0.02], Mat("#d8ccb0", rough=0.5), x * T(r * 0.7 * sgn, r * 0.45, 0), blend=0.005)
    sh = rig["l"] * RX(-1.5) * T(0, 0, 0.07)
    sc.add(sd_cylinder(0.018, 0.17, 0.01), wood("#3e2a18"), sh * RX(math.pi / 2))
    sc.add(sd_torus(0.17, 0.016), blk, sh * RX(math.pi / 2))
    sc.add(sd_box(0.12, 0.02, 0.004, 0.003), Mat("#9a1a12", rough=0.6), sh * T(0, 0, 0.02) * RZ(0.8))
    sc.add(sd_box(0.12, 0.02, 0.004, 0.003), Mat("#9a1a12", rough=0.6), sh * T(0, 0, 0.02) * RZ(-0.8))
    sc.add(sd_sphere(0.04), iron("#6a6a6a", 0.3), sh * T(0, 0, 0.02))
    # the war axe: a long haft with leather wraps and an iron butt spike; the
    # head a broad crescent blade of steel with a bright edge, a back spike, the
    # edge turned forward (the way it strikes)
    ax = held(rig["r"], -4.0 if anim == "win" else -1.8)   # held forward, ready to strike; on a win brandished high, pointing forward
    steel = iron("#c4c8d0", 0.5)
    hd = ax * RY(-math.pi / 2)                                                               # the head's frame: its +x (the edge) forward
    sc.add(sd_capsule((0, -0.1, 0), (0, 0.4, 0), 0.017), wood("#3a2818"), ax)
    for k in range(4):
        sc.add(sd_torus(0.019, 0.006), leather("#1e140c"), ax * T(0, -0.05 + 0.035 * k, 0))
    sc.add(sd_cone(0.03, 0.017, 0.002), blk, ax * T(0, -0.13, 0) * RX(math.pi))               # butt spike
    sc.add(sd_box(0.03, 0.045, 0.024, 0.006), blk, ax * T(0, 0.31, 0))                        # the socket
    B = hd * T(0.1, 0.31, 0) * RX(math.pi / 2)                                                # the blade's centre; its disk in the plane of the haft and the edge
    sc.add(sd_plane_cut(sd_cylinder(0.008, 0.13, 0.003), (-1, 0, 0), 0.075), steel, B)          # the crescent
    sc.add(sd_plane_cut(sd_cylinder(0.004, 0.137, 0.002), (-1, 0, 0), -0.04), Mat("#e4e8ee", metal=1.0, rough=0.12), B)   # its bright edge (the outer arc)
    sc.add(sd_box(0.05, 0.035, 0.009, 0.004), steel, hd * T(0.04, 0.31, 0))                    # the cheek joining it to the socket
    sc.add(sd_cone(0.05, 0.014, 0.002), blk, hd * T(-0.06, 0.31, 0) * RZ(math.pi / 2))        # the back spike
    sc.add(sd_cone(0.03, 0.013, 0.002), blk, ax * T(0, 0.43, 0))                               # the top spike
    return sc


# ─── 5 · the hill troll ─────────────────────────────────────────────────────
def hill_troll(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.r = [0.15, 0.25, 0.25]        # dragging the club
    p.l = [0.35, 0.3, 0.6]
    if anim == "win":
        p.r = [2.6, 0.3, 0.25]
        p.l = [1.6, 0.6, 0.6]
    sk = warty("#4c5844")
    m = {"skin": sk, "top": sk, "legs": cloth("#4a3a2a"), "boots": sk}
    rig = adult(sc, p, m, H=1.2, bulk=1.75, head=1.0, hunch=0.5, arm=1.35, neck=0.5, leg=0.7)
    sc.add(sd_ellipsoid(0.15, 0.13, 0.13), sk, rig["waist"] * T(0, 0.02, 0.06), blend=0.05)                         # a belly
    for sgn in (-1, 1):
        sc.add(sd_ellipsoid(0.07, 0.035, 0.07), Mat("#3e5a2a", rough=0.95), rig["torso"] * T(0.16 * sgn, 0.36, 0), blend=0.02)   # moss
    troll_face(sc, rig["head"], rig["hr"], sk, anim)
    cl = held(rig["r"], -math.pi if anim == "win" else 0.35)
    sc.add(sd_capsule((0, -0.05, 0), (0, 0.5, 0), 0.03, 0.075), wood("#4a3420"), cl)
    for k in range(4):
        sc.add(sd_ellipsoid(0.035, 0.025, 0.035), wood("#3a2818"), cl * T(0.06 * math.cos(k * 2.1), 0.25 + 0.07 * k, 0.06 * math.sin(k * 2.1)))
    return sc


# ─── 5b · the dwarf warrior (minmax) ────────────────────────────────────────
DWARF = "#d8a888"


def dwarf_warrior(anim, t, side):
    """A dwarf warrior: short, broad and deep-chested, a long braided red
    beard tucked in his belt, a round iron helm with a nasal and cheek guards,
    mail under a leather jerkin, a broad belt with a gold buckle, a heavy
    two-headed axe."""
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.r = [0.5, 0.25, 0.85]
    p.l = [0.45, 0.35, 0.95]
    if anim == "win":
        p.r = [2.6, 0.25, 0.1]
    sk = skin(DWARF, 0.4)
    mail = Mat("#7a7e86", metal=0.85, rough=0.45, pattern=lambda pl, pw, n: {
        "albedo": srgb("#7a7e86") * (0.75 + 0.35 * (torch.sin(pl[:, 0] * 420) * torch.sin(pl[:, 1] * 420) > 0).float())[:, None]})
    m = {"skin": sk, "top": leather("#3e2818"), "legs": cloth("#4a3a5a"), "boots": leather("#2a1a10"), "arms": mail}
    rig = adult(sc, p, m, H=0.8, bulk=1.3, head=1.55, leg=0.72, neck=0.9)
    sc.add(sd_ellipsoid(0.15, 0.06, 0.12), mail, rig["waist"] * T(0, -0.08, 0.0), blend=0.02)                     # mail skirt
    sc.add(sd_torus(0.125, 0.022), leather("#2a1a10"), rig["waist"] * T(0, 0.0, 0.0))                            # the broad belt
    sc.add(sd_box(0.035, 0.03, 0.01, 0.006), gold(), rig["waist"] * T(0, 0.0, 0.125))                            # its buckle
    x, r = rig["head"], rig["hr"]
    sc.add(sd_ellipsoid(r * 0.95, r * 0.98, r * 0.95), sk, x)
    sc.add(sd_capsule((0, 0, 0), (0, -r * 0.3, r * 0.25), r * 0.2, r * 0.24), sk, x * T(0, r * 0.05, r * 0.88), blend=r * 0.08)   # a big nose
    for sgn in (-1, 1):
        sc.add(sd_sphere(r * 0.1), Mat("#2a4a6a", rough=0.1, clearcoat=1.0), x * T(r * 0.34 * sgn, r * 0.12, r * 0.82))
        sc.add(sd_ellipsoid(r * 0.3, r * 0.1, r * 0.15), Mat("#a8481e", rough=0.9), x * T(r * 0.34 * sgn, r * 0.32, r * 0.78) * RZ(-0.2 * sgn))   # bushy brows
    beard = fur("#a8481e")
    sc.add(sd_ellipsoid(r * 0.95, r * 0.85, r * 0.62), beard, x * T(0, -r * 0.75, r * 0.5), blend=r * 0.15)
    for sgn in (-1, 0, 1):   # three braids down to the belt
        pts = bezier((r * 0.35 * sgn, -r * 1.1, r * 0.75), (r * 0.4 * sgn, -r * 1.6, r * 1.0), (r * 0.3 * sgn, -r * 2.1, r * 1.05), (r * 0.3 * sgn, -r * 2.5, r * 1.0), 6)
        chain(sc, pts, [r * 0.24, r * 0.22, r * 0.2, r * 0.18, r * 0.15, r * 0.11], beard, x, blend=r * 0.08)
        sc.add(sd_cylinder(r * 0.06, r * 0.13, r * 0.02), gold(), x * T(*pts[-1]))
    helm = iron("#6a6e76", 0.3)
    sc.add(sd_plane_cut(sd_ellipsoid(r * 1.08, r * 1.0, r * 1.08), (0, -1, 0), -r * 0.15), helm, x * T(0, r * 0.12, 0))
    sc.add(sd_torus(r * 1.04, r * 0.08), gold(), x * T(0, r * 0.22, 0))
    sc.add(sd_box(r * 0.08, r * 0.4, r * 0.06, r * 0.02), helm, x * T(0, -r * 0.05, r * 1.02))                  # the nasal
    for sgn in (-1, 1):
        sc.add(sd_box(r * 0.06, r * 0.4, r * 0.3, r * 0.03), helm, x * T(r * 0.98 * sgn, -r * 0.25, r * 0.2))     # cheek guards
    ax = held(rig["r"], -math.pi if anim == "win" else -1.35)
    sc.add(sd_capsule((0, -0.12, 0), (0, 0.32, 0), 0.016), wood("#4a3020"), ax)
    for sgn in (-1, 1):   # the two blades, crescents
        sc.add(sd_plane_cut(sd_cylinder(0.006, 0.1, 0.002), (-sgn, 0, 0), -0.02), iron("#a8acb4", 0.2), ax * T(0.03 * sgn, 0.27, 0) * RX(math.pi / 2))
    sc.add(sd_cylinder(0.03, 0.025, 0.006), gold(), ax * T(0, 0.27, 0))
    return sc


# ─── 5c · the orc shaman (mcts_nnue) ────────────────────────────────────────
def orc_shaman(anim, t, side):
    """An old orc shaman: bent, robed in hides and a wolf pelt over the
    shoulders, bone fetishes and feathers, red war paint, a staff topped with
    a horned skull whose eyes burn with green fire, spirits of green smoke
    curling around him."""
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.r = [0.6, 0.3, 0.8]
    p.l = [0.9, 0.5, 1.2]
    if anim == "win":
        p.r = [2.6, 0.2, 0.15]
        p.l = [2.0, 0.7, 0.4]
    sk = skin("#55683a", 0.35)
    hide = Mat("#7a5a3a", rough=0.9, pattern=lambda pl, pw, n: {"albedo": srgb("#7a5a3a") * (0.7 + 0.4 * fbm(pl * 25, 3))[:, None]})
    m = {"skin": sk, "top": hide, "legs": hide, "boots": leather("#2a1a10"), "arms": sk}
    rig = adult(sc, p, m, H=1.0, bulk=1.1, head=1.1, hunch=0.15)
    sc.add(sd_cone(0.24, 0.17, 0.08, 0.02), hide, rig["waist"] * T(0, -0.18, 0))                  # the hide robe
    for sgn in (-1, 1):   # the wolf pelt over the shoulders
        sc.add(sd_ellipsoid(0.08, 0.045, 0.08), fur("#6a6458"), rig["torso"] * T(0.1 * sgn, 0.3, -0.03), blend=0.03)
    for k in range(7):    # a string of small bones and claws
        a = -0.9 + 0.3 * k
        sc.add(sd_capsule((0, 0, 0), (0, -0.03, 0), 0.006), Mat("#e8dcc0", rough=0.5), rig["torso"] * T(0.09 * math.sin(a), 0.24, 0.095 * math.cos(a)))
    x, r = rig["head"], rig["hr"]
    orc_face(sc, x, r, sk, anim, eye="#7aff5a", tusk=1.2)
    for sgn in (-1, 1):   # red war paint: a stripe down each eye
        sc.add(sd_box(r * 0.06, r * 0.3, r * 0.03, r * 0.01), Mat("#a8201a", rough=0.7), x * T(r * 0.36 * sgn, -r * 0.08, r * 0.86))
    for k, a in enumerate((-0.5, 0.0, 0.5)):   # feathers in the hair
        sc.add(sd_ellipsoid(r * 0.08, r * 0.55, r * 0.02), Mat(["#2a2a2e", "#c8c0b0", "#8a2a1a"][k], rough=0.8),
               x * T(r * 0.3 * math.sin(a), r * 0.9, -r * 0.5) * RZ(-a) * RX(-0.5) * T(0, r * 0.4, 0))
    st = held(rig["r"], -math.pi if anim == "win" else -1.55)
    if anim == "win":                 # raised: held high on the shaft, so its head stays in the frame
        st = st * T(0, -0.3, 0)
    sc.add(sd_capsule((0, -0.42, 0), (0, 0.42, 0), 0.013), wood("#3a2818"), st)
    sk_x = st * T(0, 0.48, 0)
    bone = Mat("#e2d6b8", rough=0.5)
    sc.add(sd_ellipsoid(0.045, 0.05, 0.055), bone, sk_x)                                             # the skull
    sc.add(sd_ellipsoid(0.035, 0.025, 0.04), bone, sk_x * T(0, -0.035, 0.025), blend=0.01)
    kk = 5.0 + 3.0 * wave(t, 2) + (6.0 if anim == "win" else 0.0)
    for sgn in (-1, 1):
        sc.add(sd_sphere(0.012), glow("#7aff5a", kk), sk_x * T(0.018 * sgn, 0.005, 0.045))
        hp = bezier((0, 0, 0), (0.04 * sgn, 0.02, -0.01), (0.07 * sgn, 0.06, -0.03), (0.06 * sgn, 0.1, -0.05), 4)
        chain(sc, hp, [0.012, 0.01, 0.007, 0.003], bone, sk_x * T(0.035 * sgn, 0.03, 0), blend=0.004)
    for i in range(4):   # spirits of green smoke curling around
        a = TAU * (t + i / 4)
        q = T(0.3 * math.cos(a), BASE_TOP + 0.3 + 0.25 * ((t + i / 4) % 1), 0.3 * math.sin(a))
        sc.add(sd_sphere(0.022 * (1 - ((t + i / 4) % 1)) + 0.006), glow("#7aff5a", 3.0), q)
    return sc


# ─── 6 · the elf knight ─────────────────────────────────────────────────────
def elf_knight(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.l = [0.6, 0.3, 1.25]
    p.r = [0.4, 0.25, 0.55]
    if anim == "win":
        p.r = [2.55, 0.2, 0.12]
    plate = Mat("#dfe4ec", metal=1.0, rough=0.16)
    trim = gold()
    sk = skin(ELF, 0.5)
    blue = cloth("#24508a")
    m = {"skin": sk, "top": plate, "legs": plate, "boots": plate, "arms": plate, "hands": plate, "neck": plate}
    rig = adult(sc, p, m, H=1.06, bulk=1.05, head=0.95)
    sc.add(sd_torus(0.1, 0.01), trim, rig["waist"] * T(0, -0.02, 0))
    sc.add(sd_cone(0.1, 0.12, 0.08, 0.01), blue, rig["waist"] * T(0, -0.12, 0))
    sc.add(sd_box(0.15, 0.33, 0.012, 0.01), blue, rig["back"] * T(0, -0.2, -0.03) * RX(0.1 + 0.1 * p.lean))
    for sgn in (-1, 1):
        sc.add(sd_plane_cut(sd_ellipsoid(0.075, 0.06, 0.075), (0, -1, 0), 0.0), plate, rig["torso"] * T(0.16 * sgn, 0.3, 0))
        sc.add(sd_torus(0.07, 0.006), trim, rig["torso"] * T(0.16 * sgn, 0.3, 0))
    x, r = rig["head"], rig["hr"]
    elf_face(sc, x, r, sk, "#d9c48a", hair=None, anim=anim)
    sc.add(sd_plane_cut(sd_ellipsoid(r * 1.12, r * 1.15, r * 1.12), (0, -0.4, 1), r * 0.25), plate, x * T(0, r * 0.12, -r * 0.05))
    for sgn in (-1, 1):   # wings on the helm
        for k in range(3):
            sc.add(sd_ellipsoid(r * 0.08, r * (0.7 - 0.15 * k), r * 0.22), trim, x * T(r * 0.95 * sgn, r * (0.5 + 0.1 * k), -r * (0.3 + 0.2 * k)) * RZ(-0.5 * sgn) * RX(-0.6))
    sh = rig["l"] * RX(-1.5) * T(0, 0, 0.065)
    sc.add(sd_box(0.12, 0.19, 0.014, 0.05), Mat("#24508a", rough=0.35, clearcoat=0.8), sh)
    sc.add(sd_box(0.125, 0.195, 0.011, 0.055), trim, sh * T(0, 0, -0.005))
    sc.add(sd_capsule((0, -0.1, 0), (0, 0.1, 0), 0.01), trim, sh * T(0, 0, 0.017))
    for sgn in (-1, 1):
        sc.add(sd_capsule((0, 0.03, 0), (0.06 * sgn, 0.1, 0), 0.007), trim, sh * T(0, 0, 0.017))
    sw = held(rig["r"], -math.pi if anim == "win" else -1.25)
    sc.add(sd_capsule((0, -0.08, 0), (0, 0.04, 0), 0.013), Mat("#2a2018", rough=0.6), sw)
    sc.add(sd_box(0.08, 0.012, 0.016, 0.005), trim, sw * T(0, 0.05, 0))
    sc.add(sd_box(0.018, 0.32, 0.004, 0.003), silver(0.06), sw * T(0, 0.38, 0))
    if anim == "win":
        sc.add(sd_box(0.007, 0.3, 0.002, 0.001), glow("#bfe8ff", 4.0), sw * T(0, 0.38, 0.005))
    return sc


# ─── 7 · the orc warlord ────────────────────────────────────────────────────
def orc_warlord(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.l = [0.9, -0.1, 1.2]           # both hands on the great axe
    p.r = [0.7, 0.05, 1.0]
    if anim == "win":
        p.l = [2.6, 0.1, 0.2]
        p.r = [2.6, 0.1, 0.2]
    sk = skin("#4e6232", 0.3)
    blk = iron("#232428", 0.35)
    m = {"skin": sk, "top": blk, "legs": blk, "boots": blk, "arms": blk, "neck": sk}
    rig = adult(sc, p, m, H=1.08, bulk=1.5, head=1.15)
    red = cloth("#7a1210")
    sc.add(sd_box(0.19, 0.36, 0.014, 0.012), red, rig["back"] * T(0, -0.22, -0.04) * RX(0.08 + 0.1 * p.lean))
    for sgn in (-1, 1):
        pad = rig["torso"] * T(0.2 * sgn, 0.31, 0)
        sc.add(sd_plane_cut(sd_ellipsoid(0.11, 0.085, 0.11), (0, -1, 0), -0.01), blk, pad)
        for k in range(3):
            sc.add(sd_cone(0.07, 0.02, 0.002, 0.002), iron("#a8a8a8", 0.25), pad * T(0.04 * sgn, 0.05, 0.05 * (k - 1)) * RZ(-0.4 * sgn) * T(0, 0.05, 0))
    sc.add(sd_sphere(0.04), Mat("#e8dcc0", rough=0.5), rig["waist"] * T(0.06, -0.04, 0.09))   # a skull on the belt
    for sgn in (-1, 1):
        sc.add(sd_sphere(0.011), Mat("#100808", rough=0.6), rig["waist"] * T(0.06 + 0.015 * sgn, -0.035, 0.125))
    x, r = rig["head"], rig["hr"]
    orc_face(sc, x, r, sk, anim, eye="#ff2a1a", tusk=1.3)
    sc.add(sd_plane_cut(sd_ellipsoid(r * 1.12, r * 1.0, r * 1.12), (0, -1, 0), -r * 0.05), blk, x * T(0, r * 0.18, -r * 0.03))
    for k in range(5):    # a crown of spikes
        a = -1.0 + 0.5 * k
        sc.add(sd_cone(r * 0.45, r * 0.1, r * 0.01, 0.002), iron("#a8a8a8", 0.25), x * T(r * 0.9 * math.sin(a), r * 0.75, r * 0.9 * math.cos(a) - r * 0.2) * RZ(-0.4 * math.sin(a)) * T(0, r * 0.35, 0))
    ax = held(rig["r"], -math.pi if anim == "win" else -1.0, 0.2)
    sc.add(sd_capsule((0, -0.25, 0), (0, 0.45, 0), 0.017), wood("#2a1d12"), ax)
    for sgn in (-1, 1):   # a double-bitted head
        sc.add(sd_plane_cut(sd_cylinder(0.008, 0.13, 0.004), (0, 0, -sgn), 0.0), iron("#5a5e66", 0.2), ax * T(0, 0.38, 0) * RX(math.pi / 2) * RZ(math.pi / 2))
    sc.add(sd_box(0.03, 0.06, 0.03, 0.01), blk, ax * T(0, 0.38, 0))
    return sc


# ─── 8 · the war troll ──────────────────────────────────────────────────────
def war_troll(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    p.r = [0.5, 0.35, 0.9]
    p.l = [0.4, 0.4, 0.5]
    if anim == "win":                 # a dab: the left arm stretched up and out, the face buried in the right elbow (the hammer set down beside)
        k = 0.5 + 0.5 * wave(t, 2)    # a little pulse, twice per loop (periodic)
        # both arms point the same way: the left one stretched out and a little up (on the side turned
        # away from the camera, so it stays in the frame), the right one folded level in front of the
        # face, its forearm parallel to the left arm (angles solved numerically for those directions in
        # the torso's frame; the 4th value twists the upper arm so that the elbow bends across the face)
        p.l = [0.1, 2.3 + 0.04 * k, 0.05]
        p.r = [1.97, 0.70, 1.34, -0.50]
        p.pitch = 0.55 + 0.05 * k
        p.yaw = 0.5
        p.lean = -0.25
        p.jump = 0.03 * abs(math.sin(TAU * t))
    sk = warty("#424c4e")
    plate = rust("#4a4c50")
    m = {"skin": sk, "top": sk, "legs": cloth("#3a2a20"), "boots": plate, "arms": sk}
    rig = adult(sc, p, m, H=1.3, bulk=1.9, head=0.95, hunch=0.42, arm=1.3, neck=0.4, leg=0.72)
    rune = glow("#ff8a2a", 3.0 + 1.5 * wave(t, 2) + (3.0 if anim == "win" else 0))
    sc.add(sd_box(0.17, 0.12, 0.05, 0.03), plate, rig["chest"] * T(0, 0.0, 0.0))            # a breastplate
    for k in range(4):
        sc.add(sd_sphere(0.012), iron("#8a8a8a", 0.3), rig["chest"] * T(-0.13 + 0.087 * k, 0.09, 0.05))
    sc.add(sd_box(0.06, 0.008, 0.004, 0.002), rune, rig["chest"] * T(0, 0, 0.052))
    sc.add(sd_box(0.008, 0.06, 0.004, 0.002), rune, rig["chest"] * T(0, 0, 0.052))
    for sgn in (-1, 1):
        pad = rig["torso"] * T(0.27 * sgn, 0.4, 0)
        sc.add(sd_plane_cut(sd_ellipsoid(0.13, 0.09, 0.12), (0, -1, 0), -0.01), plate, pad)
    for k in range(6):    # chains on the belly
        sc.add(sd_torus(0.016, 0.005), iron("#6a6a6a", 0.4), rig["waist"] * T(-0.12 + 0.05 * k, -0.05 - 0.02 * math.sin(k), 0.13) * RX(math.pi / 2 * (k % 2)))
    troll_face(sc, rig["head"], rig["hr"], sk, anim, eye="#ff6a1a")
    x, r = rig["head"], rig["hr"]
    sc.add(sd_plane_cut(sd_ellipsoid(r * 1.15, r * 0.95, r * 1.1), (0, -1, 0), -r * 0.1), plate, x * T(0, r * 0.2, -r * 0.05))
    mm = held(rig["r"], -math.pi if anim == "win" else -1.0)
    if anim == "win":                 # the dab: the hammer set down, head on the base, the handle leaning on the troll's side
        mm = rig["body"] * T(0.27, BASE_TOP + 0.58, 0.12) * RZ(math.pi - 0.12)
    sc.add(sd_capsule((0, -0.12, 0), (0, 0.5, 0), 0.022), wood("#2a1d12"), mm)
    sc.add(sd_box(0.15, 0.09, 0.09, 0.025), Mat("#5a5a5e", rough=0.8), mm * T(0, 0.55, 0))
    sc.add(sd_box(0.152, 0.015, 0.092, 0.005), plate, mm * T(0, 0.5, 0))
    sc.add(sd_box(0.152, 0.015, 0.092, 0.005), plate, mm * T(0, 0.6, 0))
    sc.add(sd_box(0.06, 0.012, 0.002, 0.002), rune, mm * T(0, 0.55, 0.092))
    return sc


# ─── 9 · the elf archmage ───────────────────────────────────────────────────
def archmage(anim, t, side):
    sc = Scene()
    base(sc, side)
    p = base_pose(anim, t)
    lev = 0.06 + 0.02 * math.sin(TAU * t)
    p.bob += lev
    p.r = [0.6, 0.3, 0.8]
    p.l = [0.9, 0.55, 1.2]
    if anim == "win":
        p.r = [2.6, 0.2, 0.15]
        p.l = [2.2, 0.8, 0.3]
    robe = cloth("#e6e3ee", 0.7)
    sk = skin("#f0d4c4", 0.5)
    m = {"skin": sk, "top": robe, "legs": robe, "boots": robe, "arms": robe}
    rig = adult(sc, p, m, H=1.06, bulk=0.92, head=0.95)
    sc.add(sd_cone(0.26, 0.2, 0.09, 0.02), robe, rig["waist"] * T(0, -0.2, 0))                  # the robe down to the feet
    sc.add(sd_torus(0.19, 0.012), gold(), rig["waist"] * T(0, -0.45, 0))
    sc.add(sd_torus(0.088, 0.01), gold(), rig["waist"])
    sc.add(sd_box(0.012, 0.22, 0.004, 0.003), gold(), rig["waist"] * T(0, -0.2, 0.14) * RX(-0.18))
    # a deep blue mantle on the shoulders, falling down the back, edged with silver
    mantle = Mat("#25336e", rough=0.8, pattern=lambda pl, pw, n: {"albedo": srgb("#25336e") * (0.85 + 0.25 * fbm(pl * 60, 2))[:, None]})
    for sgn in (-1, 1):
        sc.add(sd_ellipsoid(0.085, 0.03, 0.095), mantle, rig["torso"] * T(0.11 * sgn, 0.31, -0.015) * RZ(-0.35 * sgn), blend=0.02)
    sc.add(sd_box(0.15, 0.3, 0.012, 0.01), mantle, rig["torso"] * T(0, 0.02, -0.13) * RX(0.12), blend=0.03)
    sc.add(sd_sphere(0.022), glow("#8adfff", 3.0), rig["torso"] * T(0, 0.28, 0.1))          # the mantle's clasp
    x, r = rig["head"], rig["hr"]
    elf_face(sc, x, r, sk, "#d8dce8", eye="#8adfff", hair="short", anim=anim)
    hm = Mat("#d8dce8", rough=0.35, clearcoat=0.5)
    for k in range(5):    # long silver hair in locks down the back, not one mass
        a = (k - 2) * 0.32
        sc.add(sd_capsule((r * 0.7 * math.sin(a), r * 0.2, -r * 0.55 * math.cos(a)),
                          (r * 0.75 * math.sin(a) * 1.1, -r * 1.5, -r * 0.7 * math.cos(a) - r * 0.15), r * 0.16, r * 0.07), hm, x, blend=r * 0.08)
    sc.add(sd_torus(r * 0.92, r * 0.06), gold(), x * T(0, r * 0.35, 0) * RX(0.15))
    sc.add(sd_sphere(r * 0.12), glow("#8adfff", 5.0), x * T(0, r * 0.42, r * 0.9))
    st = held(rig["r"], -math.pi if anim == "win" else -1.55)
    if anim == "win":                 # raised: held high on the shaft, so its head stays in the frame
        st = st * T(0, -0.3, 0)
    sc.add(sd_capsule((0, -0.4, 0), (0, 0.42, 0), 0.011), Mat("#e8e2d0", rough=0.3, clearcoat=0.6), st)
    for k in range(4):
        a = TAU * k / 4
        sc.add(sd_capsule((0, 0.38, 0), (0.05 * math.cos(a), 0.5, 0.05 * math.sin(a)), 0.006), gold(), st)
    kk = 8.0 + 3.0 * wave(t, 2) + (10.0 if anim == "win" else 0.0)
    sc.add(sd_ellipsoid(0.028, 0.05, 0.028), glow("#9ae4ff", kk), st * T(0, 0.5, 0))
    for i in range(3):    # runes orbiting
        a = TAU * (t + i / 3)
        q = rig["body"] * T(0.38 * math.cos(a), BASE_TOP + 0.45 + 0.1 * math.sin(2 * a + i), 0.38 * math.sin(a)) * RY(-a)
        sc.add(sd_torus(0.03, 0.004), glow("#9ae4ff", 6.0), q)
        sc.add(sd_box(0.004, 0.022, 0.003, 0.001), glow("#9ae4ff", 6.0), q)
    sc.add(sd_torus(0.42, 0.006), glow("#9ae4ff", 4.0), RY(TAU * t * 0.5) * T(0, BASE_TOP + 0.01, 0))
    return sc


# ─── 10 · the ancient dragon ────────────────────────────────────────────────
def fire_breath(L, r0, r1, t):
    """A jet of fire along +z from the origin, L long, widening from r0 to r1: its
    edge billowing in a turbulence that streams forward (periodic in t: the loop
    has no jump), a white-yellow core, orange, a dark red torn edge."""
    D = 0.35                                           # how far the turbulence streams in one loop
    sh = vec(0, 0, 1)                                  # (built once: no tensor made inside the SDF)
    st = vec(16, 16, 5)                                # the turbulence stretched along the jet: tongues

    def turb(p):
        a = fbm(p * st - sh * (t * D * 5), 3)
        b = fbm(p * st - sh * ((t - 1) * D * 5) + 7.3, 3)
        return a * (1 - t) + b * t

    def f(p):
        u = (p[:, 2] / L).clamp(0, 1)
        r = r0 + (r1 - r0) * u ** 0.7
        rad = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
        d = rad - r * (0.3 + 1.3 * turb(p)) * (1.0 - 0.35 * u)
        d = torch.maximum(d, torch.maximum(-p[:, 2], p[:, 2] - L * (0.85 + 0.25 * turb(p * 0.7))))
        return d * 0.6

    def pat(pl, pw, n):
        u = (pl[:, 2] / L).clamp(0, 1)
        rad = torch.sqrt(pl[:, 0] ** 2 + pl[:, 1] ** 2) / (r0 + (r1 - r0) * u ** 0.7)
        heat = (1.05 - 1.0 * u - 0.55 * rad + 0.5 * (turb(pl) - 0.5)).clamp(0, 1)
        c = torch.where((heat > 0.6)[:, None], torch.lerp(srgb("#ff9a20"), srgb("#fff6c8"), ((heat - 0.6) / 0.4)[:, None]),
                        torch.lerp(srgb("#7a1206"), srgb("#ff9a20"), (heat / 0.6)[:, None]))
        return {"albedo": c, "emissive": c * (0.5 + 2.2 * heat * heat)[:, None]}
    return f, Mat("#ff9a20", rough=0.9, emissive="#ff9a20", emit=1.0, pattern=pat)


def dragon(anim, t, side):
    sc = Scene()
    base(sc, side)
    flap = math.sin(TAU * t * (2 if anim in ("move", "win") else 1))
    rise = 0.04 * math.sin(math.pi * t) if anim == "move" else 0.0
    root = RY(HEAD + (0.2 * math.sin(TAU * 3 * t) if anim == "blocked" else 0)) * T(0, BASE_TOP + rise, 0)
    hide = scales("#5a1a16", k=80.0)
    dark = scales("#2e0e0e", k=110.0)
    belly = Mat("#b8925a", rough=0.6, pattern=lambda pl, pw, n: {
        "albedo": srgb("#b8925a") * (0.7 + 0.4 * (torch.sin(pl[:, 2] * 160 + pl[:, 1] * 160) > -0.6).float())[:, None]})
    horn = Mat("#2a2420", rough=0.35, clearcoat=0.5)
    # the body, crouched
    sc.add(sd_ellipsoid(0.21, 0.18, 0.3), hide, root * T(0, 0.35, -0.03) * RX(-0.15))
    sc.add(sd_ellipsoid(0.16, 0.12, 0.25), belly, root * T(0, 0.28, 0.02) * RX(-0.15), blend=0.03)
    for (sx, sz, front) in ((-1, 1, True), (1, 1, True), (-1, -1, False), (1, -1, False)):
        hip = root * T(0.16 * sx, 0.33, 0.16 * sz)
        step = 0.3 * math.sin(TAU * t * 2 + (0 if sx * sz > 0 else math.pi)) if anim == "move" else 0.0
        if front:
            sc.add(sd_capsule((0, 0, 0), (0.03 * sx, -0.14, 0.06 + step * 0.1), 0.065, 0.045), hide, hip)
            sc.add(sd_capsule((0.03 * sx, -0.14, 0.06), (0.04 * sx, -0.31, 0.1), 0.045, 0.036), hide, hip)
            paw = hip * T(0.04 * sx, -0.31, 0.12)
        else:
            sc.add(sd_ellipsoid(0.1, 0.13, 0.12), hide, hip * T(0.02 * sx, -0.04, 0), blend=0.03)
            sc.add(sd_capsule((0.03 * sx, -0.08, 0.04), (0.04 * sx, -0.2, -0.05), 0.045, 0.03), hide, hip)
            sc.add(sd_capsule((0.04 * sx, -0.2, -0.05), (0.04 * sx, -0.31, 0.02), 0.03, 0.026), hide, hip)
            paw = hip * T(0.04 * sx, -0.31, 0.04)
        sc.add(sd_ellipsoid(0.04, 0.02, 0.05), hide, paw)
        for k in range(3):
            sc.add(sd_cone(0.03, 0.009, 0.001, 0.001), horn, paw * T(0.02 * (k - 1), -0.005, 0.05) * RX(math.pi / 2) * T(0, 0.015, 0))
    # the neck, rising and arching forward, then the head
    lift = 0.06 * wave(t) if anim == "idle" else (0.1 if anim == "win" else 0.0)
    neck = bezier((0, 0.42, 0.2), (0, 0.6, 0.34), (0, 0.78 + lift, 0.3), (0, 0.8 + lift, 0.42), 8)
    chain(sc, neck, [0.1 - 0.006 * i for i in range(8)], hide, root, blend=0.03)
    for i in range(1, 8):
        sc.add(sd_cone(0.04, 0.016, 0.001, 0.001), horn, root * T(neck[i][0], neck[i][1] + 0.05, neck[i][2] - 0.04) * RX(-0.6))
    hp = neck[-1]
    hx = root * T(hp[0], hp[1] + 0.02, hp[2] + 0.04) * RY(0.15 * math.sin(TAU * t) if anim == "idle" else 0) * RX(0.35 if anim != "win" else -0.2) * T(0, 0, 0) 
    sc.add(sd_ellipsoid(0.075, 0.065, 0.09), hide, hx)
    sc.add(sd_box(0.045, 0.03, 0.085, 0.025), hide, hx * T(0, -0.005, 0.11), blend=0.02)                        # the snout
    jaw = 0.05 + (0.45 if anim == "win" else 0.12 * max(0.0, wave(t, 1)) if anim == "idle" else 0.25 if anim == "blocked" else 0.05)
    jx = hx * T(0, -0.035, 0.02) * RX(jaw)
    sc.add(sd_box(0.04, 0.016, 0.085, 0.012), hide, jx * T(0, -0.01, 0.085))
    sc.add(sd_box(0.035, 0.006, 0.08, 0.004), glow("#ff6a1a", 3.0 + 3.0 * jaw), hx * T(0, -0.035, 0.1) * RX(jaw * 0.5))   # fire in the throat
    for sgn in (-1, 1):
        sc.add(sd_ellipsoid(0.02, 0.01, 0.012), glow("#ffc82a", 6.0), hx * T(0.05 * sgn, 0.025, 0.06) * RY(0.3 * sgn))
        sc.add(sd_ellipsoid(0.05, 0.016, 0.05), hide, hx * T(0.04 * sgn, 0.04, 0.04) * RZ(-0.3 * sgn), blend=0.01)   # brow ridges
        hp_ = bezier((0, 0, 0), (0.03 * sgn, 0.03, -0.08), (0.06 * sgn, 0.08, -0.16), (0.08 * sgn, 0.06, -0.26), 5)
        chain(sc, hp_, [0.022, 0.018, 0.013, 0.008, 0.002], horn, hx * T(0.045 * sgn, 0.05, -0.03), blend=0.004)
        hp2 = bezier((0, 0, 0), (0.04 * sgn, -0.01, -0.05), (0.07 * sgn, -0.02, -0.09), (0.09 * sgn, -0.04, -0.13), 4)
        chain(sc, hp2, [0.014, 0.01, 0.006, 0.002], horn, hx * T(0.06 * sgn, 0.0, -0.03), blend=0.003)
        for k in range(3):
            sc.add(sd_cone(0.014, 0.005, 0.001, 0.001), Mat("#f2ead8", rough=0.4), hx * T(0.03 * sgn, -0.04, 0.12 + 0.03 * k) * RX(math.pi))
    if anim == "win":    # the breath: a jet of fire out of the jaws
        f, m = fire_breath(0.62, 0.018, 0.12, t)
        mouth = hx * T(0, -0.045, 0.17) * RX(-0.05)
        sc.add(f, m, mouth)
        ember = glow("#ffb04a", 8.0)
        for k in range(10):
            u = (k * 0.37 + t) % 1
            a = TAU * ((k * 0.61) % 1)
            rr = 0.03 + 0.14 * u
            sc.add(sd_sphere(0.006 + 0.004 * (k % 2)), ember, mouth * T(rr * math.cos(a), rr * math.sin(a), 0.06 + 0.5 * u))
    # the tail, curling around the base, spikes on top
    tail = bezier((0, 0.32, -0.28), (0.05, 0.2, -0.55), (0.45, 0.12, -0.45), (0.5, 0.13, 0.05 + 0.04 * math.sin(TAU * t)), 10)
    chain(sc, tail, [0.075 * (1 - 0.09 * i) for i in range(10)], hide, root, blend=0.03)
    for i in range(1, 9, 2):
        sc.add(sd_cone(0.04, 0.014, 0.001, 0.001), horn, root * T(tail[i][0], tail[i][1] + 0.06 * (1 - 0.08 * i), tail[i][2]))
    sc.add(sd_cone(0.06, 0.03, 0.002, 0.002), horn, root * T(*tail[-1]) * RY(0.3) * RX(math.pi / 2) * T(0, 0.04, 0))
    # the wings, spread and beating
    for sgn in (-1, 1):
        w = root * T(0.12 * sgn, 0.5, 0.05) * RY(0.35 * sgn if sgn > 0 else math.pi - 0.35) * RZ(0.25 * flap) * RX(-0.25)
        membrane_wing(sc, w, 0.78, -0.35, 1.3, 4, dark, Mat("#3a0e0c", rough=0.75, sss=0.6), thick=0.006, depth=0.22)
    # embers rising
    for k in range(5):
        a = TAU * (t + k / 5)
        sc.add(sd_sphere(0.01), glow("#ffb02a", 8.0), root * T(0.4 * math.cos(a), 0.2 + 0.8 * ((t + k / 5) % 1), 0.4 * math.sin(a)))
    return sc


# ─── the Baby Yolah solver: the phoenix chick ───────────────────────────────
def down(k_emit, dim=0.0):
    """A phoenix chick's down: gold on the head, orange, red at the tail (by height),
    soft and fluffy (fine noise), glowing from inside like embers; dim: the fire
    gone grey (blocked)."""
    def pat(pl, pw, n):
        h = torch.clamp((pw[:, 1] - BASE_TOP - 0.2) / 0.35, 0, 1)[:, None] ** 1.3
        a = srgb("#c8281a") * (1 - h) ** 2 + srgb("#ff7a1e") * 2 * h * (1 - h) + srgb("#ffd04a") * h ** 2
        a = a * (0.8 + 0.35 * fbm(pl * 180, 2))[:, None]
        grey = srgb("#6a625c") * (0.8 + 0.3 * fbm(pl * 180, 2))[:, None]
        a = a * (1 - dim) + grey * dim
        return {"albedo": a, "emissive": a * k_emit * (1 - dim) * (0.6 + 0.6 * fbm(pl * 40 + 3.0, 2))[:, None]}
    return Mat("#ff8a2a", rough=0.9, sss=0.5, pattern=pat)


def flame_tongue(L, r):
    """One tongue of flame: a cone drawn out, its tip bent (the caller's frame)."""
    return sd_cone(L, r, 0.002, 0.002)


def phoenix_chick(anim, t, side):
    """The young phoenix: a fluffy chick of fire on a nest of embers in the ashes of
    the bird it once was; powerful (it is the phoenix, it will be reborn forever),
    peaceful (a chick, big round eyes, a tuft of flame on its head). idle: it
    breathes, its crest flickers, embers rise from the nest; move: a hop; win: it
    opens its little wings, the crest and the tail flare up, a ring of fire rises;
    blocked: the fire goes grey, smoke, it hunches."""
    sc = Scene()
    base(sc, side)
    win, blk = anim == "win", anim == "blocked"
    hop = 0.06 * abs(math.sin(TAU * t)) if anim == "move" else 0.0
    shake = 0.15 * math.sin(TAU * 4 * t) if blk else 0.0
    root = RY(HEAD + 0.35 + shake) * T(0, BASE_TOP, 0)
    flick = 0.5 + 0.5 * math.sin(TAU * 3 * t)
    k_emit = 0.25 if blk else (1.0 if win else 0.55 + 0.1 * flick)
    dn = down(k_emit, 0.9 if blk else 0.0)
    # the nest: grey ash, a ring of charred twigs, glowing coals between them
    sc.add(sd_plane_cut(sd_ellipsoid(0.27, 0.05, 0.27), (0, -1, 0), 0.0), Mat("#3a3634", rough=1.0, pattern=lambda pl, pw, n: {
        "albedo": srgb("#3a3634") * (0.5 + 0.7 * fbm(pl * 90, 3))[:, None]}), root)
    char = Mat("#2a2220", rough=0.85, pattern=lambda pl, pw, n: {"albedo": srgb("#2a2220") * (0.7 + 0.5 * fbm(pw * 80, 2))[:, None],
                                                                 "emissive": srgb("#ff5a10") * (0.0 if blk else 2.5) * (fbm(pw * 50, 3) > 0.64).float()[:, None]})
    for k in range(18):
        a = TAU * k / 18 + 0.11 * (k % 3)
        da = 0.7 if k % 2 else -0.6
        r0, r1 = 0.22 - 0.02 * (k % 3), 0.15
        y = 0.03 + 0.02 * (k % 2)
        sc.add(sd_capsule((r0 * math.cos(a), y, r0 * math.sin(a)), (r1 * math.cos(a + da), y + 0.015, r1 * math.sin(a + da)), 0.011), char, root)
    for k in range(7):
        a = TAU * k / 7 + 0.4
        sc.add(sd_sphere(0.022), glow("#ff6a1a" if not blk else "#5a2a1a", 3.0 if not blk else 0.5),
               root * T(0.17 * math.cos(a), 0.045, 0.17 * math.sin(a)))
    B = root * T(0, 0.17 + hop, 0)
    hunch = 0.03 if blk else 0.0
    breath = 0.006 * math.sin(TAU * 2 * t)
    # the body: a ball of down, the head a smaller ball on it
    sc.add(sd_ellipsoid(0.13 + breath, 0.12 + breath, 0.13 + breath), dn, B * T(0, 0.0, -0.01))
    H = B * T(0, 0.15 - hunch, 0.04 + hunch) * RX(0.3 if blk else (-0.2 if win else 0.0))
    sc.add(sd_sphere(0.095), dn, H, blend=0.05)
    for k in range(10):   # tufts of down sticking out
        a, e = TAU * k * 0.618, (k * 0.37) % 1.0
        d = (0.14 * math.cos(a) * math.cos(e - 0.3), 0.12 * math.sin(e * 2 - 0.4), 0.13 * math.sin(a) * math.cos(e - 0.3))
        sc.add(sd_sphere(0.03), dn, B * T(*d), blend=0.03)
    # the face: big dark eyes with a catchlight, a little gold beak
    for sx in (-1, 1):
        E = H * T(sx * 0.045, 0.015, 0.075)
        if blk:
            sc.add(sd_ellipsoid(0.02, 0.005, 0.01), Mat("#1a1010", rough=0.4), E)
        else:
            sc.add(sd_sphere(0.024), Mat("#120806", rough=0.08, clearcoat=1.0), E)
            sc.add(sd_sphere(0.007), glow("#ffffff", 3.0), E * T(sx * 0.006, 0.01, 0.019))
            sc.add(sd_sphere(0.0045), glow("#ffd890", 2.0), E * T(-sx * 0.005, -0.009, 0.02))
    sc.add(sd_cone(0.04, 0.02, 0.003, 0.003), gold(), H * T(0, -0.022, 0.088) * RX(math.pi / 2 - 0.25) * T(0, -0.005, 0))
    # the crest: three tongues of flame, flickering
    col = "#7a706a" if blk else "#ffb02a"
    for k in range(3):
        a = (k - 1) * 0.45
        L = (0.09 + 0.02 * k % 2) * (1.6 if win else 1.0) * (0.85 + 0.25 * math.sin(TAU * (3 * t + k / 3)))
        sc.add(flame_tongue(L, 0.022), glow(col, 4.0 if not blk else 0.4), H * T(0.0, 0.075, -0.01 - 0.015 * k) * RZ(a) * RX(-0.35 - 0.15 * k))
    # the wings: little stubs of down, opened wide on a win (two beats per loop)
    for sx in (-1, 1):
        open_ = (0.9 + 0.35 * math.sin(TAU * 2 * t)) if win else 0.08 * math.sin(TAU * t)
        W = B * T(sx * 0.12, 0.03, -0.01) * RZ(sx * (0.25 + open_)) * RX(0.2)
        sc.add(sd_ellipsoid(0.03, 0.08, 0.06), dn, W * T(sx * 0.01, -0.035, 0), blend=0.02)
        if win:
            for k in range(3):
                sc.add(flame_tongue(0.09, 0.016), glow("#ff8a1a", 4.0), W * T(sx * 0.01, -0.06 - 0.01 * k, -0.02 + 0.025 * k) * RZ(sx * (2.2 + 0.25 * k)))
    # the tail: three long feathers ending in an eye of flame
    for k in range(3):
        a = (k - 1) * 0.4
        sway = 0.12 * math.sin(TAU * (t + k / 3))
        pts = bezier((0, 0.0, -0.1), (0.04 * (k - 1), 0.04, -0.22), (0.12 * (k - 1) + sway * 0.4, 0.14, -0.3), (0.16 * (k - 1) + sway, 0.26 + (0.08 if win else 0.0), -0.3), 6)
        chain(sc, pts, [0.018, 0.014, 0.011, 0.009, 0.007, 0.006], glow(col, 3.0 if not blk else 0.3), B, blend=0.01)
        sc.add(sd_ellipsoid(0.03, 0.04, 0.012), glow("#ff4a1a" if not blk else "#4a4240", 5.0 if not blk else 0.3), B * T(*pts[-1]) * RY(a))
        sc.add(sd_sphere(0.012), glow("#ffe88a" if not blk else "#7a7470", 7.0 if not blk else 0.3), B * T(*pts[-1]) * T(0, 0, 0.01))
    # embers rising from the nest (or smoke); a ring of fire on a win
    for k in range(6):
        u = (t + k / 6) % 1.0
        a = TAU * (k * 0.618 + 0.3 * u)
        r = 0.12 + 0.1 * (k % 2)
        if blk:
            sc.add(sd_sphere(0.02 + 0.03 * u), Mat("#7a7470", rough=1.0), root * T(r * math.cos(a), 0.15 + 0.55 * u, r * math.sin(a)))
        else:
            sc.add(sd_sphere(0.008 * (1 - u) + 0.003), glow("#ffb02a", 8.0), root * T(r * math.cos(a), 0.08 + 0.6 * u, r * math.sin(a)))
    if win:
        u = t % 0.5 * 2
        sc.add(sd_torus(0.2 + 0.12 * u, 0.008 * (1 - u) + 0.002), glow("#ff8a2a", 6.0 * (1 - u)), root * T(0, 0.06 + 0.5 * u, 0))
    return sc


SCALE = {"random": 1.4, "beginner": 1.3, "monte_carlo": 1.25, "basic_minmax": 1.3, "mcts": 1.25, "minmax": 1.3, "features": 1.3, "mcts_nnue": 1.3,
         "nnue193": 1.3, "resnet": 1.25, "dev": 1.25, "alphazero": 1.15, "baby": 1.45}
CAST = {"random": ("Gobelin chapardeur", goblin), "beginner": ("Orque éclaireur", orc_scout),
        "monte_carlo": ("Rôdeuse elfe", elf_ranger), "basic_minmax": ("Guerrier orque", orc_warrior),
        "mcts": ("Troll des collines", hill_troll), "minmax": ("Guerrier nain", dwarf_warrior), "features": ("Chaman orque", orc_shaman),
        "mcts_nnue": ("Chevalier elfe", elf_knight),
        "nnue193": ("Seigneur de guerre orque", orc_warlord), "dev": ("Troll de guerre", war_troll),
        "resnet": ("Archimage elfe", archmage), "alphazero": ("Dragon ancien", dragon),
        "baby": ("Poussin de phénix", phoenix_chick)}
EPIC = {"leg_" + k: f for k, (_, f) in CAST.items()}
NAMES = {"leg_" + k: n for k, (n, _) in CAST.items()}
