"""
models.py — the characters (robots of the AIs, the human) as functions
model(anim, t, side) → Scene, rendered by render.py.

Every piece is a miniature on a round base: the base tells the side (black:
obsidian and gold, white: porcelain and gold), the figure tells the player.
The figures are slightly turned to the right (HEADING); the app mirrors them
when they move left. Proportions are "chibi": big heads, so that the faces
and the eyes read at the size of a square.
"""
import math
from render import (KEY, DEV, Scene, Mat, X, T, RX, RY, RZ, vec, srgb, sd_sphere, sd_ellipsoid, sd_box, sd_capsule,
                    sd_cylinder, sd_torus, sd_cone, sd_plane_cut, fbm, vnoise, length, hash3)
import torch

TAU = 2 * math.pi
HEADING = math.radians(28)       # the figure turns this much to the right
BASE_TOP = 0.11                  # height of the top of the base


def wave(t, k=1, ph=0.0):
    return math.sin(TAU * (k * t + ph))


# ─── the base ───────────────────────────────────────────────────────────────
def gold():
    return Mat("#d9a441", metal=1.0, rough=0.28)


def base(sc, side):
    if side == 0:      # black: obsidian
        body = Mat("#16181e", metal=0.2, rough=0.22, clearcoat=1.0,
                   pattern=lambda pl, pw, n: {"albedo": srgb("#16181e") * (0.8 + 0.5 * fbm(pl * 9)[:, None])})
    else:              # white: porcelain with a faint vein
        body = Mat("#ece8e1", metal=0.0, rough=0.25, clearcoat=1.0,
                   pattern=lambda pl, pw, n: {"albedo": srgb("#ece8e1") * (0.9 + 0.12 * fbm(pl * 6)[:, None])})
    sc.add(sd_cylinder(0.045, 0.56, 0.035), body, T(0, 0.045, 0))
    sc.add(sd_cylinder(0.035, 0.50, 0.03), body, T(0, 0.09, 0))
    sc.add(sd_torus(0.535, 0.012), gold(), T(0, 0.088, 0))
    sc.add(sd_torus(0.49, 0.008), gold(), T(0, 0.124, 0))


# ─── materials ──────────────────────────────────────────────────────────────
def armor(hexcol, rough=0.38, lines=7.0, wear=0.35):
    base_c = srgb(hexcol)

    def pat(pl, pw, n):
        g = torch.frac(pl[:, 1] * lines + 0.5)
        groove = ((g < 0.05) | (g > 0.95)).float()
        w = fbm(pl * 14.0, 3)
        worn = ((w - 0.62).clamp_min(0) * 6 * wear).clamp(0, 1)
        a = base_c * (1 - 0.65 * groove)[:, None]
        a = a * (1 - worn[:, None]) + srgb("#b9bec6") * worn[:, None]
        r = torch.full_like(w, rough) + 0.3 * groove - 0.15 * worn
        return {"albedo": a, "rough": r}
    return Mat(hexcol, metal=0.85, rough=rough, pattern=pat)


def glow(hexcol, k=6.0):
    """A glowing material: it gives light, so it casts no shadow (sparks, embers, runes)."""
    return Mat(hexcol, metal=0.0, rough=0.2, emissive=hexcol, emit=k * 0.4, shadow=False)


# ─── NNUE dev: the Sentinel, a heavy war robot ──────────────────────────────
def painted(hexcol, paint="#c8361f", axis=0, lo=0.35, hi=0.65, rough=0.4):
    """armor with a band of war paint across local axis between lo and hi (fractions of ±1)."""
    a0 = armor(hexcol, rough=rough, lines=5.0)
    pc = srgb(paint)

    def pat(pl, pw, n):
        o = a0.pattern(pl, pw, n)
        x = pl[:, axis] / 0.2
        band = ((x > lo) & (x < hi)).float()
        chip = (fbm(pl * 22.0, 3) > 0.58).float()
        b = band * (1 - chip)
        o["albedo"] = o["albedo"] * (1 - b[:, None]) + pc * b[:, None]
        o["rough"] = o["rough"] * (1 - b) + 0.45 * b
        return o
    return Mat(hexcol, metal=0.8, rough=rough, pattern=pat)


def sentinel(anim, t, side):
    sc = Scene()
    base(sc, side)
    plate = armor("#5d6572", rough=0.34)
    dark = armor("#2a2e36", rough=0.5, lines=12, wear=0.15)
    paint = painted("#5d6572", axis=0, lo=0.15, hi=0.55)
    black = Mat("#07080a", metal=0.4, rough=0.12, clearcoat=1.0)
    red = "#ff2414"
    bob = lean = head_yaw = head_pitch = shake = step = 0.0
    visor, core = 7.0, 5.0
    arm_l, arm_r = 0.1, 0.25           # shoulder pitch (forward +)
    elbow_l, elbow_r = -0.55, -0.9
    sparks = []
    if anim == "idle":
        bob = 0.010 * wave(t)
        head_yaw = 0.2 * wave(t, 1, 0.1)
        visor = 6.0 + 3.0 * (0.5 + 0.5 * wave(t, 2))
        core = 4.0 + 2.5 * (0.5 + 0.5 * wave(t, 1, 0.25))
    elif anim == "move":
        step = math.sin(math.pi * t)
        lean = 0.25 * math.sin(math.pi * t)
        bob = 0.05 * math.sin(math.pi * t)
        arm_l, arm_r = 0.1 - 0.6 * step, 0.25 + 0.3 * step
        visor = 11.0
    elif anim == "blocked":
        shake = 0.06 * math.sin(TAU * 3 * t)
        head_yaw = 0.5 * math.sin(TAU * 2 * t)
        visor = 1.5 + 9.0 * (1.0 if (int(t * 12) % 3) else 0.1)
        core = 1.5
        for k in range(5):
            ph = (t * 2 + k * 0.23) % 1
            sparks.append((0.3 + 0.12 * math.cos(k * 2.1) + 0.1 * ph, 0.8 + 0.3 * ph - 0.25 * ph * ph,
                           0.06 * math.sin(k * 1.7), 0.02 * (1 - ph)))
    elif anim == "win":
        bob = 0.05 * abs(math.sin(TAU * t))
        arm_r, elbow_r = 2.6 + 0.2 * wave(t), -0.1       # cannon to the sky
        arm_l, elbow_l = 0.4, -1.6
        head_pitch = -0.28
        visor = 16.0 + 5.0 * wave(t, 2)
        core = 12.0 + 4.0 * wave(t, 2)
    body = RY(HEADING + shake) * T(0, bob, 0)
    y0 = BASE_TOP
    # legs: short, massive
    for sgn in (-1, 1):
        s_ = step * sgn * 0.6
        hip = body * T(0.13 * sgn, y0 + 0.30, 0)
        thigh = hip * RX(-0.5 * s_)
        sc.add(sd_capsule((0, 0, 0), (0, -0.09, 0.02), 0.08), dark, thigh)
        knee = thigh * T(0, -0.1, 0.03)
        sc.add(sd_box(0.07, 0.06, 0.05, 0.03), plate, knee * T(0, 0, 0.04))
        shin = knee * RX(0.4 * max(0.0, s_))
        sc.add(sd_capsule((0, 0, 0), (0, -0.07, -0.01), 0.085, 0.10), plate, shin)
        foot = shin * T(0, -0.1, 0.03)
        sc.add(sd_box(0.10, 0.045, 0.15, 0.035), dark, foot)
        sc.add(sd_box(0.08, 0.014, 0.03, 0.01), glow(red, 2.5), foot * T(0, -0.005, 0.16))
    torso = body * T(0, y0 + 0.36, 0) * RX(lean) * T(0, 0.24, 0)
    # pelvis, abdomen, chest (a V)
    sc.add(sd_box(0.16, 0.06, 0.12, 0.05), dark, torso * T(0, -0.22, 0))
    sc.add(sd_box(0.15, 0.08, 0.12, 0.05), dark, torso * T(0, -0.12, 0.0))
    sc.add(sd_box(0.29, 0.13, 0.18, 0.09), plate, torso * T(0, 0.04, 0), blend=0.03)
    sc.add(sd_box(0.12, 0.07, 0.03, 0.03), dark, torso * T(0, 0.02, 0.175))
    sc.add(sd_sphere(0.05), glow(red, core), torso * T(0, 0.02, 0.19))
    sc.add(sd_torus(0.062, 0.014), plate, torso * T(0, 0.02, 0.19) * RX(math.pi / 2))
    for k in range(3):
        for sgn in (-1, 1):
            sc.add(sd_box(0.05, 0.009, 0.02, 0.006), dark, torso * T(0.17 * sgn, 0.09 - 0.04 * k, 0.17))
    # backpack, exhausts
    sc.add(sd_box(0.18, 0.14, 0.08, 0.04), dark, torso * T(0, 0.04, -0.2))
    for sgn in (-1, 1):
        sc.add(sd_cylinder(0.08, 0.04, 0.012), plate, torso * T(0.1 * sgn, 0.18, -0.24))
        if anim in ("move", "win"):
            sc.add(sd_sphere(0.032), glow("#ff8a3a", 7.0), torso * T(0.1 * sgn, 0.27, -0.24))
    # arms
    for sgn, pitch, elbow in ((-1, arm_l, elbow_l), (1, arm_r, elbow_r)):
        sh = torso * T(0.36 * sgn, 0.1, 0) * RZ(0.1 * sgn) * RX(-pitch)
        pad = sh * T(0.03 * sgn, 0.07, 0) * RZ(-0.35 * sgn)
        sc.add(sd_box(0.15, 0.08, 0.15, 0.06), paint, pad)
        sc.add(sd_box(0.13, 0.03, 0.13, 0.025), dark, pad * T(0, -0.08, 0))
        sc.add(sd_capsule((0, 0, 0), (0, -0.14, 0), 0.06), dark, sh)
        el = sh * T(0, -0.15, 0) * RX(-elbow)
        sc.add(sd_sphere(0.065), plate, el)
        if sgn > 0:      # the cannon arm
            sc.add(sd_cylinder(0.13, 0.085, 0.025), plate, el * T(0, -0.14, 0))
            sc.add(sd_box(0.03, 0.09, 0.05, 0.015), dark, el * T(0.08, -0.12, 0))
            sc.add(sd_cylinder(0.06, 0.055, 0.012), dark, el * T(0, -0.31, 0))
            sc.add(sd_cylinder(0.025, 0.04, 0.006), glow(red, visor * 0.7), el * T(0, -0.37, 0))
            for k in range(3):
                sc.add(sd_torus(0.088, 0.009), dark, el * T(0, -0.05 - 0.065 * k, 0))
        else:            # the fist
            sc.add(sd_capsule((0, 0, 0), (0, -0.12, 0), 0.065, 0.075), plate, el)
            sc.add(sd_box(0.085, 0.075, 0.08, 0.04), dark, el * T(0, -0.21, 0.01))
            for k in range(4):
                sc.add(sd_box(0.012, 0.03, 0.02, 0.008), plate, el * T(-0.06 + 0.04 * k, -0.25, 0.08))
    # head: a big helmet, brow ridge, one red slit, jaw grill, swept fins
    head = torso * T(0, 0.27, 0.02) * RY(head_yaw) * RX(head_pitch)
    sc.add(sd_box(0.2, 0.15, 0.19, 0.11), plate, head * T(0, 0.09, 0))
    sc.add(sd_box(0.21, 0.035, 0.07, 0.03), dark, head * T(0, 0.13, 0.15) * RX(0.35))
    sc.add(sd_box(0.17, 0.04, 0.04, 0.03), black, head * T(0, 0.065, 0.165))
    sc.add(sd_capsule((-0.13, 0, 0), (0.13, 0, 0), 0.02), glow(red, visor), head * T(0, 0.065, 0.2))
    sc.add(sd_box(0.12, 0.06, 0.08, 0.04), dark, head * T(0, -0.04, 0.1))
    for k in range(5):
        sc.add(sd_box(0.008, 0.035, 0.01, 0.004), black, head * T(-0.06 + 0.03 * k, -0.045, 0.18))
    for sgn in (-1, 1):
        sc.add(sd_box(0.03, 0.09, 0.03, 0.02), plate, head * T(0.17 * sgn, 0.23, -0.06) * RX(-0.7) * RZ(0.3 * sgn))
        sc.add(sd_cylinder(0.035, 0.05, 0.015), dark, head * T(0.2 * sgn, 0.06, -0.01) * RZ(math.pi / 2))
    for (x, y, z, r) in sparks:
        if r > 0.002:
            sc.add(sd_sphere(r), glow("#ffd27a", 14.0), body * T(x, y0 + y, z))
    return sc


# ─── the human: an expressive face (a bust) ─────────────────────────────────
# A portrait of the user from their webcam photos (2026-11-14): the face's shape
# and skin come from a 3DMM fit (portrait.py → ref/human_face3d.npz: depth and
# albedo over the face, the 68 keypoints); tousled salt-and-pepper hair of
# medium length swept up and back, light grey-blue eyes, a grey stubble beard;
# a hooded zip sweatshirt with white drawstrings over a T-shirt (navy over
# white for Black, light grey over charcoal for White).
SKIN = "#d6a990"
_F3D = None


def face3d():
    """The baked face (portrait.py), as tensors on the render device."""
    global _F3D
    if _F3D is None:
        import os
        import numpy as np
        from scipy.ndimage import gaussian_filter
        from render import DEV
        r = np.load(os.path.join(os.path.dirname(__file__), "ref", "human_face3d.npz"))
        mask = r["mask"].astype(np.float32)
        from scipy.ndimage import binary_erosion
        core = binary_erosion(mask > 0, iterations=14).astype(np.float32)   # the edge of the fit: hair, ears
        soft = gaussian_filter(core, 7.0) * core                  # fades in from the face's edge
        alb = np.nan_to_num(r["albedo"]).astype(np.float32)
        med = np.median(r["albedo"][r["mask"]], 0)
        alb = alb * (srgb(SKIN).cpu().numpy() / med)[None, None]   # the photo's tone → SKIN
        H, W = mask.shape
        _F3D = {"depth": torch.tensor(r["depth"], device=DEV)[None, None],
                "out": torch.tensor(r["out"], device=DEV)[None, None],
                "albedo": torch.tensor(alb, device=DEV).permute(2, 0, 1)[None],
                "soft": torch.tensor(soft, device=DEV)[None, None],
                "x0": float(r["x0"]), "y0": float(r["y0"]), "step": float(r["step"]), "H": H, "W": W,
                "lm": [tuple(float(c) for c in v) for v in r["lm"]]}
    return _F3D


def face_sample(img, q):
    """Bilinear lookup of a face map (1, C, H, W) at head-local points q (x, y)."""
    F = face3d()
    gx = (q[:, 0] - F["x0"]) / F["step"] / (F["W"] - 1) * 2 - 1
    gy = (F["y0"] - q[:, 1]) / F["step"] / (F["H"] - 1) * 2 - 1
    g = torch.stack([gx, gy], -1)[None, None]
    return torch.nn.functional.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0]


def sd_face(q):
    """The face as a solid behind its surface z = depth(x, y), inside a bound."""
    F = face3d()
    z = face_sample(F["depth"], q)[0]
    d = (q[:, 2] - z) * 0.35
    o = face_sample(F["out"], q)[0] + 0.004                     # inside the outline (the cranium and jaw do the rest)
    d = torch.maximum(d, o)
    bound = sd_ellipsoid(0.215, 0.33, 0.36)(q - vec(0, -0.02, 0.0))
    return torch.maximum(torch.maximum(d, bound), -(q[:, 2] + 0.06))


def smoothstep(a, b, x):
    k = ((x - a) / (b - a)).clamp(0, 1)
    return k * k * (3 - 2 * k)


def hairline(q):
    """Height of the hairline over the head-local point q: high over the
    forehead (receding a little at the temples), above the ears on the sides,
    the nape at the back."""
    front = smoothstep(-0.02, 0.15, q[:, 2])
    temple = torch.exp(-((q[:, 0].abs() - 0.11) / 0.045) ** 2)
    fr = 0.205 + 0.03 * temple + 0.15 * (q[:, 0].abs() - 0.15).clamp_min(0)      # a forehead of normal height
    fr = fr - 0.04 * (1 - q[:, 0].abs() / 0.06).clamp_min(0)                    # a small V of hair in the middle (widow's peak)
    side = -0.08 - 0.08 * smoothstep(-0.02, -0.2, q[:, 2])          # the mane hangs to the jaw on the sides
    return front * fr + (1 - front) * side + 0.014 * (vnoise(q * 28.0) - 0.5)


def skin_mat(head=None, side=0):
    """Skin; with `head` (the head's transform): the stubble beard and moustache,
    and faint lines on the forehead, placed in the head's coordinates."""
    base_c = srgb(SKIN)

    def pat(pl, pw, n):
        q = head.to_local(pw) if head is not None else pl
        cheek = torch.exp(-(((q[:, 0].abs() - 0.14) / 0.06) ** 2 + ((q[:, 1] + 0.03) / 0.05) ** 2)) * (q[:, 2] > 0).float()
        mott = fbm(pl * 30.0, 3)
        a = base_c * (0.94 + 0.12 * mott)[:, None]
        a = a * (1 - 0.12 * cheek[:, None]) + srgb("#d9887a") * 0.12 * cheek[:, None]
        rough = 0.42 + 0.1 * mott
        if head is not None:
            # a grey stubble beard on the jaw, the chin, the upper lip (under the
            # photo's own, which is faint at this size), and forehead lines
            ax = q[:, 0].abs()
            beard = smoothstep(0.012, -0.012, q[:, 1] + 0.085 + 0.3 * (0.16 - ax).clamp_min(0)) * (q[:, 2] > -0.06).float()
            stache = smoothstep(-0.11, -0.122, q[:, 1]) * smoothstep(0.075, 0.055, ax) * (q[:, 2] > 0.2).float()
            lipzone = torch.exp(-((q[:, 0] / 0.075) ** 2 + ((q[:, 1] + 0.152) / 0.014) ** 2))
            beard = torch.maximum(beard, stache) * (1 - lipzone)
            beard = beard * smoothstep(-0.36, -0.3, q[:, 1])              # fades on the neck
            speck = fbm(q * 260.0, 2)
            grey = (fbm(q * 300.0 + 7.0, 2) > 0.45).float()
            if side == 0:      # a three-day beard, black for Black, light grey for White
                stubble = srgb("#211d1b") * (1 - 0.3 * grey[:, None]) + srgb("#3e3834") * 0.3 * grey[:, None]
            else:          # salt and pepper
                stubble = srgb("#3a3430") * (1 - 0.55 * grey[:, None]) + srgb("#dcd8d2") * 0.55 * grey[:, None]
            w = (beard * (0.6 + 0.35 * speck))[:, None]
            rough = rough + 0.25 * beard
            fore = smoothstep(0.115, 0.135, q[:, 1]) * smoothstep(0.23, 0.2, q[:, 1]) * (q[:, 2] > 0.1).float()
            lines = smoothstep(0.75, 0.95, torch.sin(q[:, 1] * 150 + 1.3 + 30 * q[:, 0] ** 2 + 2 * fbm(q * 20, 2))) * fore \
                * smoothstep(0.15, 0.06, ax)
            # the photo (its lighting removed): wrinkles, brows, stubble, pores
            F = face3d()
            ph = face_sample(F["albedo"], q).T
            wf = face_sample(F["soft"], q)[0] * smoothstep(-0.02, 0.06, q[:, 2])
            for sgn in (-1, 1):            # not on the eyes (modelled and animated)
                e = ((q[:, 0] - 0.085 * sgn) / 0.045) ** 2 + ((q[:, 1] - 0.033) / 0.024) ** 2
                wf = wf * (0.25 + 0.75 * smoothstep(0.5, 1.3, e))
            lw = vec(0.2126, 0.7152, 0.0722)
            r = ((ph @ lw) / (srgb(SKIN) @ lw)).clamp(0.2, 2.0)
            ph = ph * (r ** 1.1)[:, None] * (0.97 + 0.06 * mott)[:, None]      # the detail, more marked
            wf = wf * 0.75
            a = a * (1 - wf[:, None]) + ph * wf[:, None]
            a = a * (1 - w) + stubble * w
            a = a * (1 - 0.3 * lines[:, None])
            # the short hair over the forehead's top (the face's surface covers the hair's shell
            # there): painted above the hairline, its V in the middle included
            if side == 0:
                hc = srgb("#141210").expand_as(a)
            else:
                mix = (fbm(q * 320.0 + 9, 2) > 0.48).float()[:, None]
                hc = srgb("#2a2622") * (1 - mix) + srgb("#e2ded8") * mix
            hk = smoothstep(0.0, 0.03, q[:, 1] - hairline(q)) * (0.96 + 0.04 * fbm(q * 220.0, 2))
            hair_col = srgb(SKIN) * 0.92 * (1 - hk[:, None]) + hc * (0.85 + 0.3 * fbm(q * 300.0 + 2, 2))[:, None] * hk[:, None]
            hpaint = smoothstep(0.0, 0.006, q[:, 1] - hairline(q))
            a = a * (1 - hpaint[:, None]) + hair_col * hpaint[:, None]          # the same mix as the shell's
            rough = rough + 0.3 * hpaint
        return {"albedo": a, "rough": rough}
    return Mat(SKIN, rough=0.45, sss=0.55, pattern=pat)


def thunder_eye(gaze, k):
    """A glowing eye (the thunder armour): pale blue, white-hot round the gaze, k: its strength."""
    g = torch.nn.functional.normalize(vec(*gaze), dim=0)
    blue, white = srgb("#6cc0ff"), srgb("#ffffff")

    def pat(pl, pw, n):
        ang = torch.acos((torch.nn.functional.normalize(pl, dim=-1) @ g).clamp(-1, 1))
        core = smoothstep(0.9, 0.1, ang)
        return {"emissive": (blue * (1.4 + 1.0 * core)[:, None] + white * (3.2 * core ** 2)[:, None]) * k}
    return Mat("#d8efff", rough=0.1, clearcoat=1.0, pattern=pat, shadow=False)


def eye_mat(gaze, iris="#3f7fa0", ri=0.6, rp=0.24):
    """An eyeball looking along `gaze` (local): sclera, iris with fibres, pupil."""
    g = torch.nn.functional.normalize(vec(*gaze), dim=0)
    ic = srgb(iris)

    def pat(pl, pw, n):
        d = torch.nn.functional.normalize(pl, dim=-1)
        c = (d @ g).clamp(-1, 1)
        ang = torch.acos(c)                       # 0 at the centre of the iris
        # ri, rp: iris and pupil radii (radians)
        # angle around the gaze, for the fibres
        ref = torch.nn.functional.normalize(torch.linalg.cross(g.expand_as(d), vec(0, 1, 0).expand_as(d), dim=-1) + 1e-6, dim=-1)
        fib = torch.sin(torch.atan2((torch.linalg.cross(ref, d, dim=-1) * g).sum(-1), (ref * d).sum(-1)) * 40) * 0.5 + 0.5
        sclera = srgb("#f4efe9") * (1 - 0.25 * (ang / 1.6).clamp(0, 1) ** 3)[:, None]
        k = (ang / ri).clamp(0, 1)
        irisc = ic * (0.55 + 0.6 * (1 - k) + 0.25 * fib * k)[:, None]
        irisc = irisc * (1 - 0.7 * ((k > 0.85).float() * (k - 0.85) / 0.15))[:, None]     # limbal ring
        a = torch.where((ang < ri)[:, None], irisc, sclera)
        a = torch.where((ang < rp)[:, None], srgb("#050505").expand_as(a), a)
        # catchlights: the key light and a small second one, as painted in films
        hk = torch.nn.functional.normalize(KEY + vec(0, 0.53, 0.85), dim=0)
        h2 = torch.nn.functional.normalize(vec(0.5, 0.2, 1.0) + vec(0, 0.53, 0.85), dim=0)
        spot = ((n @ hk) > 0.975).float() + 0.6 * ((n @ h2) > 0.99).float()
        em = vec(1, 1, 1) * (spot.clamp(0, 1) * 2.5)[:, None]
        return {"albedo": a, "rough": torch.full_like(ang, 0.06), "emissive": em}
    return Mat("#ffffff", rough=0.05, clearcoat=1.5, pattern=pat)


def sd_lid(r, th, open_):
    """An eyelid: a spherical shell of radius r around the eye, kept above a plane
    through the eye's centre tilted by open_ (radians: 0 = closed at the middle,
    + opens upward)."""
    def f(p):
        shell = (length(p) - (r + th)).abs() - th
        n_y, n_z = math.cos(open_), math.sin(open_)
        plane = -(p[:, 1] * n_y - p[:, 2] * n_z)     # keeps the side above the plane
        return torch.maximum(shell, plane)
    return f


def sd_lower_lid(r, th, open_):
    def f(p):
        shell = (length(p) - (r + th)).abs() - th
        n_y, n_z = math.cos(open_), math.sin(open_)
        plane = (p[:, 1] * n_y - p[:, 2] * n_z)     # keeps the side below the plane
        return torch.maximum(shell, plane)
    return f


def lid_mat(edge, upper=True):
    """skin, with a dark lash line along the lid's edge (eye-local coordinates)."""
    sk = skin_mat()

    def pat(pl, pw, n):
        o = sk.pattern(pl, pw, n)
        el = torch.atan2(pl[:, 1], pl[:, 2])
        k = ((el - edge).abs() < (0.07 if upper else 0.05)).float() * (pl[:, 2] > 0).float() * (0.85 if upper else 0.4)
        dark = srgb("#3a2820") if upper else srgb("#9a6a58")
        o["albedo"] = o["albedo"] * (1 - k[:, None]) + dark * k[:, None]
        return o
    return Mat(SKIN, rough=0.45, sss=0.4, pattern=pat)


def curls(q, f=27.0):
    """Round curls: 1 at the centre of each cell of a jittered grid (the 2×2×2
    nearest), 0 between them; q in head units, f curls per unit."""
    p = q * f
    c0 = torch.floor(p - 0.5)
    best = torch.full_like(p[:, 0], 9.0)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                c = c0 + vec(dx, dy, dz)
                g = c + 0.2 + 0.6 * torch.stack([hash3(c), hash3(c + 3.1), hash3(c + 7.7)], 1)
                best = torch.minimum(best, ((p - g) ** 2).sum(-1))
    return (1 - torch.sqrt(best) / 0.75).clamp(0, 1)


def human(anim, t, side, outfit="plain", shades=True, armor=0):       # shades: glasses with a thick black frame
    """armor: 0..6, the campaign's armour (app @@SCENE_CAMPAIGN), one look per level:
    bronze, silver, gold, + the shield, + the sword, dazzling with sunglasses (human_armor);
    7, the thunder armour (app @@THUNDER): no glasses, the eyes glow and crackle with
    lightning, the base set all round with diamonds (diamond_rim).
    outfit: "plain" (a plain top, black or white by side; the default),
    "coat" (a long light-grey coat open on a plain white shirt), "hoodie" (a hooded zip sweatshirt) or "legendes" (a tunic, a cloak
    held by a brooch, a leather strap: the human in the Légendes set)."""
    sc = Scene()
    base(sc, side)
    thunder = armor >= 7
    if thunder:
        diamond_rim(sc, t, 1.3 if anim == "win" else 1.0)
    lip = Mat("#b08e84", rough=0.5, sss=0.2, clearcoat=0.15)
    mouth_in = Mat("#4a1418", rough=0.6)
    teeth = Mat("#f3efe6", rough=0.25, clearcoat=0.6)
    brow = Mat("#8a847c" if side == 1 else "#141313", rough=0.9)
    # expression parameters
    yaw, pitch, roll, bob = 0.0, 0.0, 0.0, 0.0
    gaze = (0.1, 0.0, 1.0)
    lid_up, lid_low = 0.62, -0.62       # opening angles: wide open, the eccentric's stare
    brow_in, brow_out = 0.0, 0.0        # heights of the inner / outer ends of the brows
    smile, open_m = 0.1, 0.0
    sweat = None
    happy_eyes = False
    if anim == "idle":
        bob = 0.008 * wave(t)
        yaw = 0.07 * wave(t, 1, 0.3)
        roll = 0.025 * wave(t, 1)
        gx = 0.35 * math.sin(TAU * t)
        gaze = (0.1 + gx, 0.05, 1.0)
        b = max(0.0, 1 - abs(t - 0.5) / 0.04)        # one blink
        lid_up = 0.62 - 1.1 * b
        lid_low = -0.62 + 0.4 * b
    elif anim == "move":
        pitch = 0.12 * math.sin(math.pi * t)
        yaw = 0.25
        gaze = (0.6, -0.05, 1.0)
        brow_in, brow_out = -0.02, 0.0
        lid_up = 0.22
        smile = 0.05
        bob = 0.03 * math.sin(math.pi * t)
    elif anim == "blocked":
        yaw = 0.18 * math.sin(TAU * 2 * t)
        pitch = 0.1
        gaze = (0.0, -0.35, 1.0)
        brow_in, brow_out = 0.035, -0.015
        lid_up = 0.4
        smile = -0.55
        sweat = (t % 1.0)
    elif anim == "win":
        bob = 0.04 * abs(math.sin(TAU * t))
        roll = 0.08 * wave(t)
        pitch = -0.1
        happy_eyes = True
        brow_in, brow_out = 0.03, 0.03
        smile, open_m = 0.8, 0.85
    y0 = BASE_TOP
    root = RY(HEADING * 0.3) * T(0, bob, 0)
    # bust: shoulders and chest, the neck
    if outfit == "legendes":
        tunic_c, cloak_c = ("#4a1c1e", "#18161a") if side == 0 else ("#3a5a34", "#e4dccb")
        tunic = Mat(tunic_c, rough=0.85, pattern=lambda pl, pw, n: {"albedo": srgb(tunic_c) * (0.8 + 0.3 * fbm(pl * 70, 2))[:, None]})
        cloak = Mat(cloak_c, rough=0.9, pattern=lambda pl, pw, n: {"albedo": srgb(cloak_c) * (0.82 + 0.25 * fbm(pl * 40, 3))[:, None]})
        sc.add(sd_ellipsoid(0.35, 0.2, 0.21), tunic, root * T(0, y0 + 0.16, 0))
        sc.add(sd_ellipsoid(0.27, 0.17, 0.17), tunic, root * T(0, y0 + 0.28, 0), blend=0.06)
        # the cloak draped on the shoulders and down the back, its collar, a brooch, a strap
        for sgn in (-1, 1):
            sc.add(sd_ellipsoid(0.15, 0.085, 0.17), cloak, root * T(0.2 * sgn, y0 + 0.3, -0.03) * RZ(-0.35 * sgn), blend=0.02)
        sc.add(sd_ellipsoid(0.33, 0.22, 0.09), cloak, root * T(0, y0 + 0.2, -0.16), blend=0.03)
        sc.add(sd_torus(0.11, 0.032), cloak, root * T(0, y0 + 0.41, -0.015) * RX(0.25))
        sc.add(sd_cylinder(0.008, 0.032, 0.004), gold(), root * T(0.12, y0 + 0.37, 0.12) * RX(1.1))
        sc.add(sd_sphere(0.013), glow("#ff4a3a" if side == 0 else "#4ad0ff", 3.0), root * T(0.12, y0 + 0.375, 0.128))
        sc.add(sd_box(0.022, 0.19, 0.012, 0.008), Mat("#4a301e", rough=0.6), root * T(-0.03, y0 + 0.24, 0.18) * RX(-0.35) * RZ(0.55))
    elif outfit == "plain":
        # a plain top, black for Black and white for White, a ribbed crew neck
        top_c = "#1a1b20" if side == 0 else "#ecebe6"
        top = Mat(top_c, rough=0.8, pattern=lambda pl, pw, n: {"albedo": srgb(top_c) * (0.9 + 0.12 * fbm(pl * 60, 2))[:, None]})
        sc.add(sd_ellipsoid(0.37, 0.2, 0.22), top, root * T(0, y0 + 0.16, 0))
        sc.add(sd_ellipsoid(0.28, 0.17, 0.18), top, root * T(0, y0 + 0.28, 0), blend=0.06)
        sc.add(sd_torus(0.09, 0.016), top, root * T(0, y0 + 0.4, 0.02) * RX(0.3))
    elif outfit == "coat":
        # the eccentric scientist: a long light-grey coat, its wide lapels open on a
        # plain white shirt, a dark polo collar
        coat_c = "#8c8b87" if side == 0 else "#a9a7a1"
        coat = Mat(coat_c, rough=0.7, pattern=lambda pl, pw, n: {"albedo": srgb(coat_c) * (0.86 + 0.18 * fbm(pl * 40, 3))[:, None]})

        shirt = Mat("#ece9e1", rough=0.8, pattern=lambda pl, pw, n: {"albedo": srgb("#ece9e1") * (0.9 + 0.1 * fbm(pl * 50, 2))[:, None]})   # plain
        lapel = Mat(coat_c, rough=0.65, pattern=lambda pl, pw, n: {"albedo": srgb(coat_c) * (0.95 + 0.1 * fbm(pl * 40, 2))[:, None]
                                                                         * (1 - 0.35 * smoothstep(0.045, 0.055, pl[:, 0].abs()))[:, None]})
        polo = Mat("#33343a", rough=0.85)
        sc.add(sd_ellipsoid(0.37, 0.2, 0.22), coat, root * T(0, y0 + 0.16, 0))
        sc.add(sd_ellipsoid(0.28, 0.17, 0.18), coat, root * T(0, y0 + 0.28, 0), blend=0.06)
        # the opening: a V of shirt down the front, the polo's collar and placket at the top
        sc.add(sd_ellipsoid(0.17, 0.2, 0.065), shirt, root * T(0, y0 + 0.21, 0.165) * RX(-0.15), blend=0.01)   # a wide opening (not a tie)
        sc.add(sd_torus(0.085, 0.016), polo, root * T(0, y0 + 0.39, 0.02) * RX(0.3))
        sc.add(sd_box(0.03, 0.06, 0.01, 0.006), polo, root * T(0, y0 + 0.34, 0.15) * RX(-0.5))
        for sgn in (-1, 1):
            # wide lapels folded back over the chest, the coat's raised collar behind the neck
            sc.add(sd_box(0.055, 0.14, 0.014, 0.012), lapel, root * T(0.105 * sgn, y0 + 0.25, 0.19) * RZ(0.36 * sgn) * RX(-0.25) * RY(-0.35 * sgn))
        sc.add(sd_torus(0.12, 0.03), coat, root * T(0, y0 + 0.38, -0.04) * RX(0.5), blend=0.02)
        btn = Mat("#9a9a96", rough=0.4)
        for k in range(2):
            sc.add(sd_cylinder(0.004, 0.012), btn, root * T(0.13, y0 + 0.12 + 0.08 * k, 0.205) * RX(1.35))
    else:
        # a hooded zip sweatshirt: fleece, the hood bunched behind the neck, the
        # zip, two white drawstrings; the T-shirt's crew neck in the opening
        hood_c, tee_c = ("#1f2739", "#ebe9e4") if side == 0 else ("#d6d3cd", "#2b2e36")
        fleece = Mat(hood_c, rough=0.85, pattern=lambda pl, pw, n: {"albedo": srgb(hood_c) * (0.85 + 0.22 * fbm(pl * 90, 3))[:, None]})
        tee = Mat(tee_c, rough=0.75)
        sc.add(sd_ellipsoid(0.37, 0.2, 0.22), fleece, root * T(0, y0 + 0.16, 0))
        sc.add(sd_ellipsoid(0.28, 0.17, 0.18), fleece, root * T(0, y0 + 0.28, 0), blend=0.06)
        sc.add(sd_torus(0.12, 0.034), fleece, root * T(0, y0 + 0.37, -0.03) * RX(0.42), blend=0.02)           # the hood's rim
        sc.add(sd_ellipsoid(0.17, 0.1, 0.085), fleece, root * T(0, y0 + 0.42, -0.15) * RX(-0.3), blend=0.03)  # the hood, folded
        sc.add(sd_torus(0.082, 0.011), tee, root * T(0, y0 + 0.385, 0.02) * RX(0.3))
        metal = Mat("#9aa0a8", metal=1.0, rough=0.3)

        def chest_z(x, y):        # the front of the two ellipsoids of the chest at (x, y - y0)
            z = 0.0
            for (rx, ry, rz, cy) in ((0.37, 0.2, 0.22, 0.16), (0.28, 0.17, 0.18, 0.28)):
                k = 1 - (x / rx) ** 2 - ((y - cy) / ry) ** 2
                if k > 0:
                    z = max(z, rz * math.sqrt(k))
            return z

        def on_chest(pts, r, mat, lift=0.0):
            q = [(x, y0 + y, chest_z(x, y) + lift) for x, y in pts]
            for a_, b_ in zip(q[:-1], q[1:]):
                sc.add(sd_capsule(a_, b_, r), mat, root)
            return q
        on_chest([(0, 0.04 + 0.04 * k) for k in range(9)], 0.006, metal, 0.002)                        # the zip
        sc.add(sd_box(0.011, 0.016, 0.004, 0.003), metal, root * T(0, y0 + 0.34, chest_z(0, 0.34) + 0.006) * RX(-0.7))
        cord = Mat("#f0eee9", rough=0.6)
        for sgn in (-1, 1):
            q = on_chest([(sgn * (0.062 + 0.004 * k), 0.37 - 0.035 * k) for k in range(8)], 0.0065, cord, 0.005)
            sc.add(sd_torus(0.009, 0.003), metal, root * T(*q[0]) * RX(1.2))
            end = q[-1]
            sc.add(sd_capsule(end, (end[0], end[1] - 0.028, end[2] + 0.004), 0.0075), metal, root)   # the aglet
    sc.add(sd_capsule((0, 0, 0), (0, 0.15, 0.01), 0.078), skin_mat(), root * T(0, y0 + 0.38, 0))
    head = root * T(0, y0 + 0.72, 0.02) * RY(yaw) * RX(pitch - 0.42) * RZ(roll)   # faces the camera
    skin = skin_mat(head, side)
    # head: the face (from the photos), the cranium, the jaw behind the face, the ears
    sc.add(sd_face, skin, head)
    sc.add(sd_ellipsoid(0.2, 0.236, 0.262), skin, head * T(0, 0.05, -0.04), blend=0.04)   # a round skull, wide, flatter on top
    sc.add(sd_ellipsoid(0.13, 0.12, 0.15), skin, head * T(0, -0.13, -0.045), blend=0.05)
    for sgn in (-1, 1):
        ear = head * T(0.18 * sgn, -0.01, -0.02) * RY(0.6 * sgn)
        sc.add(sd_ellipsoid(0.045, 0.08, 0.022), skin, ear, blend=0.012)
        sc.add(sd_ellipsoid(0.027, 0.054, 0.016), skin, ear * T(0, 0, 0.02), op="sub", blend=0.01)
    # eyes in sockets under the brow; light grey-blue irises
    lm = face3d()["lm"]
    er = 0.042
    for sgn in (-1, 1):
        ec = head * T(0.085 * sgn, 0.032, 0.195)
        sc.add(sd_sphere(er + 0.007), skin, ec * T(0, 0.003, 0.004), op="sub", blend=0.016)
        if thunder and thunder_surge(anim, t):   # the thunder armour's surges: the eyes glow and crackle (thunder_bolts)
            sc.add(sd_sphere(er), thunder_eye(gaze, (1.6, 2.2, 1.2)[thunder_surge(anim, t) - 1]), ec)
            sc.add(sd_lid(er, 0.005, lid_up), lid_mat(lid_up), ec, blend=0.005)
            sc.add(sd_lower_lid(er, 0.006, lid_low), lid_mat(lid_low, False), ec, blend=0.006)
        elif happy_eyes:   # closed, curved happily
            sc.add(sd_lid(er, 0.006, -0.1), skin, ec, blend=0.01)
            sc.add(sd_lower_lid(er, 0.006, 0.1), skin, ec, blend=0.01)
            sc.add(sd_capsule((-0.042, -0.005, 0), (0, 0.011, 0), 0.006), Mat("#2c1a12", rough=0.6), ec * T(0, 0, er + 0.01))
            sc.add(sd_capsule((0, 0.011, 0), (0.042, -0.005, 0), 0.006), Mat("#2c1a12", rough=0.6), ec * T(0, 0, er + 0.01))
        else:
            sc.add(sd_sphere(er), eye_mat(gaze, iris="#5e4a3a", ri=0.42, rp=0.2), ec)
            sc.add(sd_lid(er, 0.005, lid_up), lid_mat(lid_up), ec, blend=0.005)
            sc.add(sd_lower_lid(er, 0.006, lid_low), lid_mat(lid_low, False), ec, blend=0.006)
        # brows: along the photo's keypoints (17–21, 22–26), raised by the expression
        pts = lm[17:22] if sgn < 0 else lm[22:27][::-1]          # from the outer end to the inner one
        bp = []
        for k, (x, y, z) in enumerate(pts):
            f = k / 4
            bp.append((x, y + brow_out * (1 - f) + brow_in * f + 0.008, z + 0.002))
        for k in range(4):
            sc.add(lambda q, a_=bp[k], b_=bp[k + 1], r0=0.006 + 0.001 * k: sd_capsule(a_, b_, r0, r0 + 0.001)(q) - 0.003 * fbm(q * 400.0, 2),
                   brow, head, blend=0.003)                                       # bushy
    if shades and not thunder:   # glasses with a thick black frame (squarish, rounded corners); the lenses, clear, are not drawn
        frame = Mat("#0b0b0d", rough=0.25, clearcoat=1.0)
        for sgn in (-1, 1):
            c = head * T(0.094 * sgn, 0.03, 0.264) * RY(0.16 * sgn) * RX(-0.05)

            def rim(q):
                outer = sd_box(0.074, 0.058, 0.009, 0.022)(q)
                inner = sd_box(0.058, 0.043, 0.02, 0.015)(q)
                return torch.maximum(outer, -inner)
            sc.add(rim, frame, c)
            if armor >= 6:   # the campaign won: sunglasses, dark mirrored lenses with a gold glint
                lens_c = srgb("#101626")

                def lens_pat(pl, pw, n):
                    g = (pl[:, 1] / 0.05 + 0.5).clamp(0, 1)
                    return {"albedo": lens_c * (0.6 + 0.8 * g)[:, None]}
                sc.add(sd_box(0.062, 0.047, 0.004, 0.015), Mat("#101626", metal=0.8, rough=0.04, clearcoat=2.0, pattern=lens_pat), c * T(0, 0, 0.004))
            # the arms: from the frame's outer corner along the side of the head to the ear
            sc.add(sd_capsule((0.166 * sgn, 0.05, 0.245), (0.212 * sgn, 0.045, 0.1), 0.009, 0.008), frame, head)
            sc.add(sd_capsule((0.212 * sgn, 0.045, 0.1), (0.212 * sgn, 0.03, -0.02), 0.008, 0.007), frame, head)
        # the bridge: an arch over the nose from one rim to the other (straight at z 0.268
        # it ran inside the nose, whose skin is at z 0.278 between the eyes: invisible)
        for sgn in (-1, 1):
            sc.add(sd_capsule((0.036 * sgn, 0.045, 0.268), (0.0, 0.05, 0.29), 0.008), frame, head)
    # a real beard and moustache: a layer over the face's surface, the lips left bare
    beard_dark = srgb("#141210") if side == 0 else srgb("#2a2622")
    beard_light = srgb("#2c2824") if side == 0 else srgb("#dcd8d2")

    def beard_pat(pl, pw, n):
        q = head.to_local(pw)
        strands = fbm(torch.stack([q[:, 0] * 260, q[:, 1] * 40, q[:, 2] * 260], 1), 3)
        hair_mix = fbm(torch.stack([q[:, 0] * 420, q[:, 1] * 90, q[:, 2] * 420], 1) + 9, 2)       # strand by strand
        mix = smoothstep(0.38, 0.62, hair_mix)[:, None] * (0.25 if side == 0 else 0.8)
        a = beard_dark * (1 - mix) + beard_light * mix
        a = a * (0.7 + 0.5 * strands)[:, None]
        return {"albedo": a, "rough": torch.full_like(q[:, 0], 0.85)}

    def beard(q):
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        ax = x.abs()
        thick = 0.011 + 0.01 * smoothstep(-0.16, -0.27, y)                 # fuller on the chin
        surf = sd_face(q) - thick * 0.35 - 0.004
        bline = -0.115 - 0.45 * (0.15 - ax).clamp_min(0)                  # the beard's upper edge, low on the cheeks
        region = y - bline
        stache = torch.maximum(torch.maximum((y + 0.122).abs() - 0.013 - 0.006 * smoothstep(0.03, 0.07, ax), ax - 0.075), -z + 0.2)
        region = torch.minimum(region, stache)
        lips = (torch.sqrt((x / 0.07) ** 2 + ((y + 0.153) / 0.019) ** 2) - 1) * 0.02
        return torch.maximum(torch.maximum(surf, region), torch.maximum(-lips, -(y + 0.36)))
    sc.add(beard, Mat("#141210", rough=0.85, pattern=beard_pat), head)
    # AirPods: a glossy white bud in each ear, its stem down along the cheek
    pod = Mat("#f6f6f4", rough=0.12, clearcoat=1.2)
    for sgn in (-1, 1):
        ear = head * T(0.18 * sgn, -0.01, -0.02) * RY(0.6 * sgn)
        sc.add(sd_ellipsoid(0.017, 0.015, 0.014), pod, ear * T(0, -0.012, 0.024))
        sc.add(sd_capsule((0, -0.016, 0.03), (0.004 * sgn, -0.062, 0.042), 0.0065, 0.006), pod, ear)
    # mouth: lips along a curve (smile > 0: corners up), the mouth open by open_m
    mw = 0.074
    pts = []
    for k in range(7):
        x = -mw + 2 * mw * k / 6
        y = smile * 0.06 * (x / mw) ** 2 - smile * 0.015
        pts.append((x, y))
    mouth = head * T(0, -0.151, 0.284)
    if open_m > 0.05:
        sc.add(sd_ellipsoid(mw * 0.95, 0.02 + 0.034 * open_m, 0.05), mouth_in, mouth * T(0, -0.03 * open_m + smile * 0.01, -0.06))
        sc.add(sd_ellipsoid(mw * 1.0, 0.022 + 0.034 * open_m, 0.07), skin, mouth * T(0, -0.03 * open_m + smile * 0.01, 0.0), op="sub", blend=0.01)
        if smile > 0.3:
            sc.add(sd_box(mw * 0.7, 0.011, 0.015, 0.006), teeth, mouth * T(0, 0.0 + smile * 0.008, -0.03))
            sc.add(sd_ellipsoid(mw * 0.55, 0.018, 0.035), Mat("#b8565a", rough=0.4, sss=0.4), mouth * T(0, -0.032 * open_m, -0.055))
    gap = 0.003 + 0.045 * open_m
    for (x0, y0_), (x1, y1) in zip(pts[:-1], pts[1:]):
        z0, z1 = -0.036 * (x0 / mw) ** 2, -0.036 * (x1 / mw) ** 2
        w0, w1 = 1 - 0.55 * (x0 / mw) ** 2, 1 - 0.55 * (x1 / mw) ** 2       # thinner at the corners
        sc.add(sd_capsule((x0, y0_ + gap, z0), (x1, y1 + gap, z1), 0.004 * w0, 0.004 * w1), lip, mouth, blend=0.006)
        sc.add(sd_capsule((x0, y0_ - gap - 0.004, z0), (x1, y1 - gap - 0.004, z1), 0.006 * w0, 0.006 * w1), lip, mouth, blend=0.006)
    if open_m <= 0.05:
        for (x0, y0_), (x1, y1) in zip(pts[:-1], pts[1:]):
            z0, z1 = -0.036 * (x0 / mw) ** 2, -0.036 * (x1 / mw) ** 2
            sc.add(sd_capsule((x0, y0_, z0), (x1, y1, z1), 0.0026), mouth_in, mouth * T(0, 0, 0.004))
    # hair: tousled salt and pepper, swept up and back, over the cranium above
    # the hairline, with locks; strands run front to back on top, down on the sides
    def hair_pat(pl, pw, n):
        q = head.to_local(pw)
        if side == 0:      # black for Black
            hc = srgb("#141210")
        else:              # salt and pepper for White: dark and white hairs mixed
            mix = (fbm(q * 320.0 + 9, 2) > 0.48).float()[:, None]
            hc = srgb("#2a2622") * (1 - mix) + srgb("#e2ded8") * mix
        above = q[:, 1] - hairline(q)
        k = smoothstep(0.0, 0.03, above) * (0.96 + 0.04 * fbm(q * 220.0, 2))     # sparser at the hairline
        a = srgb(SKIN) * 0.92 * (1 - k[:, None]) + hc * (0.85 + 0.3 * fbm(q * 300.0 + 2, 2))[:, None] * k[:, None]
        return {"albedo": a, "rough": 0.75 + 0.15 * k}
    hair_m = Mat("#7a756f", rough=0.7, pattern=hair_pat)

    def hair(p):    # nearly shaved: a thin shell over the cranium, above the hairline
        cran = sd_ellipsoid(0.2, 0.236, 0.262)(p - vec(0, 0.05, -0.04))
        above = p[:, 1] - hairline(p)
        side_w = smoothstep(0.08, 0.17, p[:, 0].abs())                  # short hair is a little fuller on the sides
        d = cran - (0.002 + (0.008 + 0.006 * side_w) * smoothstep(-0.005, 0.04, above))
        return torch.maximum(d, -above * 0.5)
    sc.add(hair, hair_m, head)
    import random
    rng = random.Random(7)
    for k in range(0):              # (no wild locks any more: a tidy curly head)
        th = rng.uniform(-2.6, 2.6)                   # around the head (0 = front)
        el = rng.uniform(-0.45, 0.85)                 # height above the ear line
        if abs(th) < 1.0:
            th = math.copysign(rng.uniform(1.0, 2.6), th)   # not over the face: the sides and the back
        dirn = (math.sin(th) * math.cos(el), math.sin(el), math.cos(th) * math.cos(el))
        a0 = (dirn[0] * 0.2, 0.06 + dirn[1] * 0.29, -0.045 + dirn[2] * 0.265)
        ln = rng.uniform(0.07, 0.13)
        out = (dirn[0] * 1.0 + rng.uniform(-0.3, 0.3), dirn[1] * 0.2 + rng.uniform(-0.25, 0.15), dirn[2] * 0.5 - 0.5)
        nn = math.sqrt(sum(c * c for c in out))
        a1 = tuple(a0[i] + out[i] / nn * ln for i in range(3))
        sc.add(sd_capsule(a0, a1, rng.uniform(0.024, 0.034), 0.006), hair_m, head, blend=0.03)
    if sweat is not None:
        ph = sweat
        sc.add(sd_ellipsoid(0.018, 0.028, 0.018), Mat("#9ad8ff", rough=0.05, clearcoat=2.0, metal=0.0),
               head * T(0.23, 0.12 - 0.16 * ph, 0.12))
    if armor > 0:
        human_armor(sc, root, head, y0, side, armor, anim, t)
    return sc


def human_armor(sc, root, head, y0, side, level, anim, t):
    """The campaign's armour, over the bust of human() (root: the bust, head: the head's
    frame, y0: the top of the base), one look per finished level (app @@SCENE_CAMPAIGN):
    1 a plain bronze breastplate, gorget, pauldrons and helmet; 2 silver, engraved, with
    gold trims, a crest and a gem; 3 gold, engraved more finely, platinum trims, wings on
    the helmet and more gems; 4 + an oval shield; 5 + a sword on the back; 6 (the campaign
    won) a dazzling white gold with glowing trims and glints that flare over it (human()
    also gives it sunglasses). The gems: red for Black, blue for White.
    7, the thunder armour (app @@THUNDER, a surprise outside the campaign): the armour of a
    storm god of the northern myths, storm silver engraved with runes glowing blue, gold
    trims, great silver wings on the helmet, a silver shield with the player's name in gold
    and brilliants (shield_thunder); instead of the sword, a great sword of diamond planted
    in the base (diamond_sword), lightning that strikes it, crawls over the armour and
    crackles from the eyes (thunder_bolts); human() adds the glowing eyes and the base set
    with diamonds (diamond_rim)."""
    enamel_c, gem_c = ("#6a0f1c", "#ff3a2a") if side == 0 else ("#163a8a", "#4ad0ff")
    tier = 0 if level == 1 else 1 if level == 2 else 4 if level >= 7 else 3 if level >= 6 else 2   # bronze, silver, gold, dazzling, thunder
    if tier == 4:
        enamel_c, gem_c = "#0e1f4a", "#9fdcff"
    plate_c = ("#b8763a", "#d3d8df", "#e0ae40", "#ffd75e", "#aab4c2")[tier]
    trim_c = ("#6e421d", "#e0b04a", "#f2ecdc", "#fffaf0", "#f0c048")[tier]
    etch_k = (0.0, 90.0, 150.0, 150.0, 60.0)[tier]          # the engraved scrollwork's frequency (0: none)
    pc_ = srgb(plate_c)
    patina = srgb("#3f6a58")

    def plate_pat(pl, pw, n):     # polished plates; bronze: a little green patina; else an engraved scrollwork
        a = pc_ * (0.9 + 0.15 * fbm(pl * 30, 2))[:, None]
        r = torch.full_like(a[:, 0], (0.3, 0.2, 0.18, 0.1, 0.12)[tier])
        if tier == 0:
            g = smoothstep(0.68, 0.8, fbm(pl * 18, 3)) * 0.35
            a = a * (1 - g[:, None]) + patina * g[:, None]
            r = r + 0.3 * g
        else:
            k = etch_k
            scroll = torch.sin(pl[:, 0] * k + 4 * torch.sin(pl[:, 1] * k * 0.66)) * torch.sin(pl[:, 1] * k * 0.9 + 3 * torch.sin(pl[:, 2] * k * 0.8))
            etch = smoothstep(0.82, 0.95, scroll.abs())
            a = a * (1 - 0.35 * etch)[:, None]
            r = r + 0.25 * etch
            if tier == 4:   # the runes: the engraving glows blue, a pulse running through it
                pulse = (0.5 + 0.5 * torch.sin(pl[:, 1] * 12 - TAU * t * (2 if win else 1))) ** 3
                rune = smoothstep(0.9, 0.97, scroll.abs())
                em = srgb("#5ab8ff") * (rune * pulse * 1.2 * shine)[:, None]
                if corona:     # the surges' arcs light the silver round them (thunder_bolts fills corona)
                    P = torch.tensor([c for c, _ in corona], dtype=torch.float32, device=pw.device)
                    w = torch.tensor([k for _, k in corona], dtype=torch.float32, device=pw.device)
                    g = (torch.exp(-torch.cdist(pw, P) ** 2 / 0.022 ** 2) * w[None]).sum(1).clamp(0, 2.5)
                    em = em + srgb("#3f9dff") * g[:, None] * 1.3
                return {"albedo": a, "rough": r, "emissive": em}
        return {"albedo": a, "rough": r}
    win = anim == "win"
    corona = []    # (world point, strength): where the arcs light the plates (thunder_bolts)
    shine = 1.0 + (0.8 + 0.4 * wave(t, 2) if win else 0.25 * wave(t))
    plate = Mat(plate_c, metal=1.0, rough=0.2, clearcoat=(0.2, 0.4, 0.6, 1.0, 1.0)[tier], pattern=plate_pat)
    if tier == 3:   # the trims give light, softly pulsing
        trim = Mat(trim_c, metal=1.0, rough=0.08, clearcoat=1.0, emissive="#ffe9a8", emit=0.35 * shine)
    else:
        trim = Mat(trim_c, metal=1.0, rough=0.22 if tier else 0.4, clearcoat=0.6 if tier else 0.1)
    gem = glow(gem_c, (3.5 if tier < 3 else 6.0) * shine)
    if tier == 4:
        trim = Mat(trim_c, metal=1.0, rough=0.1, clearcoat=1.0)
    # the breastplate over the chest, a ridge down the middle; the gorget round the neck;
    # the pauldrons, three plates on each shoulder
    sc.add(sd_ellipsoid(0.39, 0.215, 0.238), plate, root * T(0, y0 + 0.16, 0))
    sc.add(sd_ellipsoid(0.298, 0.185, 0.197), plate, root * T(0, y0 + 0.28, 0), blend=0.05)
    sc.add(sd_capsule((0, y0 + 0.05, 0.236), (0, y0 + 0.2, 0.238), 0.008), trim, root)
    sc.add(sd_capsule((0, y0 + 0.2, 0.238), (0, y0 + 0.35, 0.185), 0.008), trim, root)
    sc.add(sd_torus(0.098, 0.03), plate, root * T(0, y0 + 0.405, 0.01) * RX(0.3))
    sc.add(sd_torus(0.104, 0.008), trim, root * T(0, y0 + 0.43, 0.012) * RX(0.3))
    for sgn in (-1, 1):
        for k in range(3):
            lame = root * T(0.275 * sgn, y0 + 0.34 - 0.05 * k, 0.0) * RZ(-0.55 * sgn)
            sc.add(sd_plane_cut(sd_ellipsoid(0.15 - 0.012 * k, 0.085, 0.18 - 0.01 * k), (0, -1, 0), 0.0), plate, lame)
            sc.add(sd_plane_cut(sd_torus(0.15 - 0.012 * k, 0.006), (0, -1, 0), 0.0), trim, lame * T(0, 0.003, 0))
        sc.add(sd_sphere(0.016), trim, root * T(0.3 * sgn, y0 + 0.43, 0.06))   # a stud on each pauldron
    if tier >= 1:     # a gem in a setting on the chest
        sc.add(sd_torus(0.026, 0.008), trim, root * T(0, y0 + 0.235, 0.232) * RX(1.35))
        sc.add(sd_sphere(0.02), gem, root * T(0, y0 + 0.235, 0.236))
    if tier >= 2:     # gold: two more gems down the ridge, a filigree arc on the chest
        for sgn in (-1, 1):
            for k in range(6):
                u = k / 5
                a0 = (0.035 + 0.13 * u) * sgn, y0 + 0.29 - 0.12 * u * u, 0.205 + 0.03 * u - 0.06 * u * u
                b0 = (0.035 + 0.13 * (u + 0.2)) * sgn, y0 + 0.29 - 0.12 * (u + 0.2) ** 2, 0.205 + 0.03 * (u + 0.2) - 0.06 * (u + 0.2) ** 2
                if k < 5:
                    sc.add(sd_capsule(a0, b0, 0.006), trim, root)
        for y in (0.11, 0.17):
            sc.add(sd_sphere(0.013), gem, root * T(0, y0 + y, 0.24))
    # the helmet: a dome over the cranium with the face left bare, a band above the
    # brows, cheek guards; a crest along the top from silver on, wings from gold on
    def dome(q):
        d = sd_ellipsoid(0.224, 0.258, 0.285)(q - vec(0, 0.06, -0.045))
        face = sd_box(0.168, 0.2, 0.3, 0.03)(q - vec(0, -0.115, 0.2))
        return torch.maximum(torch.maximum(d, -face), -(q[:, 1] + 0.16))
    sc.add(dome, plate, head)

    def band(q):
        e = sd_ellipsoid(0.229, 0.262, 0.29)(q - vec(0, 0.06, -0.045))
        return torch.maximum(e.abs() - 0.008, (q[:, 1] - 0.1).abs() - 0.017)
    sc.add(band, trim, head)
    for sgn in (-1, 1):
        sc.add(lambda q: torch.maximum(sd_ellipsoid(0.232, 0.27, 0.29)(q - vec(0, 0.04, -0.045)).abs() - 0.01,
                                       torch.maximum(-(q[:, 0] * sgn) + 0.16, torch.maximum(q[:, 1] - 0.05, -(q[:, 1] + 0.2)))),
               plate, head, blend=0.01)
    if tier == 0:     # bronze: a low ridge along the top
        sc.add(lambda q: torch.maximum(sd_ellipsoid(0.232, 0.27, 0.295)(q - vec(0, 0.06, -0.045)), q[:, 0].abs() - 0.01),
               trim, head)
    else:
        def crest(q):
            big = sd_ellipsoid(0.24, 0.335 + 0.03 * (tier == 3), 0.32)(q - vec(0, 0.05, -0.05))
            fin = (q[:, 0].abs() - 0.013).clamp_min(-1)
            return torch.maximum(torch.maximum(big, fin), -(q[:, 1] - 0.18))
        sc.add(crest, trim, head)
        sc.add(sd_sphere(0.016), gem, head * T(0, 0.1, 0.262))
    if tier >= 2:
        for sgn in (-1, 1):
            nf = 5 if tier == 2 else 7 if tier == 3 else 9
            wing = Mat("#eef2f8", metal=1.0, rough=0.14, clearcoat=1.0) if tier == 4 else trim   # the thunder armour: great silver wings
            for k in range(nf):        # the wings: broad feathers, fanned up and back
                f = head * T(0.21 * sgn, 0.11, -0.03) * RY(-0.35 * sgn) * RZ(-(0.2 + 0.85 * k / (nf - 1)) * sgn)
                ln = (0.11 if tier == 2 else 0.135 if tier == 3 else 0.2) - (0.012 if tier < 4 else 0.02) * k * 5 / (nf - 1)
                sc.add(sd_ellipsoid(0.008 if tier < 4 else 0.016, ln, 0.026 if tier < 4 else 0.045), wing, f * T(0, ln * 0.82, 0))
            sc.add(sd_sphere(0.012), gem, head * T(0.2 * sgn, 0.1, 0.05))
    sh = root * T(0.42, y0 + 0.22, 0.2) * RY(-0.35) * RZ(-0.1) * RX(-0.15)
    if level >= 4:
        # an oval shield leaning on the base at the figure's right, enamelled, a rim and a
        # star with a gem at its centre
        sc_e = srgb(enamel_c)
        enamel = Mat(enamel_c, metal=0.3, rough=0.18, clearcoat=1.0,
                     pattern=lambda pl, pw, n: {"albedo": sc_e * (0.85 + 0.3 * fbm(pl * 25, 2))[:, None]})
        if tier == 4:
            shield_thunder(sc, sh, plate, trim, t, shine)
        else:
            sc.add(sd_ellipsoid(0.16, 0.215, 0.03), enamel, sh)
        sc.add(lambda q: torch.maximum(sd_ellipsoid(0.172, 0.228, 0.036)(q), -sd_ellipsoid(0.148, 0.2, 0.5)(q)), trim, sh)   # the rim: a ring
        if tier != 4:
            for k in range(4):           # the star: four bars, eight rays
                sc.add(sd_box(0.014, 0.1 if k % 2 == 0 else 0.075, 0.008, 0.006), trim, sh * T(0, 0, 0.03) * RZ(k * math.pi / 4))
            sc.add(sd_sphere(0.022), gem, sh * T(0, 0, 0.038))
        if tier == 3:   # dazzling: a ring of small gems round the star
            for k in range(8):
                a_ = k * math.pi / 4 + math.pi / 8
                sc.add(sd_sphere(0.011), gem, sh * T(0.115 * math.cos(a_), 0.155 * math.sin(a_), 0.032))
    if tier == 4:
        diamond_sword(sc, root, y0, trim, anim, t)
        thunder_bolts(sc, root, head, y0, anim, t, [(-0.085, 0.032, 0.195), (0.085, 0.032, 0.195)], corona)
    elif level >= 5:
        # a sword planted point down in the base at the figure's left, leaning on it (the
        # shield's counterpart): a guard, a dark leather grip, a gem in the pommel, a plain
        # steel blade, polished like a mirror on the dazzling armour (the campaign won)
        leather = Mat("#2a1a12", rough=0.7, pattern=lambda pl, pw, n: {"albedo": srgb("#2a1a12") * (0.7 + 0.5 * (torch.sin(pl[:, 1] * 400) > 0).float())[:, None]})
        blade = Mat("#f2f4f8", metal=0.85, rough=0.26, clearcoat=0.8) if tier < 3 else Mat("#ffffff", metal=1.0, rough=0.08, clearcoat=1.0, emissive="#eef4ff", emit=0.3 * shine)
        sw = root * T(-0.4, y0 + 0.0, 0.2) * RY(0.5) * RZ(-0.1)     # sw: the point, in the base's top
        sc.add(sd_box(0.034, 0.15, 0.006, 0.004), blade, sw * T(0, 0.17, 0))
        sc.add(sd_box(0.085, 0.014, 0.02, 0.008), trim, sw * T(0, 0.33, 0))
        for e in (-1, 1):             # the guard's ends curl into small balls
            sc.add(sd_sphere(0.017), trim, sw * T(0.085 * e, 0.335, 0))
        sc.add(sd_capsule((0, 0.34, 0), (0, 0.44, 0), 0.016), leather, sw)
        sc.add(sd_sphere(0.026), trim, sw * T(0, 0.465, 0))
        sc.add(sd_sphere(0.013), gem, sw * T(0, 0.465, 0.022))
    if tier >= 3:
        # glints: small four-pointed white stars that flare one after the other over the
        # armour (each once per loop: the animation joins up)
        spots = [(root, (0.13, y0 + 0.24, 0.235)), (head, (0.1, 0.2, 0.2)), (root, (-0.29, y0 + 0.44, 0.1)),
                 (sh, (0.07, 0.11, 0.045)), (root, (-0.12, y0 + 0.12, 0.25)), (head, (-0.16, 0.16, 0.12)),
                 (root, (0.31, y0 + 0.43, 0.12)), (sh, (-0.06, -0.12, 0.045))]
        if level >= 5 and tier == 3:   # the polished blade flares too
            spots.insert(3, (sw, (0.0, 0.22, 0.01)))
        for k, (xf, (x, y, z)) in enumerate(spots):
            ph = (t * (2 if win else 1) + k / len(spots)) % 1.0
            f = max(0.0, math.sin(math.pi * min(1.0, ph / 0.22))) if ph < 0.22 else 0.0
            if f < 0.05:
                continue
            g = glow("#fffdf0", 9.0 * f)
            c = xf * T(x, y, z)
            ln = 0.055 * f
            sc.add(sd_capsule((-ln, 0, 0), (ln, 0, 0), 0.006 * f + 0.002, 0.0015), g, c)
            sc.add(sd_capsule((0, -ln, 0), (0, ln, 0), 0.006 * f + 0.002, 0.0015), g, c)
            sc.add(sd_sphere(0.012 * f), g, c)


def sd_rhombus_blade(w, d, h, tip):
    """A blade with a rhombus cross-section (half width w, half thickness d), from y = 0
    (the point) to y = h, narrowing to the point over its lowest `tip`."""
    k = math.hypot(w, d)

    def f(q):
        y = q[:, 1]
        s = (y / tip).clamp(0.02, 1.0)                 # the taper towards the point
        ws, ds = w * s, d * s
        rh = (q[:, 0].abs() * ds + q[:, 2].abs() * ws - ws * ds) / (k * s)
        return torch.maximum(rh, torch.maximum(-y, y - h))
    return f


def sd_brilliant(r, n=8):
    """A round brilliant cut, its girdle (radius r) in the xz plane at y = 0, the table up
    (+y), the culet down: the crown's n bezel facets and n star facets between them
    (planes of two slopes, the second set turned half a sector), the table, and the
    pavilion's n main facets and n half facets. Each facet is a plane, so its normal is
    constant over it: diamond_mat gives each one its own brilliance."""
    hc, hp, rt = 0.36 * r, 0.44 * r, 0.56 * r
    sec = TAU / n

    def plane(x0, y0, x1, y1):             # the half plane right of the line (x0, y0) → (x1, y1), in (u, y)
        nx, ny = y1 - y0, x0 - x1
        k = math.hypot(nx, ny)
        nx, ny = nx / k, ny / k
        if nx * (0 - x0) + ny * (0 - y0) > 0:   # the axis is inside: the normal points out
            nx, ny = -nx, -ny
        return nx, ny, -(nx * x0 + ny * y0)
    crown_a = plane(r, 0.0, rt, hc)                 # bezel facets
    crown_b = plane(r * 1.01, 0.0, rt * 0.86, hc)   # star / upper girdle facets, steeper
    pav_a = plane(r, 0.0, 0.0, -hp)
    pav_b = plane(r * 1.01, -0.02 * r, 0.0, -hp * 0.93)

    def f(q):
        rho = torch.hypot(q[:, 0], q[:, 2])
        a = torch.atan2(q[:, 2], q[:, 0])
        ua = rho * torch.cos(torch.remainder(a + sec / 2, sec) - sec / 2)
        ub = rho * torch.cos(torch.remainder(a, sec) - sec / 2)
        y = q[:, 1]
        d = y - hc
        for (nx, ny, c), u in ((crown_a, ua), (crown_b, ub), (pav_a, ua), (pav_b, ub)):
            d = torch.maximum(d, nx * u + ny * y + c)
        return torch.maximum(d, rho - r) * 0.92
    return f


def sd_octahedron(r):
    def f(q):
        return (q.abs().sum(1) - r) * 0.57735
    return f


def diamond_mat(t, k=1.0, key=None, dark="#3a4c66", lo=0.15, fire_share=0.38):
    """A diamond: no refraction in the renderer, so its look is made facet by facet, as a
    cut stone shows it: each facet (its normal, or `key`(pl, n) for a blade) gets its own
    brilliance, white flashes, a deep steel-blue for the facets that send back the dark,
    and the fire (a spectral colour) on a few; the facets twinkle in turn, each once a
    loop (the animation joins up). k: the overall sparkle (more when lightning strikes);
    dark: the colour of the facets that send back the dark, lo..1: the brilliance's range,
    fire_share: the share of the facets with fire."""
    dark, white = srgb(dark), srgb("#f6fbff")

    def pat(pl, pw, n):
        kk = key(pl, n) if key is not None else torch.round(n * 5.0)
        h, h2 = hash3(kk + 0.37), hash3(kk * 1.73 + 5.1)
        bright = lo + (1 - lo) * smoothstep(0.25, 0.7, h)
        a = dark * (1 - bright[:, None]) + white * bright[:, None]
        tw = (0.5 + 0.5 * torch.sin(TAU * (t + h2))) ** 6               # the twinkle, once a loop per facet
        hue = 0.5 + 0.5 * torch.cos(TAU * (h2[:, None] * 3 + torch.tensor([0.0, 1 / 3, 2 / 3], device=h.device)))
        fire = ((h2 > 1 - fire_share) & (h > 0.3)).float()
        em = white * (bright * (0.35 + 1.5 * tw) * k)[:, None] + hue * (fire * (0.3 + 1.6 * tw) * k)[:, None]
        return {"albedo": a, "rough": 0.015 + 0.03 * (1 - bright), "emissive": em}
    return Mat("#eef7ff", metal=1.0, rough=0.02, clearcoat=2.0, pattern=pat)


def ring_of(fn, R, y, N, phase=0.0):
    """N copies of fn round the vertical axis at radius R and height y, each turned to face
    out (fn's +y along the radius): one part for all of them (the angle folded)."""
    sec = TAU / N

    def f(q):
        a = torch.atan2(q[:, 2], q[:, 0]) - phase
        a1 = torch.remainder(a + sec / 2, sec) - sec / 2
        rho = torch.hypot(q[:, 0], q[:, 2])
        return fn(torch.stack([rho * torch.sin(a1), rho * torch.cos(a1) - R, q[:, 1] - y], 1))
    return f


def diamond_rim(sc, t, k):
    """The thunder armour's base set all round with diamonds: big brilliants in gold
    bezels on the lower step's side, a row of small ones on the upper step's."""
    gold_ = Mat("#f0c048", metal=1.0, rough=0.12, clearcoat=1.0)
    for R, y, r, N, ph in ((0.56, 0.045, 0.026, 36, 0.0), (0.5, 0.107, 0.0125, 64, 0.05)):
        sc.add(ring_of(sd_brilliant(r), R + 0.002, y, N, ph), diamond_mat(t, k))
        sc.add(ring_of(sd_torus(r * 1.08, r * 0.2), R + 0.003, y, N, ph), gold_)
    # star glints flaring on the big stones, three a frame, each stone's turn by a fixed
    # shuffle (16 frames a loop: the animation joins up)
    fi = int(round(t * 16)) % 16
    for j in range(3):
        m = (fi * 7 + j * 13) % 36
        a_ = TAU * m / 36
        f = 0.6 + 0.4 * ((fi + j) % 2)
        c = T(0.595 * math.cos(a_), 0.045, 0.595 * math.sin(a_))
        if math.sin(a_) < -0.2:                  # the back of the base: hidden
            continue
        g = glow("#ffffff", 10.0 * f * k)
        ln = 0.05 * f
        sc.add(sd_capsule((-ln, 0, 0), (ln, 0, 0), 0.004, 0.001), g, c)
        sc.add(sd_capsule((0, -ln, 0), (0, ln, 0), 0.004, 0.001), g, c)
        sc.add(sd_sphere(0.009 * f), g, c)


# the lightning: jagged channels, seeded once (the same at every frame), drawn as tapered
# tubes white at the core and blue at the edge (bloom makes their halo)
VIEW_DIR = (0.0, math.sin(math.radians(32)), math.cos(math.radians(32)))   # towards the camera (render.ELEVATION)


def bolt_path(a, b, rng, levels=4, disp=0.22):
    """A jagged channel from a to b by midpoint displacement: each level halves the
    segments and moves the new points across the segment, by half as much each time."""
    pts = [tuple(a), tuple(b)]
    amp = disp * math.dist(a, b)
    for _ in range(levels):
        out = [pts[0]]
        for p, q in zip(pts, pts[1:]):
            d = [q[i] - p[i] for i in range(3)]
            dd = sum(x * x for x in d) or 1.0
            r = [rng.gauss(0, 1) for _ in range(3)]
            s = sum(r[i] * d[i] for i in range(3)) / dd
            r = [r[i] - s * d[i] for i in range(3)]                         # across the segment
            rl = math.sqrt(sum(x * x for x in r)) or 1.0
            o = amp * (rng.random() - 0.5) * 2
            out += [tuple((p[i] + q[i]) / 2 + r[i] / rl * o for i in range(3)), q]
        pts = out
        amp *= 0.5
    return pts


def sd_polyline(pts, r0, r1):
    """Tapered tube along the points (radius r0 at the first, r1 at the last): every segment
    at once."""
    A = torch.tensor(pts[:-1], dtype=torch.float32, device=DEV)
    B = torch.tensor(pts[1:], dtype=torch.float32, device=DEV)
    BA = B - A
    inv = 1.0 / (BA * BA).sum(-1).clamp_min(1e-12)
    S = len(pts) - 1
    ra = torch.tensor([r0 + (r1 - r0) * i / S for i in range(S)], dtype=torch.float32, device=DEV)
    dr = torch.full((S,), (r1 - r0) / S, dtype=torch.float32, device=DEV)

    def f(q):
        pa = q[:, None, :] - A[None]
        h = ((pa * BA[None]).sum(-1) * inv[None]).clamp(0, 1)
        d = torch.linalg.norm(pa - BA[None] * h[..., None], dim=-1) - (ra[None] + dr[None] * h)
        return d.min(1).values
    return f


def bolt_mat(k, edge="#5aaeff", core_from=0.15):
    """Light of a bolt: white where the tube faces the camera, blue at its edges (core_from:
    where the white starts, higher for a bluer bolt)."""
    V = vec(*VIEW_DIR)
    core, rim = srgb("#ffffff"), srgb(edge)

    def pat(pl, pw, n):
        w = smoothstep(core_from, 0.95, (n @ V).abs())[:, None]
        return {"emissive": (rim * (1 - w) * 2.2 + core * w * 6.0) * k}
    return Mat("#000000", metal=0.0, rough=0.4, pattern=pat, shadow=False)


def lightning(sc, xf, a, b, k, rng, r=0.009, levels=4, disp=0.22, branches=3, edge="#5aaeff"):
    """A bolt from a to b in frame xf with branches (and their own small branches), each
    thinner, shorter, dimmer; returns the main channel's points."""
    main = bolt_path(a, b, rng, levels, disp)
    sc.add(sd_polyline(main, r, r * 0.55), bolt_mat(k, edge), xf)

    def branch(pts, n, r_, k_, depth):
        for _ in range(n):
            i = rng.randrange(1, max(2, len(pts) - 3))
            p, q = pts[i], pts[min(len(pts) - 1, i + 2)]
            d = [q[j] - p[j] for j in range(3)]
            dl = math.sqrt(sum(x * x for x in d)) or 1.0
            ln = math.dist(a, b) * (0.18 + 0.2 * rng.random()) * (0.6 if depth else 1.0)
            dirn = [d[j] / dl + rng.gauss(0, 0.8) for j in range(3)]
            dn = math.sqrt(sum(x * x for x in dirn)) or 1.0
            end = tuple(p[j] + dirn[j] / dn * ln for j in range(3))
            bp = bolt_path(p, end, rng, 3, 0.3)
            sc.add(sd_polyline(bp, r_, r_ * 0.25), bolt_mat(k_, edge), xf)
            if depth == 0:
                branch(bp, 1, r_ * 0.6, k_ * 0.7, 1)
    branch(main, branches, r * 0.55, k * 0.75, 0)
    return main


def surface_bolt(sc, xf, c, radii, p0, p1, rng, rng_forks, k, lift=1.03):
    """An arc crawling over an ellipsoid (centre c, radii, frame xf) from the angles p0 to p1
    (th round the vertical from +z, ph the height): a jagged channel in angle space hugging
    the surface (rng: the same through a surge), forks spreading from it over the surface
    (rng_forks: new at each frame), a glowing contact at each end. Returns its points (in
    xf) with a strength: the plates glow round them."""
    def on(th, ph, l):
        s_ = lift + max(-0.01, min(0.03, l * 0.25))
        return (c[0] + radii[0] * s_ * math.cos(ph) * math.sin(th), c[1] + radii[1] * s_ * math.sin(ph),
                c[2] + radii[2] * s_ * math.cos(ph) * math.cos(th))
    main = bolt_path((p0[0], p0[1], 0.0), (p1[0], p1[1], 0.0), rng, 5, 0.28)
    pts = [on(*p) for p in main]
    sc.add(sd_polyline(pts, 0.0075, 0.005), bolt_mat(1.4 * k, core_from=0.55), xf)
    lit = [(p, 0.5 * k) for p in pts]
    for _ in range(4):
        j = rng_forks.randrange(3, len(main) - 3)
        th, ph, l = main[j]
        a_ = rng_forks.uniform(0, TAU)
        ln = rng_forks.uniform(0.2, 0.45)
        fork = bolt_path((th, ph, l), (th + ln * math.cos(a_), ph + 0.7 * ln * math.sin(a_), 0.0), rng_forks, 3, 0.3)
        fp = [on(*p) for p in fork]
        sc.add(sd_polyline(fp, 0.0045, 0.0015), bolt_mat(1.2 * k, core_from=0.55), xf)
        lit += [(p, 0.3 * k) for p in fp[::2]]
        f2 = fork[len(fork) // 2]                         # and a twig off the fork
        b_ = a_ + rng_forks.choice((-1, 1)) * rng_forks.uniform(0.5, 1.2)
        twig = bolt_path(f2, (f2[0] + 0.5 * ln * math.cos(b_), f2[1] + 0.35 * ln * math.sin(b_), 0.0), rng_forks, 2, 0.35)
        sc.add(sd_polyline([on(*p) for p in twig], 0.003, 0.001), bolt_mat(k, core_from=0.55), xf)
    for p in (pts[0], pts[-1]):
        sc.add(sd_sphere(0.014), glow("#e4f4ff", 9.0 * k), xf * T(*p))
        lit.append((p, 1.2 * k))
    return lit


def shield_thunder(sc, sh, plate, trim, t, shine):
    """The thunder armour's shield (human_armor, level 7), in its frame sh (the face +z):
    a field of storm silver engraved with the glowing runes (the armour's plate, satin), a
    great lightning bolt in gold with a glowing line along it and a brilliant at each of its
    corners, a ring of brilliants in gold bezels inside the rim."""
    def face_z(x, y):
        return 0.03 * math.sqrt(max(0.0, 1 - (x / 0.16) ** 2 - (y / 0.215) ** 2))

    def field_pat(pl, pw, n):
        o = plate.pattern(pl, pw, n)
        o["albedo"] = o["albedo"] * 1.12
        o["rough"] = o["rough"] + 0.14                       # satin: the field reads silver, not a dark mirror
        return o
    sc.add(sd_ellipsoid(0.16, 0.215, 0.03), Mat("#aab4c2", metal=1.0, rough=0.2, clearcoat=1.0, pattern=field_pat), sh)
    zig = [(0.05, 0.15), (-0.04, 0.02), (0.035, 0.015), (-0.055, -0.15)]
    for (x0, y0_), (x1, y1_) in zip(zig, zig[1:]):
        sc.add(sd_capsule((x0, y0_, 0.028), (x1, y1_, 0.028), 0.016), trim, sh)
        sc.add(sd_capsule((x0, y0_, 0.043), (x1, y1_, 0.043), 0.004), glow("#bfe6ff", 5.0 * shine), sh)
    dm = diamond_mat(t, 1.2 * shine)
    stones = [(x, y, 0.016, 0.044) for x, y in zig[1:3]]
    stones += [(0.133 * math.cos(TAU * j / 16 + 0.2), 0.183 * math.sin(TAU * j / 16 + 0.2), 0.011, None) for j in range(16)]
    for x, y, r, z in stones:
        st = sh * T(x, y, face_z(x, y) if z is None else z) * RX(-math.pi / 2)
        sc.add(sd_brilliant(r), dm, st)
        sc.add(sd_torus(r * 1.1, r * 0.22), trim, st)


SWORD_K = 1.4      # the diamond sword's size (diamond_sword, thunder_bolts)


def sword_frame(root, y0):
    return root * T(-0.43, y0 + 0.0, 0.18) * RY(0.55) * RZ(-0.08)     # the point, in the base's top


def thunder_strike(anim, t):
    """How hard lightning strikes the sword at t (0: not now): the idle loop (16 frames)
    has two strikes, each a first stroke and a return stroke one frame later; the win
    four. Returns (strength, which strike, which stroke)."""
    n = 4 if anim == "win" else 2
    for i in range(n):
        f = ((t - i / n) % 1.0) * 16
        if f < 0.5 or f > 15.5:
            return 1.0, i, 0
        if 0.5 <= f < 1.5:
            return 0.7, i, 1
    return 0.0, 0, 0


def thunder_surge(anim, t):
    """The surges of the thunder armour (16-frame loops): 0 most of the time (the eyes are
    the player's own), else 1 then 2 then 3, the frames of a surge: the eyes glow and
    crackle and arcs crawl over the armour. Two surges a loop, three frames each: the eyes
    are normal 10 frames in 16."""
    fi = int(round(t * 16)) % 16
    first = (1, 9) if anim == "win" else (4, 12)
    for f0 in first:
        if 0 <= fi - f0 < 3:
            return fi - f0 + 1
    return 0


def diamond_sword(sc, root, y0, gold_mat, anim, t):
    """The thunder armour's great sword (human_armor, level 7), planted point down in the
    base at the figure's left: a blade of diamond with a rhombus section, cut in steps
    (each step of each face its own brilliance), a broad gold guard with a brilliant at
    its centre, a platinum grip wound with wire, a big brilliant held by gold claws in the pommel. When lightning strikes it,
    the diamonds blaze."""
    win = anim == "win"
    s_, _, _ = thunder_strike(anim, t)
    spark = 1.0 + (0.5 if win else 0.0) + 1.5 * s_

    def blade_key(pl, n):         # the blade's facets: steps along it, on each of its four faces
        return torch.stack([torch.sign(pl[:, 0]) * 3.1, torch.floor(pl[:, 1] * 22 + 0.5 * torch.sign(pl[:, 2])), torch.sign(pl[:, 2]) * 5.3], 1)
    blade = diamond_mat(t, 0.55 * spark, blade_key, dark="#a9c4e0", lo=0.55, fire_share=0.15)   # an icy blade, its steps gently apart
    gem_d = diamond_mat(t, spark)
    plat = Mat("#e4e8ee", metal=1.0, rough=0.12, clearcoat=0.8,
               pattern=lambda pl, pw, n: {"rough": 0.1 + 0.25 * (torch.sin(pl[:, 1] * 520) > 0.3).float()})
    sw = sword_frame(root, y0)
    g = SWORD_K
    sc.add(sd_rhombus_blade(0.05 * g, 0.016 * g, 0.5 * g, 0.16 * g), blade, sw * T(0, -0.02, 0))
    # the guard: a broad gold bar curving up at its ends, platinum caps, a brilliant at its centre
    gy = 0.5 * g
    sc.add(sd_box(0.13 * g, 0.018 * g, 0.028 * g, 0.01 * g), gold_mat, sw * T(0, gy, 0))
    for e in (-1, 1):
        sc.add(sd_capsule((0.12 * g * e, gy, 0), (0.17 * g * e, gy + 0.05 * g, 0), 0.02 * g, 0.014 * g), gold_mat, sw)
        sc.add(sd_octahedron(0.024 * g), plat, sw * T(0.175 * g * e, gy + 0.065 * g, 0))
    sc.add(sd_brilliant(0.03 * g), gem_d, sw * T(0, gy, 0.026 * g) * RX(math.pi / 2))   # a brilliant at the guard's centre, facing out
    sc.add(sd_torus(0.032 * g, 0.005 * g), gold_mat, sw * T(0, gy, 0.027 * g) * RX(math.pi / 2))
    # the grip, platinum wound with wire; the pommel: gold claws holding a big brilliant
    sc.add(sd_capsule((0, gy + 0.02 * g, 0), (0, gy + 0.15 * g, 0), 0.019 * g), plat, sw)
    sc.add(sd_torus(0.026 * g, 0.009 * g), gold_mat, sw * T(0, gy + 0.16 * g, 0))
    sc.add(sd_brilliant(0.042 * g), gem_d, sw * T(0, gy + 0.2 * g, 0) * RY(0.3))
    for k in range(4):
        a_ = k * math.pi / 2 + 0.4
        sc.add(sd_capsule((0.022 * g * math.cos(a_), gy + 0.165 * g, 0.022 * g * math.sin(a_)),
                          (0.04 * g * math.cos(a_), gy + 0.2 * g, 0.04 * g * math.sin(a_)), 0.006 * g, 0.004 * g), gold_mat, sw)


def thunder_bolts(sc, root, head, y0, anim, t, eye_pos, corona):
    """Lightning for the thunder armour (frame by frame on the 16-frame loops, so the
    animation joins up): strikes from the sky on the sword's pommel, a first stroke then a
    return stroke through the same channel with new branches, the sword blazing after;
    arcs crawling over the breastplate, the pauldrons and the helmet, along the blade;
    small crackles from the eyes. eye_pos: the eyes' centres in the head's frame; corona:
    filled with the arcs' points, the plates glow blue round them (human_armor)."""
    import random
    win = anim == "win"
    fi = int(round(t * 16)) % 16
    sw = sword_frame(root, y0)
    tip = (0.0, 0.705 * SWORD_K, 0.0)        # the pommel, in the sword's frame
    s_, i, stroke = thunder_strike(anim, t)
    if s_ > 0:
        rng = random.Random(17 + i)
        top = (tip[0] + (rng.random() - 0.3) * 0.5, tip[1] + 1.1, tip[2] + (rng.random() - 0.5) * 0.3)
        k = s_ * (1.3 if win else 1.0)
        main = bolt_path(top, tip, rng, 5, 0.2)                          # the channel: the same for both strokes
        sc.add(sd_polyline(main, 0.011, 0.007), bolt_mat(k), sw)
        rb = random.Random(500 + 10 * i + stroke)                       # the branches change at the return stroke
        for _ in range(3 + stroke):
            j = rb.randrange(2, len(main) - 6)
            p = main[j]
            end = (p[0] + (rb.random() - 0.5) * 0.6, p[1] - 0.12 - 0.2 * rb.random(), p[2] + (rb.random() - 0.5) * 0.3)
            lightning(sc, sw, p, end, k * 0.7, rb, r=0.005, levels=3, disp=0.3, branches=1)
        sc.add(sd_sphere(0.045), glow("#e8f6ff", 9.0 * k), sw * T(*tip))   # the blaze at the pommel
        for j in range(5):                                               # sparks thrown off the pommel
            a_ = TAU * j / 5 + 0.7 * i
            end = (tip[0] + 0.16 * math.cos(a_), tip[1] - 0.05 + 0.08 * rb.random(), tip[2] + 0.12 * math.sin(a_))
            sc.add(sd_polyline(bolt_path(tip, end, rb, 2, 0.35), 0.004, 0.0015), bolt_mat(0.8 * k), sw)
    # the surges: arcs crawling over the armour, from one contact to another (two per
    # surge), the same channel through the surge, new forks at each frame, fading
    surge = thunder_surge(anim, t)
    chest = ((0.0, y0 + 0.16, 0.0), (0.39, 0.215, 0.238))
    upper = ((0.0, y0 + 0.28, 0.0), (0.298, 0.185, 0.197))
    helm = ((0.0, 0.06, -0.045), (0.224, 0.258, 0.285))
    if surge:
        sid = 0 if fi < 8 else 1
        k = (1.0, 0.75, 0.45)[surge - 1] * (1.2 if win else 1.0)
        arcs = ([(root, upper, (0.0, 0.55), (-1.25, 0.35)), (head, helm, (0.0, 1.0), (-0.95, 0.45))],     # sternum → left pauldron; crest → wing
                [(root, chest, (0.15, 0.25), (1.2, 0.4)), (head, helm, (0.2, 0.95), (1.0, 0.4))])[sid]
        for n_, (xf, (c, rad), p0, p1) in enumerate(arcs):
            for p, w in surface_bolt(sc, xf, c, rad, p0, p1, random.Random(101 + 10 * sid + n_), random.Random(900 + fi * 4 + n_), k):
                corona.append((xf.point(*p).tolist(), w))
    # along the blade: a crackle from the guard down an edge, after a strike and in turn
    if s_ > 0 or fi in (2, 10) or win:
        rng = random.Random(300 + fi)
        g = SWORD_K
        e = 1 if fi % 2 else -1
        pts = bolt_path((0.045 * g * e, 0.48 * g, 0.0), (0.02 * g * e, 0.12 * g, 0.0), rng, 4, 0.12)
        sc.add(sd_polyline(pts, 0.004, 0.002), bolt_mat(0.9 + s_), sw)
    # the eyes: small crackles from their outer corners during the surges
    if surge:
        for sgn, (ex, ey, ez) in zip((-1, 1), eye_pos):
            rng = random.Random(700 + fi * 2 + (sgn > 0))
            a = (ex + 0.035 * sgn, ey + 0.005, ez + 0.02)
            for j in range(2):
                b = (a[0] + sgn * (0.07 + 0.05 * rng.random()), a[1] + (rng.random() - 0.35) * 0.09, a[2] - 0.03 * rng.random())
                sc.add(sd_polyline(bolt_path(a, b, rng, 3, 0.35), 0.0035, 0.001), bolt_mat(1.0), head)


# ─── shared bits ────────────────────────────────────────────────────────────
def paint(hexcol, rough=0.35, metal=0.0, clearcoat=0.8, noise=0.08):
    c = srgb(hexcol)
    return Mat(hexcol, metal=metal, rough=rough, clearcoat=clearcoat,
               pattern=lambda pl, pw, n: {"albedo": c * (1 - noise + 2 * noise * fbm(pl * 18.0, 2))[:, None]})


def chrome(rough=0.12):
    return Mat("#d8dde4", metal=1.0, rough=rough)


def rivets(sc, mat, xf, pts, r=0.012):
    for q in pts:
        sc.add(sd_sphere(r), mat, xf * T(*q))


def screen_eyes(sc, xf, col, k, w=0.035, h=0.045, dx=0.06, look=0.0, closed=False, happy=False):
    """Two glowing eyes on a face (xf: the face's centre, z out of the face)."""
    for sgn in (-1, 1):
        e = xf * T(dx * sgn + look, 0, 0)
        if happy:
            sc.add(sd_capsule((-w, -0.008, 0), (0, 0.012, 0), 0.008), glow(col, k), e)
            sc.add(sd_capsule((0, 0.012, 0), (w, -0.008, 0), 0.008), glow(col, k), e)
        elif closed:
            sc.add(sd_capsule((-w, 0, 0), (w, 0, 0), 0.007), glow(col, k), e)
        else:
            sc.add(sd_ellipsoid(w, h, 0.012), glow(col, k), e)


# ─── Hasard: a wind-up tin toy ──────────────────────────────────────────────
def tin_toy(anim, t, side):
    sc = Scene()
    base(sc, side)
    tin = paint("#c63b2b", rough=0.3, metal=0.6, clearcoat=1.0)
    cream = paint("#efe1bd", rough=0.35, metal=0.3)
    silver = chrome(0.2)
    key_a = TAU * t * (2 if anim != "blocked" else 0.5)
    wob = 0.06 * wave(t, 2)
    hop = 0.0
    spin = 0.0
    arm = 0.3
    spring = 0.0
    eye_spin = TAU * t
    if anim == "move":
        hop = 0.07 * abs(math.sin(TAU * t))
        wob = 0.15 * wave(t, 2)
        arm = 0.6 * wave(t, 2)
    elif anim == "blocked":
        wob = 0.03 * wave(t, 6)
        spring = 0.12 + 0.05 * wave(t, 3)
        eye_spin = TAU * t * 4
    elif anim == "win":
        spin = TAU * t
        hop = 0.05 * abs(math.sin(TAU * 2 * t))
        arm = 2.4
    body = RY(HEADING + spin) * T(0, hop, 0) * RZ(wob)
    y0 = BASE_TOP
    # little feet
    for sgn in (-1, 1):
        sc.add(sd_box(0.07, 0.035, 0.1, 0.03), silver, body * T(0.1 * sgn, y0 + 0.04, 0.02))
        sc.add(sd_cylinder(0.04, 0.035, 0.01), silver, body * T(0.1 * sgn, y0 + 0.1, 0))
    # body: a tin can, cream band, rivets
    tb = body * T(0, y0 + 0.33, 0)
    sc.add(sd_cylinder(0.17, 0.2, 0.04), tin, tb)
    sc.add(sd_cylinder(0.045, 0.205, 0.01), cream, tb * T(0, -0.02, 0))
    for k in range(10):
        a = TAU * k / 10
        sc.add(sd_sphere(0.012), silver, tb * T(0.205 * math.cos(a), 0.11, 0.205 * math.sin(a)))
    # a dial on the chest
    sc.add(sd_cylinder(0.012, 0.06, 0.006), cream, tb * T(0, 0.06, 0.2) * RX(math.pi / 2))
    sc.add(sd_box(0.004, 0.04, 0.004, 0.002), Mat("#222", rough=0.4), tb * T(0, 0.06, 0.215) * RZ(TAU * t * 3))
    # wind-up key on the back
    kb = tb * T(0, 0.02, -0.22) * RX(math.pi / 2) * RY(key_a)
    sc.add(sd_cylinder(0.05, 0.015), silver, kb * T(0, 0.05, 0))
    for sgn in (-1, 1):
        sc.add(sd_torus(0.045, 0.015), silver, kb * T(0.06 * sgn, 0.12, 0) * RZ(math.pi / 2))
    # arms: pipes with pincers
    for sgn in (-1, 1):
        sh = tb * T(0.21 * sgn, 0.06, 0) * RX(-arm * (1 if sgn > 0 else (0.6 if anim != "move" else -1))) * RZ(0.4 * sgn)
        sc.add(sd_capsule((0, 0, 0), (0, -0.16, 0.02), 0.03), silver, sh)
        sc.add(sd_torus(0.04, 0.014), tin, sh * T(0, -0.19, 0.02) * RZ(math.pi / 2))
    # head: a dome with big glass eyes
    hd = tb * T(0, 0.24, 0)
    sc.add(sd_sphere(0.16), cream, hd * T(0, 0.04, 0), blend=0.0)
    sc.add(sd_cylinder(0.03, 0.17, 0.02), tin, hd * T(0, -0.04, 0))
    for sgn in (-1, 1):
        e = hd * T(0.075 * sgn, 0.07, 0.12)
        sc.add(sd_cylinder(0.02, 0.065, 0.01), silver, e * RX(math.pi / 2))
        # a spiral pupil under a glass dome
        sp = Mat("#f4f0e6", rough=0.3, pattern=lambda pl, pw, n, ph=eye_spin * sgn: {
            "albedo": srgb("#f4f0e6") * (1 - 0.95 * (torch.sin(length(pl[:, :2]) * 160 - torch.atan2(pl[:, 1], pl[:, 0]) + ph) > 0.3).float()
                                         * (length(pl[:, :2]) < 0.05).float())[:, None]})
        sc.add(sd_cylinder(0.006, 0.055, 0.003), sp, e * T(0, 0, 0.022) * RX(math.pi / 2))
        sc.add(sd_sphere(0.058), Mat("#ffffff", glass=True), e * T(0, 0, 0.0))
    # antenna or the spring popping out
    sc.add(sd_capsule((0, 0, 0), (0, 0.1 + spring, 0), 0.01), silver, hd * T(0, 0.19, 0))
    sc.add(sd_sphere(0.03), glow("#ffcf3a", 4.0 + 3.0 * (0.5 + 0.5 * wave(t, 2))), hd * T(0, 0.3 + spring, 0))
    if spring > 0:
        for k in range(6):
            sc.add(sd_torus(0.025, 0.006), silver, hd * T(0, 0.2 + spring * k / 6, 0))
    return sc


# ─── Débutant: a little robot on a wheel ────────────────────────────────────
def roller(anim, t, side):
    sc = Scene()
    base(sc, side)
    shell = paint("#f3f5f2", rough=0.25, clearcoat=1.0)
    mint = paint("#5cc79a", rough=0.3, clearcoat=1.0)
    dark = Mat("#1e2226", rough=0.5)
    lean = 0.06 * wave(t)
    roll = 0.0
    hop = 0.0
    blink = 1.0 if (0.48 < t < 0.53) else 0.0
    face = "open"
    bulb = 3.0 + 4.0 * (1.0 if wave(t, 2) > 0 else 0.0)
    arms = 0.2
    if anim == "move":
        lean = 0.35 * math.sin(math.pi * t)
        roll = TAU * t * 1.5
    elif anim == "blocked":
        lean = 0.15 * wave(t, 3)
        face = "x"
        bulb = 2.0 + 8.0 * (1.0 if int(t * 12) % 2 else 0.0)
        arms = 1.2 + 0.3 * wave(t, 3)
    elif anim == "win":
        hop = 0.1 * abs(math.sin(TAU * t))
        face = "happy"
        bulb = 10.0
        arms = 2.5 + 0.3 * wave(t, 2)
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    wheel = root * T(0, y0 + 0.09, 0) * RZ(math.pi / 2) * RY(roll)
    sc.add(sd_torus(0.065, 0.03), dark, wheel)
    sc.add(sd_cylinder(0.025, 0.06, 0.01), mint, wheel)
    body = root * T(0, y0 + 0.09, 0) * RX(lean) * T(0, 0.27, 0)
    sc.add(sd_capsule((0, -0.25, 0), (0, -0.12, 0), 0.035), dark, body)
    sc.add(sd_ellipsoid(0.24, 0.27, 0.23), shell, body)
    sc.add(sd_ellipsoid(0.245, 0.06, 0.235), mint, body * T(0, -0.08, 0))
    # face screen
    sc.add(sd_ellipsoid(0.17, 0.12, 0.05), Mat("#0d1b1e", rough=0.08, clearcoat=1.5), body * T(0, 0.06, 0.2))
    fc = body * T(0, 0.06, 0.25)
    if face == "x":
        for sgn in (-1, 1):
            for d in (-1, 1):
                sc.add(sd_capsule((-0.025, -0.025 * d, 0), (0.025, 0.025 * d, 0), 0.008), glow("#ff5a5a", 5), fc * T(0.06 * sgn, 0, 0))
    else:
        screen_eyes(sc, fc, "#5ff3c4", 6.0, w=0.03, h=0.045 * (1 - blink) + 0.006, dx=0.06, happy=(face == "happy"))
    # arms
    for sgn in (-1, 1):
        sh = body * T(0.24 * sgn, -0.02, 0) * RZ(arms * sgn) 
        sc.add(sd_capsule((0, 0, 0), (0.12 * sgn, -0.05, 0), 0.025), mint, sh)
        sc.add(sd_sphere(0.04), shell, sh * T(0.14 * sgn, -0.06, 0))
    # antenna with a bulb
    sc.add(sd_capsule((0, 0, 0), (0.03, 0.14, 0), 0.01), dark, body * T(0, 0.26, 0))
    sc.add(sd_sphere(0.035), glow("#ff7a59", bulb), body * T(0.03, 0.42, 0))
    return sc


# ─── Monte Carlo: a robot with a die for a head ─────────────────────────────
def dicer(anim, t, side):
    sc = Scene()
    base(sc, side)
    felt = paint("#1f6f4e", rough=0.6, clearcoat=0.2)
    gold_ = gold()
    die = Mat("#f7f3ea", rough=0.18, clearcoat=1.2)
    tilt = 0.12 * wave(t)
    roll = 0.0
    hop = 0.0
    pip = "#30d0ff"
    pk = 4.0 + 2.0 * (0.5 + 0.5 * wave(t, 2))
    arm = 0.2
    if anim == "move":
        roll = math.pi / 2 * (t * t * (3 - 2 * t))      # the head rolls a quarter turn
        hop = 0.08 * math.sin(math.pi * t)
    elif anim == "blocked":
        tilt = 0.25 * wave(t, 3)
        pip = "#ff4040"
        pk = 2.0 + 7.0 * (1.0 if int(t * 12) % 2 else 0.0)
        arm = 1.0
    elif anim == "win":
        roll = TAU * t * 2
        hop = 0.08 * abs(math.sin(TAU * 2 * t))
        pip = "#ffd84a"
        pk = 9.0
        arm = 2.5
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    for sgn in (-1, 1):
        sc.add(sd_capsule((0, 0, 0), (0, 0.12, 0), 0.04), gold_, root * T(0.08 * sgn, y0 + 0.04, 0))
        sc.add(sd_box(0.06, 0.03, 0.09, 0.025), felt, root * T(0.08 * sgn, y0 + 0.03, 0.02))
    body = root * T(0, y0 + 0.3, 0)
    sc.add(sd_box(0.16, 0.13, 0.13, 0.06), felt, body)
    sc.add(sd_box(0.165, 0.02, 0.135, 0.015), gold_, body * T(0, 0.07, 0))
    sc.add(sd_cylinder(0.01, 0.05, 0.005), gold_, body * T(0, -0.01, 0.13) * RX(math.pi / 2))   # a chip
    for sgn in (-1, 1):
        sh = body * T(0.18 * sgn, 0.05, 0) * RZ(arm * sgn * 0.6) * RX(-0.3)
        sc.add(sd_capsule((0, 0, 0), (0.0, -0.15, 0.03), 0.032), gold_, sh)
        sc.add(sd_sphere(0.045), felt, sh * T(0, -0.17, 0.03))
    # the die: rounded cube, pips on every face; the front face's pips glow (eyes)
    hd = body * T(0, 0.31, 0) * RZ(tilt) * RX(-roll)
    sc.add(sd_box(0.17, 0.17, 0.17, 0.05), die, hd)
    faces = {  # normal → pips (u, v) in the face
        (0, 0, 1): [(-0.07, 0.04), (0.07, 0.04)],
        (0, 1, 0): [(-0.08, -0.08), (0, 0), (0.08, 0.08)],
        (1, 0, 0): [(-0.08, -0.08), (0.08, 0.08), (-0.08, 0.08), (0.08, -0.08)],
        (-1, 0, 0): [(0, 0)],
        (0, 0, -1): [(-0.08, -0.08), (0.08, 0.08), (-0.08, 0.08), (0.08, -0.08), (0, 0)],
        (0, -1, 0): [(-0.08, -0.08), (-0.08, 0), (-0.08, 0.08), (0.08, -0.08), (0.08, 0), (0.08, 0.08)],
    }
    for nrm_, pips in faces.items():
        nx, ny, nz = nrm_
        for (u, v) in pips:
            if nz:
                q = (u, v, 0.17 * nz)
            elif ny:
                q = (u, 0.17 * ny, v)
            else:
                q = (0.17 * nx, v, u)
            front = nrm_ == (0, 0, 1)
            sc.add(sd_sphere(0.032 if front else 0.026), glow(pip, pk) if front else Mat("#15161a", rough=0.3), hd * T(*q))
    return sc


# ─── MCTS: a robot whose antennas are a search tree ─────────────────────────
def tree_bot(anim, t, side):
    sc = Scene()
    base(sc, side)
    bronze = Mat("#b07a45", metal=1.0, rough=0.3,
                 pattern=lambda pl, pw, n: {"albedo": srgb("#b07a45") * (0.8 + 0.35 * fbm(pl * 16))[:, None]})
    teal = paint("#2a8a8a", rough=0.35, metal=0.3)
    dark = Mat("#1d2024", rough=0.5)
    sway = 0.08 * wave(t)
    hop = 0.0
    lit = lambda i: 0.5 + 0.5 * math.sin(TAU * (t * 2 - i * 0.13))
    col = "#7dffb0"
    kmul = 1.0
    if anim == "move":
        sway = 0.3 * math.sin(math.pi * t)
        hop = 0.05 * math.sin(math.pi * t)
    elif anim == "blocked":
        col = "#ff6a4a"
        lit = lambda i: 1.0 if (int(t * 15) + i) % 3 == 0 else 0.1   # 15 steps: whole 3-cycles per loop
        sway = 0.05 * wave(t, 4)
    elif anim == "win":
        lit = lambda i: 1.0
        kmul = 1.8
        hop = 0.05 * abs(math.sin(TAU * t))
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    for sgn in (-1, 1):
        sc.add(sd_cylinder(0.05, 0.06, 0.02), bronze, root * T(0.09 * sgn, y0 + 0.05, 0))
    body = root * T(0, y0 + 0.28, 0)
    sc.add(sd_cylinder(0.15, 0.17, 0.06), teal, body)
    sc.add(sd_torus(0.172, 0.018), bronze, body * T(0, 0.1, 0))
    sc.add(sd_torus(0.172, 0.018), bronze, body * T(0, -0.1, 0))
    for sgn in (-1, 1):
        sh = body * T(0.19 * sgn, 0.04, 0) * RZ(0.5 * sgn) * RX(-0.3 + (0.6 * wave(t) if anim == "move" else 0))
        sc.add(sd_capsule((0, 0, 0), (0, -0.14, 0), 0.03), bronze, sh)
        sc.add(sd_sphere(0.04), teal, sh * T(0, -0.16, 0))
    hd = body * T(0, 0.25, 0)
    sc.add(sd_sphere(0.14), bronze, hd)
    sc.add(sd_box(0.11, 0.035, 0.05, 0.03), dark, hd * T(0, 0.0, 0.11))
    screen_eyes(sc, hd * T(0, 0.0, 0.155), col, 6.0, w=0.022, h=0.022, dx=0.05)
    # the tree: trunk, two levels of branches, glowing nodes
    tr = hd * T(0, 0.13, 0) * RZ(sway)
    sc.add(sd_capsule((0, 0, 0), (0, 0.12, 0), 0.016), bronze, tr)
    n = 0
    sc.add(sd_sphere(0.03), glow(col, 6 * kmul * lit(n)), tr * T(0, 0.13, 0)); n += 1
    for a in (-0.7, 0.0, 0.7):
        b1 = tr * T(0, 0.13, 0) * RZ(a) * RX(0.2 * a)
        sc.add(sd_capsule((0, 0, 0), (0, 0.12, 0), 0.011), bronze, b1)
        sc.add(sd_sphere(0.024), glow(col, 6 * kmul * lit(n)), b1 * T(0, 0.12, 0)); n += 1
        for a2 in (-0.45, 0.45):
            b2 = b1 * T(0, 0.12, 0) * RZ(a2) * RX(0.3 * a2)
            sc.add(sd_capsule((0, 0, 0), (0, 0.08, 0), 0.008), bronze, b2)
            sc.add(sd_sphere(0.018), glow(col, 6 * kmul * lit(n)), b2 * T(0, 0.08, 0)); n += 1
    return sc


# ─── Minimax basique: a retro robot of the fifties ──────────────────────────
def retro(anim, t, side):
    sc = Scene()
    base(sc, side)
    steel = chrome(0.16)
    red = paint("#c7322c", rough=0.3, metal=0.5, clearcoat=1.0)
    dark = Mat("#202225", rough=0.5)
    blink = lambda i: 1.0 if (int(t * 9) + i) % 3 else 0.2       # 9 steps: a whole number of 3-cycles per loop
    hop = 0.0
    arm = (0.0, 0.0)
    smoke = []
    track = t
    if anim == "move":
        hop = 0.02 * abs(math.sin(TAU * 2 * t))
        arm = (0.5 * wave(t), -0.5 * wave(t))
        track = t * 3
    elif anim == "blocked":
        blink = lambda i: 1.0 if int(t * 12) % 2 else 0.0
        for k in range(3):
            ph = (t + k / 3) % 1
            smoke.append((0.0 + 0.05 * k, 0.75 + 0.25 * ph, 0.04 * ph + 0.03))
    elif anim == "win":
        blink = lambda i: 1.0
        arm = (2.6, 2.6)
        hop = 0.04 * abs(math.sin(TAU * t))
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    # tracks
    for sgn in (-1, 1):
        tk = root * T(0.12 * sgn, y0 + 0.07, 0)
        sc.add(sd_box(0.055, 0.06, 0.15, 0.05), dark, tk)
        for k in range(5):
            z = -0.14 + 0.07 * ((k + track * 2) % 5)
            sc.add(sd_box(0.058, 0.008, 0.012, 0.004), steel, tk * T(0, 0.06, z))
    body = root * T(0, y0 + 0.3, 0)
    sc.add(sd_box(0.17, 0.15, 0.13, 0.04), steel, body)
    sc.add(sd_box(0.12, 0.09, 0.02, 0.015), dark, body * T(0, 0.01, 0.13))
    for i, (x, y, c) in enumerate([(-0.07, 0.05, "#ff3b30"), (-0.02, 0.05, "#ffcc00"), (0.03, 0.05, "#34c759"), (0.08, 0.05, "#0a84ff")]):
        sc.add(sd_sphere(0.016), glow(c, 5.0 * blink(i)), body * T(x, y, 0.15))
    for sgn in (-1, 1):   # two dials
        sc.add(sd_cylinder(0.008, 0.03, 0.004), Mat("#f2efe6", rough=0.3), body * T(0.05 * sgn, -0.035, 0.15) * RX(math.pi / 2))
        sc.add(sd_box(0.003, 0.022, 0.003, 0.001), dark, body * T(0.05 * sgn, -0.035, 0.158) * RZ(TAU * t * sgn))
    # accordion arms with claws
    for sgn, a in ((-1, arm[0]), (1, arm[1])):
        sh = body * T(0.18 * sgn, 0.08, 0) * RX(-a) * RZ(0.15 * sgn)
        for k in range(5):
            sc.add(sd_torus(0.028, 0.011), steel, sh * T(0, -0.035 * k, 0))
        sc.add(sd_capsule((0, -0.18, 0), (0.025 * sgn, -0.24, 0.02), 0.014), red, sh)
        sc.add(sd_capsule((0, -0.18, 0), (-0.025 * sgn, -0.24, 0.02), 0.014), red, sh)
    # head: a box, round glass ears, a grille mouth, two antenna balls
    hd = body * T(0, 0.27, 0) * RY(0.12 * wave(t))
    sc.add(sd_box(0.14, 0.11, 0.12, 0.035), steel, hd)
    sc.add(sd_box(0.1, 0.035, 0.02, 0.015), dark, hd * T(0, 0.03, 0.115))
    screen_eyes(sc, hd * T(0, 0.03, 0.13), "#ffd36a", 6.0 * (0.4 if anim == "blocked" and int(t * 12) % 2 else 1), w=0.025, h=0.016, dx=0.045,
                happy=(anim == "win"))
    for k in range(4):
        sc.add(sd_box(0.07, 0.004, 0.01, 0.003), dark, hd * T(0, -0.04 - 0.016 * k, 0.12))
    for sgn in (-1, 1):
        sc.add(sd_cylinder(0.03, 0.05, 0.015), red, hd * T(0.15 * sgn, 0.0, 0) * RZ(math.pi / 2))
        sc.add(sd_capsule((0, 0, 0), (0.02 * sgn, 0.12, 0), 0.008), steel, hd * T(0.07 * sgn, 0.11, 0))
        sc.add(sd_sphere(0.022), red, hd * T(0.07 * sgn + 0.02 * sgn, 0.24, 0))
    for (x, y, r) in smoke:
        sc.add(sd_sphere(r), Mat("#9a9a9a", rough=0.9), root * T(x, y0 + y, 0))
    return sc


# ─── Minimax NNUE (old): a robot with a cathode-ray screen head ─────────────
def crt(anim, t, side):
    sc = Scene()
    base(sc, side)
    beige = paint("#d9cfb4", rough=0.45, noise=0.05)
    dark = Mat("#2a2a2a", rough=0.5)
    mode = anim
    phase = t

    def screen_pat(pl, pw, n):
        x, y = pl[:, 0] / 0.13, pl[:, 1] / 0.1
        scan = 0.75 + 0.25 * torch.sin(y * 40 + math.pi * 51 * phase) ** 2   # sin² has period π: a whole number of periods per loop
        g = srgb("#46ff8a")
        if mode == "blocked":     # static
            v = vnoise(torch.stack([x * 40, y * 40, torch.full_like(x, (phase % 1.0) * 97.0)], -1))
            return {"albedo": vec(0, 0, 0).expand_as(pl), "emissive": (vec(1, 1, 1) * v[:, None] * 1.2)}
        if mode == "win":         # a big smile
            smile = ((torch.sqrt(x * x + (y + 0.1) ** 2) - 0.55).abs() < 0.08) & (y < -0.1)
            eyes = (((x.abs() - 0.35) ** 2 + (y - 0.25) ** 2) < 0.012)
            on = (smile | eyes).float()
            return {"albedo": vec(0, 0, 0).expand_as(pl), "emissive": g * (on * scan * 2.5)[:, None]}
        # a small network: three layers of nodes, links between them
        on = torch.zeros_like(x)
        layers = [(-0.6, [-0.5, 0.0, 0.5]), (0.0, [-0.6, -0.2, 0.2, 0.6]), (0.6, [0.0])]
        for lx, ys in layers:
            for yy in ys:
                on = torch.maximum(on, (((x - lx) ** 2 + (y - yy) ** 2) < 0.012).float())
        for (ax, ays), (bx, bys) in zip(layers[:-1], layers[1:]):
            for ya in ays:
                for yb in bys:
                    hh = ((x - ax) / (bx - ax)).clamp(0, 1)
                    yy = ya + (yb - ya) * hh
                    on = torch.maximum(on, ((y - yy).abs() < 0.025).float() * ((x > ax) & (x < bx)).float() * 0.45)
        pulse = 0.6 + 0.4 * torch.sin(x * 6 - TAU * 2 * phase)               # two pulses per loop (periodic)
        return {"albedo": vec(0, 0, 0).expand_as(pl), "emissive": g * (0.08 + on * pulse * 2.2)[:, None] * scan[:, None]}
    screen = Mat("#05140a", rough=0.05, clearcoat=1.5, pattern=screen_pat)
    hop = 0.0
    arm = 0.0
    if anim == "move":
        hop = 0.04 * abs(math.sin(TAU * t))
        arm = 0.6 * wave(t)
    elif anim == "win":
        arm = 2.3
        hop = 0.04 * abs(math.sin(TAU * 2 * t))
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    for sgn in (-1, 1):
        sc.add(sd_capsule((0, 0, 0), (0, 0.13, 0), 0.035), dark, root * T(0.07 * sgn, y0 + 0.04, 0))
        sc.add(sd_box(0.05, 0.025, 0.08, 0.02), beige, root * T(0.07 * sgn, y0 + 0.03, 0.02))
    body = root * T(0, y0 + 0.28, 0)
    sc.add(sd_box(0.15, 0.1, 0.11, 0.03), beige, body)
    for k in range(4):        # a keyboard on the chest
        for j in range(3):
            sc.add(sd_box(0.018, 0.008, 0.012, 0.004), Mat("#8a8270", rough=0.5), body * T(-0.075 + 0.05 * k, -0.04 + 0.03 * j, 0.11))
    sc.add(sd_box(0.03, 0.01, 0.005, 0.003), glow("#ffb020", 4.0), body * T(0.09, 0.07, 0.11))
    for sgn in (-1, 1):
        sh = body * T(0.17 * sgn, 0.05, 0) * RX(-arm * (1 if sgn > 0 else (1 if anim == "win" else -1))) * RZ(0.2 * sgn)
        sc.add(sd_capsule((0, 0, 0), (0, -0.15, 0), 0.028), dark, sh)
        sc.add(sd_box(0.035, 0.035, 0.035, 0.015), beige, sh * T(0, -0.18, 0))
    hd = body * T(0, 0.25, -0.02) * RX(-0.1)
    sc.add(sd_box(0.19, 0.15, 0.15, 0.03), beige, hd)
    sc.add(sd_box(0.14, 0.1, 0.1, 0.03), beige, hd * T(0, 0, -0.15))
    sc.add(sd_box(0.15, 0.11, 0.02, 0.025), dark, hd * T(0, 0.01, 0.145))
    sc.add(sd_ellipsoid(0.13, 0.095, 0.03), screen, hd * T(0, 0.01, 0.15))
    sc.add(sd_cylinder(0.01, 0.012, 0.004), glow("#ff3b30", 4.0), hd * T(0.14, -0.12, 0.15) * RX(math.pi / 2))
    return sc


# ─── Minimax Features: a brass geometer with a lens eye ─────────────────────
def geometer(anim, t, side):
    sc = Scene()
    base(sc, side)
    brass = Mat("#c9a14a", metal=1.0, rough=0.25,
                pattern=lambda pl, pw, n: {"albedo": srgb("#c9a14a") * (0.85 + 0.25 * fbm(pl * 20))[:, None]})
    teal = paint("#1f5c66", rough=0.4, metal=0.2)
    dark = Mat("#1a1c1f", rough=0.4)
    focus = 0.5 + 0.5 * wave(t)
    hop = 0.0
    hat = 0.0
    arm = 0.4 * wave(t)
    lens_col, lk = "#62e0ff", 4.0 + 2.0 * focus
    if anim == "move":
        hop = 0.05 * abs(math.sin(TAU * t))
    elif anim == "blocked":
        lens_col, lk = "#ff5f4a", 2.0 + 6.0 * (1.0 if int(t * 12) % 2 else 0.0)
        arm = 0.2 * wave(t, 4)
    elif anim == "win":
        hat = 0.18 * math.sin(math.pi * min(1.0, t * 2))
        arm = 1.5
        lk = 9.0
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    # three thin legs (a tripod)
    for a in (0.0, 2.1, 4.2):
        sc.add(sd_capsule((0, 0, 0), (0.12 * math.sin(a), -0.2, 0.12 * math.cos(a)), 0.016), brass, root * T(0, y0 + 0.24, 0))
        sc.add(sd_sphere(0.025), dark, root * T(0.12 * math.sin(a), y0 + 0.04, 0.12 * math.cos(a)))
    body = root * T(0, y0 + 0.33, 0)
    sc.add(sd_ellipsoid(0.13, 0.12, 0.11), teal, body)
    sc.add(sd_torus(0.125, 0.014), brass, body)
    sc.add(sd_cylinder(0.06, 0.02, 0.005), brass, body * T(0, 0.14, 0))
    # an arm holding a pair of compasses
    sh = body * T(0.13, 0.03, 0) * RZ(-0.6 - arm) * RX(-0.4)
    sc.add(sd_capsule((0, 0, 0), (0.12, -0.04, 0), 0.018), brass, sh)
    cp = sh * T(0.13, -0.04, 0) * RZ(-1.2)
    sc.add(sd_capsule((0, 0, 0), (0.04, -0.14, 0), 0.008), chrome(0.15), cp)
    sc.add(sd_capsule((0, 0, 0), (-0.04, -0.14, 0), 0.008), chrome(0.15), cp)
    sc.add(sd_sphere(0.016), brass, cp)
    sh2 = body * T(-0.13, 0.03, 0) * RZ(0.8) * RX(0.2)
    sc.add(sd_capsule((0, 0, 0), (-0.11, -0.06, 0), 0.018), brass, sh2)
    # head: a sphere, the big lens with its rings, a small top hat
    hd = body * T(0, 0.25, 0)
    sc.add(sd_sphere(0.13), brass, hd)
    le = hd * T(0.0, 0.0, 0.12)
    sc.add(sd_cylinder(0.035 + 0.02 * focus, 0.085, 0.015), dark, le * RX(math.pi / 2))
    sc.add(sd_torus(0.085, 0.014), brass, le * T(0, 0, 0.03) * RX(math.pi / 2))
    sc.add(sd_sphere(0.04), glow(lens_col, lk), le * T(0, 0, 0.02))
    sc.add(sd_sphere(0.075), Mat("#cfefff", glass=True), le * T(0, 0, 0.035))
    sc.add(sd_sphere(0.03), Mat("#cfefff", glass=True), hd * T(-0.09, 0.05, 0.08))     # a small second lens
    hatx = hd * T(0, 0.12 + hat, 0) * RZ(-0.15 - hat)
    sc.add(sd_cylinder(0.008, 0.09, 0.004), dark, hatx)
    sc.add(sd_cylinder(0.06, 0.06, 0.01), dark, hatx * T(0, 0.06, 0))
    sc.add(sd_cylinder(0.012, 0.062, 0.003), brass, hatx * T(0, 0.02, 0))
    return sc


# ─── MCTS ResNet: a sleek android with a glowing brain under glass ──────────
def android(anim, t, side):
    sc = Scene()
    base(sc, side)
    ceramic = Mat("#f2f3f5", rough=0.18, clearcoat=1.5)
    joint = Mat("#2b2f38", metal=0.6, rough=0.3)
    accent = Mat("#7c5cff", metal=0.0, rough=0.3)
    br_col, bk = "#b48cff", 4.0 + 2.5 * (0.5 + 0.5 * wave(t, 2))
    yaw = 0.15 * wave(t)
    lean = 0.0
    hop = 0.0
    arm_open = 0.15
    if anim == "move":
        lean = 0.2 * math.sin(math.pi * t)
        hop = 0.06 * math.sin(math.pi * t)
    elif anim == "blocked":
        br_col, bk = "#ff4a6a", 2.0 + 7.0 * (1.0 if int(t * 12) % 3 else 0.0)
        yaw = 0.35 * wave(t, 2)
    elif anim == "win":
        arm_open = 1.4
        bk = 10.0 + 3 * wave(t, 2)
        hop = 0.06 * abs(math.sin(TAU * t))
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)

    def brain_pat(pl, pw, n):
        folds = torch.sin(pl[:, 0] * 90 + torch.sin(pl[:, 1] * 60) * 2) * torch.sin(pl[:, 2] * 80 + pl[:, 1] * 40)
        v = (0.5 + 0.5 * folds).clamp(0, 1)
        return {"emissive": srgb(br_col) * (bk * 0.4 * (0.35 + 0.9 * v))[:, None]}
    brain = Mat("#3a1f6a", rough=0.4, pattern=brain_pat)
    # legs: slim, smooth
    for sgn in (-1, 1):
        hip = root * T(0.07 * sgn, y0 + 0.3, 0)
        sc.add(sd_capsule((0, 0, 0), (0, -0.13, 0.01), 0.04, 0.03), ceramic, hip)
        sc.add(sd_sphere(0.03), joint, hip * T(0, -0.14, 0.01))
        sc.add(sd_capsule((0, -0.14, 0.01), (0, -0.25, 0), 0.03, 0.035), ceramic, hip)
        sc.add(sd_ellipsoid(0.035, 0.02, 0.06), joint, hip * T(0, -0.28, 0.02))
    body = root * T(0, y0 + 0.4, 0) * RX(lean)
    sc.add(sd_ellipsoid(0.13, 0.15, 0.1), ceramic, body * T(0, 0.08, 0))
    sc.add(sd_ellipsoid(0.08, 0.07, 0.07), joint, body * T(0, -0.06, 0))
    sc.add(sd_capsule((-0.06, 0.12, 0.09), (0.06, 0.12, 0.09), 0.008), glow(br_col, bk * 0.6), body)
    sc.add(sd_ellipsoid(0.03, 0.05, 0.01), accent, body * T(0, 0.04, 0.1))
    for sgn in (-1, 1):
        sh = body * T(0.15 * sgn, 0.17, 0) * RZ(arm_open * sgn) * RX(-0.1)
        sc.add(sd_sphere(0.04), joint, sh)
        sc.add(sd_capsule((0, 0, 0), (0.0, -0.15, 0.0), 0.032, 0.026), ceramic, sh)
        sc.add(sd_capsule((0, -0.16, 0), (0.0, -0.27, 0.04), 0.024, 0.02), ceramic, sh)
        sc.add(sd_sphere(0.026), joint, sh * T(0, -0.29, 0.05))
    # head: a smooth face, a glass dome on top with the brain
    hd = body * T(0, 0.3, 0.0) * RY(yaw)
    sc.add(sd_capsule((0, -0.06, 0), (0, -0.02, 0), 0.035), joint, body * T(0, 0.27, 0))
    sc.add(sd_plane_cut(sd_ellipsoid(0.12, 0.13, 0.12), (0, 1, 0), 0.0), ceramic, hd)
    sc.add(sd_box(0.085, 0.022, 0.02, 0.02), Mat("#0c0e14", rough=0.05, clearcoat=1.5), hd * T(0, -0.02, 0.105))
    screen_eyes(sc, hd * T(0, -0.02, 0.122), br_col, 7.0, w=0.022, h=0.01, dx=0.04, happy=(anim == "win"))
    sc.add(sd_torus(0.118, 0.01), joint, hd)
    sc.add(sd_ellipsoid(0.09, 0.07, 0.09), brain, hd * T(0, 0.06, 0))
    sc.add(sd_plane_cut(sd_ellipsoid(0.115, 0.14, 0.115), (0, -1, 0), 0.0), Mat("#e8f0ff", glass=True), hd)
    return sc


# ─── AlphaZero: an energy core in orbiting rings ────────────────────────────
def core(anim, t, side):
    sc = Scene()
    base(sc, side)
    obsidian = Mat("#0d0f16", metal=0.5, rough=0.12, clearcoat=1.5)
    platinum = Mat("#e6e8ee", metal=1.0, rough=0.15)
    spin = TAU * t
    tilt = 0.0
    k_core = 9.0 + 3.0 * wave(t, 2)
    ring_r = 1.0
    jitter = 0.0
    col = "#9fdcff"
    hover = 0.03 * wave(t)
    if anim == "move":
        tilt = 0.4 * math.sin(math.pi * t)
        spin = TAU * t * 2
    elif anim == "blocked":
        jitter = 0.08
        col = "#ff6a7a"
        k_core = 3.0 + 6.0 * (1.0 if int(t * 12) % 2 else 0.0)
    elif anim == "win":
        ring_r = 1.0 + 0.25 * (0.5 + 0.5 * wave(t, 2))
        k_core = 18.0
        spin = TAU * t * 2
    y0 = BASE_TOP
    # a pedestal and a beam of light
    sc.add(sd_cone(0.06, 0.16, 0.08, 0.01), obsidian, T(0, y0 + 0.06, 0))
    sc.add(sd_cylinder(0.012, 0.085, 0.004), glow(col, 4.0), T(0, y0 + 0.125, 0))
    sc.add(sd_cylinder(0.2, 0.02, 0.0), glow(col, 1.5), T(0, y0 + 0.33, 0))
    c0 = T(0, y0 + 0.55 + hover, 0)
    c = c0 * RY(spin / 6)          # the cage has 6 bars: 1/6 turn per loop joins up (1/4 jumped)
    # the core: a bright sphere in a faceted dark crystal cage
    sc.add(sd_sphere(0.085), glow("#ffffff", k_core * 0.7), c)
    sc.add(sd_sphere(0.11), Mat("#bfe6ff", glass=True), c)
    for k in range(6):
        a = TAU * k / 6
        sc.add(sd_box(0.012, 0.13, 0.012, 0.006), obsidian, c * RY(a) * T(0.12, 0, 0) * RZ(0.15))
    # three rings in orbit, each tilted differently, with beads of light
    for i, (ax, az, sp) in enumerate(((1.2, 0.0, 1), (0.3, 1.1, -1), (-0.9, 0.5, 1))):
        j = jitter * math.sin(TAU * (t * 6 + i * 0.3))
        rx = c0 * RX(ax + tilt + j) * RZ(az) * RY(spin * sp)   # not turned with the cage: the tilted rings would not join up
        R = (0.2 + 0.05 * i) * ring_r
        sc.add(sd_torus(R, 0.012), platinum, rx)
        for b in range(3):
            a = TAU * b / 3
            sc.add(sd_sphere(0.02), glow(col, 8.0), rx * T(R * math.cos(a), 0, R * math.sin(a)))
    return sc


# ─── Baby Yolah solver: the nursling, a baby robot asleep in its egg-pod ────
def nursling(anim, t, side):
    """The robot that knows the whole game, still a baby: a round white baby robot
    asleep in an open egg-shaped pod that floats above the base, its seams lit, a
    big round head, the eyes two closed arcs of light, a little antenna with a
    light at its tip; three thin rings of energy turn slowly around the pod (the
    power, held in). idle: it breathes, the antenna's light pulses, the rings turn
    (a whole turn per loop); move: the pod rocks; win: it sits up, raises its arms,
    the eyes open wide and the rings widen and spin; blocked: the light stutters red,
    the pod trembles."""
    sc = Scene()
    base(sc, side)
    shell = paint("#f2f3f6", rough=0.22, metal=0.1, clearcoat=1.2, noise=0.03)
    inner = Mat("#1c2230", rough=0.35, metal=0.3)
    accent = paint("#8fd8ff", rough=0.25, metal=0.2)
    red = anim == "blocked"
    col = "#ff6a6a" if red else "#9fe0ff"
    breath = wave(t)
    hover = 0.025 * wave(t)
    rock, jit, sit, arms, eye_open = 0.0, 0.0, 0.0, 0.0, 0.0
    if anim == "move":
        rock = 0.25 * math.sin(TAU * t)
    elif red:
        jit = 0.04 * math.sin(TAU * 6 * t)
    elif anim == "win":
        sit = 1.0
        arms = 0.5 + 0.5 * wave(t, 2)
        eye_open = 1.0
    y0 = BASE_TOP
    # a ring of light on the base, under the floating pod
    sc.add(sd_torus(0.15, 0.008), glow(col, 3.0), T(0, y0 + 0.012, 0))
    pod = RY(HEADING) * T(0, y0 + 0.2 + hover, 0) * RZ(rock * 0.4 + jit) * RX(0.25)   # tipped towards us: we look in
    # the cradle-pod: the lower half of an egg, white outside, soft blue lining, a glowing rim
    sc.add(sd_ellipsoid(0.27, 0.2, 0.23), shell, pod)
    sc.add(sd_ellipsoid(0.245, 0.18, 0.205), inner, pod, op="sub", blend=0.008)
    sc.add(sd_box(0.4, 0.2, 0.4), inner, pod * T(0, 0.2, 0), op="sub", blend=0.008)
    sc.add(sd_plane_cut(sd_ellipsoid(0.24, 0.17, 0.2), (0, 1, 0), 0.0), Mat("#b8cce4", rough=0.85), pod * T(0, -0.01, 0))   # the lining
    sc.add(sd_torus(0.25, 0.01), glow(col, 3.5 + 1.5 * breath), pod)                                  # the rim
    for k in range(6):   # glowing seams down the shell
        a = TAU * (k + 0.5) / 6
        sc.add(sd_capsule((0.262 * math.cos(a), -0.03, 0.222 * math.sin(a)), (0.16 * math.cos(a), -0.15, 0.13 * math.sin(a)), 0.005),
               glow(col, 2.2), pod)
    # the baby: lying back in the pod, the big head above the rim, facing us
    b = pod * T(0, 0.02 + 0.05 * sit, 0.0) * RX(-0.55 + 0.45 * sit)
    sc.add(sd_ellipsoid(0.1, 0.09 + 0.004 * breath, 0.085), shell, b)                                    # the belly
    sc.add(sd_sphere(0.022), glow(col, 3.0 + 3.0 * (0.5 + 0.5 * breath)), b * T(0, 0.015, 0.08))          # the heart-light
    hd = b * T(0, 0.17, 0.01)
    sc.add(sd_sphere(0.13), shell, hd)                                                                   # the big round head
    sc.add(sd_plane_cut(sd_ellipsoid(0.105, 0.075, 0.06), (0, 0, -1), 0.0), inner, hd * T(0, -0.01, 0.085))   # the dark visor
    for sx in (-1, 1):   # the eyes: closed arcs asleep, round when it wins
        if eye_open > 0:
            sc.add(sd_sphere(0.02), glow(col, 8.0), hd * T(sx * 0.045, -0.005, 0.135))
        else:
            arc = hd * T(sx * 0.045, 0.002, 0.14) * RX(math.pi / 2)
            sc.add(sd_torus(0.022, 0.005), glow(col, 6.0), arc)
            sc.add(sd_box(0.04, 0.02, 0.04), inner, arc * T(0, 0, -0.026), op="sub")   # keep the lower half: a closed eye
        sc.add(sd_cylinder(0.012, 0.035, 0.006), accent, hd * T(sx * 0.128, 0.0, 0) * RZ(math.pi / 2))   # the ear discs
        sc.add(sd_sphere(0.014), Mat("#ffb0c0", rough=0.5, emissive="#ff8aa0", emit=0.3), hd * T(sx * 0.07, -0.05, 0.11))  # rosy cheeks
    sc.add(sd_capsule((0, 0.12, 0), (0.0, 0.19, -0.02), 0.008), chrome(), hd)                              # the antenna
    sc.add(sd_sphere(0.022), glow(col, 4.0 + 3.0 * (0.5 + 0.5 * wave(t, 2))), hd * T(0, 0.2, -0.022))
    for sx in (-1, 1):   # stubby arms and legs
        up = arms * 1.6
        hand = (sx * (0.13 + 0.03 * up), 0.04 + 0.12 * up, 0.05)
        sc.add(sd_capsule((sx * 0.08, 0.04, 0.0), hand, 0.03), shell, b, blend=0.012)
        sc.add(sd_sphere(0.035), accent, b * T(*hand))
        sc.add(sd_capsule((sx * 0.05, -0.07, 0.0), (sx * 0.07, -0.1, 0.09), 0.034), shell, b, blend=0.012)
        sc.add(sd_sphere(0.038), accent, b * T(sx * 0.07, -0.1, 0.1))
    # two rings of energy round the pod (whole turns per loop)
    spin = TAU * t * (2 if anim == "win" else 1)
    R0 = 0.36 + (0.05 * (0.5 + 0.5 * wave(t, 2)) if anim == "win" else 0.0)
    c0 = RY(HEADING) * T(0, y0 + 0.3 + hover, 0)
    for i, (ax, az) in enumerate(((0.38, 0.15), (-0.3, -0.35))):
        rx = c0 * RX(ax) * RZ(az) * RY(spin * (1 if i == 0 else -1))
        R = R0 + 0.03 * i
        sc.add(sd_torus(R, 0.004), glow(col, 2.0), rx)
        sc.add(sd_sphere(0.016), glow("#ffffff" if not red else col, 6.0), rx * T(R, 0, 0))
    return sc


# ─── Minimax: a stopwatch robot with four arms (time per move, lazy SMP) ────
def chrono(anim, t, side):
    """The search by the clock: the head is a stopwatch whose hand sweeps the
    time of the move; four arms, the threads that search together; a stack of
    lit rings on the chest, the depths reached (iterative deepening)."""
    sc = Scene()
    base(sc, side)
    steel = chrome(0.18)
    navy = paint("#24407a", rough=0.3, metal=0.4)
    orange = paint("#e8782a", rough=0.3, metal=0.2)
    dark = Mat("#1d2024", rough=0.5)
    hop, arm = 0.0, 0.0
    depth = int(t * 6) % 6 + 1
    if anim == "move":
        hop = 0.04 * abs(math.sin(TAU * t))
        arm = 0.5 * wave(t)
    elif anim == "blocked":
        depth = 1 + int(t * 12) % 2
    elif anim == "win":
        hop = 0.04 * abs(math.sin(TAU * 2 * t))
        arm = 2.4
        depth = 6
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    for sgn in (-1, 1):   # legs
        sc.add(sd_capsule((0, 0, 0), (0, 0.13, 0), 0.03), steel, root * T(0.07 * sgn, y0 + 0.04, 0))
        sc.add(sd_box(0.045, 0.025, 0.075, 0.02), navy, root * T(0.07 * sgn, y0 + 0.03, 0.02))
    body = root * T(0, y0 + 0.28, 0)
    sc.add(sd_cylinder(0.12, 0.13, 0.05), navy, body)
    for k in range(6):    # the depths reached: rings lit from the bottom
        on = k < depth
        sc.add(sd_torus(0.132, 0.008), glow("#5ad8ff", 5.0) if on else dark, body * T(0, -0.08 + 0.032 * k, 0))
    for i, (sgn, y) in enumerate(((-1, 0.07), (1, 0.07), (-1, -0.03), (1, -0.03))):   # four arms, the threads
        a = arm if y > 0 else arm * 0.5
        sh = body * T(0.14 * sgn, y, 0) * RX(-a - 0.25 * math.sin(TAU * t + i)) * RZ((0.35 if y > 0 else 0.7) * sgn)
        sc.add(sd_sphere(0.028), steel, sh)
        sc.add(sd_capsule((0, 0, 0), (0, -0.12, 0), 0.016), steel, sh)
        sc.add(sd_sphere(0.024), orange, sh * T(0, -0.14, 0))
    # the stopwatch head: a chrome case, a white dial, the sweeping hand, the crown on top
    hd = body * T(0, 0.27, 0) * RY(0.1 * wave(t))
    sc.add(sd_cylinder(0.04, 0.15, 0.03), steel, hd * RX(math.pi / 2))
    sc.add(sd_cylinder(0.005, 0.13, 0.003), Mat("#f4f2ec", rough=0.3), hd * T(0, 0, 0.04) * RX(math.pi / 2))
    for k in range(12):
        a = TAU * k / 12
        sc.add(sd_box(0.003, 0.012, 0.003, 0.001), dark, hd * T(0.11 * math.sin(a), 0.11 * math.cos(a), 0.046) * RZ(-a))
    sweep = -TAU * t * (3 if anim == "win" else 1)
    sc.add(sd_box(0.004, 0.05, 0.003, 0.0015), orange, hd * T(0, 0, 0.05) * RZ(sweep) * T(0, 0.045, 0))
    sc.add(sd_sphere(0.012), orange, hd * T(0, 0, 0.05))
    screen_eyes(sc, hd * T(0, -0.045, 0.05), "#5ad8ff", 5.0 * (0.3 if anim == "blocked" and int(t * 12) % 2 else 1.0),
                w=0.018, h=0.012, dx=0.04, happy=(anim == "win"))
    sc.add(sd_cylinder(0.02, 0.022, 0.006), steel, hd * T(0, 0.17, 0))
    sc.add(sd_cylinder(0.008, 0.03, 0.004), orange, hd * T(0, 0.195, 0))
    for sgn in (-1, 1):
        sc.add(sd_cylinder(0.012, 0.014, 0.004), steel, hd * T(0.11 * sgn, 0.13, 0) * RZ(-0.7 * sgn))
    return sc


# ─── MCTS NNUE: the tree robot grown up, a neural core judging its leaves ───
def sylve(anim, t, side):
    """The tree search, now with a judge: a silver robot carrying a tree of
    branches whose leaves light up one after the other; each lit leaf sends a
    pulse down to the neural core in its chest (stacked glowing layers) and
    three lamps (black wins, draw, white wins) give the verdict."""
    sc = Scene()
    base(sc, side)
    silver_ = chrome(0.2)
    green = paint("#2a7a5a", rough=0.3, metal=0.4)
    dark = Mat("#1d2024", rough=0.5)
    hop, sway = 0.0, 0.06 * wave(t)
    col = "#a8ff7a"
    if anim == "move":
        hop = 0.05 * math.sin(math.pi * t)
        sway = 0.25 * math.sin(math.pi * t)
    elif anim == "blocked":
        col = "#ff6a4a"
        sway = 0.05 * wave(t, 4)
    elif anim == "win":
        hop = 0.05 * abs(math.sin(TAU * t))
    y0 = BASE_TOP
    root = RY(HEADING) * T(0, hop, 0)
    sc.add(sd_cylinder(0.04, 0.13, 0.02), silver_, root * T(0, y0 + 0.04, 0))           # a round foot
    body = root * T(0, y0 + 0.26, 0)
    sc.add(sd_box(0.13, 0.14, 0.1, 0.05), green, body)
    core = body * T(0, 0.02, 0.1)
    sc.add(sd_box(0.08, 0.09, 0.012, 0.01), dark, core)
    for k, w in enumerate((0.065, 0.045, 0.03)):   # the network's layers, narrower and narrower
        p_ = 0.5 + 0.5 * math.sin(TAU * (t * 2 - k * 0.2))
        sc.add(sd_box(w, 0.008, 0.004, 0.003), glow("#ffd24a", 2.0 + 5.0 * p_), core * T(0, 0.05 - 0.035 * k, 0.012))
    verdict = int(t * 3) % 3 if anim != "win" else 0
    for k, c in enumerate(("#f2f2f2", "#9a9aa8", "#3a3a48")):
        sc.add(sd_sphere(0.012), glow(c if k != 2 else "#5a6aff", 6.0 if k == verdict else 0.6), core * T(-0.04 + 0.04 * k, -0.07, 0.012))
    for sgn in (-1, 1):
        sh = body * T(0.16 * sgn, 0.06, 0) * RZ(0.45 * sgn) * RX(-0.3 - (2.2 if anim == "win" else 0.0))
        sc.add(sd_capsule((0, 0, 0), (0, -0.14, 0), 0.025), silver_, sh)
        sc.add(sd_sphere(0.034), green, sh * T(0, -0.16, 0))
    hd = body * T(0, 0.22, 0)
    sc.add(sd_ellipsoid(0.12, 0.09, 0.1), silver_, hd)
    sc.add(sd_box(0.09, 0.028, 0.04, 0.025), dark, hd * T(0, 0.0, 0.07))
    screen_eyes(sc, hd * T(0, 0.0, 0.11), col, 6.0, w=0.02, h=0.02, dx=0.045, happy=(anim == "win"))
    # the tree, wider than the MCTS robot's, a leaf lit in turn and its pulse running down
    tr = hd * T(0, 0.08, 0) * RZ(sway)
    sc.add(sd_capsule((0, 0, 0), (0, 0.1, 0), 0.016), silver_, tr)
    leaves = []
    for a in (-0.8, -0.27, 0.27, 0.8):
        b1 = tr * T(0, 0.1, 0) * RZ(a) * RX(0.2 * a)
        sc.add(sd_capsule((0, 0, 0), (0, 0.11, 0), 0.01), silver_, b1)
        for a2 in (-0.4, 0.4):
            b2 = b1 * T(0, 0.11, 0) * RZ(a2) * RX(0.3 * a2)
            sc.add(sd_capsule((0, 0, 0), (0, 0.07, 0), 0.007), silver_, b2)
            leaves.append(b2 * T(0, 0.07, 0))
    lit = int(t * len(leaves) * (2 if anim == "win" else 1)) % len(leaves)
    for i, lf in enumerate(leaves):
        on = anim == "win" or i == lit
        sc.add(sd_sphere(0.02), glow(col, 8.0 if on else 1.2), lf)
    u = (t * len(leaves)) % 1     # the pulse going down the trunk to the core
    sc.add(sd_sphere(0.014), glow("#ffd24a", 6.0), tr * T(0, 0.1 * (1 - u), 0))
    return sc


SCALE = {"tin_toy": 1.3, "roller": 1.2, "dicer": 1.2, "tree_bot": 1.15, "retro": 1.35, "crt": 1.25, "geometer": 1.35,
         "android": 1.3, "core": 1.3, "chrono": 1.3, "sylve": 1.3}
BASE_PARTS = 4        # the parts of base(): never scaled


def scaled(name, f):
    k = SCALE.get(name, 1.0)
    if k == 1.0:
        return f
    return lambda anim, t, side: f(anim, t, side).scale_from(BASE_PARTS, k, (0, BASE_TOP, 0))


_MODELS = {"sentinel": sentinel, "human": human, "tin_toy": tin_toy, "roller": roller, "dicer": dicer, "tree_bot": tree_bot,
          "retro": retro, "crt": crt, "geometer": geometer, "android": android, "core": core,
          "chrono": chrono, "sylve": sylve, "nursling": nursling}
SCALE["nursling"] = 1.3
MODELS = {k: scaled(k, f) for k, f in _MODELS.items()}


# the "Légendes" set (legends.py)
def _add_legends():
    import legends
    MODELS["human_legendes"] = lambda anim, t, side: human(anim, t, side, "legendes")
    for k in range(1, 8):        # the campaign's armour, level k (app @@SCENE_CAMPAIGN); 7: the thunder armour (@@THUNDER)
        MODELS[f"human_a{k}"] = lambda anim, t, side, k=k: human(anim, t, side, armor=k)
    for k, f in legends.LEGENDS.items():
        SCALE.setdefault(k, legends.SCALE.get(k, 1.3))
        MODELS[k] = scaled(k, f)

