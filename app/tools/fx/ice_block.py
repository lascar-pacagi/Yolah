"""
ice_block.py — the block of ice of the "Gel" power (app @@POWERS, draw_ice_block):
assets/backgrounds/fx_ice_block.png, drawn over a frozen figurine.

A cube seen a little from above and from the left: its front face, its top and its right
side. Clear in the middle of the front face (the figurine shows through), milky and frosty
towards the edges (frost growing in from them, feathery), cracks inside, bright edges,
a snow drift at its foot (lumps of snow) that hides the figurine's base.

    cd app/tools/fx && ~/env/bin/python ice_block.py
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H, SS = 384, 448, 3                      # the image, the supersampling of the drawn lines
rng = np.random.default_rng(11)

# the faces (fractions of the image): front, top, right side
FL, FR, FT, FB = 0.05, 0.84, 0.25, 0.90     # front face
DX, DY = 0.11, -0.15                        # the depth: the back edge is up and to the right


def noise(shape, scales, seed):
    """Smooth value noise: random grids of cell `scales` pixels, enlarged and blurred, summed."""
    r = np.random.default_rng(seed)
    out = np.zeros(shape)
    for k, s in enumerate(scales):
        small = r.random((max(2, shape[0] // s + 1), max(2, shape[1] // s + 1)))
        img = Image.fromarray((small * 255).astype(np.uint8)).resize((shape[1], shape[0]), Image.BICUBIC)
        img = img.filter(ImageFilter.GaussianBlur(s * 0.35))
        out += np.asarray(img, dtype=float) / 255.0 / (k + 1)
    out /= sum(1 / (k + 1) for k in range(len(scales)))
    return (out - out.min()) / (out.max() - out.min() + 1e-9)


y, x = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
alpha = np.zeros((H, W))
col = np.zeros((H, W, 3))
frost_n = noise((H, W), [10, 22, 48], 1)
fine_n = noise((H, W), [5, 9], 2)

# front face: distance to its nearest edge (in units of the face's width)
inside = (x >= FL) & (x <= FR) & (y >= FT) & (y <= FB)
d = np.minimum.reduce([x - FL, FR - x, (y - FT) * H / W, (FB - y) * H / W])
d = np.clip(d, 0, None)
edge = np.exp(-d / 0.06)                               # 1 at the edge, fading inwards
feather = np.clip((frost_n - 0.5) * 3.0, 0, 1) * np.exp(-d / 0.1)   # frost tongues reaching in (the middle stays clear)
streak = np.exp(-(((x - FL) - 0.9 * (y - FT)) - 0.18) ** 2 / 0.004) * 0.22   # a diagonal reflection
a_front = np.clip(0.05 + 0.85 * edge + 0.6 * feather + streak + 0.04 * fine_n, 0, 0.95)
alpha = np.where(inside, a_front, alpha)
frost = np.clip(edge + feather, 0, 1)
for c, (lo, hi) in enumerate([(185, 248), (222, 252), (246, 255)]):
    col[..., c] = np.where(inside, lo + (hi - lo) * frost, col[..., c])

# the top face: a parallelogram FT → FT + DY, shifted by DX; frostier (snow-like) and lighter
t = (FT - y) / -DY                                     # 0 at the front edge, 1 at the back
xs = x - DX * t
top = (t >= 0) & (t <= 1) & (xs >= FL) & (xs <= FR)
d_top = np.minimum.reduce([xs - FL, FR - xs, t * 0.15, (1 - t) * 0.15])
a_top = np.clip(0.55 + 0.35 * np.exp(-np.clip(d_top, 0, None) / 0.05) + 0.15 * frost_n, 0, 0.97)
alpha = np.where(top, a_top, alpha)
for c, v in enumerate([232, 244, 255]):
    col[..., c] = np.where(top, v - 10 * fine_n, col[..., c])

# the right side: from the front's right edge to the back one, darker blue
s = (x - FR) / DX
ys = y - DY * s
side = (s >= 0) & (s <= 1) & (ys >= FT) & (ys <= FB)
d_side = np.minimum.reduce([s * 0.1, (1 - s) * 0.1, (ys - FT) * H / W, (FB - ys) * H / W])
a_side = np.clip(0.38 + 0.45 * np.exp(-np.clip(d_side, 0, None) / 0.05) + 0.25 * np.clip(frost_n - 0.4, 0, 1), 0, 0.95)
alpha = np.where(side, a_side, alpha)
for c, (lo, hi) in enumerate([(150, 215), (195, 238), (235, 252)]):
    col[..., c] = np.where(side, lo + (hi - lo) * frost_n, col[..., c])

# cracks and edges, drawn at SS× then reduced (smooth lines)
layer = Image.new("L", (W * SS, H * SS), 0)
dr = ImageDraw.Draw(layer)
P = lambda u, v: (u * W * SS, v * H * SS)
def fracture(u, v, n_rays):   # a star of cracks from an impact point, each ray forking once
    for k in range(n_rays):
        ang = 2 * np.pi * k / n_rays + rng.normal(0, 0.25)
        pu, pv, pts = u, v, [P(u, v)]
        for step in range(rng.integers(3, 6)):
            ang += rng.normal(0, 0.35)
            pu = float(np.clip(pu + 0.035 * np.cos(ang), FL + 0.02, FR - 0.02))
            pv = float(np.clip(pv + 0.035 * np.sin(ang), FT + 0.02, FB - 0.06))
            pts.append(P(pu, pv))
            if step == 1 and rng.random() < 0.6:   # a fork
                a2 = ang + rng.choice([-0.8, 0.8])
                dr.line([P(pu, pv), P(pu + 0.05 * np.cos(a2), pv + 0.05 * np.sin(a2))], fill=200, width=int(SS * 1.4))
        dr.line(pts, fill=int(rng.uniform(190, 250)), width=int(SS * rng.uniform(1.6, 2.8)))
    for r in (0.018, 0.034):   # the rings of a star crack
        dr.ellipse([P(u - r, v - r * W / H), P(u + r, v + r * W / H)], outline=170, width=int(SS * 1.2))
fracture(0.30, 0.42, 7)
fracture(0.66, 0.66, 6)
for _ in range(22):                                    # cracks in the front face, from an edge inwards
    u, v = rng.uniform(FL + 0.05, FR - 0.05), rng.choice([FT + 0.02, FB - 0.08, rng.uniform(FT, FB)])
    ang = rng.uniform(0, 2 * np.pi)
    pts = [P(u, v)]
    for _ in range(rng.integers(4, 9)):
        ang += rng.normal(0, 0.6)
        u = float(np.clip(u + 0.045 * np.cos(ang), FL + 0.02, FR - 0.02))
        v = float(np.clip(v + 0.045 * np.sin(ang), FT + 0.02, FB - 0.02))
        pts.append(P(u, v))
    dr.line(pts, fill=int(rng.uniform(170, 240)), width=int(SS * rng.uniform(1.5, 3.2)))
corners = [(FL, FT), (FR, FT), (FR, FB), (FL, FB)]
back = [(FL + DX, FT + DY), (FR + DX, FT + DY), (FR + DX, FB + DY)]
edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
edges += [(corners[0], back[0]), (corners[1], back[1]), (corners[2], back[2]), (back[0], back[1]), (back[1], back[2])]
glow = Image.new("L", layer.size, 0)
gd = ImageDraw.Draw(glow)
for a_, b_ in edges:
    gd.line([P(*a_), P(*b_)], fill=255, width=SS * 9)
    dr.line([P(*a_), P(*b_)], fill=150, width=SS * 2)
glow = glow.filter(ImageFilter.GaussianBlur(SS * 9))
crack_glow = np.asarray(layer.filter(ImageFilter.GaussianBlur(SS * 4)).resize((W, H), Image.LANCZOS)) / 255.0
lines = np.asarray(layer.resize((W, H), Image.LANCZOS)) / 255.0
lines = np.clip(lines + crack_glow * 0.8, 0, 1)
glow = np.asarray(glow.resize((W, H), Image.LANCZOS)) / 255.0
cube = inside | top | side
alpha = np.where(cube, np.maximum(alpha, np.clip(lines * 0.95 + glow * 0.6, 0, 1)), alpha)
col = np.where(cube[..., None], col * (1 - lines[..., None]) + 255 * lines[..., None], col)

# rounded edges: the cube's silhouette blurred and cut again (round corners, softer edges)
m = Image.fromarray((cube * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9))
m = np.asarray(m, dtype=float) / 255.0
round_mask = np.clip((m - 0.3) / 0.4, 0, 1)
alpha = alpha * round_mask
# the edge zone a little milkier (light scattered by a rounded edge)
rim = np.clip(1 - np.abs(m - 0.5) * 3, 0, 1)
alpha = np.where(cube, np.maximum(alpha, 0.55 * rim * round_mask), alpha)
col = col * (1 - 0.4 * rim[..., None]) + 250 * 0.4 * rim[..., None]

# the snow drift at the foot: lumps (ellipses) side by side along the cube's base, merged,
# lighter on top, a blue shadow underneath, soft edges, a few sparkles
lumps = [(0.09, 0.945, 0.14, 0.055), (0.24, 0.925, 0.17, 0.070), (0.42, 0.930, 0.19, 0.068),
         (0.60, 0.918, 0.17, 0.074), (0.76, 0.932, 0.15, 0.060), (0.88, 0.950, 0.11, 0.045)]
field = np.zeros((H, W))
for cx, cy, rx, ry in lumps:   # smooth union of the lumps (soft maximum): one drift, not cushions
    field += np.exp(6 * (1 - ((x - cx) / rx) ** 2 - ((y - cy) / (ry * W / H)) ** 2))
field = np.log(np.maximum(field, 1e-9)) / 6
a_snow = np.clip(field * 9, 0, 1)                      # soft edge
lit = np.clip(field * 2.2, 0, 1)                       # towards a lump's top: lit
below = np.clip((y - 0.95) * 14, 0, 1)                 # the lower part: in a light shadow
grain = noise((H, W), [3, 6], 7)
snow_col = np.stack([240 - 28 * below + 10 * grain, 246 - 18 * below + 8 * grain, 255 - 4 * below], -1)
snow_col = snow_col * (0.9 + 0.1 * lit[..., None])
sparkle = (np.random.default_rng(9).random((H, W)) > 0.996) & (a_snow > 0.8)
snow_col[sparkle] = 255
col = col * (1 - a_snow[..., None]) + snow_col * a_snow[..., None]
alpha = np.clip(alpha * (1 - a_snow) + a_snow, 0, 1)

img = np.dstack([np.clip(col, 0, 255), alpha * 255])
# a gentle warp of the whole picture (bilinear): no straight edge left, as in real ice
wx = (noise((H, W), [60, 120], 21) - 0.5) * 9
wy = (noise((H, W), [60, 120], 22) - 0.5) * 9
yy, xx = np.mgrid[0:H, 0:W].astype(float)
sx, sy = np.clip(xx + wx, 0, W - 1.001), np.clip(yy + wy, 0, H - 1.001)
x0, y0 = sx.astype(int), sy.astype(int)
fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
img = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) +
       img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
img = np.clip(img, 0, 255).astype(np.uint8)
out = "../../assets/backgrounds/fx_ice_block.png"
Image.fromarray(img, "RGBA").save(out)
print("written", out)
