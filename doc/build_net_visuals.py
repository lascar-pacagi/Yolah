"""
build_net_visuals.py — PICTURE versions of the architecture diagrams (in the
style of the classic CNN posters: stacked feature maps in perspective, the
3x3 kernel highlighted, neurons and their connections), as PNG in doc/figs/:

    python3 doc/build_net_visuals.py

    net_resnet_visual.png          the app's ResNet (2-channel policy head)
    net_resnet_ft_visual.png       resnet_ft (from-to policy head)
    net_resnet_ft_cont_visual.png  resnet_ft_cont (+ the opponent's last move)
    net_nnue_visual.png            the dev player's NNUE

The block diagrams with every shape are in build_net_figures.py; these show
the same networks as pictures. The board is an example position (Black to
move); the heat maps are illustrative, not a real network's activations.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
INK = "#222222"
GREY = "#666666"
YELLOW = "#f2c200"
COL = {
    "input": "#cfe0f5", "input_e": "#3b78c2",
    "trunk": "#cfe8d4", "trunk_e": "#3a8f4f",
    "value": "#f8d9bf", "value_e": "#c46a1d",
    "policy": "#e3d6f5", "policy_e": "#7646b8",
    "new": "#f7cfdb", "new_e": "#c43a63",
}
RNG = np.random.default_rng(7)

# The example position, rank 8 first (B black, W white, # hole, . free); Black to move.
BOARD = ["..W#...B",      # not symmetric: the views « nous » and « eux » look different
         ".#.##...",
         "..#.....",
         "#..B.#W.",
         ".W#..#.#",
         ".##..B..",
         "..#.#...",
         "B.#W..#."]
MOVES = [("d5", "e6", 0.46), ("f3", "f1", 0.21), ("h8", "g7", 0.09)]   # the policy's favourites
LAST = "e5"   # the opponent's last move landed here (resnet_ft_cont)

# The "_reel" pictures (main --real): the real activations of doc/net_activations.py and
# test/nnue_trace_main.cpp replace the illustrative values; REAL = the current network's.
REAL = None
NN = None
SOURCE = ""


def A(key, fallback):
    """The real activation `key` of the current network, else the illustrative fallback."""
    return np.asarray(REAL[key]) if REAL is not None and key in REAL else fallback


def v_text(v):
    who = ("Noir devrait gagner" if v > 0.3 else "Noir devrait perdre" if v < -0.3
           else "équilibré,\nNoir un peu mieux" if v > 0 else "équilibré,\nBlanc un peu mieux")
    return f"v = {v:+.2f}".replace(".", ","), who


def sq_rc(name):                       # "d5" → (row from the top, column)
    return 8 - int(name[1]), ord(name[0]) - ord("a")


def new_fig(title, w=200, h=84):
    fig = plt.figure(figsize=(w / 10, h / 10), dpi=130)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(w / 2, h - 4, title, ha="center", va="center", fontsize=20, fontweight="bold", color=INK)
    return fig, ax


def label(ax, x, y, text, fs=10.5, color=INK, bold=False, ha="center", va="center"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, fontweight="bold" if bold else "normal",
            linespacing=1.3)


def arrow(ax, p, q, color=GREY, lw=1.5, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def dashed(ax, p, q, color=GREY):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.0, ls=(0, (3, 2.5)))


def grid(ax, x, y, s, values=None, cmap=None, ec="#ffffff", lw=0.5, fc=None):
    """An 8x8 grid, lower-left corner (x, y), side s; values (8x8, row 0 = top) coloured by cmap."""
    c = s / 8
    for r in range(8):
        for f in range(8):
            col = fc if values is None else cmap(values[r][f])
            ax.add_patch(Rectangle((x + f * c, y + (7 - r) * c), c, c, fc=col, ec=ec, lw=lw))
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec="#555555", lw=0.9))


def board(ax, x, y, s, arrows=(), last=None, title=None):
    """The example position, with optional move arrows (from, to, probability)."""
    c = s / 8
    for r in range(8):
        for f in range(8):
            light = (r + f) % 2 == 0
            ch = BOARD[r][f]
            fc = "#3d3d3d" if ch == "#" else ("#efe2c4" if light else "#d6c29a")
            ax.add_patch(Rectangle((x + f * c, y + (7 - r) * c), c, c, fc=fc, ec="none"))
            if ch in "BW":
                ax.add_patch(Circle((x + (f + 0.5) * c, y + (7.5 - r) * c), c * 0.36,
                                    fc="#111111" if ch == "B" else "#fafafa", ec="#111111", lw=0.8))
    if last:
        r, f = sq_rc(last)
        ax.add_patch(Rectangle((x + f * c, y + (7 - r) * c), c, c, fc="none", ec=COL["new_e"], lw=2.2))
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec="#555555", lw=1.0))
    for (a, b, p) in arrows:
        (ra, fa), (rb, fb) = sq_rc(a), sq_rc(b)
        pa = (x + (fa + 0.5) * c, y + (7.5 - ra) * c)
        pb = (x + (fb + 0.5) * c, y + (7.5 - rb) * c)
        alpha = 0.35 + 0.65 * p / max(m[2] for m in arrows)
        ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle="-|>", mutation_scale=10 + 10 * p, lw=1.2 + 4 * p,
                                     color=(0.85, 0.15, 0.25, alpha)))
        ax.text(pb[0] + c * 0.15, pb[1] + c * 0.55, f"{round(100 * p)} %", fontsize=8.5, color="#b0102a", fontweight="bold")
    if title:
        label(ax, x + s / 2, y + s + 2.5, title, fs=10.5, bold=True)


def plane_values(kind):
    v = np.zeros((8, 8))
    for r in range(8):
        for f in range(8):
            ch = BOARD[r][f]
            v[r][f] = {"black": ch == "B", "white": ch == "W", "holes": ch == "#", "turn": 0.0}[kind]
    return v


def stack(ax, x, y, s, n, step, fc, ec, front=None, cmap=None):
    """n sheets of side s seen in perspective (each one step up-right behind the previous);
    (x, y) = lower-left corner of the FRONT sheet; front = 8x8 values drawn on the front sheet."""
    for k in range(n - 1, -1, -1):
        ox, oy = x + k * step, y + k * step
        ax.add_patch(Rectangle((ox, oy), s, s, fc=fc, ec=ec, lw=0.8, alpha=1.0))
    if front is not None:
        grid(ax, x, y, s, front, cmap, ec=fc, lw=0.3)
        ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=ec, lw=1.0))
    return (x, y, s, n, step)


def stack_right(st):
    x, y, s, n, step = st
    return (x + s + (n - 1) * step, y + s / 2 + (n - 1) * step / 2)


def stack_left(st):
    x, y, s, n, step = st
    return (x, y + s / 2)


def kernel(ax, gx, gy, s, r, f, size=3, color=YELLOW):
    """A size x size kernel square on an 8x8 grid at (gx, gy, side s), centred on cell (r, f)."""
    c = s / 8
    x0 = gx + (f - size // 2) * c
    y0 = gy + (7 - r - size // 2) * c
    ax.add_patch(Rectangle((x0, y0), size * c, size * c, fc="none", ec=color, lw=2.2))
    return (x0, y0, size * c)


def bar(ax, x, y, w, h, n, colors, ec="#555555", label_text=None):
    """A vertical vector of n cells (drawn as len(colors) cells), lower-left (x, y)."""
    k = len(colors)
    for i, col in enumerate(colors):
        ax.add_patch(Rectangle((x, y + h - (i + 1) * h / k), w, h / k, fc=col,
                               ec="#ffffff" if k <= 160 else "none", lw=0.3 if k <= 160 else 0))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=0.9))
    if label_text:
        label(ax, x + w / 2, y - 2.2, label_text, fs=9)


def neurons(ax, x, yc, n, spacing, r, fc, ec, fcs=None):
    """n neurons in a column; fcs: one fill colour each (their activations), else fc."""
    ys = [yc + (i - (n - 1) / 2) * spacing for i in range(n)]
    for i, yy in enumerate(ys):
        ax.add_patch(Circle((x, yy), r, fc=fcs[i] if fcs is not None else fc, ec=ec, lw=0.9, zorder=3))
    return [(x, yy) for yy in ys]


def connect(ax, A, B, color="#999999", lw=0.35, alpha=0.7):
    for a in A:
        for b in B:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, alpha=alpha, zorder=1)


def heat(n=8, peak=None, seed=0, base=0.25):
    r = np.random.default_rng(seed)
    v = base * r.random((n, n))
    if peak:
        pr, pf = peak
        for i in range(n):
            for j in range(n):
                v[i, j] += 0.75 * np.exp(-((i - pr) ** 2 + (j - pf) ** 2) / (0.06 * n * n))
    return np.clip(v, 0, 1)


def bracket(ax, x0, x1, y, text, fs=11):
    ax.plot([x0, x0, x1, x1], [y + 1.2, y, y, y + 1.2], color="#777777", lw=1.0)
    label(ax, (x0 + x1) / 2, y - 2.6, text, fs=fs, color="#444444")


# ── the shared part of the three ResNets: input, stem, trunk ────────────────

def resnet_trunk(ax, extra_plane=False):
    """Draws input → stem → trunk; returns the trunk's right edge point and its stack."""
    board(ax, 3, 40, 18, last=LAST if extra_plane else None, title="Entrée : la position")
    if extra_plane:
        label(ax, 12, 36.5, "cadre rose : arrivée du\ndernier coup adverse", fs=8.5, color=COL["new_e"])
    # the 4 input planes
    names = [("black", "pièces noires"), ("white", "pièces blanches"), ("holes", "trous"), ("turn", "trait (tout 0 : Noir)")]
    blues = plt.get_cmap("Blues")
    py = 62
    planes = []
    for k, (kind, nm) in enumerate(names):
        vals = plane_values(kind)
        grid(ax, 28, py - k * 11.5, 8, vals * 0.75 + 0.05, blues, ec="#ffffff", lw=0.4)
        label(ax, 32, py - k * 11.5 - 1.6, nm, fs=8)
        planes.append((28, py - k * 11.5, 8))
    arrow(ax, (21.5, 49), (27, 49))
    label(ax, 32, 73, "4 plans 8×8", fs=10.5, bold=True)
    extra = None
    if extra_plane:
        v = np.zeros((8, 8))
        r, f = sq_rc(LAST)
        v[r][f] = 1
        grid(ax, 28, 6, 8, v * 0.8 + 0.05, plt.get_cmap("RdPu"), ec="#ffffff", lw=0.4)
        label(ax, 32, 4.4, "5ᵉ plan : dernier coup", fs=8, color=COL["new_e"])
        extra = (28, 6, 8)
    # the stem: conv 3x3, 256 kernels
    greens = plt.get_cmap("Greens")
    st0 = stack(ax, 44, 36, 14, 10, 0.6, COL["trunk"], COL["trunk_e"], front=A("stem", heat(seed=1, peak=(3, 3))), cmap=greens)
    kr, kf = sq_rc(MOVES[0][0])                    # the kernel on the first plane, around the best move's piece
    kx = kernel(ax, *planes[0], r=kr, f=kf)
    tx, ty = 44 + (kf + 0.5) * 14 / 8, 36 + (7.5 - kr) * 14 / 8   # the cell it produces on the first feature map
    for (cx, cy) in [(kx[0], kx[1]), (kx[0] + kx[2], kx[1] + kx[2])]:
        dashed(ax, (cx, cy), (tx, ty))
    ax.add_patch(Rectangle((tx - 14 / 16, ty - 14 / 16), 14 / 8, 14 / 8, fc=YELLOW, ec="#a07a00", lw=0.8, zorder=4))
    label(ax, 51, 32, "Convolution 3×3\n256 noyaux de 3×3×4\n→ 256 cartes 8×8", fs=9.5)
    label(ax, 22, 68, "noyau 3×3\n(en jaune)", fs=8.5, color="#8a6d00")
    # the trunk: 30 residual blocks (block 1, …, block 30)
    xs = [72, 106]
    sts = []
    for i, x in enumerate(xs):
        sts.append(stack(ax, x, 36, 14, 10, 0.6, COL["trunk"], COL["trunk_e"],
                         front=A(("block1", "block30")[i], heat(seed=10 + i, peak=(3 - i % 2, 4))), cmap=greens))
    arrow(ax, stack_right(st0), stack_left(sts[0]))
    arrow(ax, stack_right(sts[0]), (95, 45.5))
    label(ax, 98.5, 45.5, "…", fs=24, bold=True, color=COL["trunk_e"])
    arrow(ax, (101.5, 45.5), stack_left(sts[1]))
    label(ax, 98.5, 40.5, "28 blocs", fs=8.5, color=COL["trunk_e"])
    for st in sts:   # the skip connection over each block
        x, y, s, n, step = st
        ax.add_patch(FancyArrowPatch((x - 3, y + s + 6.5), (x + s + n * step + 2, y + s + 6.5), arrowstyle="-|>",
                                     mutation_scale=10, lw=1.2, color=COL["trunk_e"], connectionstyle="arc3,rad=-0.35"))
    label(ax, 98.5, 66.5, "saut : x + F(x)   (chaque bloc : BN → ReLU → conv 3×3, deux fois)", fs=9, color=COL["trunk_e"])
    for x, nm in zip(xs, ["bloc 1", "bloc 30"]):
        label(ax, x + 7, 32, nm + "\n256 × 8×8", fs=9.5)
    bracket(ax, 42, 128, 25, "Extraction des caractéristiques : le TRONC (convolution d'entrée + 30 blocs résiduels, 256 canaux)")
    return stack_right(sts[-1]), extra


def value_branch(ax, origin, y=56):
    oranges = plt.get_cmap("Oranges")
    v1 = stack(ax, 142, y, 8, 1, 0.0, COL["value"], COL["value_e"], front=A("value_map", heat(seed=3, base=0.5)), cmap=oranges)
    arrow(ax, origin, (141.5, y + 4), rad=-0.15)
    label(ax, 146, y + 10.5, "conv 1×1\n1 noyau", fs=8.5)
    bar(ax, 155, y - 3, 2.2, 14, 64, [oranges(0.1 + 0.8 * t) for t in A("value_flat", RNG.random(16))])
    label(ax, 156, y - 5.3, "64", fs=8.5)
    arrow(ax, (150.5, y + 4), (154.5, y + 4))
    hid = A("value_hidden", None)
    N = neurons(ax, 164, y + 4, 9, 1.75, 0.65, COL["value"], COL["value_e"],
                fcs=None if hid is None else [oranges(0.1 + 0.8 * t) for t in hid])
    connect(ax, [(157.3, y - 3 + 14 * (i + 0.5) / 16) for i in range(16)], N, lw=0.25)
    label(ax, 164, y - 5.3, "256" if hid is None else "9 des 256\n(les plus actifs)", fs=8.5)
    o = neurons(ax, 172, y + 4, 1, 0, 0.9, COL["value"], COL["value_e"])
    connect(ax, N, o, lw=0.35)
    vt, who = v_text(float(A("v", 0.62)))
    label(ax, 186, y + 4, f"tanh → {vt}\n{who}", fs=9.5, bold=True, color=COL["value_e"])
    label(ax, 163, y + 13.5, "TÊTE DE VALEUR", fs=10.5, bold=True, color=COL["value_e"])


# ── the three ResNet pictures ───────────────────────────────────────────────

def resnet_visual(kind):
    titles = {"orig": "ResNet 256×30 de l'app : tête de politique classique",
              "ft": "resnet_ft : tête de politique « de → vers »",
              "cont": "resnet_ft_cont : tête « de → vers » + dernier coup adverse"}
    fig, ax = new_fig(titles[kind], w=232 if kind == "cont" else 200)
    origin, extra = resnet_trunk(ax, extra_plane=(kind == "cont"))
    value_branch(ax, origin)
    purples = plt.get_cmap("Purples")
    reds = plt.get_cmap("RdPu")
    if kind == "orig":
        p1 = stack(ax, 142, 12, 8, 2, 0.8, COL["policy"], COL["policy_e"], front=np.asarray(A("policy_maps", [heat(seed=5, peak=(3, 3))]))[0], cmap=purples)
        arrow(ax, origin, (141.5, 16), rad=0.15)
        label(ax, 146, 9, "conv 1×1\n2 noyaux", fs=8.5)
        bar(ax, 154, 6, 2.2, 20, 128, [purples(0.1 + 0.8 * t) for t in A("policy_flat", RNG.random(20))])
        label(ax, 155, 3.5, "128", fs=8.5)
        arrow(ax, (151.5, 16), (153.5, 16))
        bar(ax, 165, 3, 2.2, 26, 4096, [purples(0.1 + 0.8 * t ** 3) for t in A("logits_sample", RNG.random(34))])
        connect(ax, [(156.4, 6 + 20 * (i + 0.5) / 10) for i in range(10)], [(165, 3 + 26 * (i + 0.5) / 14) for i in range(14)],
                color=COL["policy_e"], lw=0.25, alpha=0.5)
        label(ax, 166, 1, "4096 logits" + (" (triés)" if REAL is not None else ""), fs=8.5)
        label(ax, 160, 32, "TÊTE DE POLITIQUE (dense 128 → 4096)", fs=10.5, bold=True, color=COL["policy_e"])
        arrow(ax, (168, 16), (172, 16))
        board(ax, 173, 8, 18, arrows=MOVES)
        label(ax, 182, 5.5, "softmax sur les coups légaux", fs=8.5)
        return finish(fig, kind)
    # the from-to head (ft and cont)
    if kind == "cont":
        # the 5th plane → E·plane (e on the last move's square, 0 elsewhere) → + t → 2 blocks → h
        ne = COL["new_e"]
        rl, fl = sq_rc(LAST)
        ax.add_patch(FancyArrowPatch((36.5, 10), (64.5, 10), arrowstyle="-", lw=1.5, color=ne, ls="--"))
        label(ax, 50, 6.0, "le 5ᵉ plan ne passe pas par le tronc :\nseule la politique voit le dernier coup", fs=8.2, color=ne)
        # E = Conv 1x1, 1 → 256 channels, no bias: 256 kernels of ONE weight each (e_1 … e_256).
        # Kernel k multiplies the plane by e_k → sheet k (e_k on the last move's square, 0 elsewhere).
        cmapE = plt.get_cmap("RdBu_r")
        col_of = lambda v: cmapE(0.5 + v / 3)
        label(ax, 80, 20.0, "E : Conv 1×1 sans biais, 256 noyaux → 256 plans 8×8", fs=8.2, bold=True, color=ne)
        label(ax, 51.5, 15.6, "chaque noyau k (un seul poids e_k)\nest appliqué aux 64 cases :\n1 × e_k sur la case du dernier coup,\n"
                              "0 × e_k = 0 sur les 63 autres", fs=7.3, color=INK)
        rows = [(16.3, "e₁", 0.7, "feuille 1", (69.6, 15.3)), (10.0, "e₂", -1.2, "feuille 2", (71.6, 8.7)),
                (3.6, "e₂₅₆", 0.3, "feuille 256", (68.6, 4.4))]
        gs = 4.8
        for yc, nm, v, fname, lp in rows:
            arrow(ax, (64.5, 10), (77.7, yc), color=ne, lw=1.2)
            label(ax, *lp, f"noyau {fname[8:]} : {nm} = {v:+.1f}".replace(".", ","), fs=7.2, bold=True, color=ne)
            vals = np.full((8, 8), 0.5)
            vals[rl][fl] = 0.5 + v / 3
            grid(ax, 78, yc - gs / 2, gs, vals, cmapE, ec="#dddddd", lw=0.3)
            label(ax, 83.4, yc, f"plan {fname[8:]} :\n{v:+.1f} en {LAST}\n0 ailleurs".replace(".", ","), fs=6.8, color=INK, ha="left")
            arrow(ax, (92.2, yc), (101.4, 10 + (yc - 10) * 0.25), color=ne, lw=1.0)
        label(ax, 80.4, 6.9, "⋮", fs=10, bold=True, color=ne)
        # E·plane, the output of E: the 256 sheets stacked
        c9 = 9 / 8
        ev = [0.7, -1.2, 0.5, -0.4, 1.1, -0.8, 0.2, 0.3]
        for k in range(7, -1, -1):          # back to front
            ox, oy = 102 + k * 0.55, 5.5 + k * 0.55
            ax.add_patch(Rectangle((ox, oy), 9, 9, fc="white", ec=ne, lw=0.8))
            ax.add_patch(Rectangle((ox + fl * c9, oy + (7 - rl) * c9), c9, c9, fc=col_of(ev[k]), ec="#777", lw=0.4))
        es = (102, 5.5, 9, 8, 0.55)
        label(ax, 108, 20.2, "E·plan : 256 × 8×8", fs=8.2, bold=True, color=ne)
        label(ax, 107.5, 1.6, f"les 256 plans empilés : nuls\nsauf en {LAST}, qui porte e", fs=7.6, color=ne)
        # + t (the trunk's output, straight down from block 30)
        px, py = 122.5, 10
        ax.add_patch(Circle((px, py), 1.5, fc="white", ec=ne, lw=1.4, zorder=4))
        ax.text(px, py + 0.1, "+", ha="center", va="center", fontsize=13, fontweight="bold", color=ne, zorder=5)
        arrow(ax, stack_right(es), (px - 1.7, py), color=ne)
        arrow(ax, (origin[0] - 3, origin[1] - 7), (px + 0.4, py + 1.7), rad=0.12)
        label(ax, 123.6, 30, "t", fs=12, bold=True, color=COL["trunk_e"])
        # t + E·plane: the trunk's maps, only the last move's square changed
        greens = plt.get_cmap("Greens")
        ts = stack(ax, 126, 5.5, 9, 8, 0.55, COL["trunk"], COL["trunk_e"], front=A("block30", heat(seed=11, peak=(2, 4))), cmap=greens)
        c9 = 9 / 8
        ax.add_patch(Rectangle((126 + fl * c9, 5.5 + (7 - rl) * c9), c9, c9, fc=COL["new"], ec=ne, lw=1.8, zorder=5))
        arrow(ax, (px + 1.7, py), (125.5, py), color=ne)
        label(ax, 132, 20.2, "t + E·plan", fs=8.2, bold=True, color=ne)
        label(ax, 132.5, 1.6, f"t[{LAST}] + e ; les 63\nautres cases : t", fs=7.8, color=ne)
        # 2 residual blocks of the head → h
        hb = stack(ax, 146, 5.5, 9, 8, 0.55, COL["new"], ne, front=A("head", heat(seed=8, peak=(3, 4))), cmap=reds)
        arrow(ax, stack_right(ts), (145.5, 10), color=ne)
        label(ax, 142.6, 14.6, "2 blocs\nrésiduels", fs=7.6, color=ne)
        label(ax, 152, 1.6, "h : 256 × 8×8\n(BN → ReLU)", fs=7.8, color=ne)
        src = stack_right(hb)
        qy, ky = 27, 11
        x0 = 169
    else:
        src = origin
        qy, ky = 27, 11
        x0 = 144
    qs = stack(ax, x0, qy, 8, 8, 0.5, COL["new"], COL["new_e"], front=A("q_map", heat(seed=6, peak=(3, 3))), cmap=reds)
    ks = stack(ax, x0, ky, 8, 8, 0.5, COL["new"], COL["new_e"], front=A("k_map", heat(seed=7, peak=(2, 4))), cmap=reds)
    arrow(ax, src, (x0 - 0.5, qy + 4), rad=0.1)
    arrow(ax, src, (x0 - 0.5, ky + 4), rad=0.15)
    label(ax, x0 - 4.2, qy + 4, "q", fs=12, bold=True, color=COL["new_e"])
    label(ax, x0 - 4.2, ky + 4, "k", fs=12, bold=True, color=COL["new_e"])
    # the 128-vector of one square in each: q at d5 (from), k at e6 (to)
    c = 1.0
    rd, fd = sq_rc(MOVES[0][0])
    re_, fe = sq_rc(MOVES[0][1])
    ax.add_patch(Rectangle((x0 + fd * c, qy + (7 - rd) * c), c, c, fc=YELLOW, ec="#a07a00", lw=0.8, zorder=4))
    ax.add_patch(Rectangle((x0 + fe * c, ky + (7 - re_) * c), c, c, fc=YELLOW, ec="#a07a00", lw=0.8, zorder=4))
    vx = x0 + 13.5
    bar(ax, vx, qy - 1, 1.4, 10, 128, [reds(0.1 + 0.8 * t) for t in A("q_vec", RNG.random(12))])
    bar(ax, vx, ky - 1, 1.4, 10, 128, [reds(0.1 + 0.8 * t) for t in A("k_vec", RNG.random(12))])
    dashed(ax, (x0 + (fd + 1) * c, qy + (8 - rd) * c), (vx, qy + 9))
    dashed(ax, (x0 + (fe + 1) * c, ky + (8 - re_) * c), (vx, ky + 9))
    mf, mt = MOVES[0][0], MOVES[0][1]
    label(ax, vx + 0.7, qy + 10.8, f"q_{mf}", fs=8.5)
    label(ax, vx + 0.7, ky + 10.8, f"k_{mt}", fs=8.5)
    # the dot product → the 64 x 64 matrix
    mx = vx + 6
    ax.add_patch(Circle((mx + 1.5, (qy + ky) / 2 + 4), 0.7, fc=INK, ec="none"))   # the dot product
    r9 = np.random.default_rng(9)
    S = 0.06 * r9.random((64, 64))                     # most moves: illegal or poor
    for _ in range(140):
        S[r9.integers(64), r9.integers(64)] = 0.3 + 0.5 * r9.random()
    i_from, i_to = (7 - rd) * 8 + fd, (7 - re_) * 8 + fe   # square numbers (a1 = 0) of the best move
    S[i_from, i_to] = 1.0
    S = A("S", S)
    if REAL is not None:
        S = np.sqrt(S)                                   # probabilities: small ones made visible
    ax.imshow(S, extent=(mx + 4, mx + 18, ky - 1, ky + 13), cmap="RdPu", origin="upper", zorder=2,
              interpolation="nearest")
    ax.add_patch(Rectangle((mx + 4, ky - 1), 14, 14, fc="none", ec=COL["new_e"], lw=1.0, zorder=3))
    # the (d5, e6) cell
    cs = 14 / 64
    ax.add_patch(Rectangle((mx + 4 + i_to * cs - 0.4, ky + 13 - (i_from + 1) * cs - 0.4), cs + 0.8, cs + 0.8,
                           fc=YELLOW, ec="#a07a00", lw=0.8, zorder=4))
    label(ax, mx + 11, ky - 3.2, "S : 64 × 64\nligne = départ, colonne = arrivée", fs=8.2)
    label(ax, mx + 11, ky + 15.3, f"q_{mf} · k_{mt} / √128\n= logit de {mf}→{mt}", fs=8.2, color="#8a6d00")
    head_title = "TÊTE « DE → VERS »" + (" + DERNIER COUP" if kind == "cont" else "")
    label(ax, 163 if kind == "ft" else 178, 42, head_title, fs=10.5, bold=True, color=COL["new_e"])
    # the probabilities on the board
    bx = mx + 20
    arrow(ax, (mx + 18.3, ky + 6), (bx - 0.3, ky + 6))
    board(ax, bx, ky - 2, 14, arrows=MOVES, last=LAST if kind == "cont" else None)
    label(ax, bx + 7, ky - 4.5, "softmax sur les\ncoups légaux", fs=8.2)
    return finish(fig, kind)


def real_note(ax, more):
    w, h = ax.get_xlim()[1], ax.get_ylim()[1]
    ax.text(w / 2, h - 8.6, "VRAIES ACTIVATIONS sur une vraie position de partie (" + SOURCE + "). " + more,
            fontsize=9, color="#555", ha="center", va="center")


def finish(fig, kind):
    name = {"orig": "net_resnet_visual", "ft": "net_resnet_ft_visual", "cont": "net_resnet_ft_cont_visual"}[kind]
    if REAL is not None:
        name += "_reel"
        real_note(fig.axes[0], "Chaque carte : le canal le plus contrasté de sa couche, mis à l'échelle ; "
                               "flèches : les 3 coups préférés (softmax sur les coups légaux).")
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    return name


# ── the NNUE picture ────────────────────────────────────────────────────────

def nnue_visual():
    fig, ax = new_fig("Le NNUE du joueur dev : une évaluation en ~2 µs, en entiers 8 bits", h=86)
    board(ax, 1, 33, 18, title="Entrée : la position")
    # the two perspectives: 192 binary inputs each = 3 planes 8x8 (mine | his | holes), drawn as
    # planes then flattened into the bar. Input row r of a view (final_nnue.h, Network::row):
    # Black: r = 63 − sq; White: r = (63 − sq) ^ 7, its board mirrored a↔h. Drawn at
    # (line r // 8, column 7 − r % 8): Black's view as the board, White's mirrored.
    PART_COL = ("#2c6fbd", "#c0392b", "#444444")
    def view_bits(who):
        if NN is not None:            # the 192 real inputs of this view
            return list(NN["in_us" if who == "nous" else "in_them"])
        view_black = who == "nous"    # the example: Black to move
        mine, his = ("B", "W") if view_black else ("W", "B")
        bits = [0] * 192
        for i in range(8):
            for f in range(8):
                sq = (7 - i) * 8 + f
                r = 63 - sq if view_black else (63 - sq) ^ 7
                ch = BOARD[i][f]
                if ch == mine: bits[r] = 1
                if ch == his: bits[64 + r] = 1
                if ch == "#": bits[128 + r] = 1
        return bits
    def inputs(x, y, who, ly, title):
        bits = view_bits(who)
        gs, gx = 6.0, 22.2
        for part, nm in enumerate(("mes pièces", "ses pièces", "trous")):
            gy = y + 26 - (part + 1) * 8.6 + 2.0
            c = gs / 8
            for i in range(8):
                for j in range(8):
                    lit = bits[part * 64 + i * 8 + (7 - j)]
                    ax.add_patch(Rectangle((gx + j * c, gy + (7 - i) * c), c, c, fc=PART_COL[part] if lit else "#f6f6f6",
                                           ec="#dddddd", lw=0.3))
            ax.add_patch(Rectangle((gx, gy), gs, gs, fc="none", ec="#777", lw=0.7))
            label(ax, gx + gs / 2, gy - 1.1, nm, fs=6.6, color=PART_COL[part])
            # flattened: this plane = its 64 rows of the bar
            by0 = y + 26 - (part + 1) * 26 / 3
            ax.plot([gx + gs + 0.3, x - 0.2], [gy + gs, by0 + 26 / 3], color="#bbbbbb", lw=0.6)
            ax.plot([gx + gs + 0.3, x - 0.2], [gy, by0], color="#bbbbbb", lw=0.6)
        label(ax, gx + gs / 2, y + 28.4, title, fs=8, bold=True)
        bar(ax, x, y, 2.6, 26, 192, [PART_COL[i // 64] if b else "#f4f4f4" for i, b in enumerate(bits)])
        label(ax, x + 1.3, ly, f"« {who} » : 192 entrées 0/1", fs=8.5)
    stm_black = NN is None or NN["stm"] == 0
    inputs(32, 46, "nous", 43.6, "« nous » : " + ("Noir" if stm_black else "Blanc") + " (au trait)")
    inputs(32, 8, "eux", 5.6, "« eux » : " + ("Blanc" if stm_black else "Noir"))
    arrow(ax, (19.5, 45), (21.8, 55), rad=-0.1)
    arrow(ax, (19.5, 39), (21.8, 26), rad=0.1)
    label(ax, 22, 1.5, "entrées : 3 plans 8×8 aplatis (mes pièces · ses pièces · trous ; une case allumée = 1) · "
                       "la vue de Blanc est retournée a↔h : les mêmes poids servent aux deux camps", fs=8.0,
          color="#555", ha="left")
    # layer 1 → accumulators (1024 each)
    greens = plt.get_cmap("Greens")
    def clipped(key):               # an accumulator after the bornage [0, 64], in [0, 1]
        return np.clip(np.asarray(NN[key]), 0, 64) / 64.0
    for y, key in ((46, "acc_us"), (8, "acc_them")):
        vals = clipped(key) if NN is not None else RNG.random(40)
        bar(ax, 52, y, 3.2, 26, 1024, [greens(0.08 + 0.85 * t) for t in vals])
        connect(ax, [(34.6, y + 26 * (i + 0.5) / 12) for i in range(12)], [(52, y + 26 * (i + 0.5) / 14) for i in range(14)],
                color=COL["trunk_e"], lw=0.25, alpha=0.45)
        nz = f" ({int((np.asarray(NN[key]) > 0).sum())} > 0)" if NN is not None else ""
        label(ax, 53.6, y - 2.4, "1024 sommes" + nz, fs=8.5)
    label(ax, 53.6, 75, "ACCUMULATEURS", fs=10.5, bold=True, color=COL["trunk_e"])
    label(ax, 43.5, 38.5, "couche 1 : 192 → 1024 · 4 jeux de poids selon la phase", fs=8.5, color=COL["trunk_e"], ha="center")
    # the incremental update
    ax.add_patch(Rectangle((58, 56), 30, 15, fc="#f4fbf5", ec=COL["trunk_e"], lw=1.0, ls=(0, (3, 2))))
    label(ax, 73, 63.5, "un coup ne change que 3 entrées :\nla pièce part, arrive, sa case\ndevient un trou → ± 3 lignes\nde poids, pas 192 × 1024 produits",
          fs=8.5, color=COL["trunk_e"])
    # clipped ReLU + concat with the 10 space inputs
    if NN is not None:   # nous (1024, every other one drawn), the 10 space inputs (×4, to be seen), eux
        reds_ = plt.get_cmap("RdPu")
        sp_v = np.asarray(NN["space"]) / 64.0
        cat_cols = ([greens(0.08 + 0.85 * t) for t in clipped("acc_us")[::2]] +
                    [reds_(0.15 + 0.8 * t) for t in np.repeat(sp_v, 4)] +
                    [greens(0.08 + 0.85 * t) for t in clipped("acc_them")[::2]])
    else:
        cat_cols = [greens(0.15 + 0.7 * t) for t in RNG.random(24)] + ["#f7cfdb"] * 2 + [greens(0.15 + 0.7 * t) for t in RNG.random(24)]
    bar(ax, 72, 8, 3.2, 44, 2058, cat_cols)
    arrow(ax, (55.6, 59), (71.5, 40), rad=-0.1)
    arrow(ax, (55.6, 21), (71.5, 22), rad=0.1)
    label(ax, 73.6, 5.2, "2058 = 1024 + 10 + 1024", fs=8.5)
    label(ax, 64.5, 31, "bornage\n[0, 64]", fs=8.5)
    sp = (88, 24)
    ax.add_patch(Rectangle(sp, 9, 6, fc="#f7cfdb", ec=COL["new_e"], lw=1.0))
    label(ax, sp[0] + 4.5, sp[1] + 3, "10 entrées\nd'espace", fs=8)
    arrow(ax, (87.7, 27), (75.6, 30))
    label(ax, 93, 19, "cases atteintes en 1-2-3\ncoups de dame, atteintes\nen premier, influence", fs=7.8, color=COL["new_e"])
    if NN is not None:
        label(ax, 93, 13.5, "ici : " + " ".join(str(v) for v in NN["space"]), fs=7.8, color=COL["new_e"], bold=True)
    # the small layers: 64 → 32 → 1, 8 heads by phase
    oranges = plt.get_cmap("Oranges")
    srcs = [(75.2, 8 + 44 * (i + 0.5) / 16) for i in range(16)]
    def picked(key, n):             # n of the neurons, evenly spaced, their activation in [0, 1]
        v = np.asarray(NN[key]) / 64.0
        return [oranges(0.05 + 0.85 * v[int(i * len(v) / n)]) for i in range(n)]
    L2 = neurons(ax, 112, 30, 12, 3.2, 1.0, COL["value"], COL["value_e"], fcs=picked("h2", 12) if NN else None)
    L3 = neurons(ax, 126, 30, 8, 3.6, 1.0, COL["value"], COL["value_e"], fcs=picked("h3", 8) if NN else None)
    L4 = neurons(ax, 140, 30, 1, 0, 1.4, COL["value"], COL["value_e"])
    connect(ax, srcs, L2, lw=0.2, alpha=0.5)
    connect(ax, L2, L3, lw=0.3)
    connect(ax, L3, L4, lw=0.4)
    label(ax, 112, 8.5, "couche 2\n2058 → 64" + ("\n(12 des 64)" if NN else ""), fs=8.5)
    label(ax, 126, 12.5, "couche 3\n64 → 32" + ("\n(8 des 32)" if NN else ""), fs=8.5)
    label(ax, 140, 25, "couche 4\n32 → 1", fs=8.5)
    label(ax, 126, 56, "8 TÊTES SELON LA PHASE (couches 2-4)", fs=10.5, bold=True, color=COL["value_e"])
    # the phase selector
    for k, nm in enumerate(["0–7", "8–14", "15–21", "22–28", "29–35", "36–42", "43–49", "50–56"]):
        on = k == (NN["head"] if NN else 4)
        ax.add_patch(Rectangle((104 + k * 5.2, 49), 4.8, 3.6, fc=COL["value_e"] if on else "#fbeee2", ec=COL["value_e"], lw=0.8))
        label(ax, 104 + k * 5.2 + 2.4, 50.8, nm, fs=6.8, color="white" if on else "#7a4a1d")
    label(ax, 147.5, 50.8, f"← le nombre de trous\nchoisit la tête (ici {NN['holes'] if NN else 31})", fs=8.2, color="#7a4a1d", ha="left")
    arrow(ax, (141.6, 30), (147, 30))
    vt, _ = v_text(NN["value"] if NN else 0.62)
    label(ax, 160, 30, f"tanh\n{vt}\npour le camp au trait", fs=10, bold=True, color=COL["value_e"])
    # quantisation note
    ax.add_patch(Rectangle((150, 4), 46, 14, fc="#fff8dc", ec="#b08a00", lw=1.0))
    label(ax, 173, 11, "QUANTIFIÉ : un réel x est l'entier round(64·x)\npoids et activations sur 8 bits, >> 6 après\nchaque produit · entraîné avec ces arrondis (QAT)",
          fs=8.5, color="#6b5400")
    name = "net_nnue_visual"
    if NN is not None:
        name += "_reel"
        real_note(ax, "Neurones colorés selon leur activation (0 à 64).")
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    return name


def real_mode():
    """The _reel pictures from doc/figs/net_activations.json (doc/net_activations.py) and
    doc/figs/nnue_trace.json (test/nnue_trace_main.cpp); a network without data is skipped."""
    global REAL, NN, BOARD, MOVES, LAST, SOURCE
    import json
    act = json.load(open(os.path.join(OUT, "net_activations.json")))
    BOARD, LAST = act["board"], act["last"]
    SOURCE = f"{act['holes']} trous, Noir au trait, {act['nb_moves']} coups légaux"
    for kind, key in (("orig", "resnet"), ("ft", "resnet_ft"), ("cont", "resnet_ft_cont")):
        if key not in act:
            print(f"no real activations for {key}: skipped (doc/net_activations.py --ft / --cont)")
            continue
        REAL = act[key]
        MOVES = [tuple(m) for m in REAL["moves"]]
        print("wrote", os.path.join(OUT, resnet_visual(kind) + ".png"))
    REAL = None
    tr = os.path.join(OUT, "nnue_trace.json")
    if os.path.isfile(tr):
        NN = json.load(open(tr))
        print("wrote", os.path.join(OUT, nnue_visual() + ".png"))


if __name__ == "__main__":
    import sys
    os.makedirs(OUT, exist_ok=True)
    if "--real" in sys.argv:
        real_mode()
    else:
        for k in ("orig", "ft", "cont"):
            print("wrote", os.path.join(OUT, resnet_visual(k) + ".png"))
        print("wrote", os.path.join(OUT, nnue_visual() + ".png"))
