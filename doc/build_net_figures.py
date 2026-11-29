"""
build_net_figures.py — the architecture diagrams of Yolah's networks, as PNG
(doc/figs/net_*.png): an overview at the top, the blocks in detail below.

    python3 doc/build_net_figures.py

    net_resnet.png          the supervised ResNet 256x30 of the app (2-channel policy head)
    net_resnet_ft.png       resnet_ft: the same trunk, the from-to policy head
    net_resnet_ft_cont.png  resnet_ft_cont: + the opponent's last move in the policy head
    net_nnue.png            the dev player's NNUE (g046_qat_ib4f_ref2u_az20_distill)

The numbers (shapes, parameters) are those of nnue/transformer_value_policy.py,
nnue/cnn_resnet_value_policy_chunked.py and doc/final_nnue.h.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")

# Palette: one colour per role, the same in every figure.
C = {
    "input":  ("#e8f1fb", "#3b78c2"),
    "trunk":  ("#eaf6ec", "#3a8f4f"),
    "block":  ("#f3faf4", "#3a8f4f"),
    "value":  ("#fdf0e6", "#c46a1d"),
    "policy": ("#f2ecfa", "#7646b8"),
    "new":    ("#fde8ee", "#c43a63"),
    "note":   ("#f6f6f6", "#9a9a9a"),
    "quant":  ("#fff8dc", "#b08a00"),
}
INK = "#222222"


def new_fig(title, subtitle, h=11.5):
    fig = plt.figure(figsize=(16, h), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(4, h * 10 - 4, title, fontsize=22, fontweight="bold", color=INK, va="top")
    ax.text(4, h * 10 - 9.5, subtitle, fontsize=12.5, color="#555555", va="top", linespacing=1.5)
    return fig, ax


def box(ax, x, y, w, h, text, role="trunk", fs=11, bold=False, lw=1.6, align="center"):
    fc, ec = C[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if align == "center" else x + 1.5
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)
    return (x, y, w, h)


def frame(ax, x, y, w, h, label, role="note"):
    fc, ec = C[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc="none", ec=ec, lw=1.2, ls=(0, (4, 3))))
    ax.text(x + 1.5, y + h - 1.2, label, ha="left", va="top", fontsize=12, fontweight="bold", color=ec)


def arrow(ax, p, q, color="#555555", text=None, fs=9.5, rad=0.0, side=1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx + (1.2 if p[0] == q[0] else 0), my + (0 if p[0] == q[0] else 1.4 * side), text,
                ha="left" if p[0] == q[0] else "center", va="center", fontsize=fs, color="#444444")


def right(b):  return (b[0] + b[2] + 0.3, b[1] + b[3] / 2)
def left(b):   return (b[0] - 0.3, b[1] + b[3] / 2)
def top(b):    return (b[0] + b[2] / 2, b[1] + b[3] + 0.3)
def bottom(b): return (b[0] + b[2] / 2, b[1] - 0.3)


# ── the ResNet family ───────────────────────────────────────────────────────

def resnet_overview(ax, y0, head, extra_plane=False):
    """The overview strip: input → trunk → value / policy. head: 'orig' | 'ft' | 'cont'."""
    planes = "4 plans 8×8\nnoir · blanc · trous · trait" + ("\n+ 5ᵉ plan : arrivée du\ndernier coup adverse" if extra_plane else "")
    bi = box(ax, 4, y0 + 2, 25, 20 if extra_plane else 14, "Entrée\n" + planes, "input", fs=10.5)
    bs = box(ax, 36, y0 + 4, 20, 10, "Convolution\nd'entrée 3×3\n4 → 256", "trunk", fs=10.5)
    bt = box(ax, 63, y0 + 2, 30, 14, "Tronc\n30 blocs résiduels\npuis BN → ReLU\n256 canaux × 8×8", "trunk", fs=11.5, bold=True)
    arrow(ax, right(bi), left(bs))
    arrow(ax, right(bs), left(bt))
    bv = box(ax, 104, y0 + 14, 52, 9, "Tête de valeur → v ∈ [−1, 1]\n(issue attendue pour le camp au trait)", "value", fs=10.5)
    if head == "orig":
        ptxt, prole = "Tête de politique « classique »\n2 canaux → couche dense → 4096 logits", "policy"
    elif head == "ft":
        ptxt, prole = "Tête « de → vers »\nlogit(de, vers) = q_de · k_vers / √128", "new"
    else:
        ptxt, prole = "Tête « de → vers » + dernier coup\n2 blocs propres à la tête, puis q · k", "new"
    bp = box(ax, 104, y0 - 1, 52, 10, ptxt, prole, fs=10.5)
    arrow(ax, right(bt), left(bv), rad=-0.15)
    arrow(ax, right(bt), left(bp), rad=0.15)
    if extra_plane:
        # the 5th plane bypasses the trunk to the policy head
        ax.add_patch(FancyArrowPatch((16.5, y0 + 1.6), (104, y0 + 1.5), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                     color=C["new"][1], ls="--", connectionstyle="arc3,rad=0.12"))
        ax.text(62, y0 - 5.2, "le 5ᵉ plan ne passe PAS par le tronc : seule la politique voit le dernier coup",
                ha="center", fontsize=10, color=C["new"][1])
    return bp


SHAPE = "#1f4e9c"   # the tensor shapes written between the blocks


def nlines(t):
    return t.count("\n") + 1


def step_box(ax, x, ytop, w, text, role, fs=9.6):
    """A box whose top is at ytop, its height from its number of lines; returns it."""
    h = 1.6 + 2.15 * nlines(text)
    return box(ax, x, ytop - h, w, h, text, role, fs=fs)


def link(ax, a, b, shape=None, dx=1.0):
    """Arrow from the bottom of a to the top of b, the tensor's shape written beside it."""
    p, q = bottom(a), top(b)
    arrow(ax, p, q)
    if shape:
        ax.text(p[0] + dx, (p[1] + q[1]) / 2, shape, ha="left", va="center", fontsize=9.6, color=SHAPE,
                fontweight="bold")


def pipeline(ax, x, ytop, w, steps, gap=3.6, fs=9.6):
    """steps: [(text, role, shape of its output or None)]; one box under the other. Returns the boxes."""
    boxes, y = [], ytop
    for k, (text, role, shp) in enumerate(steps):
        b = step_box(ax, x, y, w, text, role, fs=fs)
        if boxes:
            link(ax, boxes[-1], b, steps[k - 1][2])
        boxes.append(b)
        y = b[1] - gap
    return boxes


def resblock_detail(ax, x, y, h):
    frame(ax, x, y, 37, h, "Un bloc résiduel (×30)", "trunk")
    xs, w = x + 3, 25
    yt = y + h - 5
    b = pipeline(ax, xs, yt, w, [
        ("entrée x", "trunk", "256 × 8×8"),
        ("BatchNorm → ReLU", "block", "256 × 8×8"),
        ("Conv 3×3 : 256 noyaux\nde taille 3×3×256", "block", "256 × 8×8"),
        ("BatchNorm → ReLU", "block", "256 × 8×8"),
        ("Conv 3×3 : 256 noyaux\nde taille 3×3×256", "block", "256 × 8×8  = F(x)"),
        ("x + F(x)", "block", None),
    ], gap=3.4)
    ax.text(xs + w / 2, b[-1][1] - 2.2, "sortie : 256 × 8×8", ha="center", fontsize=9.6, color=SHAPE, fontweight="bold")
    # skip connection: from x around the boxes to the sum
    sx = xs + w + 3.5
    y1, y2 = b[0][1] + b[0][3] / 2, b[-1][1] + b[-1][3] / 2
    ax.plot([xs + w + 0.3, sx, sx], [y1, y1, y2], color=C["trunk"][1], lw=1.4)
    ax.add_patch(FancyArrowPatch((sx, y2), (xs + w + 0.4, y2), arrowstyle="-|>", mutation_scale=12, lw=1.4,
                                 color=C["trunk"][1]))
    ax.text(sx + 1.6, (y1 + y2) / 2, "saut : x passe tel quel", fontsize=9.3, color=C["trunk"][1],
            ha="center", va="center", rotation=90)
    ax.text(x + 18.5, y + 1.3, "chaque noyau 3×3 regarde les 256 canaux\ndes 9 cases autour : bords complétés par des 0",
            fontsize=8.6, color="#555", ha="center", linespacing=1.3)


def value_detail(ax, x, y, h):
    frame(ax, x, y, 40, h, "Tête de valeur (la même pour les 3)", "value")
    pipeline(ax, x + 3, y + h - 5, 34, [
        ("sortie du tronc t", "trunk", "256 × 8×8"),
        ("Conv 1×1 : 1 noyau de 1×1×256\n(par case, une somme pondérée\nde ses 256 canaux)\n→ BatchNorm → ReLU", "value", "1 × 8×8"),
        ("aplatir", "value", "64"),
        ("Dense 64 → 256, ReLU", "value", "256"),
        ("Dense 256 → 1", "value", "1"),
        ("tanh", "value", None),
    ], gap=3.4)
    ax.text(x + 20, y + 1.3, "v ∈ [−1, 1] : issue attendue pour le camp au trait\n(cible : le résultat de la partie)",
            fontsize=8.6, color="#555", ha="center", linespacing=1.3)


def policy_orig_detail(ax, x, y, h):
    frame(ax, x, y, 73, h, "Tête de politique classique", "policy")
    pipeline(ax, x + 3, y + h - 5, 40, [
        ("sortie du tronc t", "trunk", "256 × 8×8"),
        ("Conv 1×1 : 2 noyaux de 1×1×256\n→ BatchNorm → ReLU", "policy", "2 × 8×8"),
        ("aplatir", "policy", "128 nombres"),
        ("Dense 128 → 4096 (524 k poids)", "policy", "4096 logits"),
        ("logit du coup (de, vers) = n° de × 64 + vers\ncoups illégaux masqués → softmax", "policy", None),
    ], gap=4.2)
    box(ax, x + 46, y + 8, 24.5, h - 22,
        "Deux défauts :\n\n• goulot : les 256 canaux\n  de chaque case sont\n  réduits à 2 nombres\n\n• aucun partage : chaque\n  coup a sa ligne de 128\n  poids, apprise à part\n  (c3→f6 et d4→g7, même\n  forme, rien en commun)",
        "note", fs=9.3, align="left")


def policy_ft_detail(ax, x, y, h, cont=False):
    frame(ax, x, y, 73, h, "Tête « de → vers » + dernier coup" if cont else "Tête « de → vers »", "new")
    xl, wc, gapc = x + 3, 21, 2      # two columns q | k, total 44
    wall = 2 * wc + gapc
    yt = y + h - 5
    if cont:
        bt = step_box(ax, xl, yt, 20, "sortie du tronc t", "trunk")
        bp = step_box(ax, xl + 24, yt, 20, "5ᵉ plan : un 1 sur la\ncase d'arrivée du\ndernier coup adverse", "input", fs=9)
        ax.text(xl + 1, bt[1] - 1.8, "256 × 8×8", fontsize=9.6, color=SHAPE, fontweight="bold")
        ax.text(xl + 25, bp[1] - 1.8, "1 × 8×8", fontsize=9.6, color=SHAPE, fontweight="bold")
        # E: Conv 1x1 from 1 to 256 channels, no bias: 256 kernels of a single weight = the vector e
        bE = step_box(ax, xl + 24, bp[1] - 4.5, 20, "E : Conv 1×1, sans biais\n256 noyaux de 1×1×1 :\n1 poids chacun, e_k\n(e = ces 256 poids)", "new", fs=9)
        arrow(ax, bottom(bp), top(bE), color=C["new"][1])
        ax.text(xl + 33, bE[1] - 1.8, "E·plan : 256 × 8×8", ha="right", fontsize=9.6, color=SHAPE, fontweight="bold")
        be = step_box(ax, xl, bE[1] - 4.5, wall,
                      "t + E · plan : E·plan vaut e sur la case du dernier coup\net 0 ailleurs ; e s'ajoute donc aux 256 caractéristiques\n"
                      "de cette case, les 63 autres cases sont inchangées", "new", fs=9.2)
        arrow(ax, bottom(bt), (bt[0] + bt[2] / 2, be[1] + be[3] + 0.3))
        arrow(ax, bottom(bE), (bE[0] + bE[2] / 2, be[1] + be[3] + 0.3), color=C["new"][1])
        bh = step_box(ax, xl, be[1] - 3.6, wall, "2 blocs résiduels propres à la tête\n(comme ceux du tronc) → BatchNorm → ReLU = h", "new", fs=9.2)
        link(ax, be, bh, "256 × 8×8")
        src, srcname = bh, "h"
    else:
        src = step_box(ax, xl, yt, wall, "sortie du tronc t", "trunk")
        srcname = "t"
    yq = src[1] - 4.2
    ax.text(xl + 0.5, src[1] - 2.1, srcname + " : 256 × 8×8", fontsize=9.6, color=SHAPE, fontweight="bold")
    cols = []
    for k, (name, role) in enumerate([("q", "« partir d'ici »"), ("k", "« arriver ici »")]):
        cx = xl + k * (wc + gapc)
        c1 = step_box(ax, cx, yq, wc, f"{name} : Conv 1×1\n128 noyaux de 1×1×256", "new", fs=9.1)
        arrow(ax, (src[0] + src[2] / 2, src[1] - 0.3), top(c1), rad=0.15 if k == 0 else -0.15)
        c2 = step_box(ax, cx, c1[1] - 4.4, wc, f"aplatir les cases :\n{name.upper()} = 64 lignes de 128", "new", fs=9.1)
        link(ax, c1, c2, "128 × 8×8", dx=0.6)
        cols.append(c2)
    ax.text(xl + 0.5, cols[0][1] - 2.1, "64 × 128", fontsize=9.6, color=SHAPE, fontweight="bold")
    ax.text(xl + wc + gapc + 0.5, cols[1][1] - 2.1, "64 × 128", fontsize=9.6, color=SHAPE, fontweight="bold")
    bs = step_box(ax, xl, cols[0][1] - 4.4, wall,
                  "S = Q · Kᵀ / √128    (64×128) · (128×64)\nS[de, vers] = q_de · k_vers / √128\nligne = case de départ, colonne = case d'arrivée", "new", fs=9.2)
    for c in cols:
        arrow(ax, bottom(c), (c[0] + c[2] / 2, bs[1] + bs[3] + 0.3))
    bf = step_box(ax, xl, bs[1] - 4.2, wall, "aplatir : logit du coup n° de × 64 + vers\ncoups illégaux masqués → softmax", "policy", fs=9.2)
    link(ax, bs, bf, "64 × 64")
    ax.text(xl + wall / 2, bf[1] - 2.2, "4096 logits", ha="center", fontsize=9.6, color=SHAPE, fontweight="bold")
    if cont:
        note = ("q et k sont calculés\nà partir de h, qui\ncontient le dernier\ncoup adverse : q · k\npeut relier la réponse\n(départ ET arrivée)\nà ce coup, selon la\nposition.\n\n"
                "La valeur ne voit pas\nle dernier coup : elle\npart du tronc, avant\nque le plan soit\najouté.")
    else:
        note = ("Chaque case reçoit\n2 vecteurs de 128 :\nq « partir d'ici »,\nk « arriver ici ».\n\n"
                "q_de · k_vers est grand\nquand ce que la pièce\ncherche correspond à\nce que la case offre.\n\n"
                "Les 2 convolutions\nservent à toutes les\ncases : 65 k poids au\nlieu de 524 k, et plus\nde goulot.")
    if cont:
        bottom_of = last_move_drawing(ax, x + 49, y + h - 6, 21.5)
        box(ax, x + 49, y + 4, 21.5, bottom_of - y - 7, note, "note", fs=9.1, align="left")
    else:
        box(ax, x + 49, y + 4, 21.5, h - 13, note, "note", fs=9.1, align="left")


def last_move_drawing(ax, x, ytop, w):
    """The small picture of E and t + E · plan (the last move landing in h3): the plan
    multiplied by each kernel's single weight e_k → sheet k; the sheets stacked = E·plan;
    added to t, only h3 changes. Returns its bottom."""
    fc, ec = C["new"]
    H = 52
    ax.add_patch(FancyBboxPatch((x, ytop - H), w, H, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=ec, lw=1.4))
    ax.text(x + w / 2, ytop - 1.4, "Exemple : dernier coup\nadverse arrivé en h3", ha="center", va="top", fontsize=9.2,
            fontweight="bold", color=INK, linespacing=1.3)
    rdbu = cm.RdBu_r
    col_of = lambda v: rdbu(0.5 + v / 3)
    H3 = (7, 2)                                       # file h, rank 3

    def board(bx, by, cell, fill, files=True):
        """8x8 board, lower-left corner (bx, by); fill(file, rank) → colour."""
        for f in range(8):
            for r in range(8):
                ax.add_patch(Rectangle((bx + f * cell, by + r * cell), cell, cell, fc=fill(f, r), ec="#bbbbbb", lw=0.35))
        if files:
            for f in range(8):
                ax.text(bx + (f + 0.5) * cell, by - 0.6, "abcdefgh"[f], ha="center", va="center", fontsize=5, color="#888")
    # E, kernel by kernel: the plan × e_k → sheet k
    ax.text(x + w / 2, ytop - 7.2, "E : 256 noyaux → 256 plans 8×8", ha="center", fontsize=7.6, color=ec, fontweight="bold")
    ax.text(x + w / 2, ytop - 10.6, "noyau k (un poids e_k) appliqué aux 64\ncases : 1 × e_k en h3, 0 × e_k = 0 ailleurs",
            ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.25)
    yc0 = ytop - 22.5
    board(x + 0.8, yc0 - 2.8, 0.7, lambda f, r: ec if (f, r) == H3 else "white")
    ax.text(x + 0.8 + 2.8, yc0 + 3.3, "plan", ha="center", fontsize=7, color=SHAPE, fontweight="bold")
    rows = [(ytop - 15.5, "e₁", 0.7), (ytop - 21.3, "e₂", -1.2), (ytop - 29.0, "e₂₅₆", 0.3)]
    for yc, nm, v in rows:
        ax.annotate("", xy=(x + 9.6, yc), xytext=(x + 6.6, yc0), arrowprops=dict(arrowstyle="-|>", color=ec, lw=0.9))
        board(x + 9.8, yc - 2.0, 0.5, lambda f, r, v=v: col_of(v) if (f, r) == H3 else "white", files=False)
        num = {"e₁": "1", "e₂": "2", "e₂₅₆": "256"}[nm]
        ax.text(x + 14.4, yc, f"noyau {num}\n{nm} = {v:+.1f}\n→ plan {num}".replace(".", ","),
                ha="left", va="center", fontsize=6.2, color=INK, linespacing=1.2)
    ax.text(x + 11.8, ytop - 25.6, "⋮", ha="center", va="center", fontsize=9, color=ec, fontweight="bold")
    ax.text(x + w / 2, ytop - 33.8, "les 256 plans empilés = E·plan\n(nuls sauf en h3, qui porte e)",
            ha="center", va="center", fontsize=6.8, color=SHAPE, fontweight="bold", linespacing=1.25)
    # t + E·plan: the board of t where only h3 receives e
    cell = 1.0
    by2 = ytop - H + 3.2
    board(x + 1.2, by2, cell, lambda f, r: "#ffd5e1" if (f, r) == H3 else C["trunk"][0])
    hx, hy = x + 1.2 + 7 * cell, by2 + 2 * cell
    ax.add_patch(Rectangle((hx, hy), cell, cell, fc="none", ec=ec, lw=1.6))
    ax.text(x + 1.2, by2 + 8 * cell + 0.7, "t + E · plan (256 × 8×8)", ha="left", fontsize=7.3, color=SHAPE, fontweight="bold")
    ax.annotate("t[h3] + e", xy=(hx + cell + 0.2, hy + cell / 2), xytext=(x + 11.8, hy + cell / 2), fontsize=7.4, color=ec,
                fontweight="bold", va="center", arrowprops=dict(arrowstyle="-|>", color=ec, lw=1.0))
    ax.text(x + 10.6, by2 + 6.0, "les 63 autres\ncases : t\ninchangé", ha="left", va="center", fontsize=7, color="#555",
            linespacing=1.15)
    return ytop - H


def resnet_figure(kind):
    if kind == "orig":
        title = "ResNet 256×30 (le réseau de l'app)"
        sub = ("Réseau à deux têtes, entraîné en supervisé sur ~980 M de positions de parties du joueur dev.\n"
               "36,0 M paramètres · utilisé par le MCTS de l'app.")
    elif kind == "ft":
        title = "resnet_ft : le même tronc, une tête « de → vers »"
        sub = ("Seule la tête de politique change : 35,5 M paramètres. Au pas 505 k : 57,1 % des coups du professeur au 1er choix "
               "contre 54,8 % (même recette)\nMCTS à 1 s par coup : +114 Elo [+106, +122] contre le ResNet de l'app (1889 parties).")
    else:
        title = "resnet_ft_cont : + le dernier coup adverse dans la tête de politique"
        sub = ("37,9 M paramètres. Validation (200 M lignes) : époque 1 56,62 % contre 56,30 % pour resnet_ft "
               "(+0,32 point)\népoque 2 : 58,96 % (resnet_ft à 2 époques : en cours).")
    dh = 101 if kind == "cont" else 58              # height of the detail panels
    y0 = dh + 22                                   # the overview strip
    H = y0 + 44
    fig, ax = new_fig(title, sub, h=H / 10)
    ax.text(4, y0 + 26.5, "Vue d'ensemble", fontsize=14, fontweight="bold", color="#333")
    resnet_overview(ax, y0, kind, extra_plane=(kind == "cont"))
    ax.plot([4, 156], [dh + 10, dh + 10], color="#cccccc", lw=1)
    ax.text(4, dh + 7.5, "Les blocs en détail  (en bleu : la forme du tenseur entre deux blocs, canaux × lignes × colonnes)",
            fontsize=14, fontweight="bold", color="#333")
    resblock_detail(ax, 3, 2, dh)
    value_detail(ax, 42, 2, dh)
    if kind == "orig":
        policy_orig_detail(ax, 84, 2, dh)
    else:
        policy_ft_detail(ax, 84, 2, dh, cont=(kind == "cont"))
    name = {"orig": "net_resnet", "ft": "net_resnet_ft", "cont": "net_resnet_ft_cont"}[kind]
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    return name


# ── the NNUE ────────────────────────────────────────────────────────────────

def nnue_figure():
    fig, ax = new_fig("Le NNUE du joueur dev",
                      "g046_qat_ib4f_ref2u_az20_distill · évalue une feuille de la recherche minimax en ~2 µs, "
                      "en entiers 8 bits (CPU, AVX2) · valeur ∈ [−1, 1] pour le camp au trait.", h=12)
    ax.text(4, 101, "Vue d'ensemble", fontsize=14, fontweight="bold", color="#333")
    y = 76
    bpos = box(ax, 3, y + 2, 17, 12, "Position\nnoires · blanches\n· trous", "input", fs=10.5)
    bn = box(ax, 25, y + 9.5, 22, 7, "point de vue « nous »\n192 entrées 0/1", "input", fs=9.8)
    be = box(ax, 25, y - 0.5, 22, 7, "point de vue « eux »\n192 entrées 0/1", "input", fs=9.8)
    arrow(ax, right(bpos), left(bn), rad=-0.1)
    arrow(ax, right(bpos), left(be), rad=0.1)
    bl1n = box(ax, 52, y + 9.5, 24, 7, "couche 1 : 192 → 1024\nint8 · 4 jeux (phase)", "trunk", fs=9.8)
    bl1e = box(ax, 52, y - 0.5, 24, 7, "couche 1 : 192 → 1024\n(mêmes poids)", "trunk", fs=9.8)
    arrow(ax, right(bn), left(bl1n))
    arrow(ax, right(be), left(bl1e))
    bcat = box(ax, 82, y + 1, 24, 15, "bornage [0, 64]\npuis concaténation\n1024 + 1024 + 10\n= 2058 int8", "trunk", fs=9.8)
    arrow(ax, right(bl1n), left(bcat), rad=-0.1)
    arrow(ax, right(bl1e), left(bcat), rad=0.1)
    bsp = box(ax, 82, y + 21, 24, 6, "10 entrées d'« espace »", "new", fs=9.8)
    arrow(ax, bottom(bsp), top(bcat))
    bh = box(ax, 111, y + 1, 24, 15, "couche 2 : 2058 → 64\ncouche 3 : 64 → 32\ncouche 4 : 32 → 1\n(8 têtes selon la phase)", "value", fs=9.8)
    arrow(ax, right(bcat), left(bh))
    bv = box(ax, 140, y + 4.5, 16, 8, "tanh\nv ∈ [−1, 1]", "value", fs=10.5, bold=True)
    arrow(ax, right(bh), left(bv))
    ax.text(64, y - 5, "accumulateur : 2 × 1024 sommes int16, mises à jour à chaque coup (3 lignes de poids par point de vue)",
            ha="center", fontsize=10, color=C["trunk"][1])

    ax.plot([4, 156], [69, 69], color="#cccccc", lw=1)
    ax.text(4, 66.5, "Les blocs en détail", fontsize=14, fontweight="bold", color="#333")

    # 1. the inputs and the perspectives
    frame(ax, 3, 3, 36, 58, "Entrées et points de vue", "input")
    box(ax, 6, 40, 30, 15, "192 entrées = 3 plans de 64 :\n• MES pièces (0–63)\n• SES pièces (64–127)\n• les TROUS (128–191)",
        "input", fs=9.8, align="left")
    box(ax, 6, 22, 30, 15, "Deux points de vue tenus à jour :\nNoir (mes = noires) et Blanc\n(mes = blanches, plateau en\nmiroir a ↔ h). On lit d'abord\ncelui du camp au trait.",
        "input", fs=9.5, align="left")
    box(ax, 6, 6, 30, 13, "Une seule fonction « vue par\ncelui qui joue », au lieu\nd'une pour Noir et une\npour Blanc.", "note", fs=9.5, align="left")

    # 2. the accumulator
    frame(ax, 42, 3, 36, 58, "Couche 1 et accumulateur", "trunk")
    box(ax, 45, 41, 30, 14, "Les entrées sont des 0/1 et un\ncoup n'en change que 3 : la\npièce part, arrive, sa case\nde départ devient un trou.", "trunk", fs=9.5, align="left")
    box(ax, 45, 24, 30, 14, "Au lieu de 192 × 1024 produits :\n± 3 lignes de poids ajoutées\naux 1024 sommes gardées\n(« l'accumulateur »).", "trunk", fs=9.5, align="left")
    box(ax, 45, 6, 30, 15, "4 jeux de poids selon la phase\n(trous 0–14, 15–28, 29–42,\n43–56) ; changement de jeu\n3 fois par partie : un cache\nde rafraîchissement.", "note", fs=9.3, align="left")

    # 3. the space inputs
    frame(ax, 81, 3, 36, 58, "Les 10 entrées d'espace", "new")
    box(ax, 84, 30, 30, 25, "Calculées à chaque évaluation\n(non incrémentales), 5 par camp :\n\n• cases libres atteintes en\n  1, 2 et 3 coups de dame\n• cases atteintes avant\n  l'adversaire\n• influence (expansion d'un\n  pas de roi à la fois)",
        "new", fs=9.3, align="left")
    box(ax, 84, 6, 30, 20, "Choisies par ablation parmi\n9 groupes (92 colonnes) :\nbeaucoup améliorent la\nprécision mais coûtent trop\nde temps par évaluation.", "note", fs=9.3, align="left")

    # 4. the small layers, quantised
    frame(ax, 120, 3, 37, 58, "Couches 2 à 4, quantifiées", "value")
    box(ax, 123, 37, 31, 18, "8 têtes selon la phase\n(trous 0–7, 8–14, …, 50–56) :\nl'ouverture et la finale ne\nse jugent pas pareil.\nProduit creux en couche 2.", "value", fs=9.3, align="left")
    box(ax, 123, 18, 31, 16, "Échelle 64 : un réel x est\nl'entier round(64·x).\nPoids et activations int8,\n>> 6 après chaque produit,\nbornage [0, 64].", "quant", fs=9.3, align="left")
    box(ax, 123, 6, 31, 9, "QAT : entraîné avec ces\narrondis ; distillé depuis\nun professeur ResNet.", "note", fs=9.3, align="left")

    fig.savefig(os.path.join(OUT, "net_nnue.png"))
    plt.close(fig)
    return "net_nnue"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k in ("orig", "ft", "cont"):
        print("wrote", os.path.join(OUT, resnet_figure(k) + ".png"))
    print("wrote", os.path.join(OUT, nnue_figure() + ".png"))
