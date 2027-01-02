"""
transformer_value_policy.py
===========================
A two-headed TRANSFORMER of the same size as the supervised ResNet 256x30
(cnn_resnet_256x30_value_policy, ~36 M parameters, ~4.5 GFLOP per position),
trained on the SAME data with the SAME targets (the cache of preprocess.py:
game outcome z for the player to move, move played), so that the two can be
compared on the validation set and then inside the same MCTS (the exported
TorchScript has the ResNet's interface: (B, 4, 8, 8) → value (B,), logits
(B, 4096), action = from*64 + to in Yolah's square numbering).

Network (pre-LayerNorm encoder, one token per square)
─────────────────────────────────────────────────────
    token i  = cell i of the cache planes (cell i is square 63 - i, see
               cnn_resnet_value_policy_chunked._bitboard_to_plane)
    input    : Linear(4 → d) of the 4 planes of the square (black, white,
               empty, turn) + a learned position embedding (64 × d)
    L blocks : x += Attn(LN(x)) ; x += MLP(LN(x))   (GELU, hidden 4d)
               attention has a learned bias per head and per pair of squares
               (h × 64 × 64), so geometry (lines, diagonals, neighbours) can
               be learned directly
    value    : LN → [mean, max] over the squares (2d) → FC 256 → ReLU → FC 1 → tanh
    policy   : LN → q = W_from x, k = W_to x (128 each) → logit(from, to) = q_from · k_to / √128
               (a "from-to attention" policy head, as in Lc0's attention policy)

Default size d = 512, 8 heads, 12 layers: 37.9 M parameters, ≈ 4.8 GFLOP per
position (the ResNet: 36.2 M, ≈ 4.6 GFLOP).

Training (differences with the ResNet script, both necessary for transformers)
───────────────────────────────────────────────────────────────────────────────
    Against memorising the games (the hole pattern identifies a game; the
    first transformer run: val value mse 0.31 vs 0.11 in training): a random
    symmetry of the board (8) per training position, dropout 0.1 in the
    attention and on the residual branches, stochastic depth up to 0.1
    (YOLAH_TF_AUGMENT / _DROPOUT / _DROP_PATH; "auto" = on for the
    transformer, off for the ResNets). AdamW (weight decay 0.05 on the matrices only), lr warmup 2000 steps then
    cosine to 1 % per STEP; gradient clipping 1.0; bf16 autocast.
    Same loader (ChunkedShuffleLoader), same 95 % / 5 % split, same logged
    metrics (value_mse, value_sign_acc, policy_ce, policy_acc).
    Checkpoint every SAVE_CHUNKS chunks (model + optimizer + step): a stopped
    job resumes where it was, chunk-exact (time limit, scancel).

Stability (2026-12-02, after the 512x30 run's validation went NaN twice while its
training went on normally: the BatchNorm running statistics, which the gradient
clipping does not protect and the checkpoint check did not look at, had been
poisoned by a batch with huge activations; its policy loss had spikes of 1.9 and 14.7):
    - the from-to policy logits soft-capped, s → c·tanh(s / c) (YOLAH_TF_SOFTCAP, 30;
      unchanged below ~10; ResNets with the from-to head; part of the checkpoint's config,
      0 for the older ones, and of the traced .ts);
    - a z-loss, YOLAH_TF_ZLOSS × logsumexp(logits)² (1e-4): the logits do not drift;
    - a batch whose loss is above YOLAH_TF_SPIKE (5) × its running mean is learnt, but the
      running statistics are restored from the last finite copy (taken every 200 steps);
      skipping it, as until 2026-12-28, froze the 512x30 (see the spike guard in the loop);
    - a batch whose loss or gradient is not finite is skipped on every GPU;
    - a checkpoint is written only with finite parameters AND buffers, and not during a crisis
      (> 5 % of the last ~1000 steps); the one before it stays as transformer_prev.pt;
      above 50 % the job stops;
    - transformer.e1.pt copied to transformer_last.pt resumes at the end of epoch 1, with a
      new optimizer and a second warmup;
    - the log line shows the largest |logit| and the largest gradient norm (before clipping)
      of the last 5000 steps.
    `repair --model X.pt`: lists what is not finite in a checkpoint, recomputes the
    BatchNorm statistics on training batches (the weights unchanged), evaluates, rewrites it.

YOLAH_TF_ARCH = transformer (default) | resnet_ft (the ResNet 256x30 with this
from-to policy head, to separate the head from attention) | resnet (the
ResNet unchanged, trained with this recipe: the fair baseline). resnet_ft_cont = resnet_ft
+ the opponent's last move in the policy head (a 5th input plane, YOLAH_TF_HEAD_BLOCKS residual blocks, see ResNetFromToCont).
YOLAH_TF_AUX = 1 (resnet_ft only): two more heads DURING the training, dropped by eval and
export, so the network played is the same: for each square, who will leave it before the end
(the side to move, the opponent, nobody), and the distribution of the difference of the points
still to come, which is the sum of that map (KataGo's heads, alphazero_aux.py). Every move
leaves a hole and scores a point: the targets are read from the moves of the rest of the game,
in the cache (an NNUE cache), nothing to prepare. The log gives own_ce, own_acc (the squares
that are not holes yet) and margin_ce.
YOLAH_TF_CHANNELS / _BLOCKS (256 / 30): the ResNets' size; YOLAH_TF_TRAIN_POS: cap on the training rows.

Usage (inside the AlphaZero image; see transformer_value_policy.sh):
    python3 transformer_value_policy.py train  --cache /cache --out /work
    python3 transformer_value_policy.py eval   --cache /cache --model X.pt [--resnet] [--chunks 8]
    python3 transformer_value_policy.py export --model /work/transformer.pt   # → .ts + .test.bin
    python3 transformer_value_policy.py repair --cache /cache --model /work/transformer_last.pt [--batches 400] [--chunks 8]
    python3 transformer_value_policy.py selftest                              # shapes, params, trace, fp16
Environment: YOLAH_TF_DIM (512), YOLAH_TF_HEADS (8), YOLAH_TF_LAYERS (12),
YOLAH_TF_LR (5e-4), YOLAH_NB_EPOCHS (2), YOLAH_TF_BATCH (1024 per GPU).
"""

import argparse
import gc
import json
import math
import os
import random
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
sys.path.append(os.path.join(HERE, "../server"))
import cnn_resnet_value_policy_chunked as R          # noqa: E402  (loader, encoder, ResNet)
import alphazero_aux as A                            # noqa: E402  (the auxiliary heads and their losses)

torch.set_float32_matmul_precision('high')

DIM        = int(os.environ.get("YOLAH_TF_DIM", "512"))
HEADS      = int(os.environ.get("YOLAH_TF_HEADS", "8"))
LAYERS     = int(os.environ.get("YOLAH_TF_LAYERS", "12"))
LR         = float(os.environ.get("YOLAH_TF_LR", "5e-4"))
NB_EPOCHS  = int(os.environ.get("YOLAH_NB_EPOCHS", "2"))
BATCH      = int(os.environ.get("YOLAH_TF_BATCH", "1024"))
WARMUP     = 2000
WEIGHT_DECAY = 0.05
CHUNK        = int(os.environ.get("YOLAH_TF_CHUNK", str(R.CHUNK_SIZE)))   # positions per chunk (tests: small)
SAVE_CHUNKS  = int(os.environ.get("YOLAH_TF_SAVE_CHUNKS", "4"))   # checkpoint every 4 chunks per rank
# Size ladder (2026-11-27): the ResNets' width and depth (256x30 = 35.5 M params, 360x30 ≈ 70 M,
# 512x30 ≈ 141 M), and a cap on the training positions (0: all of the 95 % train split).
RES_CHANNELS = int(os.environ.get("YOLAH_TF_CHANNELS", "256"))
RES_BLOCKS   = int(os.environ.get("YOLAH_TF_BLOCKS", "30"))
TRAIN_POS    = int(os.environ.get("YOLAH_TF_TRAIN_POS", "0"))
HEAD_BLOCKS  = int(os.environ.get("YOLAH_TF_HEAD_BLOCKS", "2"))   # resnet_ft_cont: residual blocks of its policy head
POLICY_DIM = 128
VALUE_FC   = 256
SOFTCAP    = float(os.environ.get("YOLAH_TF_SOFTCAP", "30"))   # from-to logits: c·tanh(s / c) (0: none)
ZLOSS      = float(os.environ.get("YOLAH_TF_ZLOSS", "1e-4"))   # × logsumexp(logits)², averaged
SPIKE      = float(os.environ.get("YOLAH_TF_SPIKE", "5"))      # skip a batch above this × the running loss (0: never)
NORM       = os.environ.get("YOLAH_TF_NORM", "bn")             # resnet_ft: bn | gn | ln (see set_norm)
# The auxiliary heads, and the weights of their losses: who leaves each square, then the margin's
# distribution and its cumulative one (KataGo's values, as in alphazero_learn.py).
AUX         = os.environ.get("YOLAH_TF_AUX", "0") == "1"
AUX_WEIGHTS = tuple(float(w) for w in os.environ.get("YOLAH_TF_AUX_WEIGHTS", "1.5/0.02/0.02").split("/"))
# Against memorising the games (2026-11-20: transformer val value mse 0.31 vs 0.11 in training, the
# ResNets 0.23 / 0.22): "auto" = on for the transformer, off for the ResNets (their runs unchanged).
def _auto(name, on, off):
    v = os.environ.get(name, "auto")
    return (on if ARCH == "transformer" else off) if v == "auto" else type(on)(v)


# ── Network ─────────────────────────────────────────────────────────────────

class Block(nn.Module):
    def __init__(self, d, h, dropout=0.0, drop_path=0.0):
        super().__init__()
        self.h = h
        self.dropout, self.drop_path = dropout, drop_path
        self.ln1  = nn.LayerNorm(d)
        self.qkv  = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2  = nn.LayerNorm(d)
        self.fc1  = nn.Linear(d, 4 * d)
        self.fc2  = nn.Linear(4 * d, d)
        self.bias = nn.Parameter(torch.zeros(h, 64, 64))   # learned bias per head, per (square, square)

    def forward(self, x):                                  # x: (B, 64, d)
        d = x.shape[-1]
        q, k, v = self.qkv(self.ln1(x)).reshape(-1, 64, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias.type_as(q),   # type_as: traced dynamically (fp16 in C++)
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self._branch(self.proj(a.transpose(1, 2).reshape(-1, 64, d)))
        return x + self._branch(self.fc2(F.gelu(self.fc1(self.ln2(x)))))

    def _branch(self, y):
        """Dropout on a residual branch, and stochastic depth: the branch dropped for a whole
        position with probability drop_path (the survivors scaled up). Nothing at inference."""
        if not self.training:
            return y
        if self.dropout > 0:
            y = F.dropout(y, self.dropout, True)
        if self.drop_path > 0:
            keep = (torch.rand(y.shape[0], 1, 1, device=y.device) >= self.drop_path).to(y.dtype)
            y = y * keep / (1 - self.drop_path)
        return y


class TransformerNet(nn.Module):
    def __init__(self, dim=DIM, heads=HEADS, layers=LAYERS, dropout=None, drop_path=None):
        super().__init__()
        self.config = {"arch": "transformer", "dim": dim, "heads": heads, "layers": layers}
        dropout = DROPOUT if dropout is None else dropout
        drop_path = DROP_PATH if drop_path is None else drop_path
        self.embed  = nn.Linear(4, dim)
        self.pos    = nn.Parameter(torch.randn(64, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout, drop_path * i / max(1, layers - 1)) for i in range(layers)])
        self.ln_f   = nn.LayerNorm(dim)
        self.value_fc1 = nn.Linear(2 * dim, VALUE_FC)
        self.value_fc2 = nn.Linear(VALUE_FC, 1)
        self.pol_from  = nn.Linear(dim, POLICY_DIM)
        self.pol_to    = nn.Linear(dim, POLICY_DIM)
        self.apply(self._init)
        for b in self.blocks:                              # GPT-2 style: residual outputs scaled down
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(b.fc2.weight,  std=0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):                                  # x: (B, 4, 8, 8), any memory format
        t = x.reshape(-1, 4, 64).transpose(1, 2)           # (B, 64, 4): token i = cell i = square 63 - i
        h = self.embed(t) + self.pos
        for b in self.blocks:
            h = b(h)
        h = self.ln_f(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        v = torch.tanh(self.value_fc2(torch.relu(self.value_fc1(pooled)))).squeeze(-1)
        s = self.pol_from(h) @ self.pol_to(h).transpose(1, 2) * (1.0 / math.sqrt(POLICY_DIM))  # (B, 64 cells, 64 cells)
        p = s.flip(1).flip(2).reshape(-1, 64 * 64)         # cell order → square order: index from*64 + to
        return v, p

    def clip(self):
        pass


class LayerNorm2d(nn.Module):
    """The transformers' LayerNorm on a (B, C, 8, 8) map: each cell of each position is
    normalised over its own C channels."""
    def __init__(self, channels):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        y = nn.functional.layer_norm(x.permute(0, 2, 3, 1), self.weight.shape, self.weight, self.bias)
        return y.permute(0, 3, 1, 2)


def set_norm(net, norm):
    """
    Replaces every BatchNorm2d of a ResNet: the mean and the variance come from
        bn    the 1024 positions of the batch in training, running averages in play (the original);
        gn    one position: its 64 cells, 32 groups of channels;
        ln    one cell of one position, all its channels.
    With gn and ln a position never acts on another one, and there are no running averages:
    neither of the 512x30's two troubles (2026-12) can happen. The value head's map has
    a single channel, whose level over the board IS the information: no norm there (and
    no ReLU, see heads: without a norm it could be negative everywhere, a dead head).
    """
    if norm not in ("bn", "gn", "ln"):
        raise ValueError(f"unknown norm {norm}")
    for name, m in list(net.named_children()):
        if not isinstance(m, nn.BatchNorm2d):
            set_norm(m, norm)
        elif norm != "bn":
            c = m.num_features
            setattr(net, name, nn.Identity() if c == 1 else nn.GroupNorm(32, c) if norm == "gn" else LayerNorm2d(c))


class ResNetFromTo(R.Net):
    """
    The ResNet 256x30 (same trunk, same value head) with the transformer's
    from-to policy head instead of its 2-channel one: two 1x1 convolutions
    give every square a 128-number "from" vector q and "to" vector k, and
    logit(from, to) = q_from · k_to / √128. It separates the effect of the
    policy head from the effect of attention. GPU (.ts) only: the C++ CPU
    backend knows only the original head.
    """
    def __init__(self, channels=256, nb_blocks=30, softcap=0.0, norm="bn"):
        super().__init__(channels=channels, nb_blocks=nb_blocks)
        self.softcap, self.norm = float(softcap), norm
        self.config = {"arch": "resnet_ft", "channels": channels, "nb_blocks": nb_blocks, "softcap": self.softcap,
                       "norm": norm}
        del self.policy_conv, self.policy_bn, self.policy_fc
        self.pol_from = nn.Conv2d(channels, POLICY_DIM, kernel_size=1)
        self.pol_to   = nn.Conv2d(channels, POLICY_DIM, kernel_size=1)
        set_norm(self, norm)

    def heads(self, x):                                    # x: (B, C, 8, 8), relu'd trunk
        v = self.value_conv(x)
        v = (torch.relu(self.value_bn(v)) if self.norm == "bn" else v).flatten(1)
        v = torch.tanh(self.value_fc2(torch.relu(self.value_fc1(v)))).squeeze(-1)
        q = self.pol_from(x).reshape(-1, POLICY_DIM, 64)   # cell i = square 63 - i (as the planes)
        k = self.pol_to(x).reshape(-1, POLICY_DIM, 64)
        s = self.cap(q.transpose(1, 2) @ k * (1.0 / math.sqrt(POLICY_DIM)))
        return v, s.flip(1).flip(2).reshape(-1, 64 * 64)

    def cap(self, s):                                      # the soft cap of the logits (stability)
        return self.softcap * torch.tanh(s / self.softcap) if self.softcap > 0 else s


class ResNetFromToAux(ResNetFromTo):
    """resnet_ft with the two auxiliary heads, for the training only: load_net gives the plain resnet_ft."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.config["aux"] = True
        A.add_aux_heads(self, kw["channels"])

    def forward(self, x):
        h = self.trunk(x)
        return *self.heads(h), *A.aux_outputs(self, h)


class ResNetFromToCont(ResNetFromTo):
    """
    resnet_ft + the opponent's last move, in the POLICY HEAD only (2026-11-27, the
    idea of the NNUE's continuation history: "after a move that lands there, this
    reply is good"; my design). The input gets a 5th plane, the one-hot
    cell of the square where the opponent's last move landed (all zero: no last
    move, i.e. first position of the cache's game or after a pass). The trunk
    sees the 4 usual planes only, so the value does not depend on the last move.
    The policy head adds the plane to the trunk's output (a learned vector at
    that cell, i.e. a concatenation followed by a 1x1 mix), runs `head_blocks`
    residual blocks of its own over it (4 convolutions 3x3 for 2 blocks: the
    last move seen up to 4 squares away), then the from-to head of resnet_ft:
        h = blocks(trunk(x) + E · plane)
        logit(from, to) = q(h)_from · k(h)_to / √128
    so q and k themselves depend on the last move, and any interaction between
    the opponent's move and the reply (from AND to) can be expressed. Input
    (B, 5, 8, 8): the C++ encoders do not know it yet (the .ts only, no .test.bin).
    """
    IN_PLANES = 5

    def __init__(self, channels=256, nb_blocks=30, head_blocks=2, softcap=0.0, norm="bn"):
        super().__init__(channels=channels, nb_blocks=nb_blocks, softcap=softcap, norm=norm)
        self.config = {"arch": "resnet_ft_cont", "channels": channels, "nb_blocks": nb_blocks, "head_blocks": head_blocks,
                       "softcap": self.softcap, "norm": norm}
        self.last_embed  = nn.Conv2d(1, channels, kernel_size=1, bias=False)
        self.head_blocks = nn.Sequential(*[R.ResBlock(channels) for _ in range(head_blocks)])
        self.head_bn     = nn.BatchNorm2d(channels)
        set_norm(self, norm)

    def policy_trunk(self, t, plane):
        return torch.relu(self.head_bn(self.head_blocks(t + self.last_embed(plane))))

    def forward(self, x):
        t = self.trunk(x[:, :4])
        v = torch.relu(self.value_bn(self.value_conv(t))).flatten(1)
        v = torch.tanh(self.value_fc2(torch.relu(self.value_fc1(v)))).squeeze(-1)
        h = self.policy_trunk(t, x[:, 4:5])
        q = self.pol_from(h).reshape(-1, POLICY_DIM, 64)    # cell i = square 63 - i (as the planes)
        k = self.pol_to(h).reshape(-1, POLICY_DIM, 64)
        s = self.cap(q.transpose(1, 2) @ k * (1.0 / math.sqrt(POLICY_DIM)))
        return v, s.flip(1).flip(2).reshape(-1, 64 * 64)


class ResNetPlain(R.Net):
    """The ResNet 256x30 unchanged, trained with THIS script's recipe (fair baseline)."""
    def __init__(self, channels=256, nb_blocks=30):
        super().__init__(channels=channels, nb_blocks=nb_blocks)
        self.config = {"arch": "resnet", "channels": channels, "nb_blocks": nb_blocks}


ARCH = os.environ.get("YOLAH_TF_ARCH", "transformer")   # transformer | resnet_ft | resnet_ft_cont | resnet
LAST_MOVE = ARCH == "resnet_ft_cont"   # the loaders add the 5th plane (set again by eval from the checkpoint)
AUGMENT   = _auto("YOLAH_TF_AUGMENT", 1, 0)        # a random symmetry of the board (8) per training position
DROPOUT   = _auto("YOLAH_TF_DROPOUT", 0.1, 0.0)    # in the attention weights and on the residual branches
DROP_PATH = _auto("YOLAH_TF_DROP_PATH", 0.1, 0.0)  # stochastic depth: a block skipped, up to this rate (last block)
if os.environ.get("YOLAH_TF_WD"):
    WEIGHT_DECAY = float(os.environ["YOLAH_TF_WD"])


# ── The 8 symmetries of the board ───────────────────────────────────────────
# The rules are the same under rotations and mirrors: a transformed position
# keeps its result for the side to move, and its move played is the
# transformed move. Planes (B, 4, 8, 8) in cell order (cell c = square 63 - c,
# row-major): g = k + 4·f is rot90 k times, then a left-right flip if f.
def _sym(x, g):
    x = torch.rot90(x, g % 4, (-2, -1))
    return x.flip(-1) if g >= 4 else x


def _policy_tables():
    """(8, 4096): the policy index from·64 + to after symmetry g; 0 (the pass) stays 0."""
    cells = (63 - torch.arange(64)).reshape(8, 8)            # the square in each cell
    tabs = []
    for g in range(8):
        img = _sym(cells, g).reshape(-1)                      # cell c' now holds square img[c']
        perm = torch.empty(64, dtype=torch.long)
        perm[img] = 63 - torch.arange(64)                     # square s moves to the square of c'
        t = (perm[:, None] * 64 + perm[None, :]).reshape(-1)
        t[0] = 0
        tabs.append(t)
    return torch.stack(tabs)


_POL_TABLES = {}


def augment(X, p_t):
    """A random symmetry per position (X on the device, any dtype); policy targets moved with it."""
    dev = X.device
    if dev not in _POL_TABLES:
        _POL_TABLES[dev] = _policy_tables().to(dev)
    tab = _POL_TABLES[dev]
    g = torch.randint(0, 8, (X.shape[0],), device=dev)
    out = torch.empty_like(X)
    for k in range(8):
        m = (g == k).nonzero().squeeze(1)
        if m.numel():
            out[m] = _sym(X[m], k)
    p = torch.where(p_t >= 0, tab[g, p_t.clamp(min=0)], p_t)
    return out, p


def make_net(cfg=None):
    cfg = dict(cfg or {"arch": ARCH})
    arch = cfg.pop("arch", "transformer")
    if arch == "transformer":
        return TransformerNet(**{"dim": DIM, "heads": HEADS, "layers": LAYERS, **cfg})
    classes = {"resnet_ft": ResNetFromToAux if cfg.pop("aux", False) else ResNetFromTo,
               "resnet_ft_cont": ResNetFromToCont, "resnet": ResNetPlain}
    if arch in classes:                                   # a checkpoint's config wins over the environment
        base = {"channels": RES_CHANNELS, "nb_blocks": RES_BLOCKS}
        if arch == "resnet_ft_cont":
            base["head_blocks"] = HEAD_BLOCKS
        if arch in ("resnet_ft", "resnet_ft_cont"):
            base["softcap"], base["norm"] = SOFTCAP, NORM
        return classes[arch](**{**base, **cfg})
    raise ValueError(f"unknown arch {arch}")


def load_net(path):
    """The network of a checkpoint, as it plays: without its auxiliary heads."""
    ck = torch.load(path, map_location="cpu")
    sd = ck["model"] if "model" in ck else ck
    cfg = ck.get("config") if "model" in ck else None
    if cfg and cfg.get("arch") in ("resnet_ft", "resnet_ft_cont"):
        cfg = {"softcap": 0.0, "norm": "bn", **cfg, "aux": False}   # trained before these options existed
    net = make_net(cfg)
    net.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in A.base_state_dict(sd).items()})
    return net


def split_of(meta):
    """(positions, training positions) of a cache: the rows after n_train are the validation
    (devdata_cache.py writes n_train; the other caches: the last 5 %)."""
    n = int(meta["n_positions"])
    return n, int(meta.get("n_train", int(0.95 * n)))


# ── Loaders: either cache, and an exact resume ──────────────────────────────

class _PlanesOfNNUE:
    """Rows of an NNUE cache (N, 193: black, white, holes, turn; cell c = square
    63 - c) seen as the ResNet's (N, 4, 8, 8) planes: the same cells, so
    positions[a:b] gives what preprocess.py would have written.
    With `policies` (resnet_ft_cont): a 5th plane, the cell where the opponent's
    last move landed = the move played in the row before (policies[i - 1]),
    when that row is of the same game (not −1, the last row of a game) and the
    move is not a pass (0); otherwise the plane is all zero."""
    def __init__(self, inputs, policies=None):
        self.inputs, self.policies = inputs, policies
        self.shape = (inputs.shape[0], 4 if policies is None else 5, 8, 8)

    def __getitem__(self, sl):
        a = np.asarray(self.inputs[sl])
        out = np.zeros((len(a), self.shape[1], 8, 8), dtype=np.uint8)
        out[:, :3] = a[:, :192].reshape(-1, 3, 8, 8)
        out[:, 3] = a[:, 192, None, None]
        if self.policies is not None:
            lo, hi, _ = sl.indices(self.shape[0])
            prev = np.full(hi - lo, -1, dtype=np.int64)
            prev[1 if lo == 0 else 0:] = self.policies[max(0, lo - 1):hi - 1]
            rows = np.nonzero(prev > 0)[0]
            out[:, 4].reshape(-1, 64)[rows, 63 - prev[rows] % 64] = 1
        return out


class _PlanesAndLeavers(_PlanesOfNNUE):
    """The 4 planes, and a 5th one that is the target of the auxiliary heads, not an input:
    for each cell, A.OWN_* (who will leave it before the end of the game, or a hole already).
    Each square is left once at most in a game: a table (game, cell) of the row where it is
    left, and by whom, answers for all the rows of the game."""
    REST = 200                                             # rows read after the slice: more than a game holds

    def __init__(self, inputs, policies):
        super().__init__(inputs)
        self.moves, self.shape = policies, (inputs.shape[0], 5, 8, 8)

    def __getitem__(self, sl):
        out = super().__getitem__(sl)
        lo, hi, _ = sl.indices(self.shape[0])
        end = min(self.shape[0], hi + self.REST)
        move = np.asarray(self.moves[lo:end]).astype(np.int64)
        turn = np.concatenate([out[:, 3, 0, 0], self.inputs[hi:end, 192]])
        last = move == -1                                  # the last position of a game
        game = np.cumsum(last) - last
        rows = np.nonzero(move > 0)[0]                     # neither a pass (0) nor an end
        cell = 63 - (move[rows] >> 6)                      # the square left
        left_at, left_by = np.full((game[-1] + 1, 64), -1, np.int32), np.zeros((game[-1] + 1, 64), np.uint8)
        left_at[game[rows], cell], left_by[game[rows], cell] = rows, turn[rows]
        for a in range(0, hi - lo, 65536):                 # by blocks: a whole chunk would take gigabytes
            r = np.arange(a, min(a + 65536, hi - lo))
            g = game[r]
            who = np.where(left_by[g] == turn[r, None], A.OWN_MINE, A.OWN_OPP)
            hole = np.where(out[r, 2].reshape(-1, 64) > 0, A.OWN_PAST, A.OWN_NONE)
            out[r, 4] = np.where(left_at[g] >= r[:, None], who, hole).reshape(-1, 8, 8)
        return out


class CacheLoader(R.ChunkedShuffleLoader):
    """The ResNet loader, which also reads an NNUE cache (preprocess_nnue.py)
    once policies.i16 has been added to it by policies_from_nnue_cache.py."""
    leavers = False                                        # True: the targets of the auxiliary heads as a 5th plane

    def _open(self):
        with open(os.path.join(self.cache_dir, "meta.json")) as f:
            meta = json.load(f)
        if "positions" in meta:
            if LAST_MOVE or self.leavers:
                raise ValueError("resnet_ft_cont and the auxiliary heads need an NNUE cache (the moves from policies.i16)")
            return super()._open()
        n = int(meta["n_positions"])
        pol = os.path.join(self.cache_dir, "policies.i16")
        if not os.path.isfile(pol):
            raise FileNotFoundError(f"{pol}: run policies_from_nnue_cache.py {self.cache_dir} first")
        inputs = np.memmap(os.path.join(self.cache_dir, meta["inputs"]["path"]), dtype=np.uint8, mode='r',
                           shape=tuple(meta["inputs"]["shape"]))
        self.values = np.memmap(os.path.join(self.cache_dir, meta["values"]["path"]), dtype=np.int8, mode='r', shape=(n,))
        self.policies = np.memmap(pol, dtype=np.int16, mode='r', shape=(n,))
        self.positions = (_PlanesAndLeavers(inputs, self.policies) if self.leavers
                          else _PlanesOfNNUE(inputs, self.policies if LAST_MOVE else None))


class ResumableLoader(CacheLoader):
    skip_chunks = 0

    def __iter__(self):
        import queue as queue_mod, threading
        order = list(range(len(self.my_chunks)))
        if self.shuffle:
            random.Random(self.epoch).shuffle(order)       # same order as the ResNet loader
        order = order[self.skip_chunks:]
        q = queue_mod.Queue(maxsize=self.queue_depth)
        t = threading.Thread(target=self._producer, args=(order, q), daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item
        t.join()


# ── Metrics (the ResNet script's) ───────────────────────────────────────────

class Meter:
    def __init__(self):
        self.n = self.v = self.p = self.sign = self.pc = self.pt = 0.0
        self.own = self.own_acc = self.margin = 0.0        # the auxiliary heads

    def add(self, v_pred, p_logits, v_t, p_t, v_loss, p_loss):
        bs = len(v_t)
        self.n += bs
        self.v += v_loss.item() * bs
        self.p += p_loss.item() * bs
        self.sign += (torch.sign(v_pred) == torch.sign(v_t)).sum().item()
        mask = p_t != R.POLICY_IGNORE_INDEX
        self.pc += ((p_logits.argmax(1) == p_t) & mask).sum().item()
        self.pt += mask.sum().item()

    def add_aux(self, bs, l_own, l_margin, acc):
        self.own += l_own.item() * bs
        self.margin += l_margin.item() * bs
        self.own_acc += acc * bs

    def text(self):
        n = max(self.n, 1)
        aux = f" | own_ce: {self.own / n:.4f} own_acc: {self.own_acc / n:.4f} margin_ce: {self.margin / n:.4f}" if self.own else ""
        return (f"value_mse: {self.v / n:.4f} value_sign_acc: {self.sign / n:.4f} "
                f"policy_ce: {self.p / n:.4f} policy_acc: {self.pc / max(self.pt, 1):.4f}{aux}")


def losses(v_pred, p_logits, v_t, p_t):
    v_loss = F.mse_loss(v_pred.float(), v_t)
    p_loss = F.cross_entropy(p_logits.float(), p_t, ignore_index=R.POLICY_IGNORE_INDEX)
    return v_loss, p_loss


def split_leavers(X):
    """The input planes, and the 5th one as the targets of A.aux_losses, (B, 64)."""
    return X[:, :4], X[:, 4].flatten(1).long()


def z_loss(p_logits, p_t):
    """logsumexp(logits)² over the rows with a target: keeps the logits from drifting (PaLM)."""
    mask = p_t != R.POLICY_IGNORE_INDEX
    if not mask.any():
        return p_logits.sum() * 0
    return torch.logsumexp(p_logits.float()[mask], dim=1).pow(2).mean()


def buffers_finite(net):
    return all(torch.isfinite(b).all() for b in net.buffers() if b.is_floating_point())


def not_finite(net):
    """The names of the parameters and buffers holding a NaN or an infinity."""
    return [n for n, t in list(net.named_parameters()) + list(net.named_buffers())
            if t.is_floating_point() and not torch.isfinite(t).all()]


def recalibrate_bn(net, loader, device, amp_dtype, batches):
    """The BatchNorm running statistics recomputed from `batches` training batches (a plain
    average, the weights unchanged), as the training sees them (with the symmetries if on)."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                                 # cumulative average
    net.train()
    with torch.no_grad():
        for i, (X, v_t, p_t) in enumerate(loader):
            if i >= batches:
                break
            X = X.to(device, non_blocking=True)
            if AUGMENT:
                X, _ = augment(X, p_t.to(device))
            with torch.autocast('cuda', dtype=amp_dtype):
                net(X.contiguous(memory_format=torch.channels_last))
    for m, mo in zip(bns, saved):
        m.momentum = mo
    net.eval()


def evaluate(model, loader, device, amp_dtype, max_batches=None):
    """The metrics on a loader. A batch that overflows in fp16 (a loss not finite) is computed
    again in fp32, otherwise one position would make the averages of the whole validation NaN."""
    model.eval()
    # the network without DDP for the second computation: a forward through DDP can synchronise
    # the buffers between the GPUs, and the others have no such batch
    net = getattr(model, "module", model)
    redone = 0
    m = Meter()
    with torch.no_grad():
        for i, (X, v_t, p_t) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            X, v_t, p_t = X.to(device, non_blocking=True), v_t.to(device), p_t.to(device)
            if loader.leavers:
                X, own = split_leavers(X)
            with torch.autocast('cuda', dtype=amp_dtype):
                v_pred, p_logits, *aux = model(X)
            v_loss, p_loss = losses(v_pred, p_logits, v_t, p_t)
            if not torch.isfinite(v_loss + p_loss):
                v_pred, p_logits, *aux = net(X)
                v_loss, p_loss = losses(v_pred, p_logits, v_t, p_t)
                redone += 1
            m.add(v_pred.float(), p_logits, v_t, p_t, v_loss, p_loss)
            if loader.leavers:
                l_own, l_margin, _, acc = A.aux_losses(*aux, own)
                m.add_aux(len(v_t), l_own, l_margin, acc)
    if redone:
        print(f"validation: {redone} batches overflowed on {device}, computed again in fp32", flush=True)
    model.train()
    return m


# ── Training (one process per GPU, DDP) ─────────────────────────────────────

def train_worker(rank, world, args):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    os.environ.setdefault("MASTER_ADDR", "localhost")
    # one port per job: two jobs on one node (crn25 has several GPUs) must not share the rendezvous
    os.environ.setdefault("MASTER_PORT", str(20000 + int(os.environ.get("SLURM_JOB_ID", "45439")) % 40000))
    # One GPU: no DDP and no process group, there is nothing to share. NCCL needs NVML, which fails on a
    # node whose driver was updated without a reboot (crn25, 2027-01-02), and with gloo in its place the
    # training stayed at chance level there.
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(rank)[0] >= 8 else torch.float16
    if os.environ.get("YOLAH_TF_AMP") in ("fp16", "bf16"):      # tests: force one
        amp_dtype = torch.float16 if os.environ["YOLAH_TF_AMP"] == "fp16" else torch.bfloat16
    # fp16 (GPUs before Ampere, e.g. the RTX 8000) needs loss scaling, bf16 does not: without
    # it, the 512x30 run (2026-11-28, job 806515 on crn21) went to NaN at step ~40k. The
    # scaler skips a step whose gradients are not finite and lowers its scale.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    if rank == 0:
        print(f"GPU {torch.cuda.get_device_name(rank)}, autocast {amp_dtype}, loss scaling {scaler.is_enabled()}", flush=True)

    with open(os.path.join(args.cache, "meta.json")) as f:
        meta = json.load(f)
    n_total, n_train = split_of(meta)
    val_start = n_train                                   # the validation set never moves
    if TRAIN_POS:
        n_train = min(n_train, max(1, TRAIN_POS // CHUNK) * CHUNK)
    CacheLoader.leavers = AUX
    train_loader = ResumableLoader(args.cache, 0, n_train, BATCH, rank, world, chunk_size=CHUNK, shuffle=True)
    val_loader   = CacheLoader(args.cache, val_start, n_total, BATCH, rank, world, chunk_size=CHUNK, shuffle=False)
    per_epoch = len(train_loader)
    total = NB_EPOCHS * per_epoch
    if rank == 0:
        print(f"regularisation: augment {AUGMENT} (8 symmetries), dropout {DROPOUT}, drop path {DROP_PATH}, "
              f"weight decay {WEIGHT_DECAY}", flush=True)

    if AUX and ARCH != "resnet_ft":
        raise ValueError("YOLAH_TF_AUX: resnet_ft only")
    net = make_net({"arch": ARCH, "aux": AUX}) if AUX else make_net()
    net = net.to(device).to(memory_format=torch.channels_last)
    decay    = [p for n, p in net.named_parameters() if p.dim() >= 2 and n != "pos" and not n.endswith(".bias")]
    no_decay = [p for n, p in net.named_parameters() if not (p.dim() >= 2 and n != "pos" and not n.endswith(".bias"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95), fused=True)
    step = 0
    rewarm = None                                          # resumed without the optimizer's state, at this step
    loss_mean = None                                       # running mean of the normal losses (the spike guard)
    ck_path = os.path.join(args.out, "transformer_last.pt")
    if os.path.isfile(ck_path):
        ck = torch.load(ck_path, map_location="cpu")
        net.load_state_dict(ck["model"])
        step = ck["step"]
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        else:                                              # an end-of-epoch file (weights only): a second warmup
            rewarm = step
        loss_mean = ck.get("loss_mean")
        if "scaler" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
    if rank == 0:
        print(f"dataset {n_total:,} positions, train {n_train:,}; {world} GPU(s), batch {BATCH}/GPU; "
              f"{per_epoch:,} steps/epoch, {NB_EPOCHS} epochs; params {sum(p.numel() for p in net.parameters()):,}; "
              f"start at step {step:,}{', new optimizer: warmup again' if rewarm is not None else ''}", flush=True)

    model = torch.compile(DDP(net, device_ids=[rank], gradient_as_bucket_view=True, static_graph=True) if world > 1 else net)

    def lr_at(s):
        if s < WARMUP:
            return LR * (s + 1) / WARMUP
        x = (s - WARMUP) / max(1, total - WARMUP)
        up = 1.0 if rewarm is None else min(1.0, (s - rewarm + 1) / WARMUP)
        return up * LR * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, x))))

    def save(tag=None):
        if rank != 0:
            return
        if crisis > 0.05:                                  # the checkpoint from before the crisis stays
            print(f"step {step:,}: {crisis:.0%} of the recent steps in crisis, checkpoint NOT written", flush=True)
            return
        if not buffers_finite(net) and bn_good is not None:   # the running statistics: the last finite copy
            print(f"step {step:,}: running statistics not finite ({', '.join(not_finite(net)[:4])}), restored", flush=True)
            restore_buffers()
        if not all(torch.isfinite(p).all() for p in net.parameters()) or not buffers_finite(net):
            # never overwrite a good checkpoint with a diverged network: a resubmitted job
            # then restarts from the last finite one
            print(f"step {step:,}: parameters or buffers not finite ({', '.join(not_finite(net)[:4])}), checkpoint NOT written", flush=True)
            return
        ck = {"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "config": net.config,
              "scaler": scaler.state_dict(), "loss_mean": loss_mean}
        tmp = ck_path + ".tmp"
        torch.save(ck, tmp)
        if os.path.isfile(ck_path):
            os.replace(ck_path, os.path.join(args.out, "transformer_prev.pt"))
        os.replace(tmp, ck_path)
        if tag is not None:
            torch.save({"model": net.state_dict(), "config": net.config, "step": step},
                       os.path.join(args.out, f"transformer.{tag}.pt"))

    # The last finite copy of the buffers (the BatchNorm running statistics), every 200 steps.
    bn_good = None

    def snapshot_buffers():
        nonlocal bn_good
        if buffers_finite(net):
            bn_good = [b.detach().clone() for b in net.buffers()]

    def restore_buffers():
        if bn_good is None:
            return
        with torch.no_grad():
            for b, g in zip(net.buffers(), bn_good):
                b.copy_(g)

    snapshot_buffers()
    skipped = spikes = 0                                   # steps without update; steps with a loss far too high
    crisis = 0.0                                           # their share among the last ~1000 steps
    max_logit = torch.zeros((), device=device)
    max_gnorm = torch.zeros((), device=device)
    bpc = train_loader.batches_per_chunk
    gc.disable()
    while step < total:
        epoch = step // per_epoch
        in_epoch = step % per_epoch
        assert in_epoch % bpc == 0, "checkpoints are taken at chunk boundaries"
        train_loader.set_epoch(epoch)
        train_loader.skip_chunks = in_epoch // bpc
        meter, t0, shown = Meter(), time.time(), step
        for X, v_t, p_t in train_loader:
            X, v_t, p_t = X.to(device, non_blocking=True), v_t.to(device, non_blocking=True), p_t.to(device, non_blocking=True)
            if AUGMENT:
                X, p_t = augment(X, p_t)
            if AUX:
                X, own = split_leavers(X)
            X = X.contiguous(memory_format=torch.channels_last)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast('cuda', dtype=amp_dtype):
                v_pred, p_logits, *aux = model(X)
            v_loss, p_loss = losses(v_pred, p_logits, v_t, p_t)
            loss = v_loss + p_loss + (ZLOSS * z_loss(p_logits, p_t) if ZLOSS > 0 else 0)
            if AUX:
                l_own, l_margin, l_cdf, own_acc = A.aux_losses(*aux, own)
                loss = loss + AUX_WEIGHTS[0] * l_own + AUX_WEIGHTS[1] * l_margin + AUX_WEIGHTS[2] * l_cdf
            # The spike guard. In training mode the BatchNorm normalises a position with the others of
            # its batch, and a deep trunk can amplify this until the whole batch collapses (loss ~8.7
            # instead of 1.3). Such a batch is LEARNT, its gradient clipped like any other: it is what
            # brings the network back. Until 2026-12-28 it was skipped, and the 512x30 froze: 91 % of the
            # batches of each GPU in crisis, 3 good ones needed at once, 5 updates in 21,000 steps.
            # Only its effect on the running statistics is undone. Not finite (loss or gradient): no update.
            lv = loss.detach().float()
            nan = (~torch.isfinite(lv)).float()
            high = torch.zeros_like(nan)
            if SPIKE > 0 and loss_mean is not None and step >= WARMUP:
                high = (lv > SPIKE * loss_mean).float()
            flags = torch.stack([nan, high])               # the same decision on every GPU
            if world > 1:
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            any_nan, any_high = flags.tolist()
            if not any_nan and not high.item():
                loss_mean = lv.item() if loss_mean is None else 0.99 * loss_mean + 0.01 * lv.item()
                max_logit = torch.maximum(max_logit, p_logits.detach().float().abs().max())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()                  # always: DDP expects a backward after each forward
            if not any_nan:
                scaler.unscale_(opt)                       # clip the true gradients
                gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).detach().float()   # equal on every GPU
                max_gnorm = torch.maximum(max_gnorm, gnorm)
                if scaler.is_enabled():
                    scaler.step(opt)                       # skipped if a gradient is inf / NaN (fp16)
                    scaler.update()
                elif torch.isfinite(gnorm):
                    opt.step()
                else:
                    any_nan = 1.0
            if any_nan or any_high:
                opt.zero_grad(set_to_none=True)
                restore_buffers()
                skipped += int(any_nan)
                spikes += 1
                if rank == 0 and spikes <= 100:
                    print(f"step {step:,}: loss {lv.item():.3f} on GPU 0 (running mean {loss_mean or 0:.3f}), "
                          f"{'not finite, batch skipped' if any_nan else 'spike, learnt'}", flush=True)
            crisis += 0.001 * (float(bool(any_nan or any_high)) - crisis)
            if crisis > 0.5:                               # does not heal: stop rather than burn the GPUs
                raise RuntimeError(f"step {step:,}: more than half of the recent steps in crisis; the last good "
                                   f"checkpoints are {ck_path} and transformer_prev.pt")
            step += 1
            if step % 200 == 0:
                meter.add(v_pred.detach().float(), p_logits.detach(), v_t, p_t, v_loss.detach(), p_loss.detach())
                if AUX:
                    meter.add_aux(len(v_t), l_own.detach(), l_margin.detach(), own_acc)
                if buffers_finite(net):
                    snapshot_buffers()
                elif bn_good is not None:
                    if rank == 0:
                        print(f"step {step:,}: running statistics not finite ({', '.join(not_finite(net)[:4])}), restored", flush=True)
                    restore_buffers()
            if (step % 5000 == 0 or step == 1000) and rank == 0:      # 1000: does it learn at all?
                rate = (step - shown) * BATCH * world / (time.time() - t0)
                shown, t0 = step, time.time()
                print(f"step {step:,}/{total:,} epoch {step / per_epoch:.3f} lr {lr_at(step):.2e} "
                      f"train(sampled) {meter.text()} | max |logit| {max_logit.item():.1f} max grad norm {max_gnorm.item():.2f}"
                      f" spikes {spikes} skipped {skipped} | {rate:,.0f} pos/s", flush=True)
                meter = Meter()
                max_logit.zero_()
                max_gnorm.zero_()
                gc.collect()
            if step % (bpc * SAVE_CHUNKS) == 0:
                save()
            if step >= total:
                break
        # end of epoch: validation on the whole 5 % (every rank its share), checkpoint
        m = evaluate(model, val_loader, device, amp_dtype)
        t = torch.tensor(list(vars(m).values()), device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(t)
        for name, total_ in zip(vars(m), t.tolist()):
            setattr(m, name, total_)
        if rank == 0 and m.n > 0:
            print(f"epoch {step / per_epoch:.2f} val {m.text()}", flush=True)
            with open(os.path.join(args.out, "val.jsonl"), "a") as f:
                f.write(json.dumps({"epoch": step / per_epoch, "step": step, "value_mse": m.v / m.n,
                                    "policy_ce": m.p / m.n, "policy_acc": m.pc / m.pt,
                                    "value_sign_acc": m.sign / m.n,
                                    **({"own_ce": m.own / m.n, "own_acc": m.own_acc / m.n, "margin_ce": m.margin / m.n} if AUX else {})}) + "\n")
        save(tag=f"e{round(step / per_epoch)}")
    if rank == 0:
        torch.save({"model": net.state_dict(), "config": net.config, "step": step},
                   os.path.join(args.out, "transformer.pt"))
        print("done", flush=True)
    if world > 1:
        dist.destroy_process_group()


# ── Evaluation of a checkpoint (transformer or ResNet) on the validation set ─

def cmd_eval(args):
    device = torch.device("cuda")
    if args.resnet:
        sd = torch.load(args.model, map_location="cpu")
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        net, _ = R.net_from_state_dict(sd)
    else:
        net = load_net(args.model)
    global LAST_MOVE
    LAST_MOVE = net.config.get("arch") == "resnet_ft_cont" if hasattr(net, "config") else False
    net = net.to(device).eval()
    with open(os.path.join(args.cache, "meta.json")) as f:
        meta = json.load(f)
    n_total, n_train = split_of(meta)
    # devdata_cache.py: the validation of the new games and that of the older cache, apart
    for name, (lo, hi) in meta.get("val_parts", {"": [n_train, n_total]}).items():
        loader = CacheLoader(args.cache, lo, hi, BATCH, 0, 1, chunk_size=CHUNK, shuffle=False)
        max_b = None if args.chunks <= 0 else args.chunks * loader.batches_per_chunk
        m = evaluate(net, loader, device, torch.bfloat16, max_b)
        print(f"{os.path.basename(args.model)}: {int(m.n):,} validation positions{' ' + name if name else ''}: {m.text()}", flush=True)
    # the loader's producer thread may still be filling its queue (--chunks stops early):
    # leave without tearing it down (otherwise "terminate called without an active exception")
    sys.stdout.flush()
    os._exit(0)


# ── Repair of a checkpoint: the BatchNorm statistics recomputed ─────────────

def cmd_repair(args):
    """What is not finite in a checkpoint; the BatchNorm running statistics recomputed on
    training batches (the weights unchanged); the validation before (if finite) and after;
    the checkpoint rewritten (the old one kept as .bak). Its other keys (optimizer, step)
    are kept: a training resumes from it."""
    device = torch.device("cuda")
    ck = torch.load(args.model, map_location="cpu")
    net = load_net(args.model).to(device).to(memory_format=torch.channels_last)
    global LAST_MOVE
    LAST_MOVE = net.config.get("arch") == "resnet_ft_cont"
    bad = not_finite(net)
    print(f"{args.model}: step {ck.get('step', '?')}, {len(bad)} tensors not finite"
          + (f": {', '.join(bad[:8])}{' …' if len(bad) > 8 else ''}" if bad else ""), flush=True)
    if any(n in dict(net.named_parameters()) for n in bad):
        print("parameters not finite: the weights themselves are lost, nothing to repair here", flush=True)
        sys.stdout.flush()
        os._exit(1)
    with open(os.path.join(args.cache, "meta.json")) as f:
        meta = json.load(f)
    n_total, n_train = split_of(meta)
    val = CacheLoader(args.cache, n_train, n_total, BATCH, 0, 1, chunk_size=CHUNK, shuffle=False)
    max_b = None if args.chunks <= 0 else args.chunks * val.batches_per_chunk
    if not bad:
        m = evaluate(net.eval(), val, device, torch.bfloat16, max_b)
        print(f"before: {int(m.n):,} validation positions: {m.text()}", flush=True)
    train = CacheLoader(args.cache, 0, n_train, BATCH, 0, 1, chunk_size=CHUNK, shuffle=True)
    recalibrate_bn(net, train, device, torch.bfloat16, args.batches)
    m = evaluate(net, val, device, torch.bfloat16, max_b)
    print(f"after recomputing the statistics on {args.batches} batches: {int(m.n):,} validation positions: {m.text()}", flush=True)
    left = not_finite(net)
    if left:
        print(f"still not finite: {', '.join(left[:8])}; checkpoint not rewritten", flush=True)
    else:
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        if "model" in ck:
            had_module = any(k.startswith("module.") for k in ck["model"])
            ck["model"] = {("module." + k if had_module else k): v for k, v in sd.items()}
            ck["config"] = net.config
        else:
            ck = sd
        os.replace(args.model, args.model + ".bak")
        torch.save(ck, args.model)
        print(f"rewritten: {args.model} (the old one: {args.model}.bak)", flush=True)
    sys.stdout.flush()
    os._exit(0)


# ── Export for the C++ MCTS (libtorch backend) ──────────────────────────────

def cmd_export(args):
    net = load_net(args.model).eval()
    base = os.path.splitext(args.model)[0]
    planes = getattr(net, "IN_PLANES", 4)
    with torch.no_grad():
        traced = torch.jit.trace(net, torch.zeros(1, planes, 8, 8))
    traced.save(base + ".ts")
    print(f"wrote {base}.ts (input (B, {planes}, 8, 8))")
    if planes != 4:
        print("no .test.bin: its format (and the C++ encoders) have no last move yet")
        return
    import resnet_export as E
    E.export_test_vectors(net, base + ".test.bin", 32)


def _check_augment(n=4000, seed=1):
    """The symmetries keep the move played legal: random boards (4 + 4 pieces, holes), a random
    queen move of the side to move, both transformed; legality checked by rays, on squares."""
    rng = np.random.default_rng(seed)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    def legal(board, f, t):                     # board[sq]: 0 free, 1 black, 2 white, 3 hole
        fr, fc, tr, tc = f // 8, f % 8, t // 8, t % 8
        dr, dc = np.sign(tr - fr), np.sign(tc - fc)
        if (dr, dc) == (0, 0) or not (fr == tr or fc == tc or abs(tr - fr) == abs(tc - fc)):
            return False
        r, c = fr + dr, fc + dc
        while True:
            if board[r * 8 + c] != 0:
                return False
            if (r, c) == (tr, tc):
                return True
            r, c = r + dr, c + dc
    X = np.zeros((n, 4, 8, 8), np.uint8)
    P = np.zeros(n, np.int64)
    boards = []
    for i in range(n):
        while True:
            sq = rng.permutation(64)
            board = np.zeros(64, np.int64)
            board[sq[:4]], board[sq[4:8]] = 1, 2
            board[sq[8:8 + rng.integers(0, 40)]] = 3
            stm = int(rng.integers(0, 2))
            moves = [(f, t) for f in np.nonzero(board == 1 + stm)[0] for t in range(64) if legal(board, f, t)]
            if moves:
                break
        f, t = moves[rng.integers(len(moves))]
        for s_ in range(64):
            if board[s_]:
                X[i, board[s_] - 1].reshape(-1)[63 - s_] = 1          # cell 63 - s
        X[i, 3] = stm
        P[i] = f * 64 + t
        boards.append(board)
    P[:5] = 0                                    # passes stay passes
    P[5:10] = -1                                 # ignored rows stay ignored
    Xa, Pa = augment(torch.tensor(X), torch.tensor(P))
    Xa, Pa = Xa.numpy(), Pa.numpy()
    bad = 0
    for i in range(n):
        board = np.zeros(64, np.int64)
        for k in range(3):
            board[63 - np.nonzero(Xa[i, k].reshape(-1))[0]] = k + 1
        assert (Xa[i, 3] == X[i, 3, 0, 0]).all() and np.bincount(board, minlength=4)[1:].tolist() == np.bincount(boards[i], minlength=4)[1:].tolist()
        if P[i] <= 0:
            assert Pa[i] == P[i]
            continue
        f, t = divmod(int(Pa[i]), 64)
        bad += not (board[f] == 1 + int(X[i, 3, 0, 0]) and legal(board, f, t))
    assert bad == 0, f"{bad} moves not legal after the symmetry"
    return n


def _check_cont(x):
    """resnet_ft_cont: the 5th plane (the last move's landing cell) read from policies.i16 as
    the loader does, and the head's logits equal to their direct square-order computation."""
    inputs = np.zeros((6, 193), np.uint8)
    pol = np.array([12 * 64 + 40, -1, 3 * 64 + 7, 0, 63 * 64 + 0, 5], np.int16)   # −1: end of a game, 0: a pass
    planes = _PlanesOfNNUE(inputs, pol)
    got = [np.nonzero(planes[i:i + 1][0, 4].reshape(-1))[0].tolist() for i in range(6)]
    assert got == [[], [63 - 40], [], [63 - 7], [], [63 - 0]], got
    assert (planes[0:6][:, 4] == np.stack([planes[i:i + 1][0, 4] for i in range(6)])).all()
    torch.manual_seed(1)
    net = ResNetFromToCont(channels=32, nb_blocks=2, head_blocks=2).eval()
    with torch.no_grad():
        for m in net.modules():                              # BatchNorm statistics away from identity
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0, 0.1); m.running_var.uniform_(0.5, 2.0)
        x5 = torch.cat([x, torch.zeros(3, 1, 8, 8)], 1)
        for b, sq in enumerate([None, 17, 63]):
            if sq is not None:
                x5[b, 4].view(-1)[63 - sq] = 1
        v, p = net(x5)
        t = net.trunk(x)
        h = net.policy_trunk(t, x5[:, 4:5])
        q, k = net.pol_from(h).flatten(2), net.pol_to(h).flatten(2)
        for b in range(3):
            for (fr, to) in [(0, 63), (12, 5), (63, 0)]:
                d = (q[b, :, 63 - fr] * k[b, :, 63 - to]).sum() / math.sqrt(POLICY_DIM)
                assert torch.allclose(d, p[b, fr * 64 + to], atol=1e-4), ("resnet_ft_cont", b, fr, to)
        # the value ignores the last move; the policy does not
        x5b = x5.clone()
        x5b[:, 4] = 0
        x5b[:, 4].view(3, -1)[:, 63 - 30] = 1
        v2, p2 = net(x5b)
        assert torch.allclose(v, v2, atol=1e-6) and not torch.allclose(p, p2, atol=1e-3)
        tr = torch.jit.trace(net, torch.zeros(1, 5, 8, 8))
        assert torch.allclose(tr(x5)[1], p, atol=1e-4)
    print(f"resnet_ft_cont: last-move plane from policies.i16 and head logits checked; "
          f"256x30 {sum(p_.numel() for p_ in ResNetFromToCont().parameters()):,} params")


def _check_leavers(x, games=300, seed=2):
    """The targets of the auxiliary heads, against a direct reading of made-up games (each square left
    once at most, some passes), by slices that cut the games; and load_net without these heads."""
    import tempfile
    rng = np.random.default_rng(seed)
    inputs, pol, want = [], [], []
    for _ in range(games):
        squares = rng.permutation(64)[:rng.integers(1, 57)].tolist()
        moves = [0 if rng.random() < 0.1 or not squares else squares.pop() * 64 + 63 for _ in range(rng.integers(1, 80))]
        for i in range(len(moves) + 1):
            row, w = np.zeros(193, np.uint8), np.full(64, A.OWN_NONE)
            row[192] = i % 2
            for j, m in enumerate(moves):
                if m:
                    w[63 - m // 64] = A.OWN_PAST if j < i else A.OWN_MINE if (j - i) % 2 == 0 else A.OWN_OPP
                    row[128 + 63 - m // 64] = j < i
            inputs.append(row), want.append(w), pol.append(moves[i] if i < len(moves) else -1)
    inputs, pol, want = np.stack(inputs), np.array(pol, np.int16), np.stack(want)
    planes = _PlanesAndLeavers(inputs, pol)
    for a in range(0, len(pol), 501):
        got = planes[a:a + 501]
        assert (got[:, 4].reshape(-1, 64) == want[a:a + 501]).all() and (got[:, :4] == _PlanesOfNNUE(inputs)[a:a + 501]).all()
    net = make_net({"arch": "resnet_ft", "channels": 32, "nb_blocks": 2, "norm": "ln", "aux": True}).eval()
    with tempfile.NamedTemporaryFile(suffix=".pt") as f, torch.no_grad():
        torch.save({"model": net.state_dict(), "config": net.config}, f.name)
        plain = load_net(f.name).eval()
        v, p, own, margin = net(x)
        assert own.shape == (3, 3, 64) and margin.shape == (3, A.SCORE_BINS) and type(plain) is ResNetFromTo
        assert all(torch.equal(a, b) for a, b in zip((v, p), plain(x)))
    print(f"auxiliary heads: the targets of {len(pol):,} rows checked, and the network without these heads plays the same")


def cmd_selftest(args):
    print(f"augmentation: {_check_augment()} random positions, the transformed move legal in each")
    torch.manual_seed(0)
    net = TransformerNet().eval()
    res = R.Net()
    print(f"transformer {sum(p.numel() for p in net.parameters()):,} params, "
          f"ResNet 256x30 {sum(p.numel() for p in res.parameters()):,}")
    # the action index must follow Yolah's squares: compare with a direct square-order computation
    x = torch.randint(0, 2, (3, 4, 8, 8)).float()
    v, p = net(x)
    assert v.shape == (3,) and p.shape == (3, 4096)
    with torch.no_grad():
        t = x.reshape(-1, 4, 64).transpose(1, 2)
        h = net.embed(t) + net.pos
        for b in net.blocks:
            h = b(h)
        h = net.ln_f(h)
        q, k = net.pol_from(h), net.pol_to(h)
        for (fr, to) in [(0, 63), (12, 5), (63, 0), (40, 41)]:
            direct = (q[:, 63 - fr] * k[:, 63 - to]).sum(-1) / math.sqrt(POLICY_DIM)
            assert torch.allclose(direct, p[:, fr * 64 + to], atol=1e-5), (fr, to)
    # channels_last input gives the same result
    v2, p2 = net(x.contiguous(memory_format=torch.channels_last))
    assert torch.allclose(p, p2, atol=1e-6)
    rf = ResNetFromTo().eval()
    print(f"ResNet 256x30 + from-to head {sum(p.numel() for p in rf.parameters()):,} params")
    with torch.no_grad():
        vr, pr = rf(x)
        tr = torch.relu(rf.output_bn(rf.res_blocks(rf.input_conv(x))))
        qf, kt = rf.pol_from(tr).flatten(2), rf.pol_to(tr).flatten(2)
        for (fr, to) in [(0, 63), (12, 5), (63, 0)]:
            direct = (qf[:, :, 63 - fr] * kt[:, :, 63 - to]).sum(-1) / math.sqrt(POLICY_DIM)
            assert torch.allclose(direct, pr[:, fr * 64 + to], atol=1e-4), ("resnet_ft", fr, to)
        trf = torch.jit.trace(rf, torch.zeros(1, 4, 8, 8))
        assert torch.allclose(trf(x)[1], pr, atol=1e-4)
    _check_cont(x)
    _check_leavers(x)
    traced = torch.jit.trace(net, torch.zeros(1, 4, 8, 8))
    vt, pt = traced(x)
    assert torch.allclose(vt, v, atol=1e-5) and torch.allclose(pt, p, atol=1e-4), "trace"
    if torch.cuda.is_available():
        import copy
        th = torch.jit.trace(copy.deepcopy(net), torch.zeros(1, 4, 8, 8)).cuda().half()   # (a trace shares the net's parameters)
        for bs in (1, 64):
            xb = torch.randint(0, 2, (bs, 4, 8, 8)).float()
            vf, pf = net(xb)
            vh, ph = th(xb.cuda().half())
            print(f"fp16 batch {bs}: max |dv| {(vh.float().cpu() - vf).abs().max():.4f}, "
                  f"max |dlogit| {(ph.float().cpu() - pf).abs().max():.4f}")
        xb = torch.zeros(64, 4, 8, 8).cuda().half()
        for _ in range(5):
            th(xb)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(50):
            th(xb)
        torch.cuda.synchronize()
        print(f"fp16 batch 64 forward: {(time.time() - t0) / 50 * 1e3:.2f} ms")
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval", "export", "selftest", "repair"])
    ap.add_argument("--cache", default=os.environ.get("YOLAH_CACHE_DIR", "/cache"))
    ap.add_argument("--out", default="/work")
    ap.add_argument("--model")
    ap.add_argument("--resnet", action="store_true", help="eval: the checkpoint is the ResNet")
    ap.add_argument("--chunks", type=int, default=0, help="eval, repair: only the first N chunks of the validation set (0: all)")
    ap.add_argument("--batches", type=int, default=400, help="repair: training batches for the BatchNorm statistics")
    args = ap.parse_args()
    if args.cmd == "train":
        os.makedirs(args.out, exist_ok=True)
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        world = len([c for c in cvd.split(",") if c.strip()]) if cvd else torch.cuda.device_count()
        torch.multiprocessing.spawn(train_worker, args=(world, args), nprocs=world)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "repair":
        cmd_repair(args)
    else:
        cmd_selftest(args)


if __name__ == "__main__":
    main()
