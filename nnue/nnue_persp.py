"""
nnue_persp.py — the NNUE seen from the side to move, with one head per game phase
(step 1 of doc/nnue_roadmap.qmd).

    192 inputs, two points of view ──► 1024 (shared fc1) ──► K heads 64 → 32 → 1

Inputs. The network no longer knows the colours. Its 192 inputs are
    0–63    MY pieces       (those of the owner of the point of view)
    64–127  HIS pieces
    128–191 the holes
Two points of view exist, one per colour:
    black view : mine = black, his = white, squares as they are
    white view : mine = white, his = black, squares mirrored a <-> h
The mirror maps the black starting squares (a1, h8, d5, e4) onto the white ones
(h1, a8, e5, d4), so both colours see the same start and share the weights.
In the cache layout (MSB first: index i is square 63 − i) the mirror of index i
is i ^ 7, as for squares.

The network evaluates the position for the side to move with "us" = the view
of the side to move. With THEM=True it also reads "them" = the other view:
fc2 sees [clamp(fc1(us)), clamp(fc1(them))], always in that order.

Heads. The phase is the number of holes (one per move played, 0..56):
    bucket = holes · K // 57          (0..K−1; the C++ uses the same formula)
fc2 computes the K heads' 64 outputs at once; fc3 and the value head are one
small matrix per head. All heads are computed and the right one is kept.

Space features (YOLAH_SPACE_MASK, step 2): the second layer also reads up to
16 numbers computed from the position (nnue/space_features.h: corrected flood
fill, queen distance, zones reached late, mobility, for the side to move then
the other side), precomputed for the cache by `space_features compute` into
space.u8 (N × 16, integers 0–64). The batch then has 193 + 16 columns; the
bits of `space_mask` select the features, each given as value / 64 (in C++ the
int8 at scale 64 is the integer itself: no quantization error). fc2 sees
[h1(us), h1(them), space]; the space columns start at 0, so a network
initialised from one without them (init_from_persp) gives the same values.

All candidate features (YOLAH_SPACE_GROUPS, the ablation): space_all.u8
(`space_features compute-all`, N × 92, columns 0–15 = space.u8) appended
instead; the mask then has up to 92 bits (bit i = column i), and the selected
columns are saved with the weights (space_cols_t). Only masks within the first
16 columns can be exported to C++ for now.

Direct path (step 3, "piste 2"; direct=True): the space features also reach
the value of each head in a straight line, before the tanh,
    v = tanh(w4[b] · h3 + b4[b] + Σ_j d[b, j] · f_j / 64)
one float weight per (head, feature), initialised at 0 (the network then gives
the values of the one it starts from). Like Stockfish's PSQT term: what is
nearly linear in a feature does not have to cross fc2, two clipped ReLUs and
w3, and is not limited by the int8 range of fc2 (|w| ≤ 127/64), which the
space columns of spacelite hit (up to 75 of 512 rows). In C++ it costs one
multiply-add per feature, in float ("DIRECT" section of the weights file).

First layer per phase (fc1_buckets=N > 1): N sets of fc1 weights and biases, the
set chosen by the holes as for the heads (bucket = holes · N // 57), for both
views. All the sets are computed here and the right one is kept; the C++ player
(nnue_persp.cpp) computes only the active one: updating the accumulator reads as
many rows as with one set, with a refresh when the position changes set. fc1 is (N · l1) × 192 in the
file, the N sets one after the other. Random start only.

Factorised first layer per phase (fc1_factor=True, with fc1_buckets=N > 1), as
Stockfish's factoriser: a shared set fc1_shared (l1 × 192) plus a correction per
phase in fc1 (N · l1 × 192), which starts at 0. The set of phase b is
fc1_shared + fc1[b]: every position trains the shared set, so a phase with few
positions (the endgame) still learns from all of them, and each phase only
learns its difference. Merged (merged_fc1), it is the plain network with N sets:
quantization-aware training rounds the merged weights, as the C++ would.

Squared outputs (square=True): w3 reads [h2, h2²] instead of h2, so 2 · l2 inputs;
in QAT h2² is floor(h2 · h2 · 64) / 64, the (x · x) >> 6 of h2 as integers 0..64.
l2 = 32 with square has the w3 of l2 = 64, with half of fc2. Random start only.
The sets by phase: C++ in nnue_persp.cpp (export_value_nets.py merges the factorised
sets); the squared outputs: no C++ yet (export_value_nets.py refuses them).

Pairwise product (pairwise=True, Stockfish's "pairwise multiplication"): each view's
clamped accumulator h1 (l1 values in [0, 1]) is cut in two halves a, b, and fc2 reads
a · b (l1 / 2 values per view) instead of h1. A nonlinearity almost for free (the
product of two clipped ReLUs), and fc2 reads half as many inputs. In QAT a · b is
floor(a · b · 64) / 64, the (a · b) >> 6 of the integers 0..64. Random start only, no
C++ yet (export_value_nets.py refuses it).

Threat inputs (threats=True, the user's idea, 2026-11-30): 128 more inputs per view,
read by fc1 like the others (so they live in the accumulator):
    192–255  MY exits under threat: the free squares next to one of my pieces (8
             neighbours) that one of HIS pieces reaches in one move (it can fill them)
    256–319  HIS exits under threat: the same with the roles swapped
in the view's squares (white view mirrored a <-> h, as the other inputs). Computed
on the GPU from the batch (threat_planes): no new cache. Random start only, no C++
yet. In C++ the update after a move stays cheap: a move only makes its landing
square blocking (the departure square becomes a hole, which blocks as the piece
did), so only the moved piece's rays and the rays through the landing square change.

Quantization-aware training (qat=True): the forward pass computes what the
C++ computes (nnue_persp.cpp), not the float network:
    weights   round(w · 64) / 64, clamped to ±127/64          (int8 at scale 64)
    biases    fc1: round(b · 64) / 64; fc2, fc3: round(b · 4096) / 4096   (int16)
    h1        clamp(fc1, 0, 1): already on the grid 1/64 (sums of the weights)
    h2, h3    floor(x · 64) / 64, then clamp(0, 1)            (the >> 6 of the int32 sums)
The rounding has no derivative; the gradient goes through as if it were the
identity (straight-through estimator) and updates the float weights, which
the export rounds exactly as the forward pass did. The network thus learns
weights whose ROUNDED version is good, instead of losing ~0.04 of mean error
to the rounding afterwards. Saved with the weights (qat_t): the reference
values of check_persp_net.py are then those of the C++ to within float sums.

Data. The cache of preprocess_nnue.py (193 inputs: black, white, holes, turn)
and its teacher labels are used as they are: `perspective()` converts a batch
on the GPU. The targets (z and the teacher value) are already for the side to
move.
"""
import torch
from torch import nn

CACHE_INPUT_SIZE = 193          # the cache of preprocess_nnue.py
SPACE_SIZE = 16                 # space.u8, nnue/space_features.h
SPACE_SCALE = 64
INPUT_SIZE = 192                # mine, his, holes
MAX_HOLES = 56
WEIGHT_MAX = 127 / 64           # int8 at scale 64
Q = 64                          # the C++ scale (nnue_persp.cpp FACTOR)
BIAS16_MAX = 32767


def ste(x, xq):
    """xq in the forward pass, the gradient of x in the backward pass (straight-through)."""
    return x + (xq - x).detach()


def q_weight(w):
    """int8 weight at scale 64, as export_value_nets.py writes it (round half to even, like round())."""
    return ste(w, torch.clamp(torch.round(w * Q), -127, 127) / Q)


def q_bias(b, scale):
    """int16 bias at `scale` (64 for fc1, 64 · 64 for fc2 and fc3)."""
    return ste(b, torch.clamp(torch.round(b * scale), -BIAS16_MAX - 1, BIAS16_MAX) / scale)


def q_floor(x):
    """The >> 6 of the int32 sums: down to the grid 1/64."""
    return ste(x, torch.floor(x * Q) / Q)


THREAT_SIZE = 128               # threats=True: my exits under threat, his


def mirror_index(blocks=3):
    """Index permutation of the inputs for the a <-> h mirror (i ^ 7 in each block of 64)."""
    sq = torch.arange(64) ^ 7
    return torch.cat([sq + 64 * b for b in range(blocks)])


def _shift(g, dr, dc):
    """(bs, 8, 8) planes moved by (dr, dc) cells, zeros coming in."""
    p = nn.functional.pad(g, (1, 1, 1, 1))
    return p[:, 1 - dr:9 - dr, 1 - dc:9 - dc]


DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def threat_planes(black, white, holes):
    """(threats on black, threats on white), each (bs, 64) in the cache's layout: the free
    squares next to a piece of that side that a piece of the other side reaches in one
    queen move. The cache's index i is square 63 − i: as an 8 × 8 grid (row i // 8,
    column i % 8) the board is turned by 180°, which keeps neighbours and lines."""
    bs = black.shape[0]
    b, w = black.view(bs, 8, 8), white.view(bs, 8, 8)
    free = 1.0 - torch.clamp(b + w + holes.view(bs, 8, 8), max=1.0)

    def reach(p):         # free squares on a queen ray of a piece of p (rays stop at a non-free square)
        out = torch.zeros_like(p)
        for dr, dc in DIRECTIONS:
            r = _shift(p, dr, dc) * free
            ray = r
            for _ in range(6):
                r = _shift(r, dr, dc) * free
                ray = torch.maximum(ray, r)
            out = torch.maximum(out, ray)
        return out

    def exits(p):         # free squares next to a piece of p
        out = torch.zeros_like(p)
        for dr, dc in DIRECTIONS:
            out = torch.maximum(out, _shift(p, dr, dc))
        return out * free

    on_black = exits(b) * reach(w)
    on_white = exits(w) * reach(b)
    return on_black.reshape(bs, 64), on_white.reshape(bs, 64)


def bucket_of(holes, k):
    """Head of each position from its number of holes (tensor of ints)."""
    return torch.clamp(holes * k // (MAX_HOLES + 1), max=k - 1)


def space_columns(mask):
    """The space features selected by a mask (bit i = column i), in order."""
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


class NetPersp(nn.Module):
    def __init__(self, k=8, them=False, l1_size=1024, l2_size=64, l3_size=32, space_mask=0,
                 direct=False, qat=False, fc1_buckets=1, square=False, fc1_factor=False,
                 pairwise=False, threats=False):
        super().__init__()
        self.k, self.them = k, them
        self.l1_size, self.l2_size, self.l3_size = l1_size, l2_size, l3_size
        self.space_mask = int(space_mask)
        self.n_space = len(space_columns(self.space_mask))
        self.fc1_buckets, self.square = int(fc1_buckets), bool(square)
        self.pairwise, self.threats = bool(pairwise), bool(threats)
        if self.pairwise and l1_size % 2:
            raise ValueError("pairwise: l1 must be even")
        self.n_inputs = INPUT_SIZE + (THREAT_SIZE if self.threats else 0)
        self.fc1 = nn.Linear(self.n_inputs, l1_size * self.fc1_buckets)
        self.fc1_factor = bool(fc1_factor)
        if self.fc1_factor:
            if self.fc1_buckets < 2:
                raise ValueError("fc1_factor needs fc1_buckets > 1")
            self.fc1_shared = nn.Linear(self.n_inputs, l1_size)
            with torch.no_grad():                # the corrections start at 0: N copies of one layer
                self.fc1.weight.zero_()
                self.fc1.bias.zero_()
        self.fc2_trunk = (l1_size // 2 if self.pairwise else l1_size) * (2 if them else 1)   # fc2's inputs from fc1
        self.fc2 = nn.Linear(self.fc2_trunk + self.n_space, l2_size * k)
        # One (l3 × l2) matrix and one (l3) value head per phase, initialised like nn.Linear.
        fc3 = [nn.Linear(l2_size * (2 if self.square else 1), l3_size) for _ in range(k)]
        fc4 = [nn.Linear(l3_size, 1) for _ in range(k)]
        self.w3 = nn.Parameter(torch.stack([m.weight.data for m in fc3]))           # (K, l3, l2 or 2 · l2)
        self.b3 = nn.Parameter(torch.stack([m.bias.data for m in fc3]))             # (K, l3)
        self.w4 = nn.Parameter(torch.stack([m.weight.data[0] for m in fc4]))        # (K, l3)
        self.b4 = nn.Parameter(torch.stack([m.bias.data[0] for m in fc4]))          # (K,)
        self.register_buffer("mirror", mirror_index(5 if self.threats else 3), persistent=False)
        cols = space_columns(self.space_mask)
        self.register_buffer("space_idx", torch.tensor(cols, dtype=torch.long) + CACHE_INPUT_SIZE,
                             persistent=False)
        # saved with the weights: export and load_persp read the columns from them
        # (space_mask_t: the mask when it fits in 63 bits, else −1; space_cols_t: the columns)
        self.register_buffer("space_mask_t", torch.tensor(self.space_mask if self.space_mask < 1 << 63 else -1,
                                                          dtype=torch.long))
        self.register_buffer("space_cols_t", torch.tensor(cols, dtype=torch.long))
        if direct and not self.n_space:
            raise ValueError("direct path without space features")
        self.direct = nn.Parameter(torch.zeros(k, self.n_space)) if direct else None   # (K, n_space)
        # A plain attribute for the forward pass (a constant for torch.compile, no graph break),
        # and a buffer to save it with the weights.
        self.qat = bool(qat)
        self.register_buffer("qat_t", torch.tensor(int(self.qat), dtype=torch.long))
        self.register_buffer("fc1_buckets_t", torch.tensor(self.fc1_buckets, dtype=torch.long))
        self.register_buffer("square_t", torch.tensor(int(self.square), dtype=torch.long))
        self.register_buffer("fc1_factor_t", torch.tensor(int(self.fc1_factor), dtype=torch.long))
        self.register_buffer("pairwise_t", torch.tensor(int(self.pairwise), dtype=torch.long))
        self.register_buffer("threats_t", torch.tensor(int(self.threats), dtype=torch.long))

    def merged_fc1(self):
        """(weight, bias) of fc1 with the N sets: the shared set added to each correction."""
        if not self.fc1_factor:
            return self.fc1.weight, self.fc1.bias
        n = self.fc1_buckets
        return self.fc1.weight + self.fc1_shared.weight.repeat(n, 1), self.fc1.bias + self.fc1_shared.bias.repeat(n)

    def perspective(self, x):
        """Cache batch (bs, 193) → (us, them, bucket)."""
        black, white, holes = x[:, 0:64], x[:, 64:128], x[:, 128:192]
        white_to_move = x[:, 192:193] > 0.5
        if self.threats:
            on_black, on_white = threat_planes(black, white, holes)
            black_view = torch.cat([black, white, holes, on_black, on_white], dim=1)
            white_view = torch.cat([white, black, holes, on_white, on_black], dim=1)[:, self.mirror]
        else:
            black_view = torch.cat([black, white, holes], dim=1)
            white_view = torch.cat([white, black, holes], dim=1)[:, self.mirror]
        us = torch.where(white_to_move, white_view, black_view)
        them = torch.where(white_to_move, black_view, white_view)
        bucket = bucket_of(holes.sum(dim=1).round().long(), self.k)
        return us, them, bucket

    def forward(self, x, features=False):
        """The value; features=True: (the value, the clamped accumulators [us, them]),
        what an auxiliary head reads during training (nnue_persp_distill.py)."""
        us, them, bucket = self.perspective(x[:, :CACHE_INPUT_SIZE])
        if self.qat:     # what the C++ computes (see the module docstring)
            w1, b1 = self.merged_fc1()
            w1, b1 = q_weight(w1), q_bias(b1, Q)
            w2, b2 = q_weight(self.fc2.weight), q_bias(self.fc2.bias, Q * Q)
            w3, b3 = q_weight(self.w3), q_bias(self.b3, Q * Q)
            act = q_floor
        else:
            (w1, b1), w2, b2, w3, b3 = self.merged_fc1(), self.fc2.weight, self.fc2.bias, self.w3, self.b3
            act = lambda t: t      # noqa: E731
        h1 = nn.functional.linear(us, w1, b1)
        h1t = nn.functional.linear(them, w1, b1) if self.them else None
        if self.fc1_buckets > 1:     # the set of the position's phase
            ib = bucket_of(x[:, 128:192].sum(dim=1).round().long(), self.fc1_buckets)
            ib = ib.view(-1, 1, 1).expand(-1, 1, self.l1_size)
            h1 = h1.view(-1, self.fc1_buckets, self.l1_size).gather(1, ib).squeeze(1)
            if self.them:
                h1t = h1t.view(-1, self.fc1_buckets, self.l1_size).gather(1, ib).squeeze(1)
        h1 = torch.clamp(h1, 0.0, 1.0)
        if self.them:
            h1t = torch.clamp(h1t, 0.0, 1.0)
        acc = torch.cat([h1, h1t], dim=1) if self.them else h1
        if self.pairwise:     # each view: first half × second half
            half = self.l1_size // 2
            h1 = act(h1[:, :half] * h1[:, half:])
            if self.them:
                h1t = act(h1t[:, :half] * h1t[:, half:])
        if self.them:
            h1 = torch.cat([h1, h1t], dim=1)
        if self.n_space:
            space = (x[:, self.space_idx] / SPACE_SCALE).to(h1.dtype)
            h1 = torch.cat([h1, space], dim=1)
        h2 = torch.clamp(act(nn.functional.linear(h1, w2, b2)), 0.0, 1.0).view(-1, self.k, self.l2_size)  # (bs, K, l2)
        if self.square:
            h2 = torch.cat([h2, act(h2 * h2)], dim=2)                                                # (bs, K, 2 · l2)
        h3 = torch.clamp(act(torch.einsum('bki,koi->bko', h2, w3) + b3), 0.0, 1.0)                     # (bs, K, l3)
        v = (h3 * self.w4).sum(dim=2) + self.b4                                                      # (bs, K)
        if self.direct is not None:
            # elementwise (14 features): float32, outside autocast's matmul casts
            v = v + (space.float().unsqueeze(1) * self.direct).sum(dim=2)                            # (bs, K)
        v = v.gather(1, bucket.unsqueeze(1)).squeeze(1)
        return (torch.tanh(v), acc) if features else torch.tanh(v)

    def clip(self):
        # The int8 trunk (fc1, fc2, w3) stays quantizable; the value heads are free (float in C++).
        for p in (self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, self.w3, self.b3):
            p.data.clamp_(-WEIGHT_MAX, WEIGHT_MAX)
        if self.fc1_factor:     # the merged sets within the range: shared clamped, then each correction
            n = self.fc1_buckets
            for c, sh in ((self.fc1.weight, self.fc1_shared.weight), (self.fc1.bias, self.fc1_shared.bias)):
                sh.data.clamp_(-WEIGHT_MAX, WEIGHT_MAX)
                rep = sh.data.repeat(n, 1) if sh.dim() == 2 else sh.data.repeat(n)
                c.data.copy_(torch.maximum(torch.minimum(c.data, WEIGHT_MAX - rep), -WEIGHT_MAX - rep))

    @torch.no_grad()
    def init_from_nnue193(self, sd):
        """Start from a 193 → 1024 → 64 → 32 → 1 network (nnue193x1024x64x32x1.py).

        fc1 keeps the black / white / holes rows (black = mine) and drops the
        turn row; every head gets a copy of fc2–fc4, and the "them" half of fc2
        starts at 0. The new network then gives exactly the old one's values on
        the positions with black to move."""
        if self.fc1_buckets > 1 or self.square or self.fc1_factor or self.pairwise or self.threats:
            raise ValueError("first layer per phase, squared outputs, pairwise, threats: random start only")
        sd = {(k[7:] if k.startswith("module.") else k): v.float() for k, v in sd.items()}
        if sd["fc1.weight"].shape != (self.l1_size, CACHE_INPUT_SIZE):
            raise ValueError(f"fc1 {tuple(sd['fc1.weight'].shape)}: not a 193 → {self.l1_size} network")
        self.fc1.weight.copy_(sd["fc1.weight"][:, :INPUT_SIZE])
        self.fc1.bias.copy_(sd["fc1.bias"])
        self.fc2.weight.zero_()
        for k in range(self.k):
            rows = slice(k * self.l2_size, (k + 1) * self.l2_size)
            self.fc2.weight[rows, :self.l1_size] = sd["fc2.weight"]
            self.fc2.bias[rows] = sd["fc2.bias"]
            self.w3[k] = sd["fc3.weight"]
            self.b3[k] = sd["fc3.bias"]
            self.w4[k] = sd["fc4.weight"][0]
            self.b4[k] = sd["fc4.bias"][0]


    @torch.no_grad()
    def init_from_persp(self, sd):
        """Start from another NetPersp with the same K / them / sizes and FEWER (or
        no) space features: everything is copied, the fc2 columns of the space
        features it lacks start at 0 — same values as the source network. A plain
        source (one fc1 set) into a factorised network: its fc1 is the shared set,
        the corrections per phase start at 0."""
        sd = {(k[7:] if k.startswith("module.") else k): v.float() for k, v in sd.items()}
        if self.pairwise or self.threats or int(sd.get("pairwise_t", 0)) or int(sd.get("threats_t", 0)):
            raise ValueError("pairwise, threats: random start only")
        k, them, l1, l2, l3, mask = config_of(sd)
        # A plain network into a factorised one: its fc1 becomes the shared set, the
        # corrections stay at 0 — the same values as the source.
        plain_to_factor = self.fc1_factor and int(sd.get("fc1_buckets_t", 1)) == 1 and not bool(sd.get("fc1_factor_t", 0))
        if plain_to_factor:
            sd = dict(sd)
            sd["fc1_shared.weight"], sd["fc1_shared.bias"] = sd["fc1.weight"], sd["fc1.bias"]
            sd["fc1.weight"], sd["fc1.bias"] = torch.zeros_like(self.fc1.weight), torch.zeros_like(self.fc1.bias)
        if (k, them, l1, l2, l3) != (self.k, self.them, self.l1_size, self.l2_size, self.l3_size) \
                or (not plain_to_factor and (int(sd.get("fc1_buckets_t", 1)) != self.fc1_buckets
                                             or bool(sd.get("fc1_factor_t", 0)) != self.fc1_factor)) \
                or bool(sd.get("square_t", 0)) != self.square \
                or mask & ~self.space_mask:
            raise ValueError(f"init_from_persp: source K={k} them={them} mask={mask:#x} does not fit "
                             f"K={self.k} them={self.them} mask={self.space_mask:#x}")
        for name in ("fc1.weight", "fc1.bias", "fc2.bias", "w3", "b3", "w4", "b4") \
                + (("fc1_shared.weight", "fc1_shared.bias") if self.fc1_factor else ()):
            self.get_parameter(name).copy_(sd[name])
        if self.direct is not None:     # the direct weights of the features the source has, else 0
            self.direct.zero_()
        trunk = l1 * (2 if them else 1)
        self.fc2.weight.zero_()
        self.fc2.weight[:, :trunk] = sd["fc2.weight"][:, :trunk]
        src_cols = space_columns(mask)
        for j, c in enumerate(space_columns(self.space_mask)):
            if c in src_cols:
                self.fc2.weight[:, trunk + j] = sd["fc2.weight"][:, trunk + src_cols.index(c)]
                if self.direct is not None and "direct" in sd:
                    self.direct[:, j] = sd["direct"][:, src_cols.index(c)]


def config_of(sd):
    """(k, them, l1, l2, l3, space_mask) of a NetPersp state dict (direct path: "direct" in sd;
    quantization-aware: sd["qat_t"])."""
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    k, l3, l2 = sd["w3"].shape
    if "square_t" in sd and int(sd["square_t"]):
        l2 //= 2
    l1 = sd["fc1.weight"].shape[0] // (int(sd["fc1_buckets_t"]) if "fc1_buckets_t" in sd else 1)
    if "space_cols_t" in sd:
        mask = sum(1 << int(c) for c in sd["space_cols_t"])
    else:
        mask = int(sd["space_mask_t"]) if "space_mask_t" in sd else 0
    n_space = len(space_columns(mask))
    per_view = l1 // 2 if "pairwise_t" in sd and int(sd["pairwise_t"]) else l1
    them = sd["fc2.weight"].shape[1] - n_space == 2 * per_view
    return k, them, l1, l2, l3, mask


def load_persp(path, map_location="cpu"):
    sd = torch.load(path, map_location=map_location)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    sd = {(k[7:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    k, them, l1, l2, l3, mask = config_of(sd)
    net = NetPersp(k, them, l1, l2, l3, mask, direct="direct" in sd,
                   qat=bool(sd["qat_t"]) if "qat_t" in sd else False,
                   fc1_buckets=int(sd["fc1_buckets_t"]) if "fc1_buckets_t" in sd else 1,
                   square=bool(sd["square_t"]) if "square_t" in sd else False,
                   fc1_factor=bool(sd["fc1_factor_t"]) if "fc1_factor_t" in sd else False,
                   pairwise=bool(sd["pairwise_t"]) if "pairwise_t" in sd else False,
                   threats=bool(sd["threats_t"]) if "threats_t" in sd else False)
    # networks saved before step 2 / before the ablation / before step 3 lack these buffers: take the new network's
    sd.setdefault("space_mask_t", net.space_mask_t)
    sd.setdefault("space_cols_t", net.space_cols_t)
    sd.setdefault("qat_t", net.qat_t)
    sd.setdefault("fc1_buckets_t", net.fc1_buckets_t)
    sd.setdefault("square_t", net.square_t)
    sd.setdefault("fc1_factor_t", net.fc1_factor_t)
    sd.setdefault("pairwise_t", net.pairwise_t)
    sd.setdefault("threats_t", net.threats_t)
    net.load_state_dict(sd)
    return net
