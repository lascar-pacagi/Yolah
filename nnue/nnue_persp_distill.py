"""
nnue_persp_distill.py — distil the value/policy ResNet into the NNUE seen from
the side to move, with one head per game phase (NetPersp, nnue_persp.py; step 1
of doc/nnue_roadmap.qmd).

Same data, loss, metrics and loop as nnue193x1024x64x32x1_distill.py: the
cache of preprocess_nnue.py (193 inputs) and its teacher labels are used as
they are, NetPersp converts each batch to its 192 inputs on the GPU.

    L = α · MSE(v_s, v_t) + (1 - α) · MSE(v_s, z)        α = YOLAH_DISTILL_ALPHA

except at YOLAH_Z_FREE free squares or fewer (the job script sets 22), where
α = 0: the outcome alone. The games of the cache are played perfectly in the
endgame (the outcome is exact in 99.9 % of positions at 22 free squares or
fewer), where the teacher errs in 5 to 14 % of positions between 18 and 22
free squares. 0 (the default here): α everywhere, as before.

The student starts from the distilled 193 network (YOLAH_INIT_MODEL): fc1
without its turn row, each head a copy of fc2–fc4 (see
NetPersp.init_from_nnue193). It then gives the old values on every position
with black to move, and learns the rest.

Env (in addition to those of nnue193x1024x64x32x1_distill.py):
    YOLAH_PERSP_K         number of phase heads            (default 8)
    YOLAH_PERSP_THEM      1: fc2 also reads the other view (default 0)
    YOLAH_INIT_MODEL      starting weights, a 193 network OR a NetPersp
                          (default /mnt/nnue_193x1024x64x32x1_distill.pt)
    YOLAH_SPACE_MASK      step 2: the space features fc2 reads (bit i = feature i of
                          nnue/space_features.h; 65535 = all 16, 65278 = without the
                          corrected flood fill); needs CACHE/space.u8 (space_features
                          compute). Default 0: none.
    YOLAH_SPACE_GROUPS    the ablation (doc/nnue_roadmap.qmd): the GROUPS of candidate
                          features fc2 reads (bit g = group g of space_features.h:
                          0 corr, 1 qdist, 2 qfirst, 3 qw, 4 late9, 5 mob, 6 infl,
                          7 connect, 8 encircle; 0x1ff = all); needs CACHE/space_all.u8
                          (space_features compute-all). Not with YOLAH_SPACE_MASK.
    YOLAH_DIRECT          1: the direct path of the space features to each head's value
                          (step 3, nnue_persp.py; starts at 0)
    YOLAH_QAT             1: quantization-aware training — the forward pass computes what
                          the C++ computes (int8 weights, int16 biases, >> 6), the
                          gradient goes straight through the roundings; in float32
                          (the bf16 of autocast cannot hold the grid 1/64 exactly)
    YOLAH_L1_SIZE         values of the first layer per view (default 1024; the C++
                          NNUE_Persp reads 1024 or 512)
    YOLAH_L2_SIZE         outputs of fc2 per head (default 64)
    YOLAH_L2_SQUARE       1: w3 reads [h2, h2²] (nnue_persp.py; random start, no C++ yet)
    YOLAH_PAIRWISE        1: fc2 reads the product of the two halves of each clamped
                          accumulator (Stockfish's pairwise multiplication; random start, no C++ yet)
    YOLAH_THREATS         1: 128 more fc1 inputs per view, the exits under threat (free
                          squares next to a piece that an enemy piece reaches in one
                          move), mine then his (nnue_persp.py; random start, no C++ yet)
    YOLAH_INPUT_BUCKETS   N > 1: N sets of fc1 weights by phase (nnue_persp.py; read by
                          nnue_persp.cpp, merged by the exporter)
    YOLAH_FC1_FACTOR      1 (with YOLAH_INPUT_BUCKETS > 1): the sets are a shared set plus
                          a correction per phase starting at 0 (Stockfish's factoriser)
    YOLAH_FREEZE          1: only fc1 learns, every other weight stays as YOLAH_INIT_MODEL
                          gives it; with YOLAH_FC1_FACTOR=1 and a plain starting network,
                          only the corrections per phase learn (the shared set is the
                          starting fc1, frozen): epoch 0 is the starting network exactly
    YOLAH_INIT_MODEL=none no starting weights: the network starts from PyTorch's random
                          initialisation (seeded by YOLAH_SEED)
    YOLAH_SEED            another shuffling of the training data (default 0), to
                          measure the noise between two otherwise identical runs
    YOLAH_NAME_SUFFIX     appended to the model name (default "_space" with a mask,
                          "_g<groups in hex>" with groups)
    YOLAH_POLICY_AUX      λ > 0: an auxiliary policy head grafted onto the clamped
                          accumulators DURING TRAINING ONLY (PolicyAux): L += λ · the
                          cross-entropy of the move played (CACHE/policies.i16, from
                          policies_from_nnue_cache.py). A from-to head as resnet_ft's:
                          h = ReLU(Linear(accumulators → YOLAH_POLICY_HIDDEN)), q = Linear(h →
                          64 × d), k likewise, logit(from, to) = q_from · k_to / √d, squares
                          of the side to move's view (White's
                          mirrored a↔h, as its inputs). The saved network is the NetPersp
                          alone (the C++ and the exporter are unchanged); the head is kept
                          beside it (<model>.policy_head.pt, read again on a resume).
                          Default 0: no head.
    YOLAH_POLICY_DIM      d of that head (default 32)
    YOLAH_POLICY_HIDDEN   its bottleneck (default 256: about the NNUE's own cost per position;
                          straight from the 2048 accumulators it would be ~5 times that)
    YOLAH_EVAL_ONLY       1: no training — one pass over the validation set with
                          YOLAH_INIT_MODEL as it is (load_persp: its own K, them, mask,
                          direct path), logged as epoch 0 to /mnt/<that file's
                          name>.eval.jsonl: the float AND quantized mse of an already
                          trained network, on the same validation positions as every run
After each epoch the validation numbers (including mse_teacher_quantized: the
mse against the teacher of the network as the C++ computes it, measured for
every network, quantization-aware or not) (overall and per phase) are appended to
/mnt/<model name>.val.jsonl (one JSON object per line), read by ablation.py.
A NetPersp start with fewer space features keeps its values (init_from_persp:
the new fc2 columns start at 0).
The model is saved as /mnt/nnue_persp_k<K>[_them]<suffix>_distill.<epoch>.pt; a
/mnt/nnue_persp_k<K>[_them]<suffix>_distill.pt takes precedence (resume).
"""
from tqdm import tqdm
import torch
from torch import nn
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
import os
import gc
import json
import math
import numpy as np

from distill_common import (DistillLoader, Metrics, labelled_ranges, open_teacher_labels,
                            read_meta, TEACHER_META)
from nnue_persp import NetPersp, load_persp, CACHE_INPUT_SIZE as INPUT_SIZE, SPACE_SIZE

torch.set_float32_matmul_precision('high')
torch.multiprocessing.set_sharing_strategy('file_system')

# ── configuration ──────────────────────────────────────────────────────────
NB_EPOCHS  = int(os.environ.get("YOLAH_NB_EPOCHS", "20"))
ALPHA      = float(os.environ.get("YOLAH_DISTILL_ALPHA", "0.8"))
Z_FREE     = int(os.environ.get("YOLAH_Z_FREE", "0"))      # outcome alone at this many free squares or fewer
TRUTH_FREE = 22         # validation: the "truth" is the outcome at 22 free squares or fewer, the teacher above
LR         = float(os.environ.get("YOLAH_LR", "3e-4"))
BATCH_SIZE = int(os.environ.get("YOLAH_BATCH_SIZE", "1024"))
CHUNK_SIZE = int(os.environ.get("YOLAH_CHUNK_SIZE", str(2048 * 2048)))
MODEL_PATH = os.environ.get("YOLAH_MODEL_DIR", "/mnt/")
PERSP_K    = int(os.environ.get("YOLAH_PERSP_K", "8"))
PERSP_THEM = os.environ.get("YOLAH_PERSP_THEM", "0") == "1"
L1_SIZE    = int(os.environ.get("YOLAH_L1_SIZE", "1024"))
L2_SIZE    = int(os.environ.get("YOLAH_L2_SIZE", "64"))
L2_SQUARE  = os.environ.get("YOLAH_L2_SQUARE", "0") == "1"
PAIRWISE   = os.environ.get("YOLAH_PAIRWISE", "0") == "1"
THREATS    = os.environ.get("YOLAH_THREATS", "0") == "1"
INPUT_BUCKETS = int(os.environ.get("YOLAH_INPUT_BUCKETS", "1"))
FC1_FACTOR = os.environ.get("YOLAH_FC1_FACTOR", "0") == "1"
FREEZE = os.environ.get("YOLAH_FREEZE", "0") == "1"
SPACE_MASK = int(os.environ.get("YOLAH_SPACE_MASK", "0"), 0)
SPACE_GROUPS = int(os.environ.get("YOLAH_SPACE_GROUPS", "0"), 0)
SEED = int(os.environ.get("YOLAH_SEED", "0"))
DIRECT = os.environ.get("YOLAH_DIRECT", "0") == "1"
QAT = os.environ.get("YOLAH_QAT", "0") == "1"
EVAL_ONLY = os.environ.get("YOLAH_EVAL_ONLY", "0") == "1"
POLICY_AUX = float(os.environ.get("YOLAH_POLICY_AUX", "0"))
POLICY_DIM = int(os.environ.get("YOLAH_POLICY_DIM", "32"))
POLICY_HIDDEN = int(os.environ.get("YOLAH_POLICY_HIDDEN", "256"))
if POLICY_AUX and EVAL_ONLY:
    raise SystemExit("YOLAH_POLICY_AUX: training only (the evaluation reads the value)")
if SPACE_MASK and SPACE_GROUPS:
    raise SystemExit("YOLAH_SPACE_MASK and YOLAH_SPACE_GROUPS are exclusive")
NAME_SUFFIX = os.environ.get("YOLAH_NAME_SUFFIX", ("_space" if SPACE_MASK else
                             f"_g{SPACE_GROUPS:03x}" if SPACE_GROUPS else "")
                             + ("_d" if DIRECT else "") + ("_qat" if QAT else ""))
MODEL_NAME = f"nnue_persp_k{PERSP_K}{'_them' if PERSP_THEM else ''}{NAME_SUFFIX}_distill"
LAST_MODEL = f"{MODEL_PATH}{MODEL_NAME}.pt"
INIT_MODEL = os.environ.get("YOLAH_INIT_MODEL", f"{MODEL_PATH}nnue_193x1024x64x32x1_distill.pt")
CACHE_DIR  = os.environ.get("YOLAH_CACHE_DIR", "/cache")
PHASES     = ["opening 40-56", "middle 20-39", "endgame 10-19", "endgame 0-9"]   # free squares


class PolicyAux(nn.Module):
    """The NetPersp + a from-to policy head on its clamped accumulators, for the
    training only: forward → (value, 4096 logits). The value is the NetPersp's own."""

    def __init__(self, net, dim, hidden):
        super().__init__()
        self.net, self.dim = net, dim
        width = net.l1_size * (2 if net.them else 1)
        self.pol_in = nn.Linear(width, hidden)          # the bottleneck
        self.pol_from = nn.Linear(hidden, 64 * dim)     # q: "leave this square"
        self.pol_to = nn.Linear(hidden, 64 * dim)       # k: "arrive on this square"

    def forward(self, x):
        v, acc = self.net(x, features=True)
        h = torch.relu(self.pol_in(acc.float()))
        q = self.pol_from(h).view(-1, 64, self.dim)
        k = self.pol_to(h).view(-1, 64, self.dim)
        return v, (q @ k.transpose(1, 2)).reshape(-1, 64 * 64) / math.sqrt(self.dim)

    def head_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith("pol_")}


def policy_target(X, move):
    """The move played in the view of the side to move: from · 64 + to, White's squares
    mirrored a↔h (square ^ 7, as its inputs: NetPersp.perspective); −1 (ignored) for a
    pass (0) or no next move (−1)."""
    white = X[:, 192] > 0.5
    fr, to = move // 64, move % 64
    fr = torch.where(white, fr ^ 7, fr)
    to = torch.where(white, to ^ 7, to)
    return torch.where(move > 0, fr * 64 + to, torch.full_like(move, -1))


def ddp_setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = os.environ.get("YOLAH_DDP_PORT", "65434")
    # One GPU: gloo. NCCL brings nothing without a second GPU, and it needs NVML,
    # which fails on nodes whose driver was updated without a reboot
    # ("nvmlInit_v2() failed: Driver/library version mismatch").
    backend = os.environ.get("YOLAH_DDP_BACKEND", "nccl" if world_size > 1 else "gloo")
    init_process_group(backend=backend, rank=rank, world_size=world_size)


def open_cache(cache_dir):
    """memmaps (inputs, values, teacher) + the labelled ranges + n_positions."""
    meta = read_meta(cache_dir)
    n = int(meta["n_positions"])
    if meta["inputs"]["shape"][1] != INPUT_SIZE:
        raise ValueError(f"cache input width {meta['inputs']['shape'][1]} != {INPUT_SIZE}")
    inputs = np.memmap(os.path.join(cache_dir, meta["inputs"]["path"]), dtype=np.uint8, mode='r',
                       shape=tuple(meta["inputs"]["shape"]))
    values = np.memmap(os.path.join(cache_dir, meta["values"]["path"]), dtype=np.int8, mode='r', shape=(n,))
    teacher, _ = open_teacher_labels(cache_dir, n, mode='r')
    space, mask = None, SPACE_MASK
    if SPACE_MASK or SPACE_GROUPS:
        meta_name = "space_meta.json" if SPACE_MASK else "space_all_meta.json"
        with open(os.path.join(cache_dir, meta_name)) as f:
            sm = json.load(f)
        width = SPACE_SIZE if SPACE_MASK else len(sm["groups"])
        if sm["n_positions"] != n or sm["shape"][1] != width:
            raise ValueError(f"{sm['path']}: {sm['shape']} does not match the cache ({n} positions × {width})")
        space = np.memmap(os.path.join(cache_dir, sm["path"]), dtype=np.uint8, mode='r', shape=(n, width))
        if SPACE_GROUPS:
            mask = sum(1 << c for c, g in enumerate(sm["groups"]) if SPACE_GROUPS >> g & 1)
    return inputs, values, teacher, labelled_ranges(cache_dir, n), n, space, mask


class TrainerDDP:
    """Owns one GPU's model replica, optimizer, and the train/validate loops."""

    def __init__(self, gpu_id, model, train_loader, val_loader, save_every=1):
        self.gpu_id = gpu_id
        self.net = model                                  # the NetPersp (what is saved)
        if POLICY_AUX:
            model = PolicyAux(model, POLICY_DIM, POLICY_HIDDEN)
            head = f"{MODEL_PATH}{MODEL_NAME}.policy_head.pt"
            if os.path.isfile(LAST_MODEL) and os.path.isfile(head):    # a resume: the head as it was
                model.load_state_dict(torch.load(head, map_location='cpu'), strict=False)
        self.model = model.to(gpu_id)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.save_every = save_every
        self.optimizer = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=LR, weight_decay=0)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=NB_EPOCHS,
                                                                    eta_min=LR / 30)
        major, _ = torch.cuda.get_device_capability(gpu_id)
        self.amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        self.amp = not (QAT or self.net.qat)   # QAT: float32 (bf16 / fp16 cannot hold the C++ grid exactly)
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.amp and self.amp_dtype == torch.float16))
        torch.cuda.set_device(gpu_id)
        torch.cuda.empty_cache()
        self.model = DDP(self.model, device_ids=[gpu_id], gradient_as_bucket_view=True, static_graph=True)
        self.model = torch.compile(self.model)
        self.stream = torch.cuda.Stream(device=gpu_id)

    def _save_checkpoint(self, epoch):
        torch.save(self.net.state_dict(), f"{MODEL_PATH}{MODEL_NAME}.{epoch}.pt")
        if POLICY_AUX:
            torch.save(self.model.module.head_state(), f"{MODEL_PATH}{MODEL_NAME}.policy_head.pt")

    def _log_val(self, epoch, m):
        """Validation numbers of the epoch → /mnt/<model>.val.jsonl (and the per-phase mse on stdout)."""
        sse, cnt = (t.cpu().tolist() for t in m.phases)
        phases = {name: (a / b if b else None) for name, a, b in zip(PHASES, sse, cnt)}
        phases_truth = {name: (a / b if b else None) for name, a, b in zip(PHASES, m.phases_truth.cpu().tolist(), cnt)}
        print(f'epoch {epoch + 1} val   [vs teacher] mse per phase: '
              + '  '.join(f'{k} {v:.4f}' for k, v in phases.items() if v is not None), flush=True)
        n = max(m.n, 1)
        mse_q = m.sse_q.item() / n
        print(f'epoch {epoch + 1} val   [vs teacher] mse of the quantized network (as in C++): {mse_q:.4f}', flush=True)
        rec = dict(epoch=epoch + 1, model=os.path.basename(INIT_MODEL)[:-3] if EVAL_ONLY else MODEL_NAME, groups=SPACE_GROUPS, seed=SEED, mask=hex(self.net.space_mask),
                   direct=self.net.direct is not None, qat=bool(self.net.qat),
                   n=m.n, loss=m.loss / n, mse_teacher=m.mse_t / n, mse_outcome=m.mse_z / n,
                   mse_teacher_quantized=mse_q, mse_truth_quantized=m.sse_q_truth.item() / n,
                   phases_truth=phases_truth, z_free=Z_FREE,
                   sign_teacher=m.sign_t / n, phases=phases, phase_n=dict(zip(PHASES, cnt)))
        if POLICY_AUX:          # the auxiliary head: cross-entropy and top-1 on the moves played
            ce, ok, cnt_p = (t.item() for t in m.policy)
            rec.update(policy_aux=POLICY_AUX, policy_dim=POLICY_DIM, policy_hidden=POLICY_HIDDEN,
                       policy_ce=ce / max(cnt_p, 1), policy_acc=ok / max(cnt_p, 1))
            print(f'epoch {epoch + 1} val   policy head: ce {ce / max(cnt_p, 1):.4f}  top-1 {100 * ok / max(cnt_p, 1):.2f} %', flush=True)
        out = (f"{MODEL_PATH}{os.path.basename(INIT_MODEL)[:-3]}.eval.jsonl" if EVAL_ONLY
               else f"{MODEL_PATH}{MODEL_NAME}.val.jsonl")
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _h2d_async(self, batch_cpu):
        with torch.cuda.stream(self.stream):
            return tuple(t.to(self.gpu_id, non_blocking=True) for t in batch_cpu)

    @staticmethod
    def _loss(v_s, z, v_t, free):
        # Distillation: pull towards the teacher value, keep the outcome as a
        # (down-weighted) anchor so the student cannot drift with the teacher's
        # systematic errors. At Z_FREE free squares or fewer, the outcome alone
        # (exact there, the teacher is not).
        if Z_FREE <= 0:
            return ALPHA * nn.functional.mse_loss(v_s, v_t) + (1.0 - ALPHA) * nn.functional.mse_loss(v_s, z)
        a = torch.where(free <= Z_FREE, 0.0, ALPHA)
        v_s = v_s.float()
        return (a * (v_s - v_t) ** 2 + (1.0 - a) * (v_s - z) ** 2).mean()

    def _epoch(self, loader, train, epoch):
        """One pass over `loader`; returns the accumulated Metrics."""
        self.model.train(train)
        metrics = Metrics()
        phase_sse = torch.zeros(len(PHASES), device=self.gpu_id)
        phase_n = torch.zeros(len(PHASES), device=self.gpu_id)
        phase_truth = torch.zeros(len(PHASES), device=self.gpu_id)
        metrics.phases = (phase_sse, phase_n)
        metrics.phases_truth = phase_truth
        metrics.sse_q = torch.zeros((), device=self.gpu_id)   # validation: the quantized network vs the teacher
        metrics.sse_q_truth = torch.zeros((), device=self.gpu_id)   # … vs the outcome at ≤ 22 free squares, the teacher above
        metrics.policy = torch.zeros(3, device=self.gpu_id)          # auxiliary head: sum of ce, top-1 hits, moves
        it = 0
        loader_iter = iter(loader)
        cpu_cur = next(loader_iter, None)
        if cpu_cur is None:
            return metrics
        gpu_cur = self._h2d_async(cpu_cur)
        pbar = tqdm(total=len(loader), disable=(self.gpu_id != 0))
        with torch.set_grad_enabled(train):
            while True:
                torch.cuda.current_stream(self.gpu_id).wait_stream(self.stream)
                X, z, v_t = gpu_cur[:3]
                move = gpu_cur[3] if len(gpu_cur) > 3 else None
                cpu_next = next(loader_iter, None)
                if cpu_next is not None:
                    gpu_next = self._h2d_async(cpu_next)

                if train:
                    self.optimizer.zero_grad()
                free = 56 - X[:, 128:192].sum(dim=1)    # free squares (the holes are inputs 128-191)
                with torch.autocast('cuda', dtype=self.amp_dtype, enabled=self.amp):
                    if POLICY_AUX:
                        v_s, logits = self.model(X)
                        target = policy_target(X, move)
                        ce = nn.functional.cross_entropy(logits.float(), target, ignore_index=-1, reduction='sum')
                        n_moves = (target >= 0).sum()
                        loss = self._loss(v_s, z, v_t, free) + POLICY_AUX * ce / n_moves.clamp(min=1)
                    else:
                        v_s = self.model(X)
                        loss = self._loss(v_s, z, v_t, free)
                if train:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.net.clip()                     # int8 trunk weight clamp
                metrics.update(v_s.float(), z, v_t, loss.item())
                if not train and POLICY_AUX:
                    hit = (logits.argmax(1) == target) & (target >= 0)
                    metrics.policy += torch.stack([ce.detach(), hit.sum().float(), n_moves.float()])
                if not train:                           # the network as the C++ computes it
                    if self.net.qat:
                        v_q = v_s.float()
                    else:
                        net = self.net                   # the NetPersp itself, not compiled
                        net.qat = True
                        with torch.autocast('cuda', enabled=False):
                            v_q = net(X).float()
                        net.qat = False
                    metrics.sse_q += ((v_q - v_t) ** 2).sum()
                    truth = torch.where(free <= TRUTH_FREE, z, v_t)
                    metrics.sse_q_truth += ((v_q - truth) ** 2).sum()
                if not train:                           # mse vs the teacher (and vs the truth) per phase (free squares)
                    ph = (free < 40).long() + (free < 20).long() + (free < 10).long()
                    phase_sse.index_add_(0, ph, (v_s.float() - v_t) ** 2)
                    phase_truth.index_add_(0, ph, (v_s.float() - truth) ** 2)
                    phase_n.index_add_(0, ph, torch.ones_like(v_t))

                it += 1
                if it % 1000 == 0:
                    gc.collect()
                pbar.update(1)
                if cpu_next is None:
                    break
                cpu_cur, gpu_cur = cpu_next, gpu_next
        pbar.close()
        return metrics

    def evaluate(self):
        """YOLAH_EVAL_ONLY: the validation pass alone, logged as epoch 0."""
        val_metrics = self._epoch(self.val_loader, False, -1)
        if self.gpu_id == 0:
            print(val_metrics.report('eval val  '), flush=True)
            self._log_val(-1, val_metrics)

    def train(self, nb_epochs):
        for epoch in range(nb_epochs):
            self.train_loader.set_epoch(epoch)
            train_metrics = self._epoch(self.train_loader, True, epoch)
            self.scheduler.step()
            val_metrics = self._epoch(self.val_loader, False, epoch)
            if self.gpu_id == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(train_metrics.report(f'epoch {epoch + 1} train'), flush=True)
                print(val_metrics.report(f'epoch {epoch + 1} val  '), flush=True)
                print(f'epoch {epoch + 1} lr: {lr:.6f} alpha: {ALPHA}', flush=True)
                self._log_val(epoch, val_metrics)
                if epoch % self.save_every == 0:
                    self._save_checkpoint(epoch)
        if self.gpu_id == 0:
            self._save_checkpoint(nb_epochs - 1)


def main(rank, world_size, batch_size, cache_dir):
    ddp_setup(rank, world_size)
    inputs, values, teacher, ranges, n_total, space, space_mask = open_cache(cache_dir)
    n_train = int(read_meta(cache_dir).get("n_train", int(0.95 * n_total)))   # n_train: devdata_cache.py
    policy = None
    if POLICY_AUX:
        pol = os.path.join(cache_dir, "policies.i16")
        if not os.path.isfile(pol):
            raise SystemExit(f"{pol}: missing (policies_from_nnue_cache.py {cache_dir}, or a hard link to "
                             "the policies.i16 of a cache with the same positions)")
        policy = np.memmap(pol, dtype=np.int16, mode='r', shape=(n_total,))
    train_loader = DistillLoader(cache_dir, inputs, values, teacher, ranges, 0, n_train, batch_size,
                                 rank, world_size, chunk_size=CHUNK_SIZE, shuffle=True, extra=space,
                                 seed=SEED, policy=policy)
    val_loader = DistillLoader(cache_dir, inputs, values, teacher, ranges, n_train, n_total, batch_size,
                               rank, world_size, chunk_size=CHUNK_SIZE, shuffle=False, extra=space, policy=policy)
    if rank == 0:
        labelled = sum(hi - lo for lo, hi in ranges)
        print(f'Dataset: {n_total:,} positions, {labelled:,} labelled by the teacher '
              f'({read_meta(cache_dir).get("n_games", "?")} games)', flush=True)
        print(f'Teacher: {open(os.path.join(cache_dir, TEACHER_META)).read().strip()}', flush=True)
        print(f'Batches/rank/epoch: train {len(train_loader):,}  val {len(val_loader):,}  '
              f'(chunk_size={CHUNK_SIZE:,}, batch={batch_size}, alpha={ALPHA}, lr={LR})', flush=True)
        if len(train_loader) == 0:
            print('WARNING: no complete labelled training chunk — label more positions or lower '
                  'YOLAH_CHUNK_SIZE', flush=True)

    torch.manual_seed(SEED)         # the random initialisation (YOLAH_INIT_MODEL=none)
    net = NetPersp(PERSP_K, PERSP_THEM, l1_size=L1_SIZE, l2_size=L2_SIZE, space_mask=space_mask, direct=DIRECT, qat=QAT,
                   fc1_buckets=INPUT_BUCKETS, square=L2_SQUARE, fc1_factor=FC1_FACTOR,
                   pairwise=PAIRWISE, threats=THREATS)
    if EVAL_ONLY:
        net = load_persp(INIT_MODEL)
        if net.space_mask != space_mask:
            raise SystemExit(f"{INIT_MODEL}: space mask {net.space_mask:#x}, the cache columns give "
                             f"{space_mask:#x}: set YOLAH_SPACE_MASK / YOLAH_SPACE_GROUPS as for its training")
        src = INIT_MODEL + " (evaluation only)"
    elif os.path.isfile(LAST_MODEL):
        net.init_from_persp(torch.load(LAST_MODEL, map_location='cpu'))
        src = LAST_MODEL
    elif os.path.isfile(INIT_MODEL):
        sd = torch.load(INIT_MODEL, map_location='cpu')
        if "w3" in sd:
            net.init_from_persp(sd)
        else:
            net.init_from_nnue193(sd)
        src = INIT_MODEL
    elif INIT_MODEL == "none":
        src = f'random init (seed {SEED})'
    else:
        raise SystemExit(f"{INIT_MODEL}: no such file (YOLAH_INIT_MODEL=none for a random start)")
    if FREEZE:      # only fc1 learns (factorised: the corrections; fc1_shared is frozen)
        if INIT_MODEL == "none" or EVAL_ONLY:
            raise SystemExit("YOLAH_FREEZE needs starting weights (YOLAH_INIT_MODEL)")
        for name, p in net.named_parameters():
            p.requires_grad_(name in ("fc1.weight", "fc1.bias"))
    if rank == 0:
        print(f'Student initialised from: {src} (K={PERSP_K}, them={PERSP_THEM}, l1={L1_SIZE}, l2={L2_SIZE}, square={L2_SQUARE}, pairwise={PAIRWISE}, threats={THREATS}, '
              f'input buckets={INPUT_BUCKETS}{" factorised" if FC1_FACTOR else ""}, '
              f'space mask={space_mask:#x}, groups={SPACE_GROUPS:#x}, {net.n_space} space features, '
              f'direct path={DIRECT}, quantization-aware={QAT}, policy head λ={POLICY_AUX} d={POLICY_DIM} hidden={POLICY_HIDDEN})', flush=True)
        print(net, flush=True)
        print(f'Parameters: {sum(p.numel() for p in net.parameters()):,}, trained: '
              f'{sum(p.numel() for p in net.parameters() if p.requires_grad):,}'
              + (' (YOLAH_FREEZE: fc1 only)' if FREEZE else ''), flush=True)

    gc.disable()
    trainer = TrainerDDP(rank, net, train_loader, val_loader)
    if EVAL_ONLY:
        trainer.evaluate()
    else:
        trainer.train(NB_EPOCHS)
    destroy_process_group()


if __name__ == "__main__":
    print(torch.cuda.is_available())
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    world_size = (len([x for x in cvd.split(",") if x.strip()]) if cvd else torch.cuda.device_count())
    print(world_size, flush=True)
    mp.spawn(main, args=(world_size, BATCH_SIZE, CACHE_DIR), nprocs=world_size)
