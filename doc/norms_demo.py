"""
norms_demo.py: the two failures of batch norm shown in section 5 of doc/final_mcts.html,
on 1024 made-up positions, and the same tests with layer norm. A few seconds on the CPU.

    ~/env/bin/python doc/norms_demo.py
"""
import torch
import torch.nn as nn

torch.manual_seed(1)
C = 256                                          # channels, one cell per position to keep it small
x = 20 * torch.randn(1024, C)                    # the numbers of 1024 ordinary positions
mad = x.clone()
mad[0] = 1e6 * torch.randn(C)                    # position 0 goes mad: numbers 50,000 times larger

bn, ln = nn.BatchNorm1d(C), nn.LayerNorm(C)      # 1d: the same formula as BatchNorm2d, without the board
others = slice(1, None)                          # the 1023 ordinary positions


def spread(y):
    """How different the 1023 ordinary positions still are from one another (1 = as they should be)."""
    return y[others].std(0).mean().item()


# ── 1. Training mode: one position against the 1023 others ──────────────────
for name, norm in (("batch norm", bn), ("layer norm", ln)):
    norm.train()
    a, b = norm(x), norm(mad)
    print(f"{name}: spread of the others {spread(a):.4f}, with the mad position {spread(b):.4f}; "
          f"largest change {(a - b)[others].abs().max().item():.4f}")

# ── 2. Play mode: the running variance remembers the mad batch ──────────────
bn = nn.BatchNorm1d(C)
for _ in range(100):                             # 100 ordinary batches: the running variance settles at 20² = 400
    bn(20 * torch.randn(1024, C))
print(f"running variance after 100 ordinary batches: {bn.running_var.mean().item():.0f}")
bn(mad)                                          # one mad batch
print(f"after one mad batch: {bn.running_var.mean().item():.3g}")
n = 0
while bn.running_var.mean() > 440:               # ordinary batches until it is back within 10 %
    bn(20 * torch.randn(1024, C))
    n += 1
print(f"ordinary batches needed to come back within 10 %: {n}")

mad[0] = 1e20                                    # its square does not fit in a 32-bit number
bn(mad)
for _ in range(10_000):
    bn(x)
print(f"after one batch whose variance overflows, then 10,000 ordinary batches: {bn.running_var.mean().item()}")
print(f"numbers that layer norm remembers from one batch to the next: {len(list(ln.buffers()))}")
