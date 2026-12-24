#!/usr/bin/env python3
"""The weights of the guided slides (guide.inc), from the moves of `deck imitate`.

    ./deck imitate --depth 4 --n 160 --seed 5000 --dump imit.txt
    python3 cluster/fit_guide.py imit.txt > guide.inc      (needs numpy)

One softmax regression per phase: the probability of the move played among the legal slides.
One position in five is kept aside to check it."""
import sys

import numpy as np

pos = []
for block in open(sys.argv[1]).read().split("\n\n"):
    lines = block.strip().split("\n")
    if len(lines) > 2:
        ph, c = map(int, lines[0].split())
        if c >= 0:
            pos.append((ph, c, np.array([l.split() for l in lines[1:]], dtype=np.float32)))
print(f"// Fitted by cluster/fit_guide.py on {len(pos)} positions of the alpha-beta with the network.")
print("const float GUIDE[4][NF] = {")
for ph in range(4):
    sel = [(c, X) for p, c, X in pos if p == ph]
    test, train = sel[::5], [x for i, x in enumerate(sel) if i % 5]
    scale = np.concatenate([X for _, X in train]).std(0) + 1e-6

    def flat(d):
        X = np.concatenate([x for _, x in d]) / scale
        n = np.array([len(x) for _, x in d])
        s = np.concatenate([[0], np.cumsum(n)[:-1]])
        return X, n, s, s + np.array([c for c, _ in d])

    def prob(w, X, n, s):
        z = X @ w
        z -= np.repeat(np.maximum.reduceat(z, s), n)
        e = np.exp(z)
        return e / np.repeat(np.add.reduceat(e, s), n)

    X, n, s, ch = flat(train)
    w = np.zeros(X.shape[1])
    m = v = 0
    for t in range(1, 1501):
        g = (X[ch].sum(0) - (X * prob(w, X, n, s)[:, None]).sum(0)) / len(n) - 1e-3 * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w += 0.02 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-9)
    X, n, s, ch = flat(test)
    p = prob(w, X, n, s)
    top = np.mean([p[c] >= p[a:a + k].max() for a, k, c in zip(s, n, ch)])
    print("    {" + ", ".join(f"{x:.4f}f" for x in w / scale) + "},"
          f"   // {len(test)} positions apart: the move played has probability {np.exp(np.log(p[ch]).mean()):.3f} "
          f"(uniform {np.exp(-np.log(n).mean()):.3f}), first {100 * top:.0f} %")
print("};")
