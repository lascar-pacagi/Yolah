"""
resnet_filters.py: the filters of a ResNet's first layer, for the board of the application's
courses that shows them (lab_filters, app/yolah_app.cpp).

    python3 nnue/resnet_filters.py <network.bin | network.ts> ...

writes app/assets/courses/<network>.filters.bin. To run again when a network changes: the
application looks for the file named after the network that the AI plays with.

The network is the .bin or the .ts written by resnet_export.py. The file (little-endian):
char[8] "YOLAHFLT", uint32 C, then float32 weights [C][9][4] and biases [C], in the layout of
the .bin: batch normalisation folded, (filter, tap, plane) with tap = 3 * row + column.
"""
import os
import struct
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "assets", "courses")


def from_bin(path):
    with open(path, "rb") as f:
        if f.read(8) != b"YOLAHRSN":
            sys.exit(f"{path}: not a file of resnet_export.py")
        _, planes, c, _, _, _ = struct.unpack("<6I", f.read(24))
        w = np.frombuffer(f.read(c * 9 * planes * 4), "<f4").reshape(c, 9, planes)
        return w, np.frombuffer(f.read(c * 4), "<f4")


def from_torchscript(path):
    import torch
    sd = {k: v.float().numpy() for k, v in torch.jit.load(path, map_location="cpu").state_dict().items() if k.startswith("input_conv.")}
    s = sd["input_conv.1.weight"] / np.sqrt(sd["input_conv.1.running_var"] + 1e-5)
    w = sd["input_conv.0.weight"] * s[:, None, None, None]
    return w.transpose(0, 2, 3, 1).reshape(len(s), 9, -1), sd["input_conv.1.bias"] - s * sd["input_conv.1.running_mean"]


for path in sys.argv[1:]:
    w, b = (from_bin if path.endswith(".bin") else from_torchscript)(path)
    out = os.path.join(OUT, os.path.splitext(os.path.basename(path))[0] + ".filters.bin")
    with open(out, "wb") as f:
        f.write(b"YOLAHFLT" + struct.pack("<I", len(w)) + w.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    print(out, w.shape)
