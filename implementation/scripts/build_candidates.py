#!/usr/bin/env python3
"""Train the reference model and build the candidate set (paper L2).

Candidates (all derived from the same reference, fixed seed):
    ref           float32 reference, hidden 64
    prune50       50% unstructured magnitude pruning
    prune80       80% unstructured magnitude pruning
    int8          per-tensor symmetric int8 post-training quantization
    int4          per-tensor symmetric int4 post-training quantization
    prune80_int8  80% pruning, then int8

Writes models/<name>.npz and models/manifest.json (tracked; small).
Usage:  python3 -I scripts/build_candidates.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from edgeethics import model as M  # noqa: E402

DATA = os.path.join(ROOT, "data", "cache", "adult.npz")
OUT = os.path.join(ROOT, "models")
SEED = 0


def build(data_path=DATA, out_dir=OUT, hidden=64, epochs=30, lr=1e-2):
    d = np.load(data_path)
    os.makedirs(out_dir, exist_ok=True)
    ref = M.train(d["X_train"], d["y_train"], hidden=hidden, epochs=epochs, lr=lr, seed=SEED)
    specs = {
        "ref": (ref, None, None),
        "prune50": (M.prune(ref, 0.5), None, 0.5),
        "prune80": (M.prune(ref, 0.8), None, 0.8),
        "int8": (ref, 8, None),
        "int4": (ref, 4, None),
        "prune80_int8": (M.prune(ref, 0.8), 8, 0.8),
    }
    manifest = {}
    for name, (params, bits, sparsity) in specs.items():
        if bits is None:
            arrays = {k: v for k, v in params.items()}
        else:
            arrays = M.quantize(params, bits)
            # the runtime uses the dequantized weights, so use those to report accuracy
            params = M.dequantize(arrays)
        path = os.path.join(out_dir, f"{name}.npz")
        M.save_candidate(path, arrays)
        acc = {}
        for split in ("select", "confirm"):
            p = M.predict(params, d[f"X_{split}"])
            acc[split] = float(np.mean(p == d[f"y_{split}"]))
        manifest[name] = {
            "bits": bits or 32,
            "sparsity_target": sparsity or 0.0,
            "nonzero_fraction": round(M.nonzero_fraction(params), 4),
            "file_bytes": os.path.getsize(path),
            "accuracy_select": round(acc["select"], 4),
            "accuracy_confirm": round(acc["confirm"], 4),
        }
        print(name, manifest[name])
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    args = ap.parse_args()
    build(args.data, args.out, args.hidden, args.epochs, args.lr)
