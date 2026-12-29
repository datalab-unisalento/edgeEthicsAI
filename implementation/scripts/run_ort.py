#!/usr/bin/env python3
"""Run the pilot candidates on a board with ONNX Runtime (a real int8 runtime).

Predictions and probabilities come from ONNX Runtime: float32 graphs for ref,
prune50, prune80 and int8 QDQ graphs (int8 weights, uint8 activations) for int8
and prune80_int8. Single-sample latency and batch throughput are timed with the
same protocol as run_device.py. int4 is not run here (no ONNX Runtime path).

Explanation indicators (rho, faithfulness) are not produced by ONNX Runtime
(no gradients). They are copied from the numpy run on the same board
(--numpy-run), which uses the candidate weights; this is stated in the paper.

Writes to --out: host.json, timing.json, select.npz, confirm.npz in the layout
of run_device.py, so scripts/evaluate.py reads it unchanged.

Usage: python3 -I scripts/run_ort.py --label NAME --numpy-run results/NAME --out results/NAME-ort
"""
import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time
from datetime import datetime, timezone

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from run_device import cpu_model, mem_total_gib  # noqa: E402

NAMES = ["ref", "prune50", "prune80", "int8", "prune80_int8"]


def session(path: str):
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def model_path(onnx_dir: str, name: str) -> str:
    qdq = os.path.join(onnx_dir, f"{name}_qdq.onnx")
    return qdq if os.path.exists(qdq) else os.path.join(onnx_dir, f"{name}.onnx")


def run(sess, X: np.ndarray) -> np.ndarray:
    return sess.run(["proba"], {"X": X})[0].ravel().astype(np.float32)


def time_session(sess, X: np.ndarray, n: int):
    rows = X[:n]
    for i in range(min(20, n)):
        run(sess, rows[i:i + 1])
    lat = []
    for i in range(n):
        s = time.perf_counter_ns()
        run(sess, rows[i:i + 1])
        lat.append(time.perf_counter_ns() - s)
    batch = []
    for _ in range(5):
        s = time.perf_counter()
        run(sess, X)
        batch.append(time.perf_counter() - s)
    return {
        "n_single": n,
        "latency_ms_median": statistics.median(lat) / 1e6,
        "latency_ms_p95": float(np.percentile(lat, 95)) / 1e6,
        "latency_ms_p99": float(np.percentile(lat, 99)) / 1e6,
        "latency_ms_iqr": (np.percentile(lat, 75) - np.percentile(lat, 25)) / 1e6,
        "batch_rows": int(X.shape[0]),
        "batch_ms_per_row_median": statistics.median(batch) * 1e3 / X.shape[0],
        "energy_j_per_inference": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--onnx", default=os.path.join(ROOT, "models", "onnx"))
    ap.add_argument("--manifest", default=os.path.join(ROOT, "models", "manifest.json"))
    ap.add_argument("--numpy-run", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cache", "adult.npz"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--latency-n", type=int, default=500)
    ap.add_argument("--record-hostname", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(args.manifest) as fh:
        manifest = json.load(fh)
    names = [n for n in NAMES if n in manifest]
    sessions = {n: session(model_path(args.onnx, n)) for n in names}
    files = {n: os.path.basename(model_path(args.onnx, n)) for n in names}
    data = np.load(args.data)

    info = {
        "label": args.label,
        "hostname": socket.gethostname() if args.record_hostname else None,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "mem_total_gib": mem_total_gib(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "runtime": f"onnxruntime {ort.__version__}",
        "providers": ort.get_available_providers(),
        "kernel": platform.release(),
        "models": files,
        "int8_scheme": "QDQ: int8 weights (symmetric, per tensor), uint8 activations (asymmetric), calibrated on select split",
        "explanations_from": os.path.abspath(args.numpy_run),
        "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "energy_source": "none",
        "idle_package_power_w": None,
    }
    with open(os.path.join(args.out, "host.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    timing = {}
    for n in names:
        timing[n] = time_session(sessions[n], data["X_confirm"], args.latency_n)
        print(f"{n:14s} ort latency {timing[n]['latency_ms_median']:.4f} ms  "
              f"batch {timing[n]['batch_ms_per_row_median']:.5f} ms/row", flush=True)
    with open(os.path.join(args.out, "timing.json"), "w") as fh:
        json.dump(timing, fh, indent=2)

    for split in ("select", "confirm"):
        X, y, g = data[f"X_{split}"].astype(np.float32), data[f"y_{split}"], data[f"g_{split}"]
        numpy_z = np.load(os.path.join(args.numpy_run, f"{split}.npz"))
        arrays = {"y": y, "g": g}
        for n in names:
            proba = run(sessions[n], X)
            arrays[f"proba_{n}"] = proba
            arrays[f"pred_{n}"] = (proba >= 0.5).astype(np.uint8)
            arrays[f"rho_{n}"] = numpy_z[f"rho_{n}"]
            arrays[f"faith1_{n}"] = numpy_z[f"faith1_{n}"]
            arrays[f"faith3_{n}"] = numpy_z[f"faith3_{n}"]
        arrays["faith1_ref"] = numpy_z["faith1_ref"]
        arrays["faith3_ref"] = numpy_z["faith3_ref"]
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), **arrays)
        print(f"wrote {split}.npz ({X.shape[0]} rows, {len(names)} candidates)", flush=True)


if __name__ == "__main__":
    main()
