#!/usr/bin/env python3
"""Run every candidate on this device and store paired, per-example outputs.

Runs on the edge board itself (protocol P1: the reference is evaluated on the
target hardware). Needs only numpy and the edgeethics package.

Writes to --out:
    host.json         platform, CPU, memory, library versions, energy source
    timing.json       per-candidate single-sample latency and batch throughput,
                      and net package energy per inference where RAPL is readable
    select.npz, confirm.npz
                      y, g and, for every candidate c: pred_c, proba_c, rho_c
                      (Spearman agreement with the reference's attributions),
                      faith1_c, faith3_c (top-1 / top-3 comprehensiveness indicators)

Usage:  python3 -I scripts/run_device.py --label NAME --out results/NAME [--record-hostname]
"""
from __future__ import annotations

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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from edgeethics import model as M  # noqa: E402
from edgeethics.metrics import comprehensiveness_faithful, spearman_rows  # noqa: E402

RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
FAITH_TAU = 0.05


def cpu_model() -> str:
    """'model name' on x86; on ARM boards the 'Model' (board) and 'Hardware' (SoC) lines."""
    found = {}
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, val = (s.strip() for s in line.split(":", 1))
                if key == "model name" and "model name" not in found:
                    found["model name"] = val
                elif key in ("Model", "Hardware") and key not in found:
                    found[key] = val
    except OSError:
        pass
    for key in ("model name", "Model", "Hardware"):
        if key in found:
            return found[key]
    return platform.processor() or "unknown"


def mem_total_gib() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 / 1024, 2)
    except OSError:
        pass
    return float("nan")


def read_rapl():
    try:
        with open(RAPL) as fh:
            return int(fh.read().strip())
    except OSError:
        return None


def host_info(label: str, record_hostname: bool) -> dict:
    info = {
        "label": label,
        "hostname": socket.gethostname() if record_hostname else None,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "mem_total_gib": mem_total_gib(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "kernel": platform.release(),
        "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "energy_source": "rapl-package" if read_rapl() is not None else "none",
    }
    return info


def time_candidate(params: dict, X: np.ndarray, n: int, idle_w: float | None):
    rows = X[:n]
    for i in range(min(20, n)):                          # warm-up
        M.predict_proba(params, rows[i:i + 1])
    lat = []
    e0 = read_rapl()
    t0 = time.perf_counter()
    for i in range(n):
        s = time.perf_counter_ns()
        M.predict_proba(params, rows[i:i + 1])
        lat.append(time.perf_counter_ns() - s)
    t_loop = time.perf_counter() - t0
    e1 = read_rapl()
    energy_j = None
    if e0 is not None and e1 is not None and e1 >= e0 and idle_w is not None:
        active_j = (e1 - e0) * 1e-6 - idle_w * t_loop
        energy_j = active_j / n
    batch = []
    for _ in range(5):
        s = time.perf_counter()
        M.predict_proba(params, X)
        batch.append(time.perf_counter() - s)
    return {
        "n_single": n,
        "latency_ms_median": statistics.median(lat) / 1e6,
        "latency_ms_p95": float(np.percentile(lat, 95)) / 1e6,
        "latency_ms_p99": float(np.percentile(lat, 99)) / 1e6,
        "latency_ms_iqr": (np.percentile(lat, 75) - np.percentile(lat, 25)) / 1e6,
        "batch_rows": int(X.shape[0]),
        "batch_ms_per_row_median": statistics.median(batch) * 1e3 / X.shape[0],
        "energy_j_per_inference": energy_j,
    }


def idle_power(seconds: float = 3.0):
    e0, t0 = read_rapl(), time.perf_counter()
    if e0 is None:
        return None
    time.sleep(seconds)
    e1, t1 = read_rapl(), time.perf_counter()
    if e1 is None or e1 < e0:
        return None
    return (e1 - e0) * 1e-6 / (t1 - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cache", "adult.npz"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--latency-n", type=int, default=500)
    ap.add_argument("--record-hostname", action="store_true")
    ap.add_argument("--task", default="adult", help="stored in host.json so that the "
                    "diagnostics script knows which task the run belongs to")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.models, "manifest.json")) as fh:
        names = list(json.load(fh).keys())
    cands = {n: M.load_candidate(os.path.join(args.models, f"{n}.npz")) for n in names}
    ref = cands["ref"]
    data = np.load(args.data)

    info = host_info(args.label, args.record_hostname)
    info["task"] = args.task
    idle_w = idle_power() if info["energy_source"] != "none" else None
    info["idle_package_power_w"] = idle_w
    with open(os.path.join(args.out, "host.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    timing = {}
    X_c = data["X_confirm"]
    for n in names:
        timing[n] = time_candidate(cands[n], X_c, args.latency_n, idle_w)
        print(f"{n:14s} latency {timing[n]['latency_ms_median']:.4f} ms  "
              f"batch {timing[n]['batch_ms_per_row_median']:.5f} ms/row", flush=True)
    with open(os.path.join(args.out, "timing.json"), "w") as fh:
        json.dump(timing, fh, indent=2)

    for split in ("select", "confirm"):
        X, y, g = data[f"X_{split}"], data[f"y_{split}"], data[f"g_{split}"]
        arrays = {"y": y, "g": g}
        attr_ref = M.gradxinput(ref, X)
        for n in names:
            attr = attr_ref if n == "ref" else M.gradxinput(cands[n], X)
            proba = M.predict_proba(cands[n], X).astype(np.float32)
            arrays[f"pred_{n}"] = (proba >= 0.5).astype(np.uint8)
            arrays[f"proba_{n}"] = proba
            arrays[f"rho_{n}"] = spearman_rows(attr, attr_ref).astype(np.float32)
            arrays[f"faith1_{n}"] = comprehensiveness_faithful(cands[n], X, attr, 1, FAITH_TAU)
            arrays[f"faith3_{n}"] = comprehensiveness_faithful(cands[n], X, attr, 3, FAITH_TAU)
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), **arrays)
        print(f"wrote {split}.npz ({X.shape[0]} rows, {len(names)} candidates)", flush=True)


if __name__ == "__main__":
    main()
