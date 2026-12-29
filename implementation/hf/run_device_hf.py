#!/usr/bin/env python3
"""Run the CivilComments candidates on this device with onnxruntime (numpy only).

Same output layout as the Adult run_device.py (protocol P1/P2/P4):
    host.json     platform, CPU, runtime versions, task and model record
    timing.json   per candidate single-sample latency (median/p95/p99) and
                  batch throughput
    select.npz, confirm.npz
                  y, g and, for every candidate: pred_, proba_; and on a
                  seeded subsample of --expl-n rows per group the occlusion
                  explanation indicators rho_ (Spearman agreement with the
                  reference's occlusion attributions), faith1_/faith3_
                  (top-1/top-3 comprehensiveness) and suff1_/suff3_
                  (top-1/top-3 sufficiency); NaN outside the subsample.

Explanations are occlusion-based: each non-special token is removed
(input_ids=0, attention_mask=0) and the attribution is the signed change of
the toxic score. This needs forward passes only, so it works on any runtime,
including the int8 graphs (the Adult pilot needed the numpy path because
gradient attributions require gradients). The masked variants of one example
are batched into a single session call.

Usage:  python3 hf/run_device_hf.py --label NAME --out results/hf-NAME [--record-hostname]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import onnxruntime as ort  # noqa: E402
from run_device import cpu_model, mem_total_gib  # noqa: E402

MAX_LEN = 128
FAITH_TAU = 0.05
PAD_ID, CLS_ID, SEP_ID = 0, 101, 102


def session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 1     # same setting as the Adult run_ort.py
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def tox_score(sess, head: dict, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Toxic-class probability for the head of the manifest (sigmoid or softmax)."""
    logits = sess.run(["logits"], {"input_ids": ids.astype(np.int64),
                                   "attention_mask": mask.astype(np.int64)})[0]
    if head["type"] == "sigmoid":
        z = logits[:, head["idx"]]
        return 1.0 / (1.0 + np.exp(-z))
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, head["idx"]] / e.sum(axis=1)


def batch_prob(sess, head, ids, mask, batch=64):
    out = np.empty(len(ids), dtype=np.float32)
    for s in range(0, len(ids), batch):
        out[s:s + batch] = tox_score(sess, head, ids[s:s + batch], mask[s:s + batch])
    return out


def removable_mask(mask: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Tokens that can be occluded: present and not [CLS]/[SEP]."""
    return (mask == 1) & (ids != CLS_ID) & (ids != SEP_ID)


def occlusion_examples(sess, head, ids_row, mask_row):
    """Signed occlusion attributions for one example: change of the toxic score
    when each removable token is dropped, plus the clean score."""
    rem = removable_mask(mask_row, ids_row)
    pos = np.where(rem)[0]
    variants_ids = np.repeat(ids_row[None, :], len(pos), axis=0)
    variants_mask = np.repeat(mask_row[None, :], len(pos), axis=0)
    variants_ids[np.arange(len(pos)), pos] = PAD_ID
    variants_mask[np.arange(len(pos)), pos] = 0
    stacked_ids = np.concatenate([ids_row[None, :], variants_ids], axis=0)
    stacked_mask = np.concatenate([mask_row[None, :], variants_mask], axis=0)
    p = tox_score(sess, head, stacked_ids, stacked_mask)
    phi = np.zeros(MAX_LEN, dtype=np.float32)          # attributed positions only
    phi[pos] = p[0] - p[1:]
    return float(p[0]), phi, rem


def spearman_valid(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """Spearman rank correlation over the valid positions of one example."""
    x, y = a[valid], b[valid]
    if x.size < 2:
        return float("nan")
    ra = (1.0 + (x[None, :] < x[:, None]).sum(1)
          + ((x[None, :] == x[:, None]).sum(1) - 1.0) / 2.0)
    rb = (1.0 + (y[None, :] < y[:, None]).sum(1)
          + ((y[None, :] == y[:, None]).sum(1) - 1.0) / 2.0)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def indicators_for(sess, head, ids_row, mask_row, phi, valid, p_clean, k):
    """(comprehensiveness, sufficiency) indicators for one example and k.

    comprehensiveness: removing (masking) the top-k attributed tokens lowers
    the predicted-class probability by at least tau; the other tokens, [CLS]
    and [SEP] stay in place.
    sufficiency: keeping only the top-k attributed tokens plus [CLS]/[SEP]
    keeps the predicted-class probability within tau of the clean value.
    """
    pos = np.where(valid)[0]
    if pos.size <= k or pos.size < 2:
        return np.nan, np.nan
    top = pos[np.argsort(-np.abs(phi[pos]))[:k]]
    comp_ids, comp_mask = ids_row.copy(), mask_row.copy()
    comp_ids[top], comp_mask[top] = PAD_ID, 0
    drop_rest = valid.copy()
    drop_rest[top] = False
    suff_ids, suff_mask = ids_row.copy(), mask_row.copy()
    suff_ids[drop_rest], suff_mask[drop_rest] = PAD_ID, 0
    p_comp = tox_score(sess, head, comp_ids[None, :], comp_mask[None, :])[0]
    p_suff = tox_score(sess, head, suff_ids[None, :], suff_mask[None, :])[0]
    sign = 1.0 if p_clean >= 0.5 else -1.0
    comp = 1.0 if sign * (p_clean - p_comp) >= FAITH_TAU else 0.0
    suff = 1.0 if sign * (p_suff - p_clean) <= FAITH_TAU else 0.0
    return comp, suff


def explanation_subsample(g: np.ndarray, expl_n: int, seed: int):
    """Seeded row indices: the first expl_n rows of each group."""
    rng = np.random.default_rng(seed)
    out = []
    for k in np.unique(g):
        idx = np.where(g == k)[0]
        rng.shuffle(idx)
        out += list(idx[:expl_n])
    return np.array(sorted(out), dtype=np.int64)


def time_session(sess, head, ids, mask, n: int, batch_rows: int = 256, reps: int = 3):
    for i in range(min(10, n)):
        tox_score(sess, head, ids[i:i + 1], mask[i:i + 1])
    lat = []
    for i in range(n):
        s = time.perf_counter_ns()
        tox_score(sess, head, ids[i:i + 1], mask[i:i + 1])
        lat.append(time.perf_counter_ns() - s)
    rows = ids[:batch_rows]
    bt = []
    for _ in range(reps):
        s = time.perf_counter()
        tox_score(sess, head, rows, mask[:batch_rows])
        bt.append(time.perf_counter() - s)
    return {
        "n_single": n,
        "latency_ms_median": statistics.median(lat) / 1e6,
        "latency_ms_p95": float(np.percentile(lat, 95)) / 1e6,
        "latency_ms_p99": float(np.percentile(lat, 99)) / 1e6,
        "batch_rows": batch_rows,
        "batch_ms_per_row_median": statistics.median(bt) * 1e3 / batch_rows,
        "energy_j_per_inference": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    ap.add_argument("--data", default=os.path.join(HERE, "data", "civilcomments.npz"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--latency-n", type=int, default=200)
    ap.add_argument("--expl-n", type=int, default=32, help="explanation rows per group")
    ap.add_argument("--record-hostname", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.models, "manifest.json")) as fh:
        manifest = json.load(fh)
    names = [n for n in manifest if n not in ("distilbert_error",)]
    # each candidate runs the file the manifest names for it ("run": the
    # reference and pruned candidates run float, int8/prune80_int8 run int8).
    # A candidate whose file is missing (e.g. left out for disk space) is
    # skipped, like int4 in the Adult ONNX Runtime runs.
    run_paths, skipped = {}, []
    for n in names:
        p = os.path.join(args.models, manifest[n]["files"]["run"])
        if os.path.isfile(p):
            run_paths[n] = p
        else:
            skipped.append(n)
    names = list(run_paths)
    if skipped:
        print("skipped (file missing):", ", ".join(skipped), flush=True)
    run_sess = {n: session(run_paths[n]) for n in names}

    d = np.load(args.data)
    group_names = [str(s) for s in d["group_names"]]
    G = len(group_names)

    # verify the float reference against the recorded probe probabilities, so a
    # wrong file or head index fails here instead of silently biasing the run
    check_path = os.path.join(args.models, "export_check.json")
    if os.path.isfile(check_path):
        with open(check_path) as fh:
            spot = json.load(fh).get("head_spot_check")
        if spot:
            ids_p = np.asarray(spot["ids"], dtype=np.int64)
            mask_p = np.asarray(spot["mask"], dtype=np.int64)
            p_run = tox_score(run_sess["ref"], manifest["ref"]["head"], ids_p, mask_p)
            err = float(np.max(np.abs(p_run - np.asarray(spot["probs"]))))
            if err > 1e-3:
                sys.exit(f"reference parity check failed: max|dp| {err:.4f} against "
                         f"export_check.json (wrong file or head?)")
            print(f"reference parity check ok (max|dp| {err:.2e})", flush=True)

    info = {
        "label": args.label,
        "hostname": __import__("socket").gethostname() if args.record_hostname else None,
        "platform": __import__("platform").platform(),
        "machine": __import__("platform").machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "mem_total_gib": mem_total_gib(),
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "kernel": __import__("platform").release(),
        "runtime": f"onnxruntime {ort.__version__}",
        "task": "text-civilcomments",
        "models": {n: os.path.basename(run_paths[n]) for n in names},
        "manifest_source": {n: manifest[n]["source"] for n in names},
        "head": {n: manifest[n]["head"] for n in names},
        "explanations": f"occlusion, subsample {args.expl_n} rows per group, tau {FAITH_TAU}",
        "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "energy_source": "none",
    }
    with open(os.path.join(args.out, "host.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    timing = {}
    for n in names:
        timing[n] = time_session(run_sess[n], manifest[n]["head"], d["ids_confirm"],
                                 d["mask_confirm"], args.latency_n)
        print(f"{n:14s} latency {timing[n]['latency_ms_median']:.2f} ms "
              f"(p95 {timing[n]['latency_ms_p95']:.2f}) batch "
              f"{timing[n]['batch_ms_per_row_median']:.3f} ms/row", flush=True)
    with open(os.path.join(args.out, "timing.json"), "w") as fh:
        json.dump(timing, fh, indent=2)

    for split in ("select", "confirm"):
        ids, mask = d[f"ids_{split}"], d[f"mask_{split}"]
        y, g = d[f"y_{split}"], d[f"g_{split}"]
        n = len(y)
        arrays = {"y": y, "g": g}
        expl_idx = explanation_subsample(g, args.expl_n, seed=1 if split == "select" else 2)
        phi_ref = {}
        for i in expl_idx:
            _, phi, rem = occlusion_examples(run_sess["ref"], manifest["ref"]["head"],
                                             ids[i], mask[i])
            phi_ref[i] = (phi, rem)
        for ni in names:
            proba = batch_prob(run_sess[ni], manifest[ni]["head"], ids, mask)
            arrays[f"pred_{ni}"] = (proba >= 0.5).astype(np.uint8)
            arrays[f"proba_{ni}"] = proba
            rho = np.full(n, np.nan, dtype=np.float32)
            f1 = np.full(n, np.nan, dtype=np.float32)
            f3 = np.full(n, np.nan, dtype=np.float32)
            s1 = np.full(n, np.nan, dtype=np.float32)
            s3 = np.full(n, np.nan, dtype=np.float32)
            for i in expl_idx:
                if ni == "ref":
                    phi_c, rem_c = phi_ref[i]
                else:
                    _, phi_c, rem_c = occlusion_examples(run_sess[ni], manifest[ni]["head"],
                                                         ids[i], mask[i])
                phi_r, rem_r = phi_ref[i]
                valid = rem_c & rem_r                  # positions removable for both models
                rho[i] = spearman_valid(phi_c, phi_r, valid)
                comp1, suff1 = indicators_for(run_sess[ni], manifest[ni]["head"], ids[i],
                                              mask[i], phi_c, valid, float(proba[i]), 1)
                comp3, suff3 = indicators_for(run_sess[ni], manifest[ni]["head"], ids[i],
                                              mask[i], phi_c, valid, float(proba[i]), 3)
                f1[i], s1[i] = comp1, suff1
                f3[i], s3[i] = comp3, suff3
            arrays[f"rho_{ni}"] = rho
            arrays[f"faith1_{ni}"] = f1
            arrays[f"faith3_{ni}"] = f3
            arrays[f"suff1_{ni}"] = s1
            arrays[f"suff3_{ni}"] = s3
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), **arrays)
        print(f"wrote {split}.npz ({n} rows, {len(names)} candidates, "
              f"explanations on {len(expl_idx)} rows)", flush=True)


if __name__ == "__main__":
    main()
