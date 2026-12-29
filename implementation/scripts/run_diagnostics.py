#!/usr/bin/env python3
"""Compute the extended diagnostics for the pilot (paper P3: report per group).

Two kinds of output, written next to the device runs:

    results/<label>/diagnostics.json   per device run, from the stored
                       per-example outputs: calibration (Brier, ECE),
                       threshold-free (ROC-AUC, selection rate and its
                       shift, end-state FNR/FPR, equalized-odds gaps),
                       flip directions (benefit->harm vs harm->benefit)
                       and paired bootstrap intervals of Delta FNR_g and
                       Delta FPR_g, for every candidate of that run

    results/model-diagnostics.json   once, model-level (the candidate
                       weights are the same copy on every board):
                       recourse R^FN_g, a loss-threshold membership-inference
                       attack AUC (stored only; privacy is outside D) and
                       noise-robustness, computed with the numpy
                       forward pass of the shared weights on the numpy
                       reference run's stored decisions

Usage:  python3 -I scripts/run_diagnostics.py [--runs results/asus-nuc14 ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from edgeethics import model as M  # noqa: E402
from edgeethics.diagnostics import (brier_score, delta_rate_ci, ece,  # noqa: E402
                                    end_state_rates, eo_gaps, flip_directions,
                                    mia_auc, noise_flips, recourse_costs,
                                    roc_auc, selection_rates)
from edgeethics.metrics import paired_cells  # noqa: E402

SIGMAS = [0.05, 0.10, 0.20]


def _r(d):
    """Round floats in nested dicts for a readable JSON file."""
    if isinstance(d, dict):
        return {k: _r(v) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, 5)
    return d


def recourse_spec(d: np.ndarray) -> dict:
    """Actionable inputs, candidate values and cost units for recourse.

    Actionable: capital-gain, capital-loss and hours-per-week (numeric) and
    the workclass and occupation one-hot blocks (switch category, turning the
    current one-hot off and another on). Age and education are not changeable;
    marital status, relationship and native country are treated as fixed
    context. Numeric changes are costed in percentile shifts of the training
    distribution (Ustun et al., 2019); a category switch costs 1. This is a
    declared modeling choice, not a canonical cost function.
    """
    names = [str(s) for s in d["feature_names"]]
    Xtr = d["X_train"]
    numeric = []
    for target in ("num:capital-gain", "num:capital-loss", "num:hours-per-week"):
        j = names.index(target)
        grid = np.unique(np.quantile(Xtr[:, j], np.linspace(0.02, 0.98, 15)))
        numeric.append((j, [float(v) for v in grid], np.sort(Xtr[:, j].astype(np.float64))))
    cat_blocks = [[j for j, n in enumerate(names) if n.startswith(f"cat:{block}=")]
                  for block in ("workclass", "occupation")]
    return {"numeric": numeric, "cat_blocks": cat_blocks, "cat_cost": 1.0}


def run_level(z, group_names, G, boot: int, seed: int) -> dict:
    """Diagnostics computable from the stored per-example arrays of one run."""
    y, g = z["y"], z["g"]
    fnr_ref, fpr_ref = end_state_rates(y, z["pred_ref"], g, G)
    report = {}
    for n in [k[len("pred_"):] for k in z if k.startswith("pred_")]:
        proba, pred = z[f"proba_{n}"], z[f"pred_{n}"]
        fnr_c, fpr_c = end_state_rates(y, pred, g, G)
        gaps_ref, gaps_c = eo_gaps(fnr_ref, fpr_ref), eo_gaps(fnr_c, fpr_c)
        sel_ref, sel_c = selection_rates(z["pred_ref"], g, G), selection_rates(pred, g, G)
        rep = {
            "brier_ref": brier_score(y, z["proba_ref"]), "ece_ref": ece(y, z["proba_ref"]),
            "auc_ref": roc_auc(y, z["proba_ref"]),
            "brier": {}, "brier_ref_group": {}, "ece": {}, "ece_ref_group": {},
            "auc": {}, "auc_ref_group": {}, "auc_delta": None,
            "selection_rate": {}, "selection_rate_shift": {},
            "fnr_ref": {}, "fpr_ref": {}, "fnr_cand": {}, "fpr_cand": {},
            "eo_gap_fn_ref": gaps_ref[0], "eo_gap_fp_ref": gaps_ref[1],
            "eo_gap_fn_cand": gaps_c[0], "eo_gap_fp_cand": gaps_c[1],
            "flips": {},
            "delta_fnr_ci": {}, "delta_fpr_ci": {},
        }
        for k in range(G):
            m = g == k
            rep["brier"][group_names[k]] = brier_score(y[m], proba[m])
            rep["brier_ref_group"][group_names[k]] = brier_score(y[m], z["proba_ref"][m])
            rep["ece"][group_names[k]] = ece(y[m], proba[m])
            rep["ece_ref_group"][group_names[k]] = ece(y[m], z["proba_ref"][m])
            rep["auc"][group_names[k]] = roc_auc(y[m], proba[m])
            rep["auc_ref_group"][group_names[k]] = roc_auc(y[m], z["proba_ref"][m])
            rep["selection_rate"][group_names[k]] = float(sel_c[k])
            rep["selection_rate_shift"][group_names[k]] = float(sel_c[k] - sel_ref[k])
            rep["fnr_ref"][group_names[k]] = float(fnr_ref[k])
            rep["fpr_ref"][group_names[k]] = float(fpr_ref[k])
            rep["fnr_cand"][group_names[k]] = float(fnr_c[k])
            rep["fpr_cand"][group_names[k]] = float(fpr_c[k])
        rep["auc_delta"] = roc_auc(y, proba) - roc_auc(y, z["proba_ref"])
        rep["flips"] = flip_directions(y, z["pred_ref"], pred, g, G)
        for label, key in ((1, "delta_fnr_ci"), (0, "delta_fpr_ci")):
            ci = delta_rate_ci(y, z["pred_ref"], pred, g, G, label, boot, seed)
            rep[key] = {group_names[k]: {"point": ci["point"][k], "lo": ci["lo"][k], "hi": ci["hi"][k]}
                        for k in ci["point"]}
        report[n] = _r(rep)
    return report


def model_level(d, params, group_names, G, X_eval, y, g, seed: int) -> dict:
    """Recourse, MIA attack AUC and noise robustness (numpy forward pass).

    Uses the confirm split's stored decisions of the numpy run, so it is
    self-consistent with the numpy results; identical across devices by
    construction (the weights are the same copy everywhere).
    """
    spec = recourse_spec(d)
    numeric_cols = [j for j, n in enumerate(str(s) for s in d["feature_names"])
                    if n.startswith("num:")]
    out = {}
    for n, p in params.items():
        pred = (M.predict_proba(p, X_eval) >= 0.5).astype(np.uint8)
        out[n] = _r({
            "recourse": recourse_costs(p, X_eval, y, pred, g, G, spec),
            "mia_auc": mia_auc(p, d["X_train"], d["y_train"], d["g_train"],
                               d["X_confirm"], y, d["g_confirm"], G),
            "noise": noise_flips(p, X_eval, y, g, G, SIGMAS, numeric_cols, seed),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="device run dirs; default: every results/* with decisions")
    ap.add_argument("--numpy-run", default=os.path.join(ROOT, "results", "asus-nuc14"),
                    help="numpy reference run for the model-level diagnostics")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cache", "adult.npz"))
    ap.add_argument("--hf-diagnostics", default=os.path.join(ROOT, "results", "hf-asus-nuc14",
                                                             "diagnostics.json"),
                    help="stored CivilComments diagnostics, for its group names")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    d = np.load(args.data)
    data_names = [str(s) for s in d["group_names"]]
    with open(args.hf_diagnostics) as fh:
        hf_names = [str(s) for s in json.load(fh)["group_names"]]
    runs = args.runs or [p for p in sorted(glob.glob(os.path.join(ROOT, "results", "*")))
                         if os.path.isfile(os.path.join(p, "decisions_confirm.json"))]
    for run in runs:
        with open(os.path.join(run, "host.json")) as fh:
            task = json.load(fh).get("task", "adult")
        # the CivilComments runs carry no group_names of their own in the stored
        # diagnostics path; every other task reads the names from the data npz
        group_names, G = (hf_names, len(hf_names)) if task in ("civilcomments", "text-civilcomments") \
            else (data_names, len(data_names))
        with np.load(os.path.join(run, "confirm.npz")) as z:
            report = run_level(dict(z), group_names, G, args.boot, args.seed)
        out = os.path.join(run, "diagnostics.json")
        note = None
        if task != "adult":
            # recourse, membership inference and noise robustness are tabular
            # diagnostics (actionable inputs, a training split, Gaussian input
            # noise); they are not defined for the text pilot
            note = f"task {task}: run-level diagnostics only; recourse/MIA/noise are not defined"
        with open(out, "w") as fh:
            json.dump({"group_names": group_names, "candidates": report,
                       "note": note}, fh, indent=2)
        print(f"wrote {out} ({len(report)} candidates)", flush=True)

    # model-level diagnostics (recourse/MIA/noise), for the tabular data with
    # numeric and one-hot features; other tasks store run-level diagnostics only
    feature_names = [str(s) for s in d["feature_names"]]
    if not any(n.startswith("num:") for n in feature_names):
        print("model-level diagnostics skipped: no numeric/one-hot features in --data")
        return
    manifest = json.load(open(os.path.join(args.models, "manifest.json")))
    params = {n: M.load_candidate(os.path.join(args.models, f"{n}.npz")) for n in manifest}
    with np.load(os.path.join(args.numpy_run, "confirm.npz")) as z:
        X, y, g = d["X_confirm"], z["y"], z["g"]
    ml = model_level(d, params, data_names, len(data_names), X, y, g, args.seed)
    out = os.path.join(ROOT, "results", "model-diagnostics.json")
    with open(out, "w") as fh:
        json.dump({"group_names": data_names, "numpy_run": args.numpy_run,
                   "note": "recourse, MIA and noise use the numpy forward pass of the "
                           "shared candidate weights; identical across devices by construction",
                   "candidates": ml}, fh, indent=2)
    print(f"wrote {out} ({len(ml)} candidates)", flush=True)


if __name__ == "__main__":
    main()
